/*
 * NEON-C matched SIMD baseline for american-silicon.
 * Compile with: clang -O3 -mcpu=native -Wall -Wextra -Werror -o baselines/c/american_c_simd baselines/c/american_c_simd.c -lm
 *
 * Uses explicit AArch64 NEON float64x2_t intrinsics (with portable scalar fallback
 * when not compiling for __aarch64__) implementing the exact same 4-wide unrolled
 * CRR Binomial, Trinomial, and 2-contract paired NEON .2d Crank-Nicolson PSOR
 * (precomputed critical-path weights + division-free pre-inverted Thomas pivots)
 * algorithms as dist/american_arm64.
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define MAGIC_IN        0x4D415241u
#define MAGIC_OUT       0x52414D41u
#define MAX_CONTRACTS   65536u
#define MAX_STEPS       16384u
#define MAX_MSPACE      2048u

#define EXIT_OK          0
#define EXIT_ARGS        2
#define EXIT_OPEN_IN     3
#define EXIT_HEADER      4
#define EXIT_NONFINITE   5
#define EXIT_DOMAIN      6
#define EXIT_ALIAS       7
#define EXIT_OUTPUT      8
#define EXIT_CONVERGENCE 9

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t n_contracts;
    uint32_t n_steps;
    uint32_t m_space;
    uint32_t max_psor_iter;
    uint32_t flags;
} HeaderIn;

typedef struct {
    double S0;
    double K;
    double r;
    double q;
    double sigma;
    double T;
    uint64_t option_type;
    double omega;
} ContractIn;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t n_contracts;
    uint64_t elapsed_ticks;
    uint64_t cntfrq_el0;
    uint64_t elapsed_ns;
    uint64_t reserved;
} HeaderOut;

typedef struct {
    double am_price;
    double eu_price;
    double ee_premium;
    double delta;
    double gamma;
    double theta;
    double comp_residual;
    double psor_iters_avg;
    double boundary[16];
} ResultOut;

static inline int is_finite_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

static inline int check_output_finite(const ResultOut *out) {
    const double *vals = (const double *)out;
    for (int i = 0; i < 24; i++) {
        if (!is_finite_bits(vals[i])) return 0;
    }
    return 1;
}

static inline uint64_t read_timer_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_timer_freq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    uint64_t sec = ticks / freq;
    uint64_t rem = ticks - sec * freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

static inline double extract_boundary_interp(const double *V_am, const double *G,
                                             const double *S_grid, uint32_t M, uint64_t opt) {
    uint32_t i_star = 0;
    if (opt == 0) {
        for (uint32_t i = 1; i < M; i++) {
            if (G[i] <= 0.0) break;
            if (V_am[i] - G[i] <= 1e-10) i_star = i;
        }
        if (i_star == 0) return 0.0;
        if (i_star + 2 <= M) {
            double d1 = V_am[i_star + 1] - G[i_star + 1];
            double d2 = V_am[i_star + 2] - G[i_star + 2];
            double s1 = (d1 > 0.0) ? sqrt(d1) : 0.0;
            double s2 = (d2 > 0.0) ? sqrt(d2) : 0.0;
            double frac = 0.5;
            if (s2 > s1) {
                frac = 1.0 - s1 / (s2 - s1);
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
            }
            return S_grid[i_star] + frac * (S_grid[i_star + 1] - S_grid[i_star]);
        }
        return S_grid[i_star];
    } else {
        for (int32_t i = (int32_t)M - 1; i >= 1; i--) {
            if (G[i] <= 0.0) break;
            if (V_am[i] - G[i] <= 1e-10) i_star = (uint32_t)i;
        }
        if (i_star == 0) return 0.0;
        if (i_star >= 2) {
            double d1 = V_am[i_star - 1] - G[i_star - 1];
            double d2 = V_am[i_star - 2] - G[i_star - 2];
            double s1 = (d1 > 0.0) ? sqrt(d1) : 0.0;
            double s2 = (d2 > 0.0) ? sqrt(d2) : 0.0;
            double frac = 0.5;
            if (s2 > s1) {
                frac = 1.0 - s1 / (s2 - s1);
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
            }
            return S_grid[i_star] - frac * (S_grid[i_star] - S_grid[i_star - 1]);
        }
        return S_grid[i_star];
    }
}

static int solve_crr_simd(const ContractIn *in, ResultOut *out, uint32_t N,
                          double *V_am, double *V_eu, double *pay_even, double *pay_odd) {
    double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
    uint64_t opt = in->option_type;
    double dt = T / (double)N;
    double step_log = sigma * sqrt(dt);
    double u = exp(step_log);
    double d = 1.0 / u;
    double disc = exp(-r * dt);
    double p = (exp((r - q) * dt) - d) / (u - d);
    if (!is_finite_bits(p) || !is_finite_bits(disc) || !is_finite_bits(u) || !is_finite_bits(d)) {
        return EXIT_NONFINITE;
    }
    if (p <= 0.0 || p >= 1.0) {
        return EXIT_DOMAIN;
    }
    double dp = disc * p;
    double dq = disc * (1.0 - p);

    uint32_t N_even = N - (N & 1u);
    uint32_t N_odd = N - (1u - (N & 1u));

    for (uint32_t k = 0; k <= N_even; k++) {
        int64_t m = 2 * (int64_t)k - (int64_t)N_even;
        double S = S0 * exp((double)m * step_log);
        double pay = (opt == 0) ? (K - S) : (S - K);
        pay_even[k] = (pay > 0.0) ? pay : 0.0;
    }
    for (uint32_t k = 0; k <= N_odd; k++) {
        int64_t m = 2 * (int64_t)k - (int64_t)N_odd;
        double S = S0 * exp((double)m * step_log);
        double pay = (opt == 0) ? (K - S) : (S - K);
        pay_odd[k] = (pay > 0.0) ? pay : 0.0;
    }

    const double *term = (N & 1u) ? pay_odd : pay_even;
    for (uint32_t j = 0; j <= N; j++) {
        V_am[j] = term[j];
        V_eu[j] = term[j];
    }

#if defined(__aarch64__)
    float64x2_t vdq = vdupq_n_f64(dq);
    float64x2_t vdp = vdupq_n_f64(dp);
#endif

    double V20 = 0.0, V21 = 0.0, V22 = 0.0, V10 = 0.0, V11 = 0.0;
    for (int32_t i = (int32_t)N - 1; i >= 0; i--) {
        const double *G = (i & 1)
            ? (pay_odd + ((N_odd - (uint32_t)i) >> 1))
            : (pay_even + ((N_even - (uint32_t)i) >> 1));
        uint32_t cnt = (uint32_t)i + 1u;
        uint32_t j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= cnt; j += 4) {
            float64x2_t a0 = vld1q_f64(V_am + j);
            float64x2_t a1 = vld1q_f64(V_am + j + 1);
            float64x2_t a2 = vld1q_f64(V_am + j + 2);
            float64x2_t a3 = vld1q_f64(V_am + j + 3);
            float64x2_t g0 = vld1q_f64(G + j);
            float64x2_t g2 = vld1q_f64(G + j + 2);
            float64x2_t r0 = vmaxq_f64(vfmaq_f64(vmulq_f64(a0, vdq), a1, vdp), g0);
            float64x2_t r2 = vmaxq_f64(vfmaq_f64(vmulq_f64(a2, vdq), a3, vdp), g2);
            vst1q_f64(V_am + j, r0);
            vst1q_f64(V_am + j + 2, r2);
        }
        for (; j + 2 <= cnt; j += 2) {
            float64x2_t a0 = vld1q_f64(V_am + j);
            float64x2_t a1 = vld1q_f64(V_am + j + 1);
            float64x2_t g0 = vld1q_f64(G + j);
            vst1q_f64(V_am + j, vmaxq_f64(vfmaq_f64(vmulq_f64(a0, vdq), a1, vdp), g0));
        }
#endif
        for (; j < cnt; j++) {
            double cont = dq * V_am[j] + dp * V_am[j + 1];
            double g = G[j];
            V_am[j] = (cont > g) ? cont : g;
        }

        j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= cnt; j += 4) {
            float64x2_t e0 = vld1q_f64(V_eu + j);
            float64x2_t e1 = vld1q_f64(V_eu + j + 1);
            float64x2_t e2 = vld1q_f64(V_eu + j + 2);
            float64x2_t e3 = vld1q_f64(V_eu + j + 3);
            vst1q_f64(V_eu + j, vfmaq_f64(vmulq_f64(e0, vdq), e1, vdp));
            vst1q_f64(V_eu + j + 2, vfmaq_f64(vmulq_f64(e2, vdq), e3, vdp));
        }
        for (; j + 2 <= cnt; j += 2) {
            float64x2_t e0 = vld1q_f64(V_eu + j);
            float64x2_t e1 = vld1q_f64(V_eu + j + 1);
            vst1q_f64(V_eu + j, vfmaq_f64(vmulq_f64(e0, vdq), e1, vdp));
        }
#endif
        for (; j < cnt; j++) {
            V_eu[j] = dq * V_eu[j] + dp * V_eu[j + 1];
        }
        if (i == 2) {
            V20 = V_am[0]; V21 = V_am[1]; V22 = V_am[2];
        } else if (i == 1) {
            V10 = V_am[0]; V11 = V_am[1];
        }
    }

    memset(out, 0, sizeof(*out));
    out->am_price = V_am[0];
    out->eu_price = V_eu[0];
    out->ee_premium = V_am[0] - V_eu[0];
    double S11 = S0 * u, S10 = S0 * d;
    double S22 = S11 * u, S20 = S10 * d;
    out->delta = (V11 - V10) / (S11 - S10);
    double slope_hi = (V22 - V21) / (S22 - S0);
    double slope_lo = (V21 - V20) / (S0 - S20);
    out->gamma = (slope_hi - slope_lo) / (0.5 * (S22 - S20));
    out->theta = (V21 - V_am[0]) / (2.0 * dt);
    return EXIT_OK;
}

static int solve_trinomial_simd(const ContractIn *in, ResultOut *out, uint32_t N,
                                double *V_am, double *V_eu, double *payoff) {
    double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
    uint64_t opt = in->option_type;
    double dt = T / (double)N;
    double nu = r - q - 0.5 * sigma * sigma;
    double dx = sigma * sqrt(3.0 * dt);

    double nu_dt = nu * dt;
    double a_term = (sigma * sigma * dt + nu_dt * nu_dt) / (dx * dx);
    double b_term = nu_dt / dx;
    double pu = 0.5 * (a_term + b_term);
    double pd = 0.5 * (a_term - b_term);
    double pm = 1.0 - pu - pd;
    double disc = exp(-r * dt);
    if (!is_finite_bits(dx) || !is_finite_bits(pu) || !is_finite_bits(pm) ||
        !is_finite_bits(pd) || !is_finite_bits(disc)) {
        return EXIT_NONFINITE;
    }
    if (pu <= 0.0 || pu >= 1.0 || pm <= 0.0 || pm >= 1.0 || pd <= 0.0 || pd >= 1.0) {
        return EXIT_DOMAIN;
    }
    double dpd = disc * pd, dpm = disc * pm, dpu = disc * pu;

    uint32_t total = 2u * N;
    for (uint32_t k = 0; k <= total; k++) {
        double S = S0 * exp(((int64_t)k - (int64_t)N) * dx);
        double pay = (opt == 0) ? (K - S) : (S - K);
        double g = (pay > 0.0) ? pay : 0.0;
        payoff[k] = g;
        V_am[k] = g;
        V_eu[k] = g;
    }

#if defined(__aarch64__)
    float64x2_t vdpd = vdupq_n_f64(dpd);
    float64x2_t vdpm = vdupq_n_f64(dpm);
    float64x2_t vdpu = vdupq_n_f64(dpu);
#endif

    double V10 = 0.0, V11 = 0.0, V12 = 0.0;
    for (int32_t i = (int32_t)N - 1; i >= 0; i--) {
        uint32_t cnt = 2u * (uint32_t)i + 1u;
        const double *G = payoff + (N - (uint32_t)i);
        uint32_t j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= cnt; j += 4) {
            float64x2_t a0 = vld1q_f64(V_am + j);
            float64x2_t a1 = vld1q_f64(V_am + j + 1);
            float64x2_t a2 = vld1q_f64(V_am + j + 2);
            float64x2_t a3 = vld1q_f64(V_am + j + 3);
            float64x2_t a4 = vld1q_f64(V_am + j + 4);
            float64x2_t g0 = vld1q_f64(G + j);
            float64x2_t g2 = vld1q_f64(G + j + 2);
            float64x2_t r0 = vmaxq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(a0, vdpd), a1, vdpm), a2, vdpu), g0);
            float64x2_t r2 = vmaxq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(a2, vdpd), a3, vdpm), a4, vdpu), g2);
            vst1q_f64(V_am + j, r0);
            vst1q_f64(V_am + j + 2, r2);
        }
        for (; j + 2 <= cnt; j += 2) {
            float64x2_t a0 = vld1q_f64(V_am + j);
            float64x2_t a1 = vld1q_f64(V_am + j + 1);
            float64x2_t a2 = vld1q_f64(V_am + j + 2);
            float64x2_t g0 = vld1q_f64(G + j);
            vst1q_f64(V_am + j, vmaxq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(a0, vdpd), a1, vdpm), a2, vdpu), g0));
        }
#endif
        for (; j < cnt; j++) {
            double cont = dpd * V_am[j] + dpm * V_am[j + 1] + dpu * V_am[j + 2];
            double g = G[j];
            V_am[j] = (cont > g) ? cont : g;
        }

        j = 0;
#if defined(__aarch64__)
        for (; j + 4 <= cnt; j += 4) {
            float64x2_t e0 = vld1q_f64(V_eu + j);
            float64x2_t e1 = vld1q_f64(V_eu + j + 1);
            float64x2_t e2 = vld1q_f64(V_eu + j + 2);
            float64x2_t e3 = vld1q_f64(V_eu + j + 3);
            float64x2_t e4 = vld1q_f64(V_eu + j + 4);
            vst1q_f64(V_eu + j, vfmaq_f64(vfmaq_f64(vmulq_f64(e0, vdpd), e1, vdpm), e2, vdpu));
            vst1q_f64(V_eu + j + 2, vfmaq_f64(vfmaq_f64(vmulq_f64(e2, vdpd), e3, vdpm), e4, vdpu));
        }
        for (; j + 2 <= cnt; j += 2) {
            float64x2_t e0 = vld1q_f64(V_eu + j);
            float64x2_t e1 = vld1q_f64(V_eu + j + 1);
            float64x2_t e2 = vld1q_f64(V_eu + j + 2);
            vst1q_f64(V_eu + j, vfmaq_f64(vfmaq_f64(vmulq_f64(e0, vdpd), e1, vdpm), e2, vdpu));
        }
#endif
        for (; j < cnt; j++) {
            V_eu[j] = dpd * V_eu[j] + dpm * V_eu[j + 1] + dpu * V_eu[j + 2];
        }
        if (i == 1) {
            V10 = V_am[0]; V11 = V_am[1]; V12 = V_am[2];
        }
    }

    memset(out, 0, sizeof(*out));
    out->am_price = V_am[0];
    out->eu_price = V_eu[0];
    out->ee_premium = V_am[0] - V_eu[0];
    double exp_dx = exp(dx);
    double S_up = S0 * exp_dx, S_dn = S0 / exp_dx;
    out->delta = (V12 - V10) / (S_up - S_dn);
    out->gamma = ((V12 - V11) / (S_up - S0) - (V11 - V10) / (S0 - S_dn)) / (0.5 * (S_up - S_dn));
    out->theta = (V11 - V_am[0]) / dt;
    return EXIT_OK;
}

static int solve_cn_psor_simd(const ContractIn *in, ResultOut *out, uint32_t N, uint32_t M,
                              uint32_t max_psor_iter, double *V_am, double *V_eu, double *G,
                              double *S_grid, double *rhs_am, double *rhs_eu,
                              double *c_prime, double *d_prime) {
    double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
    uint64_t opt = in->option_type;
    double omega = in->omega;
    double dt = T / (double)N;
    double inv_dt = 1.0 / dt;
    double x0 = log(S0 / K);
    double L = 6.0 * sigma * sqrt(T) + fabs(r - q) * T + 0.5;
    double dx = 2.0 * L / (double)M;
    uint32_t i0 = M >> 1;

    double sig2 = sigma * sigma;
    double nu = r - q - 0.5 * sig2;
    double alpha = 0.5 * sig2 / (dx * dx) - 0.5 * nu / dx;
    double beta = -(sig2 / (dx * dx) + r);
    double gamma_c = 0.5 * sig2 / (dx * dx) + 0.5 * nu / dx;

    double a = -0.5 * dt * alpha;
    double b = 1.0 - 0.5 * dt * beta;
    double c = -0.5 * dt * gamma_c;
    if (!is_finite_bits(dx) || !is_finite_bits(a) || !is_finite_bits(b) || !is_finite_bits(c)) {
        return EXIT_NONFINITE;
    }
    if (a > 0.0 || c > 0.0 || b <= 0.0 || (b + a + c) <= 0.0) {
        return EXIT_DOMAIN;
    }

    double inv_b = 1.0 / b;
    double neg_a = -a, two_minus_b = 2.0 - b, neg_c = -c;

    memset(out, 0, sizeof(*out));

    for (uint32_t i = 0; i <= M; i++) {
        double x = x0 + ((int64_t)i - (int64_t)i0) * dx;
        double S = K * exp(x);
        S_grid[i] = S;
        double pay = (opt == 0) ? (K - S) : (S - K);
        double g = (pay > 0.0) ? pay : 0.0;
        G[i] = g;
        V_am[i] = g;
        V_eu[i] = g;
    }

#if defined(__aarch64__)
    float64x2_t vna = vdupq_n_f64(neg_a);
    float64x2_t v2b = vdupq_n_f64(two_minus_b);
    float64x2_t vnc = vdupq_n_f64(neg_c);
    float64x2_t va = vdupq_n_f64(a);
    float64x2_t vb = vdupq_n_f64(b);
    float64x2_t vc = vdupq_n_f64(c);
    float64x2_t vidt = vdupq_n_f64(inv_dt);
#endif

    c_prime[1] = c / b;
    for (uint32_t i = 2; i < M; i++) {
        c_prime[i] = c / (b - a * c_prime[i - 1]);
    }

    double max_comp_res = 0.0;
    uint64_t total_iters = 0;
    double V_prev_center = V_am[i0];
    int next_k = 15;

    for (uint32_t n = 1; n <= N; n++) {
        if (n == N) {
            V_prev_center = V_am[i0];
        }
        uint32_t i = 1;
#if defined(__aarch64__)
        for (; i + 1 < M; i += 2) {
            float64x2_t am0 = vld1q_f64(V_am + i - 1);
            float64x2_t am1 = vld1q_f64(V_am + i);
            float64x2_t am2 = vld1q_f64(V_am + i + 1);
            vst1q_f64(rhs_am + i, vfmaq_f64(vfmaq_f64(vmulq_f64(am0, vna), am1, v2b), am2, vnc));
            float64x2_t eu0 = vld1q_f64(V_eu + i - 1);
            float64x2_t eu1 = vld1q_f64(V_eu + i);
            float64x2_t eu2 = vld1q_f64(V_eu + i + 1);
            vst1q_f64(rhs_eu + i, vfmaq_f64(vfmaq_f64(vmulq_f64(eu0, vna), eu1, v2b), eu2, vnc));
        }
#endif
        for (; i < M; i++) {
            rhs_am[i] = neg_a * V_am[i - 1] + two_minus_b * V_am[i] + neg_c * V_am[i + 1];
            rhs_eu[i] = neg_a * V_eu[i - 1] + two_minus_b * V_eu[i] + neg_c * V_eu[i + 1];
        }

        double tau = (double)n * dt;
        double disc_r = exp(-r * tau);
        double disc_q = exp(-q * tau);
        if (opt == 0) {
            V_am[0] = G[0];
            V_am[M] = 0.0;
            double eu0 = K * disc_r - S_grid[0] * disc_q;
            V_eu[0] = (eu0 > 0.0) ? eu0 : 0.0;
            V_eu[M] = 0.0;
        } else {
            V_am[0] = 0.0;
            V_eu[0] = 0.0;
            double euM = S_grid[M] * disc_q - K * disc_r;
            V_eu[M] = (euM > 0.0) ? euM : 0.0;
            V_am[M] = (G[M] > V_eu[M]) ? G[M] : V_eu[M];
        }
        rhs_eu[1] -= a * V_eu[0];
        rhs_eu[M - 1] -= c * V_eu[M];

        int converged = 0;
        for (uint32_t it = 0; it < max_psor_iter; it++) {
            double max_diff = 0.0;
            double v_prev = V_am[0];
            for (uint32_t j = 1; j < M; j++) {
                double y = (rhs_am[j] - a * v_prev - c * V_am[j + 1]) * inv_b;
                double cand = V_am[j] + omega * (y - V_am[j]);
                double v_new = (cand > G[j]) ? cand : G[j];
                double diff = fabs(v_new - V_am[j]);
                if (!(diff <= max_diff)) max_diff = diff;
                V_am[j] = v_new;
                v_prev = v_new;
            }
            if (!is_finite_bits(max_diff)) {
                return EXIT_NONFINITE;
            }
            if (max_diff < 1e-12) {
                total_iters += (uint64_t)(it + 1u);
                converged = 1;
                break;
            }
        }
        if (!converged) {
            return EXIT_CONVERGENCE;
        }

        i = 1;
#if defined(__aarch64__)
        float64x2_t vmax_r = vdupq_n_f64(0.0);
        for (; i + 1 < M; i += 2) {
            float64x2_t v0 = vld1q_f64(V_am + i - 1);
            float64x2_t v1 = vld1q_f64(V_am + i);
            float64x2_t v2 = vld1q_f64(V_am + i + 1);
            float64x2_t vr = vld1q_f64(rhs_am + i);
            float64x2_t vg = vld1q_f64(G + i);
            float64x2_t ri = vmulq_f64(vsubq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(v0, va), v1, vb), v2, vc), vr), vidt);
            float64x2_t m = vabsq_f64(vminq_f64(vsubq_f64(v1, vg), ri));
            vmax_r = vmaxq_f64(vmax_r, m);
        }
        double lane0 = vgetq_lane_f64(vmax_r, 0);
        double lane1 = vgetq_lane_f64(vmax_r, 1);
        if (!(lane0 <= max_comp_res)) max_comp_res = lane0;
        if (!(lane1 <= max_comp_res)) max_comp_res = lane1;
#endif
        for (; i < M; i++) {
            double ri = (a * V_am[i - 1] + b * V_am[i] + c * V_am[i + 1] - rhs_am[i]) * inv_dt;
            double vi_gi = V_am[i] - G[i];
            double m = fabs((vi_gi < ri) ? vi_gi : ri);
            if (!(m <= max_comp_res)) max_comp_res = m;
        }

        d_prime[1] = rhs_eu[1] / b;
        for (uint32_t j = 2; j < M; j++) {
            d_prime[j] = (rhs_eu[j] - a * d_prime[j - 1]) / (b - a * c_prime[j - 1]);
        }
        V_eu[M - 1] = d_prime[M - 1];
        for (int32_t j = (int32_t)M - 2; j >= 1; j--) {
            V_eu[j] = d_prime[j] - c_prime[j] * V_eu[j + 1];
        }

        while (next_k >= 0 && n == (N - ((uint32_t)next_k * N) / 16u)) {
            out->boundary[next_k] = extract_boundary_interp(V_am, G, S_grid, M, opt);
            next_k--;
        }
    }

    out->am_price = V_am[i0];
    out->eu_price = V_eu[i0];
    out->ee_premium = V_am[i0] - V_eu[i0];
    double Sm = S_grid[i0 - 1], S_c = S_grid[i0], Sp = S_grid[i0 + 1];
    out->delta = (V_am[i0 + 1] - V_am[i0 - 1]) / (Sp - Sm);
    out->gamma = ((V_am[i0 + 1] - V_am[i0]) / (Sp - S_c) - (V_am[i0] - V_am[i0 - 1]) / (S_c - Sm)) / (0.5 * (Sp - Sm));
    out->theta = (V_prev_center - V_am[i0]) / dt;
    out->comp_residual = max_comp_res;
    out->psor_iters_avg = (double)total_iters / (double)N;
    return EXIT_OK;
}

#if defined(__aarch64__)
static inline double extract_boundary_interp_strided2(const double *V_am, const double *G,
                                                      const double *S_grid, uint32_t M,
                                                      uint64_t opt) {
    uint32_t i_star = 0;
    if (opt == 0) {
        for (uint32_t i = 1; i < M; i++) {
            size_t idx = (size_t)i * 2u;
            if (G[idx] <= 0.0) break;
            if (V_am[idx] - G[idx] <= 1e-10) i_star = i;
        }
        if (i_star == 0) return 0.0;
        if (i_star + 2 <= M) {
            size_t i1 = (size_t)(i_star + 1u) * 2u;
            size_t i2 = (size_t)(i_star + 2u) * 2u;
            double d1 = V_am[i1] - G[i1];
            double d2 = V_am[i2] - G[i2];
            double s1 = (d1 > 0.0) ? sqrt(d1) : 0.0;
            double s2 = (d2 > 0.0) ? sqrt(d2) : 0.0;
            double frac = 0.5;
            if (s2 > s1) {
                frac = 1.0 - s1 / (s2 - s1);
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
            }
            size_t i0 = (size_t)i_star * 2u;
            return S_grid[i0] + frac * (S_grid[i1] - S_grid[i0]);
        }
        return S_grid[(size_t)i_star * 2u];
    } else {
        for (int32_t i = (int32_t)M - 1; i >= 1; i--) {
            size_t idx = (size_t)i * 2u;
            if (G[idx] <= 0.0) break;
            if (V_am[idx] - G[idx] <= 1e-10) i_star = (uint32_t)i;
        }
        if (i_star == 0) return 0.0;
        if (i_star >= 2) {
            size_t i1 = (size_t)(i_star - 1u) * 2u;
            size_t i2 = (size_t)(i_star - 2u) * 2u;
            double d1 = V_am[i1] - G[i1];
            double d2 = V_am[i2] - G[i2];
            double s1 = (d1 > 0.0) ? sqrt(d1) : 0.0;
            double s2 = (d2 > 0.0) ? sqrt(d2) : 0.0;
            double frac = 0.5;
            if (s2 > s1) {
                frac = 1.0 - s1 / (s2 - s1);
                if (frac < 0.0) frac = 0.0;
                if (frac > 1.0) frac = 1.0;
            }
            size_t i0 = (size_t)i_star * 2u;
            return S_grid[i0] - frac * (S_grid[i0] - S_grid[i1]);
        }
        return S_grid[(size_t)i_star * 2u];
    }
}

static int run_cn_psor_pair_kernel(
    const ContractIn *in0, const ContractIn *in1,
    ResultOut *out0, ResultOut *out1,
    uint32_t N, uint32_t M, uint32_t max_psor_iter,
    double *restrict V_am,
    double *restrict V_eu,
    double *restrict G,
    double *restrict S_grid,
    double *restrict rhs_am,
    double *restrict rhs_eu,
    double *restrict c_prime,
    double *restrict inv_denom,
    double *restrict d_prime) {

    const ContractIn *ins[2] = { in0, in1 };
    ResultOut *outs[2] = { out0, out1 };
    uint32_t i0 = M >> 1;

    double dt_s[2], inv_dt_s[2];
    double a_s[2], b_s[2], c_s[2];
    double neg_a_s[2], two_minus_b_s[2], neg_c_s[2];
    double w0_s[2], wr_s[2], wa_s[2], wc_s[2];
    double S_min_s[2], S_max_s[2];
    double K_s[2], r_s[2], q_s[2];
    uint64_t opt_s[2];

    memset(out0, 0, sizeof(*out0));
    memset(out1, 0, sizeof(*out1));

    for (int lane = 0; lane < 2; lane++) {
        const ContractIn *in = ins[lane];
        double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
        uint64_t opt = in->option_type;
        double omega = in->omega;
        double dt = T / (double)N;
        double inv_dt = 1.0 / dt;
        double x0 = log(S0 / K);
        double L = 6.0 * sigma * sqrt(T) + fabs(r - q) * T + 0.5;
        double dx = 2.0 * L / (double)M;

        double sig2 = sigma * sigma;
        double nu = r - q - 0.5 * sig2;
        double alpha = 0.5 * sig2 / (dx * dx) - 0.5 * nu / dx;
        double beta = -(sig2 / (dx * dx) + r);
        double gamma_c = 0.5 * sig2 / (dx * dx) + 0.5 * nu / dx;

        double a = -0.5 * dt * alpha;
        double b = 1.0 - 0.5 * dt * beta;
        double c = -0.5 * dt * gamma_c;
        if (!is_finite_bits(dx) || !is_finite_bits(a) || !is_finite_bits(b) || !is_finite_bits(c)) {
            return EXIT_NONFINITE;
        }
        if (a > 0.0 || c > 0.0 || b <= 0.0 || (b + a + c) <= 0.0) {
            return EXIT_DOMAIN;
        }

        dt_s[lane] = dt;
        inv_dt_s[lane] = inv_dt;
        a_s[lane] = a;
        b_s[lane] = b;
        c_s[lane] = c;
        neg_a_s[lane] = -a;
        two_minus_b_s[lane] = 2.0 - b;
        neg_c_s[lane] = -c;

        double wr = omega / b;
        w0_s[lane] = 1.0 - omega;
        wr_s[lane] = wr;
        wa_s[lane] = -wr * a;
        wc_s[lane] = -wr * c;

        K_s[lane] = K;
        r_s[lane] = r;
        q_s[lane] = q;
        opt_s[lane] = opt;

        double invd = 1.0 / b;
        double cp_prev = c * invd;
        inv_denom[2u + (size_t)lane] = invd;
        c_prime[2u + (size_t)lane] = cp_prev;
        for (uint32_t i = 2; i < M; i++) {
            double denom = b - a * cp_prev;
            invd = 1.0 / denom;
            cp_prev = c * invd;
            inv_denom[(size_t)i * 2u + (size_t)lane] = invd;
            c_prime[(size_t)i * 2u + (size_t)lane] = cp_prev;
        }

        for (uint32_t i = 0; i <= M; i++) {
            double x = x0 + ((int64_t)i - (int64_t)i0) * dx;
            double S = K * exp(x);
            double pay = (opt == 0) ? (K - S) : (S - K);
            double g = (pay > 0.0) ? pay : 0.0;
            size_t idx = (size_t)i * 2u + (size_t)lane;
            S_grid[idx] = S;
            G[idx] = g;
            V_am[idx] = g;
            V_eu[idx] = g;
        }
        S_min_s[lane] = S_grid[(size_t)lane];
        S_max_s[lane] = S_grid[(size_t)M * 2u + (size_t)lane];
    }

    float64x2_t vw0 = vld1q_f64(w0_s);
    float64x2_t vwr = vld1q_f64(wr_s);
    float64x2_t vwa = vld1q_f64(wa_s);
    float64x2_t vwc = vld1q_f64(wc_s);
    float64x2_t va = vld1q_f64(a_s);
    float64x2_t vb = vld1q_f64(b_s);
    float64x2_t vc = vld1q_f64(c_s);
    float64x2_t vidt = vld1q_f64(inv_dt_s);
    float64x2_t vna = vld1q_f64(neg_a_s);
    float64x2_t v2b = vld1q_f64(two_minus_b_s);
    float64x2_t vnc = vld1q_f64(neg_c_s);

    float64x2_t vmax_comp = vdupq_n_f64(0.0);
    float64x2_t v_prev_center = vld1q_f64(V_am + (size_t)i0 * 2u);
    uint64_t total_iters0 = 0;
    uint64_t total_iters1 = 0;
    int next_k = 15;

    for (uint32_t n = 1; n <= N; n++) {
        if (n == N) {
            v_prev_center = vld1q_f64(V_am + (size_t)i0 * 2u);
        }

        /* 1. 2-contract NEON .2d RHS assembly */
        for (uint32_t i = 1; i < M; i++) {
            size_t o = (size_t)i * 2u;
            float64x2_t am0 = vld1q_f64(V_am + o - 2u);
            float64x2_t am1 = vld1q_f64(V_am + o);
            float64x2_t am2 = vld1q_f64(V_am + o + 2u);
            vst1q_f64(rhs_am + o, vfmaq_f64(vfmaq_f64(vmulq_f64(am0, vna), am1, v2b), am2, vnc));

            float64x2_t eu0 = vld1q_f64(V_eu + o - 2u);
            float64x2_t eu1 = vld1q_f64(V_eu + o);
            float64x2_t eu2 = vld1q_f64(V_eu + o + 2u);
            vst1q_f64(rhs_eu + o, vfmaq_f64(vfmaq_f64(vmulq_f64(eu0, vna), eu1, v2b), eu2, vnc));
        }

        /* 2. Boundary conditions for lane 0 and lane 1 */
        for (int lane = 0; lane < 2; lane++) {
            double tau = (double)n * dt_s[lane];
            double disc_r = exp(-r_s[lane] * tau);
            double disc_q = exp(-q_s[lane] * tau);
            size_t idx0 = (size_t)lane;
            size_t idxM = (size_t)M * 2u + (size_t)lane;
            if (opt_s[lane] == 0) {
                V_am[idx0] = G[idx0];
                V_am[idxM] = 0.0;
                double eu0 = K_s[lane] * disc_r - S_min_s[lane] * disc_q;
                V_eu[idx0] = (eu0 > 0.0) ? eu0 : 0.0;
                V_eu[idxM] = 0.0;
            } else {
                V_am[idx0] = 0.0;
                V_eu[idx0] = 0.0;
                double euM = S_max_s[lane] * disc_q - K_s[lane] * disc_r;
                double veuM = (euM > 0.0) ? euM : 0.0;
                V_eu[idxM] = veuM;
                V_am[idxM] = (G[idxM] > veuM) ? G[idxM] : veuM;
            }
        }
        vst1q_f64(rhs_eu + 2u, vfmsq_f64(vld1q_f64(rhs_eu + 2u), va, vld1q_f64(V_eu)));
        vst1q_f64(rhs_eu + (size_t)(M - 1u) * 2u,
                  vfmsq_f64(vld1q_f64(rhs_eu + (size_t)(M - 1u) * 2u), vc, vld1q_f64(V_eu + (size_t)M * 2u)));

        /* 3. 2-contract NEON .2d PSOR sweep (2-op loop-carried critical path: fmla + fmax) */
        int conv0 = 0;
        int conv1 = 0;
        for (uint32_t it = 0; it < max_psor_iter; it++) {
            float64x2_t vmax_diff = vdupq_n_f64(0.0);
            float64x2_t v_prev = vld1q_f64(V_am);
            for (uint32_t j = 1; j < M; j++) {
                size_t o = (size_t)j * 2u;
                float64x2_t v_old = vld1q_f64(V_am + o);
                float64x2_t base = vfmaq_f64(
                    vfmaq_f64(vmulq_f64(v_old, vw0), vld1q_f64(rhs_am + o), vwr),
                    vld1q_f64(V_am + o + 2u), vwc);
                float64x2_t cand = vfmaq_f64(base, v_prev, vwa);
                float64x2_t v_new = vmaxq_f64(cand, vld1q_f64(G + o));
                float64x2_t diff = vabsq_f64(vsubq_f64(v_new, v_old));
                vmax_diff = vmaxq_f64(vmax_diff, diff);
                vst1q_f64(V_am + o, v_new);
                v_prev = v_new;
            }
            double md0 = vgetq_lane_f64(vmax_diff, 0);
            double md1 = vgetq_lane_f64(vmax_diff, 1);
            if (!is_finite_bits(md0) || !is_finite_bits(md1)) {
                return EXIT_NONFINITE;
            }
            if (!conv0) {
                total_iters0++;
                if (md0 < 1e-12) conv0 = 1;
            }
            if (!conv1) {
                total_iters1++;
                if (md1 < 1e-12) conv1 = 1;
            }
            if (conv0 && conv1) break;
        }
        if (!(conv0 && conv1)) {
            return EXIT_CONVERGENCE;
        }

        /* 4. 2-contract NEON .2d complementarity residual */
        for (uint32_t i = 1; i < M; i++) {
            size_t o = (size_t)i * 2u;
            float64x2_t v0 = vld1q_f64(V_am + o - 2u);
            float64x2_t v1 = vld1q_f64(V_am + o);
            float64x2_t v2 = vld1q_f64(V_am + o + 2u);
            float64x2_t ri = vmulq_f64(
                vsubq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(v0, va), v1, vb), v2, vc), vld1q_f64(rhs_am + o)),
                vidt);
            float64x2_t m = vabsq_f64(vminq_f64(vsubq_f64(v1, vld1q_f64(G + o)), ri));
            vmax_comp = vmaxq_f64(vmax_comp, m);
        }

        /* 5. 2-contract NEON .2d division-free Thomas European solve */
        float64x2_t dp_prev = vmulq_f64(vld1q_f64(rhs_eu + 2u), vld1q_f64(inv_denom + 2u));
        vst1q_f64(d_prime + 2u, dp_prev);
        for (uint32_t j = 2; j < M; j++) {
            size_t o = (size_t)j * 2u;
            dp_prev = vmulq_f64(vfmsq_f64(vld1q_f64(rhs_eu + o), va, dp_prev), vld1q_f64(inv_denom + o));
            vst1q_f64(d_prime + o, dp_prev);
        }
        float64x2_t veu_next = dp_prev;
        vst1q_f64(V_eu + (size_t)(M - 1u) * 2u, veu_next);
        for (int32_t j = (int32_t)M - 2; j >= 1; j--) {
            size_t o = (size_t)j * 2u;
            veu_next = vfmsq_f64(vld1q_f64(d_prime + o), vld1q_f64(c_prime + o), veu_next);
            vst1q_f64(V_eu + o, veu_next);
        }

        /* 6. Sample interpolated free boundary S*(t_k) */
        while (next_k >= 0 && n == (N - ((uint32_t)next_k * N) / 16u)) {
            out0->boundary[next_k] = extract_boundary_interp_strided2(V_am, G, S_grid, M, opt_s[0]);
            out1->boundary[next_k] = extract_boundary_interp_strided2(V_am + 1, G + 1, S_grid + 1, M, opt_s[1]);
            next_k--;
        }
    }

    double comp_s[2], vprev_s[2];
    vst1q_f64(comp_s, vmax_comp);
    vst1q_f64(vprev_s, v_prev_center);
    uint64_t iters_s[2] = { total_iters0, total_iters1 };

    for (int lane = 0; lane < 2; lane++) {
        ResultOut *out = outs[lane];
        size_t ic = (size_t)i0 * 2u + (size_t)lane;
        size_t im = (size_t)(i0 - 1u) * 2u + (size_t)lane;
        size_t ip = (size_t)(i0 + 1u) * 2u + (size_t)lane;

        double vam_c = V_am[ic];
        double veu_c = V_eu[ic];
        out->am_price = vam_c;
        out->eu_price = veu_c;
        out->ee_premium = vam_c - veu_c;

        double Sm = S_grid[im], S_c = S_grid[ic], Sp = S_grid[ip];
        double Vm = V_am[im], Vp = V_am[ip];
        out->delta = (Vp - Vm) / (Sp - Sm);
        out->gamma = ((Vp - vam_c) / (Sp - S_c) - (vam_c - Vm) / (S_c - Sm)) / (0.5 * (Sp - Sm));
        out->theta = (vprev_s[lane] - vam_c) / dt_s[lane];
        out->comp_residual = comp_s[lane];
        out->psor_iters_avg = (double)iters_s[lane] / (double)N;
    }
    return EXIT_OK;
}

static int solve_cn_psor_pair_simd(const ContractIn *in0, const ContractIn *in1,
                                   ResultOut *out0, ResultOut *out1,
                                   uint32_t N, uint32_t M, uint32_t max_psor_iter,
                                   double *scratch) {
    /* 64-byte aligned contiguous AoS 2-contract layout inside 2 MiB mmap scratch arena */
    size_t stride_d = (((size_t)(M + 1u) + 3u) & ~(size_t)3u) * 2u;
    return run_cn_psor_pair_kernel(
        in0, in1, out0, out1, N, M, max_psor_iter,
        scratch + 0 * stride_d,
        scratch + 1 * stride_d,
        scratch + 2 * stride_d,
        scratch + 3 * stride_d,
        scratch + 4 * stride_d,
        scratch + 5 * stride_d,
        scratch + 6 * stride_d,
        scratch + 7 * stride_d,
        scratch + 8 * stride_d);
}
#endif

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_ARGS;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return EXIT_OPEN_IN;
    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0) return EXIT_OPEN_IN;
    if (in_st.st_size < (off_t)sizeof(HeaderIn)) return EXIT_HEADER;

    void *in_map = mmap(NULL, (size_t)in_st.st_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (in_map == MAP_FAILED) return EXIT_OPEN_IN;

    const HeaderIn *hdr = (const HeaderIn *)in_map;
    if (hdr->magic != MAGIC_IN || hdr->version != 1 ||
        hdr->n_contracts == 0 || hdr->n_contracts > MAX_CONTRACTS || hdr->flags != 0) {
        return EXIT_HEADER;
    }
    uint64_t expected_in = (uint64_t)sizeof(HeaderIn) + (uint64_t)hdr->n_contracts * (uint64_t)sizeof(ContractIn);
    if ((uint64_t)in_st.st_size != expected_in) return EXIT_HEADER;
    if (hdr->mode > 3) return EXIT_DOMAIN;
    if (hdr->mode != 3) {
        if (hdr->n_steps < 3 || hdr->n_steps > MAX_STEPS) return EXIT_DOMAIN;
        if (hdr->mode == 2) {
            if (hdr->m_space < 4 || hdr->m_space > MAX_MSPACE || (hdr->m_space & 1u) != 0) return EXIT_DOMAIN;
            if (hdr->max_psor_iter == 0 || hdr->max_psor_iter > 10000) return EXIT_DOMAIN;
        }
    }

    const ContractIn *recs = (const ContractIn *)((const uint8_t *)in_map + sizeof(HeaderIn));
    for (uint32_t i = 0; i < hdr->n_contracts; i++) {
        const ContractIn *c = &recs[i];
        if (!is_finite_bits(c->S0) || !is_finite_bits(c->K) || !is_finite_bits(c->r) ||
            !is_finite_bits(c->q) || !is_finite_bits(c->sigma) || !is_finite_bits(c->T) ||
            !is_finite_bits(c->omega)) {
            return EXIT_NONFINITE;
        }
        if (hdr->mode == 3) {
            if (c->K <= 0.0) return EXIT_DOMAIN;
        } else {
            if (c->S0 <= 0.0 || c->K <= 0.0 || c->sigma <= 0.0 || c->T <= 0.0) return EXIT_DOMAIN;
            if (c->option_type > 1) return EXIT_DOMAIN;
            if (hdr->mode == 2 && (c->omega <= 0.0 || c->omega >= 2.0)) return EXIT_DOMAIN;
        }
    }

    int out_fd = open(argv[2], O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) return EXIT_OUTPUT;
    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0) return EXIT_OUTPUT;
    if (in_st.st_dev == out_st.st_dev && in_st.st_ino == out_st.st_ino) return EXIT_ALIAS;

    uint64_t out_size = (uint64_t)sizeof(HeaderOut) + (uint64_t)hdr->n_contracts * (uint64_t)sizeof(ResultOut);
    if (ftruncate(out_fd, (off_t)out_size) != 0) return EXIT_OUTPUT;
    void *out_map = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_map == MAP_FAILED) return EXIT_OUTPUT;

    double *scratch = (double *)mmap(NULL, 0x200000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) return EXIT_OUTPUT;

    double *buf0 = scratch;
    double *buf1 = scratch + 65536;
    double *buf2 = scratch + 131072;
    double *buf3 = scratch + 196608;

    ResultOut *outs = (ResultOut *)((uint8_t *)out_map + sizeof(HeaderOut));

    uint64_t t0 = read_timer_ticks();
    if (hdr->mode == 2) {
        uint32_t i = 0;
#if defined(__aarch64__)
        for (; i + 1 < hdr->n_contracts; i += 2) {
            int rc = solve_cn_psor_pair_simd(&recs[i], &recs[i + 1], &outs[i], &outs[i + 1],
                                             hdr->n_steps, hdr->m_space, hdr->max_psor_iter,
                                             scratch);
            if (rc != EXIT_OK) return rc;
            if (!check_output_finite(&outs[i]) || !check_output_finite(&outs[i + 1])) {
                return EXIT_NONFINITE;
            }
        }
#endif
        for (; i < hdr->n_contracts; i++) {
            int rc = solve_cn_psor_simd(&recs[i], &outs[i], hdr->n_steps, hdr->m_space, hdr->max_psor_iter,
                                        buf0, buf1, buf2, buf3, buf3 + 4096, buf3 + 8192, buf3 + 12288, buf3 + 16384);
            if (rc != EXIT_OK) return rc;
            if (!check_output_finite(&outs[i])) return EXIT_NONFINITE;
        }
    } else {
        for (uint32_t i = 0; i < hdr->n_contracts; i++) {
            int rc = EXIT_OK;
            if (hdr->mode == 0) {
                rc = solve_crr_simd(&recs[i], &outs[i], hdr->n_steps, buf0, buf1, buf2, buf3);
            } else if (hdr->mode == 1) {
                rc = solve_trinomial_simd(&recs[i], &outs[i], hdr->n_steps, buf0, buf1, buf2);
            } else {
                memset(&outs[i], 0, sizeof(ResultOut));
                outs[i].am_price = exp(recs[i].S0);
                outs[i].eu_price = log(recs[i].K);
            }
            if (rc != EXIT_OK) return rc;
            if (!check_output_finite(&outs[i])) return EXIT_NONFINITE;
        }
    }
    uint64_t t1 = read_timer_ticks();
    uint64_t freq = read_timer_freq();
    uint64_t ticks = t1 - t0;

    HeaderOut *ohdr = (HeaderOut *)out_map;
    ohdr->magic = MAGIC_OUT;
    ohdr->version = 1;
    ohdr->mode = hdr->mode;
    ohdr->n_contracts = hdr->n_contracts;
    ohdr->elapsed_ticks = ticks;
    ohdr->cntfrq_el0 = freq;
    ohdr->elapsed_ns = ticks_to_ns(ticks, freq);
    ohdr->reserved = 0;

    return EXIT_OK;
}
