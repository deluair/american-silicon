/*
 * Scalar-C matched baseline for american-silicon.
 * Compile with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -o baselines/c/american_c baselines/c/american_c.c -lm
 *
 * Implements the exact same binary I/O format, exit codes, aliasing guard,
 * timer boundaries, and algorithms (CRR Binomial, Trinomial, Crank-Nicolson PSOR,
 * and ULP probe) as dist/american_arm64.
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

#define MAGIC_IN        0x4D415241u
#define MAGIC_OUT       0x52414D41u
#define MAX_CONTRACTS   65536u
#define MAX_STEPS       16384u
#define MAX_MSPACE      2048u

#define EXIT_OK         0
#define EXIT_ARGS       2
#define EXIT_OPEN_IN    3
#define EXIT_HEADER     4
#define EXIT_NONFINITE  5
#define EXIT_DOMAIN     6
#define EXIT_ALIAS      7
#define EXIT_OUTPUT     8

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

static void solve_crr(const ContractIn *in, ResultOut *out, uint32_t N,
                      double *V_am, double *V_eu, double *pay_even, double *pay_odd) {
    double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
    uint64_t opt = in->option_type;
    double dt = T / (double)N;
    double step_log = sigma * sqrt(dt);
    double u = exp(step_log);
    double d = 1.0 / u;
    double disc = exp(-r * dt);
    double p = (exp((r - q) * dt) - d) / (u - d);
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

    double V20 = 0.0, V21 = 0.0, V22 = 0.0, V10 = 0.0, V11 = 0.0;
    for (int32_t i = (int32_t)N - 1; i >= 0; i--) {
        const double *G = (i & 1)
            ? (pay_odd + ((N_odd - (uint32_t)i) >> 1))
            : (pay_even + ((N_even - (uint32_t)i) >> 1));
        uint32_t cnt = (uint32_t)i + 1u;
        for (uint32_t j = 0; j < cnt; j++) {
            double cont = dq * V_am[j] + dp * V_am[j + 1];
            double g = G[j];
            V_am[j] = (cont > g) ? cont : g;
        }
        for (uint32_t j = 0; j < cnt; j++) {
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
}

static void solve_trinomial(const ContractIn *in, ResultOut *out, uint32_t N,
                            double *V_am, double *V_eu, double *payoff) {
    double S0 = in->S0, K = in->K, r = in->r, q = in->q, sigma = in->sigma, T = in->T;
    uint64_t opt = in->option_type;
    double dt = T / (double)N;
    double nu = r - q - 0.5 * sigma * sigma;
    double dx_std = sigma * sqrt(3.0 * dt);
    double dx_min = 2.0 * fabs(nu) * dt;
    double dx = (dx_std > dx_min) ? dx_std : dx_min;

    double nu_dt = nu * dt;
    double a_term = (sigma * sigma * dt + nu_dt * nu_dt) / (dx * dx);
    double b_term = nu_dt / dx;
    double pu = 0.5 * (a_term + b_term);
    double pd = 0.5 * (a_term - b_term);
    double pm = 1.0 - pu - pd;
    double disc = exp(-r * dt);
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

    double V10 = 0.0, V11 = 0.0, V12 = 0.0;
    for (int32_t i = (int32_t)N - 1; i >= 0; i--) {
        uint32_t cnt = 2u * (uint32_t)i + 1u;
        const double *G = payoff + (N - (uint32_t)i);
        for (uint32_t j = 0; j < cnt; j++) {
            double cont = dpd * V_am[j] + dpm * V_am[j + 1] + dpu * V_am[j + 2];
            double g = G[j];
            V_am[j] = (cont > g) ? cont : g;
        }
        for (uint32_t j = 0; j < cnt; j++) {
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
}

static void solve_cn_psor(const ContractIn *in, ResultOut *out, uint32_t N, uint32_t M,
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

    double sig2 = sigma * sigma;
    double nu = r - q - 0.5 * sig2;
    double alpha = 0.5 * sig2 / (dx * dx) - 0.5 * nu / dx;
    double beta = -(sig2 / (dx * dx) + r);
    double gamma_c = 0.5 * sig2 / (dx * dx) + 0.5 * nu / dx;

    double a = -0.5 * dt * alpha;
    double b = 1.0 - 0.5 * dt * beta;
    double c = -0.5 * dt * gamma_c;
    double inv_b = 1.0 / b;
    double neg_a = -a, two_minus_b = 2.0 - b, neg_c = -c;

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
        for (uint32_t i = 1; i < M; i++) {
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

        uint32_t it = 0;
        for (; it < max_psor_iter; it++) {
            double max_diff = 0.0;
            for (uint32_t i = 1; i < M; i++) {
                double y = (rhs_am[i] - a * V_am[i - 1] - c * V_am[i + 1]) * inv_b;
                double cand = V_am[i] + omega * (y - V_am[i]);
                double v_new = (cand > G[i]) ? cand : G[i];
                double diff = fabs(v_new - V_am[i]);
                if (diff > max_diff) max_diff = diff;
                V_am[i] = v_new;
            }
            if (max_diff < 1e-12) {
                it++;
                break;
            }
        }
        total_iters += it;

        for (uint32_t i = 1; i < M; i++) {
            double ri = (a * V_am[i - 1] + b * V_am[i] + c * V_am[i + 1] - rhs_am[i]) * inv_dt;
            double vi_gi = V_am[i] - G[i];
            double m = (vi_gi < ri) ? vi_gi : ri;
            double am = fabs(m);
            if (am > max_comp_res) max_comp_res = am;
        }

        d_prime[1] = rhs_eu[1] / b;
        for (uint32_t i = 2; i < M; i++) {
            d_prime[i] = (rhs_eu[i] - a * d_prime[i - 1]) / (b - a * c_prime[i - 1]);
        }
        V_eu[M - 1] = d_prime[M - 1];
        for (int32_t i = (int32_t)M - 2; i >= 1; i--) {
            V_eu[i] = d_prime[i] - c_prime[i] * V_eu[i + 1];
        }

        while (next_k >= 0 && n == (N - ((uint32_t)next_k * N) / 16u)) {
            double bnd = 0.0;
            if (opt == 0) {
                for (uint32_t i = 1; i < M; i++) {
                    if (G[i] <= 0.0) break;
                    if (V_am[i] - G[i] <= 1e-7) bnd = S_grid[i];
                }
            } else {
                for (int32_t i = (int32_t)M - 1; i >= 1; i--) {
                    if (G[i] <= 0.0) break;
                    if (V_am[i] - G[i] <= 1e-7) bnd = S_grid[i];
                }
            }
            out->boundary[next_k] = bnd;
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
}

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
        if (hdr->n_steps < 2 || hdr->n_steps > MAX_STEPS) return EXIT_DOMAIN;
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
    for (uint32_t i = 0; i < hdr->n_contracts; i++) {
        if (hdr->mode == 0) {
            solve_crr(&recs[i], &outs[i], hdr->n_steps, buf0, buf1, buf2, buf3);
        } else if (hdr->mode == 1) {
            solve_trinomial(&recs[i], &outs[i], hdr->n_steps, buf0, buf1, buf2);
        } else if (hdr->mode == 2) {
            solve_cn_psor(&recs[i], &outs[i], hdr->n_steps, hdr->m_space, hdr->max_psor_iter,
                          buf0, buf1, buf2, buf3, buf3 + 4096, buf3 + 8192, buf3 + 12288, buf3 + 16384);
        } else {
            memset(&outs[i], 0, sizeof(ResultOut));
            outs[i].am_price = exp(recs[i].S0);
            outs[i].eu_price = log(recs[i].K);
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
