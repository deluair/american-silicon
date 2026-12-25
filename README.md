![american-silicon header](assets/header.jpg)

# american-silicon

**Zero-dependency raw Apple Silicon AArch64 + NEON Mach-O engine for American option pricing, Greeks, and free-boundary PDE complementarity.**

Compiled directly from pure Python ([src/build_american.py](src/build_american.py)) into a `16,688`-byte (`16.3` KiB) standalone ARM64 Mach-O executable (`dist/american_arm64`) with **zero `libc`, zero `libm`, zero dynamic libraries** (`otool -L` and `nm -u` both empty), valid ad-hoc code signature, and **92 genuine NEON `.2d` vector instructions**.

---

## Key Verified Metrics (Apple M5, macOS 27.3.1)

| Metric | Measured Value |
| :--- | :--- |
| Shipped ARM64 Mach-O size | **`16,688` bytes** (`16.3` KiB `<= 64.0 KiB` cap; Clang NEON-C is `33,792` B / `33.0` KiB) |
| Dynamic imports (`nm -u` / `otool -L`) | **0 symbols / 0 dylibs** (direct Darwin `svc #0x80` syscalls) |
| Emitted machine code | **`2,295` instructions**, **`92` NEON `.2d` ops** (`dup.2d` (12), `fabs.2d` (3), `fmax.2d` (10), `fmin.2d` (2), `fmla.2d` (33), `fmls.2d` (4), `fmul.2d` (23), `fsub.2d` (5)) |
| Internal `exp` / `log` ULP audit (1,200 pts vs 60-digit Decimal) | **`exp` max `1` ULP** (incl. `200` subnormal `exp` pts: max `1` ULP), **`log` max `2` ULP** |
| Live hardware timer (`CNTFRQ_EL0`) | **`24,000,000` Hz** (overflow-safe `udiv`/`msub` ns conversion) |
| 200-Contract SPX Counterfactual CRR (`N=1,000`) | **`26.653` ms** (`1.92x` vs Scalar-C, `1.02x` vs NEON-C, `44x` vs NumPy) |
| 200-Contract SPX Counterfactual Trinomial (`N=500`) | **`14.851` ms** (`1.66x` vs Scalar-C, `1.07x` vs NEON-C, `23x` vs NumPy) |
| 200-Contract SPX Counterfactual CN-PSOR (`M=400, N=200`) | **`294.27` ms** (`4.62x` vs Scalar-C, `4.63x` vs original per-contract NEON-C; **`0.980x` `RECLASSIFIED_PARITY`** vs fair 2-contract NEON-C re-audit on M5 Max [`264.98` vs `270.33` ms], `459x` vs Python*; max residual `1.27e-09`) |
| Class A parity vs independent Python oracle | **`< 1e-12`** across CRR (`N=3`, `1,000`, `4,000`) and Trinomial (`N=3`, `500`) |
| Class B CN-PSOR parity & complementarity | **`< 2e-11` prices / `< 1e-9` Greeks** vs oracle & C baselines; max complementarity residual **`1.16e-10`** (LS2001) / **`1.27e-09`** (200-contract SPX surface) |

---

## Benchmark & Free-Boundary Dashboard

![Benchmark and Free-Boundary Dashboard](assets/american_benchmark.png)

---

## Mathematical Formulation

`dist/american_arm64` implements three complementary American-style valuation engines plus an internal ULP probe mode, computing both **American** (`V_Am`) and **European** (`V_Eur`) prices, the **Early-Exercise Premium** (`V_Am - V_Eur`), and lattice/PDE Greeks (`Delta`, `Gamma`, `Theta`):

1. **Cox-Ross-Rubinstein (1979) Binomial Lattice (`mode = 0`, `N >= 3`):**
   - `u = exp(sigma * sqrt(dt))`, `d = 1 / u`, `p = (exp((r - q) * dt) - d) / (u - d)`.
   - **Strict Probability Guard:** Rejects any contract where `p` is non-finite (`EXIT_NONFINITE = 5`) or outside `(0, 1)` (`EXIT_DOMAIN = 6`), preventing negative martingale weights when `|r - q| * sqrt(dt) >= sigma`.
   - **Parity-Split Contiguous Memory Layout:** Splitting intrinsic payoffs into `Payoff_even` and `Payoff_odd` turns every backward-induction slice into a 100% unit-stride contiguous array executed with 4-wide unrolled NEON `.2d` (`fmul.2d` + `fmla.2d` + branchless `fmax.2d`).

2. **Kamrad-Ritchken Symmetric Log-Space Trinomial Lattice (`mode = 1`, `N >= 3`):**
   - Spacing `dx = sigma * sqrt(3 * dt)` with drift `nu = r - q - 0.5 * sigma^2`.
   - **Exact Positivity Theorem & Guard:** With `dx = sigma * sqrt(3 * dt)`, `p_u` and `p_d` are unconditionally strictly positive for `sigma > 0`, and `p_m = (2*sigma^2*dt - nu^2*dt^2) / (3*sigma^2*dt) > 0` **if and only if** `|nu| * sqrt(dt) < sqrt(2) * sigma`. Any contract violating `0 < p_u, p_m, p_d < 1` is rejected fail-closed with `EXIT_DOMAIN = 6`.
   - Contiguous in-place 4-wide NEON `.2d` backward induction (`fmul.2d` + `fmla.2d` + `fmla.2d` + `fmax.2d`).

3. **Crank-Nicolson Log-Price PDE with PSOR Free-Boundary LCP (`mode = 2`, `N >= 3`):**
   - Transforms Black-Scholes to `x = ln(S / K)` centered at `x_0 = ln(S_0 / K)` (`S_0` sits on node `i_0 = M/2`) with half-width `L = 6 * sigma * sqrt(T) + |r - q| * T + 0.5`.
   - **M-Matrix / Cell-Peclet Guard:** Explicitly checks `a <= 0`, `c <= 0`, `b > 0`, and `b + a + c > 0` (equivalent to cell-Peclet number `|nu| * dx / sigma^2 <= 1` plus strict diagonal dominance) before stepping; violations exit with `EXIT_DOMAIN = 6`.
   - At each backward time step `tau_n = n * dt`, solves the discrete Linear Complementarity Problem:
     $$V \ge g, \qquad -\mathcal{L}V \ge 0, \qquad (V - g)(-\mathcal{L}V) = 0$$
     via Projected Successive Over-Relaxation (PSOR, convergence tolerance `1e-12`). Failing to meet `max_diff < 1e-12` within `max_psor_iter` exits immediately with `EXIT_CONVERGENCE = 9`; any NaN/Inf triggers `EXIT_NONFINITE = 5`.
   - **Two-Contract NEON `.2d` Cross-Contract SoA Batching & Critical-Path Scheduling:** When `remaining >= 2`, `dist/american_arm64` pairs contracts `(2k, 2k+1)` into 16-byte-aligned NEON `.2d` lanes across RHS assembly, PSOR projection, complementarity residual, and pre-inverted Thomas European solves (zero divisions inside the time loop). Algebraically restructuring PSOR as `V_cand = (w_0*V_old + w_r*rhs + w_c*V[i+1]) + w_a*V[i-1]` shortens the loop-carried Gauss-Seidel critical path from 6 serial FP operations to 2 (`fmla.2d` + `fmax.2d`).
   - **Sub-Grid Smooth-Pasting Boundary `S*(t_k)`:** Extracts the optimal early-exercise boundary at the 16 exact sampled calendar times `t_k / T = floor(k * N / 16) / N` (`k = 0..15`), applying smooth-pasting `sqrt(V - g)` linear extrapolation across `[S[i*], S[i*+1]]` (put) / `[S[i*-1], S[i*]]` (call) and reporting local grid spacing `±dS/2` alongside `S*(0)`.

---

## Primary-Source Public Data & Counterfactual Disclosure

All 15 raw and derived files are pinned with immutable SHA-256 digests in [data/manifest.json](data/manifest.json). `scripts/fetch_data.py --verify` uses Python stdlib only and fails closed on any missing file, extra manifest key, missing provenance block, or checksum mismatch.

- **Federal Reserve H.15 / FRED Selected Interest Rates (`DGS3MO`, H.15 6M `RIFLGFCM06_N.B`, `DGS1`, `DGS2`):** Published Constant Maturity U.S. Treasury yields on `2026-12-22` — 3M `4.45%`, 6M **`4.65%`** (taken directly from `data/raw/fed_h15_sample.csv`), 1Y `4.74%`, 2Y `4.85%` — converted from semiannual bond-equivalent CMT yields to continuous compounding via `r = 2 * ln(1 + y_CMT / 2)` (`4.4012%`, `4.5968%`, `4.6847%`, `4.7921%`).
- **CRAN `RND` v1.2 Cboe S&P 500 SPX Option Chain (`sp500.2013.06.24`):** `173` real Cboe SPX strikes (`S_0 = 1573.09`, `53` days to expiry; put-call parity implied dividend yield `q = 2.12%`). Across the entire raw 173-strike chain, inverted IVs span `12.13%` to `97.99%`; the 25 liquid strikes selected for the counterfactual surface (`1325`–`1715`, OTM bid `>= $0.50`) span `12.57%` to `28.86%`.
- **Longstaff & Schwartz (2001, RFS, Vol. 14, No. 1, Table 1, p. 127):** Canonical 20-contract American Put benchmark grid (`S_0 in {36, 38, 40, 42, 44}`, `sigma in {0.20, 0.40}`, `T in {1, 2}`, `K = 40`, `r = 0.06`, `q = 0`).

> **Important Counterfactual & Attribution Notes:**
> 1. Cboe restricts automated scraping of live SPY American option quotes, and **SPX options are European-style**. Accordingly, the 200-contract surface below is explicitly a **hypothetical American-exercise counterfactual** that projects the 53-day June 24, 2013 liquid SPX implied volatilities and `q = 2.12%` across `0.25Y–2.00Y` maturities paired with the `2026-12-22` Federal Reserve H.15 Treasury curve, with verified zero vertical-spread strike-monotonicity arbitrage violations across all 4 maturities.
> 2. Longstaff & Schwartz (2001) Table 1 evaluates **50 exercise dates per year** (Bermudan) in its published Finite Difference column. Below we report BOTH our continuous-exercise CN-PSOR `(400x200)` value AND a matched **50/yr Bermudan CN** value on the identical `(400x200)` grid, cleanly separating PDE discretization error (`max |Berm50 - LS2001_FD| = 0.0063`) from the strictly positive continuous-vs-Bermudan exercise-frequency premium (`+0.0030` to `+0.0088`).
> 3. `data/raw/RND_1.2.tar.gz` is the unmodified upstream CRAN package archive (`RND` v1.2, Hamidreza Ahanchi & Kam Hamidieh, GPL-2/3) retained verbatim for offline SHA-256 reproducibility.

---

## Longstaff & Schwartz (2001) Table 1 Benchmark Results

All 20 contracts priced by `dist/american_arm64` (`K = 40`, `r = 0.06`, `q = 0`; max CN-PSOR complementarity residual `1.16e-10`):

| S0 | sigma | T | LS2001 FD (50/yr) | CN Berm50 (Disc Err) | CRR (N=1000) | Trinomial (N=500) | CN-PSOR (400x200) | Cont - Berm50 | European BS | EE Premium | S*(0) (±dS/2) | Comp Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 | 0.20 | 1 | 4.478 | 4.4772 (-0.0008) | 4.4868 | 4.4854 | 4.4860 | +0.0088 | 3.8443 | 0.6422 | 32.97 (±0.15) | 5.4e-11 |
| 36 | 0.20 | 2 | 4.840 | 4.8396 (-0.0004) | 4.8480 | 4.8463 | 4.8475 | +0.0080 | 3.7630 | 1.0850 | 32.06 (±0.19) | 5.3e-11 |
| 36 | 0.40 | 1 | 7.101 | 7.1006 (-0.0004) | 7.1094 | 7.1090 | 7.1081 | +0.0075 | 6.7114 | 0.3972 | 24.22 (±0.18) | 1.1e-10 |
| 36 | 0.40 | 2 | 8.508 | 8.5061 (-0.0019) | 8.5136 | 8.5136 | 8.5133 | +0.0072 | 7.7000 | 0.8135 | 21.97 (±0.22) | 1.1e-10 |
| 38 | 0.20 | 1 | 3.250 | 3.2496 (-0.0004) | 3.2571 | 3.2567 | 3.2565 | +0.0069 | 2.8519 | 0.4049 | 33.01 (±0.15) | 5.1e-11 |
| 38 | 0.20 | 2 | 3.745 | 3.7442 (-0.0008) | 3.7512 | 3.7501 | 3.7507 | +0.0065 | 2.9906 | 0.7601 | 31.94 (±0.19) | 4.7e-11 |
| 38 | 0.40 | 1 | 6.148 | 6.1473 (-0.0007) | 6.1541 | 6.1545 | 6.1541 | +0.0068 | 5.8343 | 0.3197 | 24.36 (±0.18) | 1.1e-10 |
| 38 | 0.40 | 2 | 7.670 | 7.6675 (-0.0025) | 7.6763 | 7.6732 | 7.6742 | +0.0066 | 6.9788 | 0.6953 | 22.10 (±0.22) | 7.6e-11 |
| 40 | 0.20 | 1 | 2.314 | 2.3134 (-0.0006) | 2.3193 | 2.3182 | 2.3187 | +0.0054 | 2.0664 | 0.2530 | 32.96 (±0.15) | 4.6e-11 |
| 40 | 0.20 | 2 | 2.885 | 2.8837 (-0.0013) | 2.8895 | 2.8880 | 2.8890 | +0.0052 | 2.3559 | 0.5339 | 32.01 (±0.19) | 6.2e-11 |
| 40 | 0.40 | 1 | 5.312 | 5.3109 (-0.0011) | 5.3175 | 5.3154 | 5.3170 | +0.0061 | 5.0596 | 0.2584 | 24.21 (±0.18) | 8.2e-11 |
| 40 | 0.40 | 2 | 6.920 | 6.9158 (-0.0042) | 6.9225 | 6.9196 | 6.9219 | +0.0061 | 6.3260 | 0.5972 | 21.93 (±0.22) | 7.9e-11 |
| 42 | 0.20 | 1 | 1.617 | 1.6167 (-0.0003) | 1.6213 | 1.6204 | 1.6208 | +0.0041 | 1.4645 | 0.1563 | 32.95 (±0.15) | 4.7e-11 |
| 42 | 0.20 | 2 | 2.212 | 2.2118 (-0.0002) | 2.2170 | 2.2158 | 2.2160 | +0.0042 | 1.8414 | 0.3750 | 31.93 (±0.19) | 6.9e-11 |
| 42 | 0.40 | 1 | 4.582 | 4.5821 (+0.0001) | 4.5880 | 4.5886 | 4.5875 | +0.0055 | 4.3787 | 0.2090 | 24.29 (±0.18) | 7.7e-11 |
| 42 | 0.40 | 2 | 6.248 | 6.2439 (-0.0041) | 6.2515 | 6.2477 | 6.2495 | +0.0057 | 5.7356 | 0.5139 | 22.10 (±0.22) | 8.0e-11 |
| 44 | 0.20 | 1 | 1.110 | 1.1095 (-0.0005) | 1.1134 | 1.1124 | 1.1125 | +0.0030 | 1.0169 | 0.0958 | 32.92 (±0.15) | 4.0e-11 |
| 44 | 0.20 | 2 | 1.690 | 1.6894 (-0.0006) | 1.6936 | 1.6929 | 1.6927 | +0.0033 | 1.4292 | 0.2638 | 31.93 (±0.19) | 6.7e-11 |
| 44 | 0.40 | 1 | 3.948 | 3.9475 (-0.0005) | 3.9536 | 3.9508 | 3.9523 | +0.0049 | 3.7828 | 0.1695 | 24.34 (±0.18) | 1.2e-10 |
| 44 | 0.40 | 2 | 5.647 | 5.6407 (-0.0063) | 5.6481 | 5.6450 | 5.6459 | +0.0052 | 5.2020 | 0.4441 | 21.97 (±0.22) | 1.1e-10 |

*Note on `S*(0)`: Each PDE grid is centered at `ln(S_0/K)`, so local grid phase shifts by a fraction of `dS` across rows with different `S_0` at fixed `(sigma, T)`. Smooth-pasting `sqrt(V - g)` interpolation halves the phase variation relative to raw grid snapping; remaining `O(dS/2)` uncertainty is shown explicitly in parentheses.*

### Crank-Nicolson PSOR Grid-Refinement Convergence (`S0=36, K=40, r=0.06, sigma=0.20, T=1`)

Measured against high-resolution CRR (`N=10,000`, `V_ref = 4.486692`; CRR reference discretization uncertainty `|CRR_10k - CRR_5k| = 0.000018`, which contributes to the slight tapering of observed refinement ratios at the finest grid):

| Grid (M, N) | CN-PSOR Price | Abs Error | Refinement Ratio | Comp Residual | Avg PSOR Iters | Kernel Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| (100, 50) | 4.474118 | 0.012574 | — | 1.10e-11 | 15.8 | 0.107 ms |
| (200, 100) | 4.483980 | 0.002712 | 4.64x | 3.47e-11 | 14.3 | 0.429 ms |
| (400, 200) | 4.485981 | 0.000711 | 3.82x | 1.88e-10 | 14.2 | 1.836 ms |
| (800, 400) | 4.486501 | 0.000191 | 3.73x | 3.65e-10 | 23.1 | 11.658 ms |

---

## Hypothetical American-Exercise Counterfactual on SPX 2013-06-24 Implied Volatilities + Dec 2026 Treasury Curve

25 liquid CRAN `RND` SPX strikes (`1325` to `1715`, OTM bid `>= $0.50`, `S_0 = 1573.09`, `q = 2.12%`, zero vertical-spread monotonicity violations) x 4 maturities x 2 option types (Put & Call) paired with the `2026-12-22` Federal Reserve H.15 yield curve:

| Maturity | Fed H.15 CMT | Continuous `r` | Put Mean EE Premium | Put Max EE Premium | Call Mean EE Premium | Call Max EE Premium |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25Y | 4.45% | 4.4012% | $1.155 | $5.964 | $0.000 | $0.000 |
| 0.50Y | 4.65% | 4.5968% | $2.286 | $9.349 | $0.000 | $0.000 |
| 1.00Y | 4.74% | 4.6847% | $4.787 | $15.177 | $0.002 | $0.014 |
| 2.00Y | 4.85% | 4.7921% | $10.776 | $26.558 | $0.043 | $0.245 |

---

## Interleaved Multi-Rep Performance Benchmarks

All native engines share the exact same binary file format, input/output validation gates, exit codes, and `CNTVCT_EL0` / `CNTFRQ_EL0` hardware timer boundaries:
- **Scalar-C (`baselines/c/american_c`):** `clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror`
- **NEON-C (`baselines/c/american_c_simd`):** `clang -O3 -mcpu=native -Wall -Wextra -Werror` with explicit `<arm_neon.h>` intrinsics (updated to match the 2-contract NEON `.2d` paired CN-PSOR + pre-inverted Thomas algorithm; the Apple M5 table below preserves the original published per-contract NEON-C receipt transparently alongside the M5 Max fair-C re-audit row)
- **Raw ARM64+NEON (`dist/american_arm64`):** Hand-emitted AArch64+NEON Mach-O (`16.3` KiB); Mode 2 applies 2-contract NEON `.2d` cross-contract SoA batching + 2-op critical-path PSOR scheduling + pre-inverted Thomas pivots.

| Workload | Raw ARM64+NEON | Orig Per-Contract NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | Python / NumPy | vs Scalar-C | vs Orig NEON-C | vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LS2001 20-Contract CRR Binomial (N=1,000) | **2.509 ms** | 2.491 ms | 4.741 ms | 105.5 ms | **1.89x** | **0.99x** | 42x |
| LS2001 20-Contract Trinomial (N=500) | **1.386 ms** | 1.453 ms | 2.304 ms | 33.7 ms | **1.66x** | **1.05x** | 24x |
| LS2001 20-Contract Crank-Nicolson PSOR (M=400, N=200) | **21.667 ms** | 110.532 ms | 111.183 ms | 12127.0 ms | **5.13x** | **5.10x** | 560x |
| 200-Contract SPX Counterfactual CRR (N=1,000) | **26.653 ms** | 27.203 ms | 51.297 ms | 1180.4 ms | **1.92x** | **1.02x** | 44x |
| 200-Contract SPX Counterfactual Trinomial (N=500) | **14.851 ms** | 15.935 ms | 24.708 ms | 342.6 ms | **1.66x** | **1.07x** | 23x |
| 200-Contract SPX Counterfactual CN-PSOR (M=400, N=200) | **294.269 ms** | 1362.280 ms | 1358.770 ms | 135132.0 ms* | **4.62x** | **4.63x** | 459x |
| **M5 Max Fair-C Re-Audit:** 200-Contract CN-PSOR (2-contract NEON-C, 5 reps) | **270.33 ms** | **264.98 ms** *(Fair NEON-C; orig 1,226.40 ms)* | — | — | — | **`0.980x` (`RECLASSIFIED_PARITY`)** | — |

*\*Note: For the 200-contract CN-PSOR Python oracle, 10 stratified contracts evenly spanning the strike/maturity/type grid (indices `[0, 22, 44, 66, 88, 111, 133, 155, 177, 199]`) were timed directly and linearly scaled (`x20`) because the sequential Gauss-Seidel inner loop runs in interpreted Python bytecode.*

### Binary & Verification Receipts

- `dist/american_arm64` SHA-256: `5aa3f9cec073f56aa26c3e100ed6172af774afa8099481adc3bf360dcd5c4172` (`16,688` B / `16.3` KiB)
- `baselines/c/american_c_simd` SHA-256: `65ef380882b102798d719ecbcf29f105c6f0a40aa5ab5b1b1b415db5254ac262` (`33,792` B / `33.0` KiB)
- `baselines/c/american_c` SHA-256: `ce6fb17413e987df25803de749b0b8528fdf4f8e990da12873009afbe05c93e0` (`33,768` B)
- Full benchmark JSON receipt: [data/benchmark_results.json](data/benchmark_results.json)

---

## Hardened Safety & Deterministic Exit Codes

Every native binary (`dist/american_arm64`, `american_c_simd`, `american_c`) enforces identical fail-closed runtime validation tested across all automated checks in [tests/test_american.py](tests/test_american.py):

| Exit Code | Condition |
| :---: | :--- |
| `0` | Success |
| `2` | Invalid CLI argument count (`argc != 3`) |
| `3` | Input file open / `fstat64` / `mmap` failure |
| `4` | Invalid header (`magic`, `version`, `n_contracts == 0` or `> 65536`, overflow-checked file size mismatch, nonzero `flags`) |
| `5` | Non-finite IEEE-754 float64 (`NaN`, `+Inf`, or `-Inf` via `0x7FF` exponent mask) in any input field, PSOR `max_diff`, **or any computed output field** (including Mode 3 `exp(710)` and degenerate `sigma=1e-20`) |
| `6` | Domain violation (`S0, K, sigma, T <= 0`; `n_steps < 3` or `> 16384`; grid/omega bounds; CRR `p not in (0,1)`; Trinomial `p_u/p_m/p_d not in (0,1)`; PDE M-matrix / cell-Peclet violation `a > 0`, `c > 0`, `b <= 0`, or `b+a+c <= 0`) |
| `7` | Input/output file aliasing: `(st_dev, st_ino)` compared via `fstat64` on opened file descriptors **before** `ftruncate` (fd-based alias check avoiding path-based TOCTOU; catches identical path, symlink, and hardlink without clobbering input; single-writer local-file model assumed while mapped) |
| `8` | Output file open / `ftruncate` / `mmap` failure |
| `9` | PSOR non-convergence (`max_psor_iter` exhausted without achieving `max_diff < 1e-12`) |

---

## Scope, Limitations & Honest Comparisons

1. **Constant Continuous Dividend Yield vs. Discrete Cash Dividends:** All three solvers model dividends as a constant continuous yield `q`. Single-name American calls with discrete cash ex-dividend dates require jump conditions at ex-dividend dates and are outside the current ABI.
2. **Lattice vs. PDE Comparison Against Clang `-O3 -mcpu=native`:**
   - On CRR (`1.02x` vs NEON-C, `1.92x` vs Scalar-C) and Trinomial (`1.07x` vs NEON-C, `1.66x` vs Scalar-C), both ARM64 and NEON-C execute the exact same 4-wide NEON `.2d` backward induction, so raw ARM64 matches Clang NEON-C at half the binary size (`16.3` KiB vs `33.0` KiB) with zero libc/libm imports.
   - On CN-PSOR, the originally published `4.63x` gap on the 200-contract surface (`5.10x` on LS2001) came entirely from an algorithmic/layout asymmetry: `dist/american_arm64` ran 2-contract NEON `.2d` AoS batching with precomputed `(w0, wr, wa, wc)` 2-op critical-path PSOR scheduling and pre-inverted `inv_denom` Thomas pivots, whereas the original `baselines/c/american_c_simd.c` ran 1-contract scalar PSOR with a 5-op loop-carried chain and per-node scalar `fdiv` Thomas elimination. Once `baselines/c/american_c_simd.c` implements the identical 2-contract NEON `.2d` algorithm with `restrict` pointers under strict IEEE-754 `-O3 -mcpu=native`, Clang matches and slightly beats raw ARM64 (**`0.980x`** on Apple M5 Max: `264.98 ms` vs `270.33 ms`, **`RECLASSIFIED_PARITY`**).
3. **Counterfactual Market Surface:** Because Cboe restricts automated scraping of live SPY American chains and SPX options are European-style, the 200-contract surface is a hypothetical American-exercise counterfactual on real historical SPX IVs and real Dec 2026 Treasury yields rather than observed American option market prices.
4. **macOS Apple Silicon Only (for `dist/american_arm64`):** The raw Mach-O emitter targets `arm64` Darwin (`svc #0x80`). Both matched C baselines (`baselines/c/american_c.c` and `baselines/c/american_c_simd.c`) include portable `#if defined(__aarch64__)` guards for x86_64/Linux builds.

---

## Quickstart & Offline Verification

### Python Dependencies

- `scripts/fetch_data.py --verify` and `src/build_american.py` require **Python 3.11+ standard library only** (zero third-party packages).
- `tests/test_american.py`, `scripts/benchmark.py`, and `scripts/generate_docs.py` require `numpy`, `scipy`, `matplotlib`, `pillow`, and `pytest` (listed in [requirements.txt](requirements.txt); install into `.venv` via `uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt`).

### Verification (Read-Only on Tracked Receipts & Docs)

```bash
# Run the complete offline verification pipeline without mutating tracked receipts, README, or charts:
bash scripts/verify.sh

# Or run pytest directly:
.venv/bin/pytest -v tests/test_american.py

# Regenerate benchmark receipts, charts, and README (explicit write step):
bash scripts/regenerate.sh
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (american-silicon — `RECLASSIFIED_PARITY`):** **No for peak compute speed over algorithm-matched C/Rust (`0.980×` — Fair NEON-C beats raw ARM64 by `2.0%`); yes only for a zero-libc `16.3` KiB Mach-O research artifact.** The originally published `4.63×` headline (`1,362.28 ms` vs `294.27 ms` on Apple M5; `1,226.40 ms` vs `270.33 ms` = `4.537×` live on M5 Max) was **NOT** an LLVM pointer-aliasing or register-spill failure — it was a pure `ALGORITHMIC_AND_LAYOUT_ASYMMETRY` baseline handicap. The original `baselines/c/american_c_simd.c` solved 1 contract per sweep in scalar FP64 with a 5-op serial loop-carried dependency chain (`y = (rhs - a*v_prev - c*V[j+1])*inv_b; cand = V[j] + omega*(y - V[j])`) plus a scalar `fdiv` per node in Thomas forward elimination, while `src/build_american.py:2495-2866` solved 2 contracts simultaneously in 16B-aligned NEON `float64x2_t` AoS buffers with precomputed `(w0, wr, wa, wc)` (1 `fmla.2d` + 1 `fmax.2d` critical path) and pre-inverted `inv_denom[j]` Thomas pivots. Implementing that exact same 2-contract NEON `.2d` algorithm in `baselines/c/american_c_simd.c` (`clang -O3 -mcpu=native -Wall -Wextra -Werror`, strict IEEE-754, zero `-ffast-math`, zero inline compute asm) collapses the ratio from **`4.537×` → `0.980×`** on Apple M5 Max (`264.98 ms` Fair NEON-C vs `270.33 ms` ARM64; also live-verified **`0.988×`** on Apple M4: `314.47 ms` vs `318.35 ms`). For production deployments, cross-platform Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) matches or exceeds raw hand-emitted ARM64 with full portability, safety, and multi-core scaling.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published Receipt** (`Apple M5`, `surface200_pde`, 1-contract C baseline) | `294.27 ms` (`1.00×`) | `1,362.28 ms` (`4.63×`, *handicapped 1-contract scalar PSOR + `fdiv` Thomas*) | `1,358.77 ms` (`4.62×`) | `135,132.0 ms*` (`459.2×` vs Python PSOR; `44×` CRR, `23×` Trin) |
| **Fair-C Re-Audit (`RECLASSIFIED_PARITY`)** (`Apple M5 Max`, `surface200_pde`, 5 interleaved reps, strict IEEE-754) | **`270.33 ms`** (`1.00×`) | **`264.98 ms`** (**`0.980×`**; *orig C live: `1,226.40 ms` / `4.537×`*) | — | — |
| **Fair-C vs. ARM64 Parity** (`4,800` output doubles, 0 NaNs, exact int fields) | Reference (`dist/american_arm64`) | Prices & Greeks `< 1e-10`; `comp_residual` diff `1.82e-10` (vs orig `4.09e-10`); `boundary[0..15] <= 4.66e-08`; `max_abs = 7.00e-02` / `max_rel = 1.05e+00` strictly on `psor_iters_avg` (tighter than orig `3.60e-01`) | `< 2e-11` prices / `< 1e-9` Greeks | `< 2e-11` prices / `< 1e-9` Greeks |
| **Binary Footprint & Imports** | **`16,688 B`**, `92` NEON `.2d` ops, **`0` libc/libm imports** | `~34 KiB` (`clang`/LLVM; same backend as `rustc`) | `33,768 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` matched NEON-C baselines):* after live M5 Max algorithmic fair-C re-audit of all `9` originally published `ARM64_CLEAR_WIN` (`>= 1.20×`) repos (plus `smartmeter-silicon`), **`0 / 9` survive above `1.05×`** (`RECLASSIFIED_PARITY` `0.909×–1.044×`, with Fair C beating raw ARM64 on `7 / 10` repos). Re-audited suite median raw ARM64+NEON vs. matched LLVM NEON-C is **`0.990×`** (IQR `[0.910×, 1.030×]`, geomean **`0.9573×`**; `0` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `28` ties `0.95×–1.09×`, `24` LLVM wins `< 0.95×`; pre-audit raw published stats were `1.005×` median / `1.025×` geomean / `9` clear wins). Across the program, **nearly 100% of the practical speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms and data layouts, and writing explicit 128-bit NEON vectorization** — all of which standard C (`-O3 -mcpu=native`) or Rust captures with full portability and maintainability.

---

## License

MIT License — see [LICENSE](LICENSE).
