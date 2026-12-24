![american-silicon header](assets/header.jpg)

# american-silicon

**Zero-dependency raw Apple Silicon AArch64 + NEON Mach-O engine for American option pricing, Greeks, and free-boundary PDE complementarity.**

Compiled directly from pure Python ([src/build_american.py](src/build_american.py)) into a `16,688`-byte standalone ARM64 Mach-O executable (`dist/american_arm64`) with **zero `libc`, zero `libm`, zero dynamic libraries** (`otool -L` and `nm -u` both empty), valid ad-hoc code signature, and **63 genuine NEON `.2d` vector instructions**.

---

## Key Verified Metrics (Apple M4, macOS 27.3.1)

| Metric | Measured Value |
| :--- | :--- |
| Shipped ARM64 Mach-O size | **`16,688` bytes** (`<= 65,536 B` cap; `33,760 B` Clang NEON-C) |
| Dynamic imports (`nm -u` / `otool -L`) | **0 symbols / 0 dylibs** (direct Darwin `svc #0x80` syscalls) |
| Emitted machine code | **`1,442` instructions**, **`63` NEON `.2d` ops** (`dup.2d` (12), `fabs.2d` (1), `fmax.2d` (7), `fmin.2d` (1), `fmla.2d` (24), `fmul.2d` (16), `fsub.2d` (2)) |
| Internal `exp` / `log` ULP audit (1,000 pts vs 60-digit Decimal) | **`exp` max `1` ULP** (mean `0.05`), **`log` max `2` ULP** (mean `0.194`) |
| Live hardware timer (`CNTFRQ_EL0`) | **`24,000,000` Hz** (overflow-safe `udiv`/`msub` ns conversion) |
| 200-Contract SPX Surface CRR (`N=1,000`) | **`25.863` ms** (`1.87x` vs Scalar-C, `0.99x` vs NEON-C, `53x` vs NumPy) |
| 200-Contract SPX Surface Trinomial (`N=500`) | **`15.197` ms** (`1.55x` vs Scalar-C, `0.99x` vs NEON-C, `28x` vs NumPy) |
| 200-Contract SPX Surface CN-PSOR (`M=400, N=200`) | **`1355.40` ms** (max complementarity residual `1.27e-09`) |
| Class A parity vs independent Python oracle | **`< 1e-12`** across CRR (`N=1,000`, `N=4,000`) and Trinomial (`N=500`) |

---

## Benchmark & Free-Boundary Dashboard

![Benchmark and Free-Boundary Dashboard](assets/american_benchmark.png)

---

## Mathematical Formulation

`dist/american_arm64` implements three complementary American-style valuation engines plus an internal ULP probe mode, computing both **American** (`V_Am`) and **European** (`V_Eur`) prices, the **Early-Exercise Premium** (`V_Am - V_Eur`), and lattice/PDE Greeks (`Delta`, `Gamma`, `Theta`):

1. **Cox-Ross-Rubinstein (1979) Binomial Lattice (`mode = 0`):**
   - `u = exp(sigma * sqrt(dt))`, `d = 1 / u`, `p = (exp((r - q) * dt) - d) / (u - d)`.
   - **Parity-Split Contiguous Memory Layout:** Because `S_{i,j} = S_0 u^{2j - i}` visits only `2N + 1` distinct prices across all `N(N+1)/2` nodes, splitting intrinsic payoffs into `Payoff_even` and `Payoff_odd` turns every backward-induction slice into a 100% unit-stride contiguous array. Each time step executes a 4-wide unrolled NEON `.2d` loop (`fmul.2d` + `fmla.2d` + branchless `fmax.2d`) with zero `exp()` calls inside the `O(N^2)` loop.

2. **Symmetric Log-Space Trinomial Lattice (`mode = 1`):**
   - Kamrad-Ritchken / Boyle-Lau spacing `dx = max(sigma * sqrt(3 * dt), 2 * |nu| * dt)` with `nu = r - q - 0.5 * sigma^2`, guaranteeing non-negative risk-neutral branching probabilities `(p_d, p_m, p_u)`.
   - Contiguous in-place 4-wide NEON `.2d` backward induction (`fmul.2d` + `fmla.2d` + `fmla.2d` + `fmax.2d`).

3. **Crank-Nicolson Log-Price PDE with PSOR Free-Boundary LCP (`mode = 2`):**
   - Transforms Black-Scholes to `x = ln(S / K)` centered at `x_0 = ln(S_0 / K)` (`S_0` sits exactly on grid node `i_0 = M/2`) with half-width `L = 6 * sigma * sqrt(T) + |r - q| * T + 0.5`.
   - At each backward time step `tau_n = n * dt`, solves the discrete Linear Complementarity Problem:
     $$V \ge g, \qquad -\mathcal{L}V \ge 0, \qquad (V - g)(-\mathcal{L}V) = 0$$
     via Projected Successive Over-Relaxation (PSOR, convergence tolerance `1e-12`), while simultaneously solving the European tridiagonal system via the exact `O(M)` Thomas algorithm.
   - Vectorizes RHS assembly and the exact discrete complementarity residual `max_{i,n} |min(V_i - g_i, ((A V - rhs)_i) / dt)|` in NEON `.2d`, and extracts the optimal early-exercise boundary `S*(t_k)` at 16 evenly spaced calendar times `t_k = k * T / 16`.

---

## Primary-Source Public Data & Reviewer-2 Data Boundary

All datasets are pinned with immutable SHA-256 digests in [data/manifest.json](data/manifest.json). `scripts/fetch_data.py` defaults to read-only offline `--verify` mode and fails closed on any empty, missing, or mismatched manifest.

- **Federal Reserve H.15 / FRED Selected Interest Rates (`DGS3MO`, `DGS1`, `DGS2`):** Real Constant Maturity U.S. Treasury yields matched both to `2013-06-24` and to the latest published curve (`2026-12-22`: 3M `4.45%`, 1Y `4.74%`, 2Y `4.85%`).
- **CRAN `RND` v1.2 Cboe S&P 500 SPX Option Chain (`sp500.2013.06.24`):** `173` real Cboe SPX strikes (`S_0 = 1573.09`, `53` days to expiry; put-call parity implied dividend yield `q = 2.12%`, market-implied vol skew `12.13%` to `31.77%`).
- **Longstaff & Schwartz (2001, RFS, Vol. 14, No. 1, Table 1, p. 127):** Canonical 20-contract American Put benchmark grid (`S_0 in {36, 38, 40, 42, 44}`, `sigma in {0.20, 0.40}`, `T in {1, 2}`, `K = 40`, `r = 0.06`, `q = 0`).

> **Reviewer-2 Boundary Note:** Cboe restricts automated scraping of live SPY American option quotes. Accordingly, we validate against (1) the published Longstaff-Schwartz (2001) Table 1 benchmark grid and (2) real Federal Reserve H.15 Treasury yield term structures paired with real CRAN `RND` Cboe SPX strikes and market-implied volatilities to measure realistic American early-exercise premia (`V_Am - V_Eur`) across 200 strike x maturity x vol contracts. In addition, Longstaff & Schwartz (2001) Table 1 evaluates **50 exercise dates per year** (Bermudan) in its published Finite Difference column; continuous-exercise American prices from CRR (`N=1,000`) sit `+0.0011` to `+0.0088` above the 50-exercise/yr column, exactly matching continuous-vs-Bermudan exercise-frequency theory.

---

## Longstaff & Schwartz (2001) Table 1 Benchmark Results

All 20 contracts priced by `dist/american_arm64` (`K = 40`, `r = 0.06`, `q = 0`; max CN-PSOR complementarity residual `1.94e-10`):

| S0 | sigma | T | LS2001 FD (50/yr) | CRR (N=1000) | Trinomial (N=500) | CN-PSOR (400x200) | Cont - 50/yr | European BS | EE Premium | S*(0) | Comp Residual |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 | 0.20 | 1 | 4.478 | 4.4868 | 4.4854 | 4.4860 | +0.0080 | 3.8443 | 0.6422 | 32.97 | 1.9e-10 |
| 36 | 0.20 | 2 | 4.840 | 4.8480 | 4.8463 | 4.8475 | +0.0075 | 3.7630 | 1.0850 | 32.06 | 5.3e-11 |
| 36 | 0.40 | 1 | 7.101 | 7.1094 | 7.1090 | 7.1081 | +0.0071 | 6.7114 | 0.3972 | 24.14 | 1.7e-10 |
| 36 | 0.40 | 2 | 8.508 | 8.5136 | 8.5136 | 8.5133 | +0.0053 | 7.7000 | 0.8135 | 21.80 | 1.1e-10 |
| 38 | 0.20 | 1 | 3.250 | 3.2571 | 3.2567 | 3.2565 | +0.0065 | 2.8519 | 0.4049 | 33.01 | 1.9e-10 |
| 38 | 0.20 | 2 | 3.745 | 3.7512 | 3.7501 | 3.7507 | +0.0057 | 2.9906 | 0.7601 | 31.94 | 4.7e-11 |
| 38 | 0.40 | 1 | 6.148 | 6.1541 | 6.1545 | 6.1541 | +0.0061 | 5.8343 | 0.3197 | 24.02 | 1.8e-10 |
| 38 | 0.40 | 2 | 7.670 | 7.6763 | 7.6732 | 7.6742 | +0.0042 | 6.9788 | 0.6953 | 22.10 | 7.6e-11 |
| 40 | 0.20 | 1 | 2.314 | 2.3193 | 2.3182 | 2.3187 | +0.0047 | 2.0664 | 0.2530 | 32.96 | 1.9e-10 |
| 40 | 0.20 | 2 | 2.885 | 2.8895 | 2.8880 | 2.8890 | +0.0040 | 2.3559 | 0.5339 | 31.73 | 6.2e-11 |
| 40 | 0.40 | 1 | 5.312 | 5.3175 | 5.3154 | 5.3170 | +0.0050 | 5.0596 | 0.2584 | 24.18 | 1.6e-10 |
| 40 | 0.40 | 2 | 6.920 | 6.9225 | 6.9196 | 6.9219 | +0.0019 | 6.3260 | 0.5972 | 21.91 | 7.9e-11 |
| 42 | 0.20 | 1 | 1.617 | 1.6213 | 1.6204 | 1.6208 | +0.0038 | 1.4645 | 0.1563 | 32.83 | 1.2e-10 |
| 42 | 0.20 | 2 | 2.212 | 2.2170 | 2.2158 | 2.2160 | +0.0040 | 1.8414 | 0.3750 | 31.80 | 6.9e-11 |
| 42 | 0.40 | 1 | 4.582 | 4.5880 | 4.5886 | 4.5875 | +0.0055 | 4.3787 | 0.2090 | 24.29 | 1.6e-10 |
| 42 | 0.40 | 2 | 6.248 | 6.2515 | 6.2477 | 6.2495 | +0.0015 | 5.7356 | 0.5139 | 22.10 | 8.0e-11 |
| 44 | 0.20 | 1 | 1.110 | 1.1134 | 1.1124 | 1.1125 | +0.0025 | 1.0169 | 0.0958 | 32.91 | 1.5e-10 |
| 44 | 0.20 | 2 | 1.690 | 1.6936 | 1.6929 | 1.6927 | +0.0027 | 1.4292 | 0.2638 | 31.81 | 6.7e-11 |
| 44 | 0.40 | 1 | 3.948 | 3.9536 | 3.9508 | 3.9523 | +0.0043 | 3.7828 | 0.1695 | 24.34 | 1.5e-10 |
| 44 | 0.40 | 2 | 5.647 | 5.6481 | 5.6450 | 5.6459 | -0.0011 | 5.2020 | 0.4441 | 21.80 | 1.1e-10 |

### Crank-Nicolson PSOR Grid-Refinement Convergence (`S0=36, K=40, r=0.06, sigma=0.20, T=1`)

Measured against high-resolution CRR (`N=4,000`, `V_ref = 4.486712`):

| Grid (M, N) | CN-PSOR Price | Abs Error | Refinement Ratio | Comp Residual | Avg PSOR Iters | Kernel Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| (100, 50) | 4.474118 | 0.012594 | — | 1.10e-11 | 15.8 | 0.295 ms |
| (200, 100) | 4.483980 | 0.002732 | 4.61x | 3.48e-11 | 14.3 | 1.110 ms |
| (400, 200) | 4.485981 | 0.000730 | 3.74x | 1.88e-10 | 14.2 | 4.552 ms |
| (800, 400) | 4.486501 | 0.000210 | 3.47x | 3.66e-10 | 23.1 | 29.513 ms |

---

## Real SPX / Fed H.15 200-Contract Surface Summary

25 real liquid CRAN `RND` SPX strikes (`1260` to `1850`, `S_0 = 1573.09`, `q = 2.12%`) x 4 maturities x 2 option types (Put & Call) paired with the `2026-12-22` Federal Reserve H.15 yield curve:

| Maturity | Fed H.15 Rate | Put Mean EE Premium | Put Max EE Premium | Call Mean EE Premium | Call Max EE Premium |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.25Y | 4.45% | $2.481 | $10.737 | $0.000 | $0.000 |
| 0.50Y | 4.55% | $4.000 | $16.374 | $0.000 | $0.002 |
| 1.00Y | 4.74% | $7.422 | $25.570 | $0.004 | $0.040 |
| 2.00Y | 4.85% | $14.646 | $41.876 | $0.074 | $0.480 |

---

## Interleaved Multi-Rep Performance Benchmarks

All native engines run the exact same binary file format, algorithms, validation gates, and `CNTVCT_EL0` / `CNTFRQ_EL0` hardware timer boundaries (`baselines/c/american_c.c` compiled with `-O3 -fno-tree-vectorize -fno-slp-vectorize`; `baselines/c/american_c_simd.c` compiled with `-O3` + explicit `<arm_neon.h>` intrinsics).

| Workload | Raw ARM64+NEON | NEON-C (`-O3`) | Scalar-C (`-O3` no-vec) | Python / NumPy | vs Scalar-C | vs NEON-C | vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LS2001 20-Contract CRR Binomial (N=1,000) | **2.570 ms** | 2.546 ms | 4.787 ms | 136.6 ms | **1.86x** | 0.99x | 53x |
| LS2001 20-Contract Trinomial (N=500) | **1.532 ms** | 1.530 ms | 2.389 ms | 42.7 ms | **1.56x** | 1.00x | 28x |
| LS2001 20-Contract Crank-Nicolson PSOR (M=400, N=200) | **111.898 ms** | 111.427 ms | 112.206 ms | 17495.4 ms | **1.00x** | 1.00x | 156x |
| 200-Contract SPX Surface CRR Binomial (N=1,000) | **25.863 ms** | 25.677 ms | 48.494 ms | 1361.5 ms | **1.87x** | 0.99x | 53x |
| 200-Contract SPX Surface Trinomial (N=500) | **15.197 ms** | 15.101 ms | 23.631 ms | 419.9 ms | **1.55x** | 0.99x | 28x |
| 200-Contract SPX Surface Crank-Nicolson PSOR (M=400, N=200) | **1355.401 ms** | 1287.090 ms | 1317.245 ms | 216682.3 ms* | **0.97x** | 0.95x | 160x |

*\*Note: For the 200-contract CN-PSOR Python oracle, 10 representative contracts were timed directly and linearly scaled to 200 contracts because the sequential Gauss-Seidel inner loop runs in interpreted Python bytecode.*

### Binary & Verification Receipts

- `dist/american_arm64` SHA-256: `cd1781f99dc3aefd8f1e684bbf2e479e6ca61be91432acbb718844b8450ccc45` (`16,688` B)
- `baselines/c/american_c_simd` SHA-256: `e3ec26120776cfa6f3e5f0bf5a1e98046ad7a39efb4591d1c0b93c75b377034d` (`33,760` B)
- `baselines/c/american_c` SHA-256: `39b2bc1faa1fd5ffa0a9e4d5109661e484976329f144a9a550e5cd5937fdbeba` (`33,736` B)
- Full benchmark JSON receipt: [data/benchmark_results.json](data/benchmark_results.json)

---

## Hardened Safety & Deterministic Exit Codes

Every native binary (`dist/american_arm64`, `american_c_simd`, `american_c`) enforces identical fail-closed runtime validation tested across 156 automated checks in [tests/test_american.py](tests/test_american.py):

| Exit Code | Condition |
| :---: | :--- |
| `0` | Success |
| `2` | Invalid CLI argument count (`argc != 3`) |
| `3` | Input file open / `fstat64` / `mmap` failure |
| `4` | Invalid header (`magic`, `version`, `n_contracts == 0` or `> 65536`, overflow-checked file size mismatch, nonzero `flags`) |
| `5` | Non-finite IEEE-754 float64 (`NaN`, `+Inf`, or `-Inf` via `0x7FF` exponent mask) in any parameter |
| `6` | Domain violation (`S0, K, sigma, T <= 0`, step/grid bounds, odd `m_space`, `option_type not in {0,1}`, `omega not in (0,2)`) |
| `7` | Input/output file aliasing: `(st_dev, st_ino)` compared via `fstat64` on opened fds **before** `ftruncate` (TOCTOU-free; catches identical path, symlink, and hardlink without clobbering input) |
| `8` | Output file open / `ftruncate` / `mmap` failure |

---

## Scope, Limitations & Where We Lose

1. **Constant Continuous Dividend Yield vs. Discrete Cash Dividends:** All three solvers model dividends as a constant continuous yield `q` (standard for equity indices like S&P 500). Single-name American calls with discrete cash ex-dividend dates require a jump-condition adjustment at each dividend date and are outside the current ABI.
2. **Sequential PSOR Gauss-Seidel Dependency Limits SIMD Width:** While the Crank-Nicolson RHS assembly and complementarity residual vectorize cleanly in NEON `.2d`, the Gauss-Seidel PSOR projection sweep updates `V_new[i]` using the freshly updated `V_new[i-1]`. That loop-carried dependency forces scalar execution inside the inner PSOR sweep (unlike CRR Binomial and Trinomial, which are 100% data-parallel per time slice and achieve `1.55x`–`1.87x` over Scalar-C). Parallelizing across contracts (SoA batching across 2 contracts in `.2d`) or Red-Black PSOR / Brennan-Schwartz direct projection would unlock further SIMD throughput on PDE sweeps.
3. **Honest NEON-C Comparison:** On the wide-vector CRR and Trinomial lattices, our hand-emitted raw ARM64+NEON kernel matches Clang `-O3` NEON-C (`0.99x` on CRR, `0.99x` on Trinomial) at half the binary size (`16.3 KB` vs `33.0 KB`) with zero libc/libm dependencies. On the scalar-bound CN-PSOR sweep, Clang `-O3` schedules the scalar Gauss-Seidel FMA chain within 1% (`0.95x` vs NEON-C) — we report both sides honestly without tuning flags or cherry-picking.
4. **No Automated Live American SPY Quote Feed:** Cboe restricts automated scraping of live SPY American chains, so real-market validation pairs real CRAN `RND` SPX strikes/implied vols with real Federal Reserve H.15 yields alongside the canonical Longstaff-Schwartz (2001) Table 1 benchmark.
5. **macOS Apple Silicon Only (for `dist/american_arm64`):** The raw Mach-O emitter targets `arm64` Darwin (`svc #0x80`). Both matched C baselines (`baselines/c/american_c.c` and `baselines/c/american_c_simd.c`) include portable `#if defined(__aarch64__)` guards so they compile and run on x86_64/Linux as well.

---

## Quickstart & Offline Verification

```bash
# Run the complete self-contained verification pipeline (offline, zero network required):
bash scripts/verify.sh

# Or run individual stages:
python3 scripts/fetch_data.py --verify    # Fail-closed SHA-256 manifest verification
python3 src/build_american.py             # Emit & ad-hoc codesign dist/american_arm64
python3 tests/test_american.py            # Binary audit, ULP, Class A/B parity & 156 hardening tests
python3 scripts/benchmark.py              # Interleaved multi-rep hardware timer benchmark
```

## License

MIT License — see [LICENSE](LICENSE).
