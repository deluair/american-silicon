"""
Independent pure Python / NumPy / SciPy reference oracle for american-silicon.

Implements:
  - Closed-form Black-Scholes European option price
  - Cox-Ross-Rubinstein (1979) Binomial Lattice (American, European, Greeks) with p in (0,1) guard
  - Kamrad-Ritchken Symmetric Log-Space Trinomial Lattice (American, European, Greeks) with pu,pm,pd in (0,1) guard
  - Crank-Nicolson Log-Price PDE with PSOR free-boundary LCP solver + Thomas/SciPy European solver,
    M-matrix / cell-Peclet check, smooth-pasting S*(t_k) interpolation, and matched Bermudan 50/yr mode
  - Strict binary I/O packing/unpacking helpers (exact byte size, mode, and record count checks)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

MAGIC_IN = 0x4D415241
MAGIC_OUT = 0x52414D41


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_european(
    S0: float, K: float, r: float, q: float, sigma: float, T: float, option_type: int
) -> float:
    srt = sigma * math.sqrt(T)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / srt
    d2 = d1 - srt
    if option_type == 1:
        return S0 * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S0 * math.exp(-q * T) * norm_cdf(-d1)


def _extract_boundary_interp(
    V_am: np.ndarray, G: np.ndarray, S_grid: np.ndarray, M: int, option_type: int
) -> float:
    i_star = 0
    if option_type == 0:
        for i in range(1, M):
            if G[i] <= 0.0:
                break
            if V_am[i] - G[i] <= 1e-10:
                i_star = i
        if i_star == 0:
            return 0.0
        if i_star + 2 <= M:
            d1 = float(V_am[i_star + 1] - G[i_star + 1])
            d2 = float(V_am[i_star + 2] - G[i_star + 2])
            s1 = math.sqrt(d1) if d1 > 0.0 else 0.0
            s2 = math.sqrt(d2) if d2 > 0.0 else 0.0
            frac = min(max(1.0 - s1 / (s2 - s1), 0.0), 1.0) if s2 > s1 else 0.5
            return float(S_grid[i_star] + frac * (S_grid[i_star + 1] - S_grid[i_star]))
        return float(S_grid[i_star])
    else:
        for i in range(M - 1, 0, -1):
            if G[i] <= 0.0:
                break
            if V_am[i] - G[i] <= 1e-10:
                i_star = i
        if i_star == 0:
            return 0.0
        if i_star >= 2:
            d1 = float(V_am[i_star - 1] - G[i_star - 1])
            d2 = float(V_am[i_star - 2] - G[i_star - 2])
            s1 = math.sqrt(d1) if d1 > 0.0 else 0.0
            s2 = math.sqrt(d2) if d2 > 0.0 else 0.0
            frac = min(max(1.0 - s1 / (s2 - s1), 0.0), 1.0) if s2 > s1 else 0.5
            return float(S_grid[i_star] - frac * (S_grid[i_star] - S_grid[i_star - 1]))
        return float(S_grid[i_star])


def oracle_crr(
    S0: float, K: float, r: float, q: float, sigma: float, T: float, option_type: int, N: int
) -> dict:
    if N < 3:
        raise ValueError(f"CRR requires N >= 3 for valid Greek stencil, got {N}")
    dt = T / N
    step_log = sigma * math.sqrt(dt)
    u = math.exp(step_log)
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (math.isfinite(p) and 0.0 < p < 1.0):
        raise ValueError(f"Invalid CRR risk-neutral probability p={p}")
    dp = disc * p
    dq = disc * (1.0 - p)

    j = np.arange(N + 1, dtype=np.float64)
    S_T = S0 * np.exp((2.0 * j - N) * step_log)
    V_am = np.maximum(S_T - K, 0.0) if option_type == 1 else np.maximum(K - S_T, 0.0)
    V_eu = V_am.copy()

    V20 = V21 = V22 = V10 = V11 = 0.0
    for i in range(N - 1, -1, -1):
        ji = np.arange(i + 1, dtype=np.float64)
        S_i = S0 * np.exp((2.0 * ji - i) * step_log)
        G_i = np.maximum(S_i - K, 0.0) if option_type == 1 else np.maximum(K - S_i, 0.0)
        V_am = np.maximum(dq * V_am[:-1] + dp * V_am[1:], G_i)
        V_eu = dq * V_eu[:-1] + dp * V_eu[1:]
        if i == 2:
            V20, V21, V22 = float(V_am[0]), float(V_am[1]), float(V_am[2])
        elif i == 1:
            V10, V11 = float(V_am[0]), float(V_am[1])

    S11, S10 = S0 * u, S0 * d
    S22, S20 = S11 * u, S10 * d
    delta = (V11 - V10) / (S11 - S10)
    gamma = ((V22 - V21) / (S22 - S0) - (V21 - V20) / (S0 - S20)) / (0.5 * (S22 - S20))
    theta = (V21 - float(V_am[0])) / (2.0 * dt)
    return {
        "am_price": float(V_am[0]),
        "eu_price": float(V_eu[0]),
        "ee_premium": float(V_am[0] - V_eu[0]),
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "comp_residual": 0.0,
        "psor_iters_avg": 0.0,
        "boundary": [0.0] * 16,
    }


def oracle_trinomial(
    S0: float, K: float, r: float, q: float, sigma: float, T: float, option_type: int, N: int
) -> dict:
    if N < 3:
        raise ValueError(f"Trinomial requires N >= 3, got {N}")
    dt = T / N
    nu = r - q - 0.5 * sigma * sigma
    dx = sigma * math.sqrt(3.0 * dt)
    nu_dt = nu * dt
    a_term = (sigma * sigma * dt + nu_dt * nu_dt) / (dx * dx)
    b_term = nu_dt / dx
    pu = 0.5 * (a_term + b_term)
    pd = 0.5 * (a_term - b_term)
    pm = 1.0 - pu - pd
    if not all(math.isfinite(x) and 0.0 < x < 1.0 for x in (pu, pm, pd)):
        raise ValueError(f"Invalid trinomial probabilities pu={pu}, pm={pm}, pd={pd}")
    disc = math.exp(-r * dt)
    dpd, dpm, dpu = disc * pd, disc * pm, disc * pu

    k = np.arange(2 * N + 1, dtype=np.float64) - N
    S_all = S0 * np.exp(k * dx)
    G_all = np.maximum(S_all - K, 0.0) if option_type == 1 else np.maximum(K - S_all, 0.0)
    V_am = G_all.copy()
    V_eu = G_all.copy()

    V10 = V11 = V12 = 0.0
    for i in range(N - 1, -1, -1):
        off = N - i
        cnt = 2 * i + 1
        V_am = np.maximum(dpd * V_am[:-2] + dpm * V_am[1:-1] + dpu * V_am[2:], G_all[off : off + cnt])
        V_eu = dpd * V_eu[:-2] + dpm * V_eu[1:-1] + dpu * V_eu[2:]
        if i == 1:
            V10, V11, V12 = float(V_am[0]), float(V_am[1]), float(V_am[2])

    exp_dx = math.exp(dx)
    S_up, S_dn = S0 * exp_dx, S0 / exp_dx
    delta = (V12 - V10) / (S_up - S_dn)
    gamma = ((V12 - V11) / (S_up - S0) - (V11 - V10) / (S0 - S_dn)) / (0.5 * (S_up - S_dn))
    theta = (V11 - float(V_am[0])) / dt
    return {
        "am_price": float(V_am[0]),
        "eu_price": float(V_eu[0]),
        "ee_premium": float(V_am[0] - V_eu[0]),
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "comp_residual": 0.0,
        "psor_iters_avg": 0.0,
        "boundary": [0.0] * 16,
    }


def oracle_cn_psor(
    S0: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    option_type: int,
    N: int,
    M: int,
    max_psor_iter: int = 250,
    omega: float = 1.25,
) -> dict:
    if N < 3:
        raise ValueError(f"CN-PSOR requires N >= 3, got {N}")
    dt = T / N
    inv_dt = 1.0 / dt
    x0 = math.log(S0 / K)
    L = 6.0 * sigma * math.sqrt(T) + abs(r - q) * T + 0.5
    dx = 2.0 * L / M
    i0 = M // 2

    sig2 = sigma * sigma
    nu = r - q - 0.5 * sig2
    alpha = 0.5 * sig2 / (dx * dx) - 0.5 * nu / dx
    beta = -(sig2 / (dx * dx) + r)
    gamma_c = 0.5 * sig2 / (dx * dx) + 0.5 * nu / dx

    a = -0.5 * dt * alpha
    b = 1.0 - 0.5 * dt * beta
    c = -0.5 * dt * gamma_c
    if a > 0.0 or c > 0.0 or b <= 0.0 or (b + a + c) <= 0.0:
        raise ValueError(f"CN-PSOR M-matrix / cell-Peclet violation: a={a}, b={b}, c={c}")
    inv_b = 1.0 / b

    idx = np.arange(M + 1, dtype=np.float64) - i0
    S_grid = K * np.exp(x0 + idx * dx)
    G = np.maximum(S_grid - K, 0.0) if option_type == 1 else np.maximum(K - S_grid, 0.0)
    V_am = G.copy()
    V_eu = G.copy()

    ab = np.zeros((3, M - 1), dtype=np.float64)
    ab[0, 1:] = c
    ab[1, :] = b
    ab[2, :-1] = a

    max_comp_res = 0.0
    total_iters = 0
    V_prev_center = float(V_am[i0])
    boundary = [0.0] * 16
    next_k = 15

    for n in range(1, N + 1):
        if n == N:
            V_prev_center = float(V_am[i0])
        rhs_am = (-a) * V_am[:-2] + (2.0 - b) * V_am[1:-1] + (-c) * V_am[2:]
        rhs_eu = (-a) * V_eu[:-2] + (2.0 - b) * V_eu[1:-1] + (-c) * V_eu[2:]

        tau = n * dt
        disc_r = math.exp(-r * tau)
        disc_q = math.exp(-q * tau)
        if option_type == 0:
            V_am[0] = G[0]
            V_am[M] = 0.0
            V_eu[0] = max(K * disc_r - S_grid[0] * disc_q, 0.0)
            V_eu[M] = 0.0
        else:
            V_am[0] = 0.0
            V_eu[0] = 0.0
            V_eu[M] = max(S_grid[M] * disc_q - K * disc_r, 0.0)
            V_am[M] = max(G[M], V_eu[M])

        rhs_eu_bc = rhs_eu.copy()
        rhs_eu_bc[0] -= a * V_eu[0]
        rhs_eu_bc[-1] -= c * V_eu[M]
        V_eu[1:M] = solve_banded((1, 1), ab, rhs_eu_bc)

        converged = False
        for it in range(1, max_psor_iter + 1):
            max_diff = 0.0
            for i in range(1, M):
                y = (rhs_am[i - 1] - a * V_am[i - 1] - c * V_am[i + 1]) * inv_b
                cand = V_am[i] + omega * (y - V_am[i])
                v_new = max(G[i], cand)
                diff = abs(v_new - V_am[i])
                if not math.isfinite(diff):
                    raise FloatingPointError("Non-finite diff in PSOR")
                max_diff = max(max_diff, diff)
                V_am[i] = v_new
            if max_diff < 1e-12:
                total_iters += it
                converged = True
                break
        if not converged:
            raise RuntimeError(f"PSOR failed to converge within {max_psor_iter} iterations")

        ri = (a * V_am[:-2] + b * V_am[1:-1] + c * V_am[2:] - rhs_am) * inv_dt
        step_res = float(np.max(np.abs(np.minimum(V_am[1:-1] - G[1:-1], ri))))
        if not math.isfinite(step_res):
            raise FloatingPointError("Non-finite residual")
        max_comp_res = max(max_comp_res, step_res)

        while next_k >= 0 and n == (N - (next_k * N) // 16):
            boundary[next_k] = _extract_boundary_interp(V_am, G, S_grid, M, option_type)
            next_k -= 1

    Sm, S_c, Sp = float(S_grid[i0 - 1]), float(S_grid[i0]), float(S_grid[i0 + 1])
    delta = (float(V_am[i0 + 1]) - float(V_am[i0 - 1])) / (Sp - Sm)
    gamma = (
        (float(V_am[i0 + 1]) - float(V_am[i0])) / (Sp - S_c)
        - (float(V_am[i0]) - float(V_am[i0 - 1])) / (S_c - Sm)
    ) / (0.5 * (Sp - Sm))
    theta = (V_prev_center - float(V_am[i0])) / dt
    return {
        "am_price": float(V_am[i0]),
        "eu_price": float(V_eu[i0]),
        "ee_premium": float(V_am[i0] - V_eu[i0]),
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "comp_residual": max_comp_res,
        "psor_iters_avg": total_iters / float(N),
        "boundary": boundary,
    }


def oracle_cn_bermudan_50(
    S0: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    option_type: int = 0,
    N: int = 200,
    M: int = 400,
) -> float:
    """
    Matched 50-exercise-date/year Bermudan Crank-Nicolson solver on the exact same (M, N) grid,
    isolating exercise-frequency effect (continuous vs 50/yr Bermudan) from grid discretization error.
    """
    dt = T / N
    x0 = math.log(S0 / K)
    L = 6.0 * sigma * math.sqrt(T) + abs(r - q) * T + 0.5
    dx = 2.0 * L / M
    i0 = M // 2

    idx = np.arange(M + 1, dtype=np.float64) - i0
    S_grid = K * np.exp(x0 + idx * dx)
    G = np.maximum(S_grid - K, 0.0) if option_type == 1 else np.maximum(K - S_grid, 0.0)
    V = G.copy()

    sig2 = sigma * sigma
    nu = r - q - 0.5 * sig2
    alpha = 0.5 * sig2 / (dx * dx) - 0.5 * nu / dx
    beta = -(sig2 / (dx * dx) + r)
    gamma_c = 0.5 * sig2 / (dx * dx) + 0.5 * nu / dx
    a = -0.5 * dt * alpha
    b = 1.0 - 0.5 * dt * beta
    c = -0.5 * dt * gamma_c

    ab = np.zeros((3, M - 1), dtype=np.float64)
    ab[0, 1:] = c
    ab[1, :] = b
    ab[2, :-1] = a

    n_ex = round(50 * T)
    assert N % n_ex == 0, f"N={N} must be divisible by 50*T={n_ex}"
    ex_stride = N // n_ex

    for n in range(1, N + 1):
        rhs = (-a) * V[:-2] + (2.0 - b) * V[1:-1] + (-c) * V[2:]
        tau = n * dt
        disc_r = math.exp(-r * tau)
        disc_q = math.exp(-q * tau)
        if option_type == 0:
            V[0] = G[0] if (n % ex_stride == 0) else max(K * disc_r - S_grid[0] * disc_q, 0.0)
            V[M] = 0.0
        else:
            V[0] = 0.0
            euM = max(S_grid[M] * disc_q - K * disc_r, 0.0)
            V[M] = max(G[M], euM) if (n % ex_stride == 0) else euM
        rhs[0] -= a * V[0]
        rhs[-1] -= c * V[M]
        V[1:M] = solve_banded((1, 1), ab, rhs)
        if n % ex_stride == 0:
            V = np.maximum(V, G)

    return float(V[i0])


def read_input_bin(path: Path) -> tuple[dict, list[dict]]:
    buf = path.read_bytes()
    assert len(buf) >= 32, f"Input file too small: {len(buf)} B"
    magic, ver, mode, n_c, n_steps, m_space, max_it, flags = struct.unpack_from("<IIIIIIII", buf, 0)
    assert magic == MAGIC_IN and ver == 1, f"Bad input header magic/version: {magic:#x}/{ver}"
    expected_bytes = 32 + n_c * 64
    assert len(buf) == expected_bytes, f"Input byte size mismatch: {len(buf)} != {expected_bytes}"
    hdr = {
        "mode": mode,
        "n_contracts": n_c,
        "n_steps": n_steps,
        "m_space": m_space,
        "max_psor_iter": max_it,
        "flags": flags,
    }
    recs = []
    for i in range(n_c):
        S0, K, r, q, sig, T, opt, omega = struct.unpack_from("<ddddddQd", buf, 32 + i * 64)
        recs.append(
            {"S0": S0, "K": K, "r": r, "q": q, "sigma": sig, "T": T, "option_type": opt, "omega": omega}
        )
    assert len(recs) == n_c
    return hdr, recs


def read_output_bin(
    path: Path,
    expected_mode: int | None = None,
    expected_count: int | None = None,
) -> tuple[dict, list[dict]]:
    buf = path.read_bytes()
    assert len(buf) >= 48, f"Output file too small: {len(buf)} B"
    magic, ver, mode, n_c, ticks, freq, ns, res = struct.unpack_from("<IIIIQQQQ", buf, 0)
    assert magic == MAGIC_OUT and ver == 1, f"Bad output header magic/version: {magic:#x}/{ver}"
    expected_bytes = 48 + n_c * 192
    assert len(buf) == expected_bytes, f"Output byte size mismatch: {len(buf)} != {expected_bytes}"
    if expected_mode is not None:
        assert mode == expected_mode, f"Output mode mismatch: {mode} != {expected_mode}"
    if expected_count is not None:
        assert n_c == expected_count, f"Output count mismatch: {n_c} != {expected_count}"
    hdr = {
        "mode": mode,
        "n_contracts": n_c,
        "elapsed_ticks": ticks,
        "cntfrq_el0": freq,
        "elapsed_ns": ns,
        "reserved": res,
    }
    outs = []
    for i in range(n_c):
        vals = struct.unpack_from("<24d", buf, 48 + i * 192)
        outs.append(
            {
                "am_price": vals[0],
                "eu_price": vals[1],
                "ee_premium": vals[2],
                "delta": vals[3],
                "gamma": vals[4],
                "theta": vals[5],
                "comp_residual": vals[6],
                "psor_iters_avg": vals[7],
                "boundary": list(vals[8:24]),
            }
        )
    assert len(outs) == n_c
    return hdr, outs
