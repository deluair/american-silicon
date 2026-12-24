#!/usr/bin/env python3
"""
Interleaved multi-rep benchmark harness for american-silicon.

Captures hardware timer receipts (CNTVCT_EL0 / live CNTFRQ_EL0), binary SHA-256s,
direct binary exp/log ULP errors (including subnormal exp/log), Longstaff-Schwartz (2001)
Table 1 results with matched 50/yr Bermudan decomposition, CN-PSOR grid-refinement convergence
& interpolated free boundary S*(t), and 200-contract hypothetical SPX/Fed H.15 surface
statistics into data/benchmark_results.json.
"""

from __future__ import annotations

import csv
import decimal
import hashlib
import json
import math
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from oracle import (
    MAGIC_IN,
    black_scholes_european,
    oracle_cn_bermudan_50,
    oracle_cn_psor,
    oracle_crr,
    oracle_trinomial,
    read_input_bin,
    read_output_bin,
)

BIN_ARM64 = ROOT / "dist" / "american_arm64"
BIN_C_SIMD = ROOT / "baselines" / "c" / "american_c_simd"
BIN_C_SCALAR = ROOT / "baselines" / "c" / "american_c"
DATA_DIR = ROOT / "data"
OUT_JSON = DATA_DIR / "benchmark_results.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd_stdout(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def pack_workload(
    mode: int,
    n_steps: int,
    m_space: int,
    max_psor: int,
    contracts: list[tuple[float, float, float, float, float, float, int, float]],
) -> bytes:
    buf = bytearray()
    buf += struct.pack("<IIIIIIII", MAGIC_IN, 1, mode, len(contracts), n_steps, m_space, max_psor, 0)
    for rec in contracts:
        buf += struct.pack("<ddddddQd", *rec)
    return bytes(buf)


def ulp_distance(a: float, b: float) -> int:
    if a == b:
        return 0
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if (ia < 0) != (ib < 0):
        return (ia & 0x7FFFFFFFFFFFFFFF) + (ib & 0x7FFFFFFFFFFFFFFF)
    return abs(ia - ib)


def measure_binary_meta() -> dict:
    dis = run_cmd_stdout(["otool", "-tvj", str(BIN_ARM64)])
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s", ln)]
    neon_ops: dict[str, int] = {}
    neon_total = 0
    for ln in insns:
        parts = ln.split("\t")
        if len(parts) >= 3 and ".2d" in ln:
            op = parts[2].strip().split(".")[0]
            neon_ops[op] = neon_ops.get(op, 0) + 1
            neon_total += 1
    return {
        "american_arm64": {
            "path": "dist/american_arm64",
            "bytes": BIN_ARM64.stat().st_size,
            "sha256": sha256_file(BIN_ARM64),
            "instruction_count": len(insns),
            "neon_2d_count": neon_total,
            "neon_2d_breakdown": neon_ops,
        },
        "american_c_simd": {
            "path": "baselines/c/american_c_simd",
            "bytes": BIN_C_SIMD.stat().st_size,
            "sha256": sha256_file(BIN_C_SIMD),
        },
        "american_c_scalar": {
            "path": "baselines/c/american_c",
            "bytes": BIN_C_SCALAR.stat().st_size,
            "sha256": sha256_file(BIN_C_SCALAR),
        },
    }


def measure_ulp_stats() -> dict:
    decimal.getcontext().prec = 60
    rng = np.random.default_rng(20261224)
    exp_sub = np.concatenate(
        [
            np.array([-708.5, -709.0, -710.0, -715.0, -720.0, -730.0, -740.0, -744.0, -744.4]),
            rng.uniform(-744.4, -708.4, 191),
        ]
    )
    exp_xs = np.concatenate(
        [
            np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, math.log(2.0), -math.log(2.0), 1e-12, -1e-12, 700.0, -700.0]),
            np.linspace(-10.0, 10.0, 300),
            rng.uniform(-700.0, 700.0, 300),
            rng.uniform(-0.2, 0.2, 388),
            exp_sub,
        ]
    )
    log_xs = np.concatenate(
        [
            np.array([1.0, 0.5, 2.0, math.sqrt(2.0), 1.0 / math.sqrt(2.0), math.e, 1e-100, 1e100, 1e-308, 1e-315]),
            np.linspace(0.05, 5.0, 300),
            np.exp(rng.uniform(-200.0, 200.0, 300)),
            rng.uniform(0.5, 2.0, 390),
            np.exp(rng.uniform(-740.0, -709.0, 200)),
        ]
    )
    contracts = [(float(ex), float(lx), 0.0, 0.0, 0.2, 1.0, 0, 1.25) for ex, lx in zip(exp_xs, log_xs, strict=True)]
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "ulp_in.bin"
        out = Path(td) / "ulp_out.bin"
        inp.write_bytes(pack_workload(3, 10, 10, 10, contracts))
        subprocess.run([str(BIN_ARM64), str(inp), str(out)], check=True)
        _, outs = read_output_bin(out, expected_mode=3, expected_count=len(contracts))
    exp_ulps = [ulp_distance(o["am_price"], float(decimal.Decimal.from_float(float(ex)).exp())) for ex, o in zip(exp_xs, outs, strict=True)]
    log_ulps = [ulp_distance(o["eu_price"], float(decimal.Decimal.from_float(float(lx)).ln())) for lx, o in zip(log_xs, outs, strict=True)]
    return {
        "n_points": len(contracts),
        "n_subnormal_points": 200,
        "exp_max_ulp": int(max(exp_ulps)),
        "exp_subnormal_max_ulp": int(max(exp_ulps[1000:])),
        "exp_mean_ulp": round(float(np.mean(exp_ulps)), 4),
        "log_max_ulp": int(max(log_ulps)),
        "log_mean_ulp": round(float(np.mean(log_ulps)), 4),
    }


def bench_native_interleaved(inp: Path, reps: int, td: Path) -> dict:
    engines = [
        ("arm64_neon", BIN_ARM64),
        ("c_neon", BIN_C_SIMD),
        ("c_scalar", BIN_C_SCALAR),
    ]
    samples_ns: dict[str, list[int]] = {k: [] for k, _ in engines}
    freqs: dict[str, int] = {}

    for k, b in engines:
        out_p = td / f"warm_{inp.stem}_{k}.bin"
        subprocess.run([str(b), str(inp), str(out_p)], check=True)
        hdr, _ = read_output_bin(out_p)
        freqs[k] = int(hdr["cntfrq_el0"])

    for rep in range(reps):
        order = engines[rep % 3 :] + engines[: rep % 3]
        for k, b in order:
            out_p = td / f"run_{inp.stem}_{k}.bin"
            subprocess.run([str(b), str(inp), str(out_p)], check=True)
            hdr, _ = read_output_bin(out_p)
            samples_ns[k].append(int(hdr["elapsed_ns"]))

    stats = {}
    for k, _ in engines:
        arr = sorted(samples_ns[k])
        med_ns = int(statistics.median(arr))
        stats[k] = {
            "reps": reps,
            "cntfrq_el0": freqs[k],
            "median_ns": med_ns,
            "median_ms": round(med_ns / 1e6, 4),
            "min_ms": round(arr[0] / 1e6, 4),
            "max_ms": round(arr[-1] / 1e6, 4),
            "samples_ms": [round(x / 1e6, 4) for x in samples_ns[k]],
        }
    return stats


def bench_python_oracle(inp: Path, reps: int = 2) -> dict:
    hdr, recs = read_input_bin(inp)
    mode = hdr["mode"]
    n_c = len(recs)

    # For 200-contract CN-PSOR, time a stratified 10-contract sample spanning strikes,
    # maturities, and puts/calls evenly across the surface, and report both exact subset
    # indices and linearly scaled full-batch estimate.
    subset = recs
    subset_indices = list(range(n_c))
    scale = 1.0
    measured_contracts = n_c
    if mode == 2 and n_c > 20:
        subset_indices = [round(i * (n_c - 1) / 9) for i in range(10)]
        subset = [recs[i] for i in subset_indices]
        measured_contracts = 10
        scale = n_c / 10.0
        reps = 1
    elif mode == 2:
        reps = 1

    samples_ms = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        for r in subset:
            if mode == 0:
                oracle_crr(r["S0"], r["K"], r["r"], r["q"], r["sigma"], r["T"], r["option_type"], hdr["n_steps"])
            elif mode == 1:
                oracle_trinomial(r["S0"], r["K"], r["r"], r["q"], r["sigma"], r["T"], r["option_type"], hdr["n_steps"])
            else:
                oracle_cn_psor(
                    r["S0"], r["K"], r["r"], r["q"], r["sigma"], r["T"], r["option_type"],
                    hdr["n_steps"], hdr["m_space"], hdr["max_psor_iter"], r["omega"]
                )
        t1 = time.perf_counter_ns()
        samples_ms.append(((t1 - t0) / 1e6) * scale)

    med_ms = round(float(statistics.median(samples_ms)), 3)
    return {
        "reps": reps,
        "measured_contracts": measured_contracts,
        "total_contracts": n_c,
        "scaled_from_subset": scale != 1.0,
        "subset_indices": subset_indices if scale != 1.0 else None,
        "median_ms": med_ms,
        "samples_ms": [round(x, 3) for x in samples_ms],
    }


def collect_ls2001_table(td: Path) -> list[dict]:
    with open(DATA_DIR / "ls2001_table1.csv", "r") as f:
        rows = list(csv.DictReader(f))

    outs = {}
    for key, mode, fname in (("crr", 0, "ls2001_crr.bin"), ("tri", 1, "ls2001_trinomial.bin"), ("pde", 2, "ls2001_pde.bin")):
        out_p = td / f"ls_{key}.bin"
        subprocess.run([str(BIN_ARM64), str(DATA_DIR / fname), str(out_p)], check=True)
        _, outs[key] = read_output_bin(out_p, expected_mode=mode, expected_count=20)

    table = []
    for idx, row in enumerate(rows):
        s0, k, r, q, sig, t_yr = (
            float(row["S0"]), float(row["K"]), float(row["r"]),
            float(row["q"]), float(row["sigma"]), float(row["T"]),
        )
        bs_eu = black_scholes_european(s0, k, r, q, sig, t_yr, 0)
        berm50 = oracle_cn_bermudan_50(s0, k, r, q, sig, t_yr, 0, N=200, M=400)
        crr = outs["crr"][idx]
        tri = outs["tri"][idx]
        pde = outs["pde"][idx]
        ls_fd = float(row["ls2001_fd_50ex_yr"])

        # Spatial grid spacing dS at S*(0) for transparent uncertainty disclosure
        L = 6.0 * sig * math.sqrt(t_yr) + abs(r - q) * t_yr + 0.5
        dx = 2.0 * L / 400.0
        s_star0 = pde["boundary"][0]
        ds_at_bnd = s_star0 * (math.exp(dx) - 1.0)

        table.append(
            {
                "id": idx,
                "S0": s0,
                "K": k,
                "sigma": sig,
                "T": t_yr,
                "ls2001_fd_50ex_yr": ls_fd,
                "cn_bermudan_50ex_yr": round(berm50, 6),
                "bs_european": round(bs_eu, 6),
                "crr_am": round(crr["am_price"], 6),
                "trinomial_am": round(tri["am_price"], 6),
                "cn_psor_am": round(pde["am_price"], 6),
                "ee_premium_crr": round(crr["ee_premium"], 6),
                "ee_premium_pde": round(pde["ee_premium"], 6),
                "delta": round(pde["delta"], 5),
                "gamma": round(pde["gamma"], 5),
                "theta": round(pde["theta"], 5),
                "comp_residual": pde["comp_residual"],
                "psor_iters_avg": round(pde["psor_iters_avg"], 2),
                "s_star_t0": round(s_star0, 4),
                "dS_at_s_star_t0": round(ds_at_bnd, 4),
                "boundary_16": [round(x, 4) for x in pde["boundary"]],
                "boundary_t_frac_16": [round(((kk * 200) // 16) / 200.0, 6) for kk in range(16)],
            }
        )
    return table


def collect_convergence(td: Path) -> list[dict]:
    ref_crr10k = oracle_crr(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 10000)["am_price"]
    ref_crr5k = oracle_crr(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 5000)["am_price"]
    ref_uncertainty = abs(ref_crr10k - ref_crr5k)
    grids = [(100, 50), (200, 100), (400, 200), (800, 400)]
    results = []
    for M, N in grids:
        inp = td / f"conv_{M}_{N}.bin"
        out = td / f"conv_{M}_{N}_out.bin"
        inp.write_bytes(pack_workload(2, N, M, 500, [(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25)]))
        subprocess.run([str(BIN_ARM64), str(inp), str(out)], check=True)
        hdr, outs = read_output_bin(out, expected_mode=2, expected_count=1)
        o = outs[0]
        results.append(
            {
                "M_space": M,
                "N_time": N,
                "am_price": round(o["am_price"], 7),
                "ref_crr_10000": round(ref_crr10k, 7),
                "ref_crr_uncertainty_est": round(ref_uncertainty, 7),
                "abs_error": abs(o["am_price"] - ref_crr10k),
                "comp_residual": o["comp_residual"],
                "psor_iters_avg": round(o["psor_iters_avg"], 2),
                "elapsed_ms": round(hdr["elapsed_ns"] / 1e6, 4),
            }
        )
    return results


def collect_spx_surface_summary(td: Path) -> dict:
    with open(DATA_DIR / "spx_surface_200.csv", "r") as f:
        rows = list(csv.DictReader(f))
    out_crr = td / "surf_crr.bin"
    out_pde = td / "surf_pde.bin"
    subprocess.run([str(BIN_ARM64), str(DATA_DIR / "surface200_crr.bin"), str(out_crr)], check=True)
    subprocess.run([str(BIN_ARM64), str(DATA_DIR / "surface200_pde.bin"), str(out_pde)], check=True)
    _, crr_outs = read_output_bin(out_crr, expected_mode=0, expected_count=200)
    _, pde_outs = read_output_bin(out_pde, expected_mode=2, expected_count=200)

    records = []
    for row, co, po in zip(rows, crr_outs, pde_outs, strict=True):
        records.append(
            {
                "K": float(row["K"]),
                "T": float(row["T"]),
                "r": float(row["r"]),
                "r_cmt": float(row["r_cmt"]),
                "q": float(row["q"]),
                "sigma": float(row["sigma"]),
                "option_type": int(row["option_type"]),
                "am_crr": round(co["am_price"], 4),
                "eu_crr": round(co["eu_price"], 4),
                "ee_crr": round(co["ee_premium"], 4),
                "am_pde": round(po["am_price"], 4),
                "ee_pde": round(po["ee_premium"], 4),
                "comp_residual": po["comp_residual"],
            }
        )

    by_maturity = {}
    for t_yr in (0.25, 0.50, 1.00, 2.00):
        puts = [x for x in records if x["T"] == t_yr and x["option_type"] == 0]
        calls = [x for x in records if x["T"] == t_yr and x["option_type"] == 1]
        by_maturity[f"{t_yr:.2f}"] = {
            "cmt_pct": round(puts[0]["r_cmt"] * 100.0, 4),
            "r_cont_pct": round(puts[0]["r"] * 100.0, 4),
            "put_mean_ee_usd": round(float(np.mean([x["ee_crr"] for x in puts])), 4),
            "put_max_ee_usd": round(float(np.max([x["ee_crr"] for x in puts])), 4),
            "call_mean_ee_usd": round(float(np.mean([x["ee_crr"] for x in calls])), 4),
            "call_max_ee_usd": round(float(np.max([x["ee_crr"] for x in calls])), 4),
        }

    return {
        "n_contracts": len(records),
        "spot_spx": 1573.09,
        "strike_min": min(x["K"] for x in records),
        "strike_max": max(x["K"] for x in records),
        "iv_min_pct": round(min(x["sigma"] for x in records) * 100.0, 2),
        "iv_max_pct": round(max(x["sigma"] for x in records) * 100.0, 2),
        "q_implied_pct": round(records[0]["q"] * 100.0, 4),
        "max_pde_comp_residual": max(x["comp_residual"] for x in records),
        "by_maturity": by_maturity,
        "put_curves": {
            f"{t_yr:.2f}": [
                {"K": x["K"], "ee_usd": x["ee_crr"], "am_usd": x["am_crr"], "eu_usd": x["eu_crr"]}
                for x in records
                if x["T"] == t_yr and x["option_type"] == 0
            ]
            for t_yr in (0.25, 0.50, 1.00, 2.00)
        },
    }


def main():
    cpu_brand = run_cmd_stdout(["sysctl", "-n", "machdep.cpu.brand_string"])
    os_ver = run_cmd_stdout(["sw_vers", "-productVersion"])
    clang_ver = run_cmd_stdout(["clang", "--version"]).splitlines()[0]

    print(f"Benchmarking on {cpu_brand} (macOS {os_ver})...")
    bin_meta = measure_binary_meta()
    ulp_stats = measure_ulp_stats()

    workloads = [
        ("ls2001_crr", DATA_DIR / "ls2001_crr.bin", 9, "LS2001 20-Contract CRR Binomial (N=1,000)"),
        ("ls2001_trinomial", DATA_DIR / "ls2001_trinomial.bin", 9, "LS2001 20-Contract Trinomial (N=500)"),
        ("ls2001_pde", DATA_DIR / "ls2001_pde.bin", 7, "LS2001 20-Contract Crank-Nicolson PSOR (M=400, N=200)"),
        ("surface200_crr", DATA_DIR / "surface200_crr.bin", 7, "200-Contract SPX Counterfactual CRR (N=1,000)"),
        ("surface200_trinomial", DATA_DIR / "surface200_trinomial.bin", 7, "200-Contract SPX Counterfactual Trinomial (N=500)"),
        ("surface200_pde", DATA_DIR / "surface200_pde.bin", 5, "200-Contract SPX Counterfactual CN-PSOR (M=400, N=200)"),
    ]

    bench_results = {}
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for key, inp, reps, label in workloads:
            print(f"  Running {label}...")
            nat = bench_native_interleaved(inp, reps, td)
            py = bench_python_oracle(inp, reps=2)
            arm_ms = nat["arm64_neon"]["median_ms"]
            bench_results[key] = {
                "label": label,
                "native": nat,
                "python_oracle": py,
                "speedup_vs_scalar_c": round(nat["c_scalar"]["median_ms"] / arm_ms, 2),
                "speedup_vs_neon_c": round(nat["c_neon"]["median_ms"] / arm_ms, 2),
                "speedup_vs_python": round(py["median_ms"] / arm_ms, 1),
            }
            print(
                f"    ARM64={arm_ms:.3f} ms | NEON-C={nat['c_neon']['median_ms']:.3f} ms ({bench_results[key]['speedup_vs_neon_c']:.2f}x) | "
                f"Scalar-C={nat['c_scalar']['median_ms']:.3f} ms ({bench_results[key]['speedup_vs_scalar_c']:.2f}x) | "
                f"Python={py['median_ms']:.1f} ms ({bench_results[key]['speedup_vs_python']:.1f}x)"
            )

        ls_table = collect_ls2001_table(td)
        convergence = collect_convergence(td)
        surface_summary = collect_spx_surface_summary(td)

    payload = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu": cpu_brand,
            "arch": "arm64",
            "macos_version": os_ver,
            "compiler": clang_ver,
            "c_scalar_flags": "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror",
            "c_neon_flags": "-O3 -mcpu=native -Wall -Wextra -Werror",
        },
        "binaries": bin_meta,
        "ulp_audit": ulp_stats,
        "benchmarks": bench_results,
        "ls2001_table1": ls_table,
        "cn_psor_convergence": convergence,
        "spx_surface_summary": surface_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote verified benchmark receipts to {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
