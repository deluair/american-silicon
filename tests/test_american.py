#!/usr/bin/env python3
"""
Comprehensive hardened verification suite for american-silicon.

Checks:
  1. Binary audit (size <= 65,536 B, nm -u empty rc=0, otool -L empty, codesign -vvv,
     full otool -tvj disassembly audit for zero reg-31/SP/XZR/WZR/x18 misuse & genuine NEON .2d).
  2. Direct exp/log ULP measurement on shipped dist/american_arm64 (Mode 3) against 60-digit Decimal,
     explicitly including subnormal exp outputs (x in [-744, -708.5]) and subnormal log inputs.
  3. Class A exact parity (< 1e-12 on LS2001) on CRR Binomial (N=3, N=1000, N=4000) and Trinomial (N=3, N=500).
  4. Class B exact parity (< 2e-11 prices, < 1e-9 finite-difference Greeks), complementarity residual (< 1e-9 on LS2001),
     monotonic smooth-pasting free boundary S*(t), single-contract + 2-contract paired Mode 2 parity, matched 50/yr
     Bermudan LS2001 decomposition, and second-order grid-refinement convergence on Crank-Nicolson PSOR PDE.
  5. 200-contract hypothetical SPX/Fed H.15 counterfactual surface sweep: parity vs NEON-C,
     Scalar-C, AND independent Python oracle, complementarity residual (< 5e-9 absolute / < 1e-11 * S0),
     and strict vertical-spread strike monotonicity (zero arbitrage violations across all 4 maturities).
  6. Deterministic exit-code & fail-closed hardening across ALL THREE binaries:
     - NaN, +-Inf inputs (EXIT_NONFINITE=5)
     - Post-compute 0x7FF output finiteness guards: sigma=1e-20, Mode 3 exp(710) (EXIT_NONFINITE=5 / EXIT_DOMAIN=6)
     - CRR & Trinomial probability domain guards (S=100, K=105, r=0.10, q=0, sigma=0.01, T=1, N=50 & N=4) (EXIT_DOMAIN=6)
     - n_steps = 2 rejection across Modes 0, 1, 2 (EXIT_DOMAIN=6)
     - PDE M-matrix / cell-Peclet rejection (EXIT_DOMAIN=6)
     - PSOR non-convergence rejection (max_psor_iter=1 -> EXIT_CONVERGENCE=9)
     - fd-based (st_dev, st_ino) aliasing via same-path/symlink/hardlink with intact input SHA-256 (EXIT_ALIAS=7)
     - Fail-closed exact-15-file manifest verification (rejects truncated/extra/missing-metadata manifests).
"""

from __future__ import annotations

import csv
import decimal
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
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

EXIT_OK = 0
EXIT_ARGS = 2
EXIT_OPEN_IN = 3
EXIT_HEADER = 4
EXIT_NONFINITE = 5
EXIT_DOMAIN = 6
EXIT_ALIAS = 7
EXIT_OUTPUT = 8
EXIT_CONVERGENCE = 9


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_workload(
    mode: int,
    n_steps: int,
    m_space: int,
    max_psor: int,
    contracts: list[tuple[float, float, float, float, float, float, int, float]],
    magic: int = MAGIC_IN,
    version: int = 1,
    flags: int = 0,
    n_contracts_override: int | None = None,
) -> bytes:
    n_c = len(contracts) if n_contracts_override is None else n_contracts_override
    buf = bytearray()
    buf += struct.pack("<IIIIIIII", magic, version, mode, n_c, n_steps, m_space, max_psor, flags)
    for rec in contracts:
        buf += struct.pack("<ddddddQd", *rec)
    return bytes(buf)


def ulp_distance(a: float, b: float) -> int:
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1 << 60
    if a == b:
        return 0
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if (ia < 0) != (ib < 0):
        ma = ia & 0x7FFFFFFFFFFFFFFF
        mb = ib & 0x7FFFFFFFFFFFFFFF
        return ma + mb
    return abs(ia - ib)


def _finite_max_diff(current: float, a: float, b: float, label: str = "") -> float:
    assert math.isfinite(a) and math.isfinite(b), f"Non-finite value in parity comparison ({label}): a={a}, b={b}"
    diff = abs(a - b)
    assert math.isfinite(diff), f"Non-finite diff ({label}): {diff}"
    return max(current, diff)


def _run_bin(
    binary: Path,
    inp: Path,
    out: Path,
    expected_mode: int,
    expected_count: int,
) -> tuple[dict, list[dict]]:
    r = subprocess.run([str(binary), str(inp), str(out)], check=False)
    assert r.returncode == 0, f"{binary.name} failed with rc={r.returncode} on {inp.name}"
    hdr, outs = read_output_bin(out, expected_mode=expected_mode, expected_count=expected_count)
    ticks, freq, ns = hdr["elapsed_ticks"], hdr["cntfrq_el0"], hdr["elapsed_ns"]
    assert freq > 0 and ticks > 0, f"Bad timer header: {hdr}"
    expected_ns = (ticks // freq) * 1_000_000_000 + ((ticks % freq) * 1_000_000_000) // freq
    assert ns == expected_ns, f"ns formula mismatch: {ns} != {expected_ns}"
    for idx, o in enumerate(outs):
        for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta", "comp_residual", "psor_iters_avg"):
            assert math.isfinite(o[k]), f"{binary.name} non-finite {k} on record {idx}: {o[k]}"
        assert len(o["boundary"]) == 16
        assert all(math.isfinite(x) for x in o["boundary"]), f"{binary.name} non-finite boundary on record {idx}"
    return hdr, outs


def test_binary_audit():
    print("[1/7] Auditing dist/american_arm64 binary structure & disassembly...")
    assert BIN_ARM64.is_file(), f"Missing binary: {BIN_ARM64}"
    size = BIN_ARM64.stat().st_size
    assert size <= 65536, f"Binary too large: {size} > 65536"

    nm = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0, f"nm -u failed with rc={nm.returncode}: {nm.stderr}"
    assert nm.stdout.strip() == "", f"Unexpected undefined symbols: {nm.stdout}"

    otool_l = subprocess.run(["otool", "-L", str(BIN_ARM64)], capture_output=True, text=True, check=True)
    dylib_lines = [ln.strip() for ln in otool_l.stdout.splitlines()[1:] if ln.strip()]
    assert len(dylib_lines) == 0, f"Unexpected dynamic library imports: {dylib_lines}"

    cs = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert cs.returncode == 0, f"codesign -vvv failed: {cs.stderr}"

    dis = subprocess.run(["otool", "-tvj", str(BIN_ARM64)], capture_output=True, text=True, check=True).stdout
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\s", ln)]
    assert len(insns) > 500, f"Suspiciously small disassembly: {len(insns)}"

    neon_2d_count = 0
    neon_mnemonics: dict[str, int] = {}
    for ln in insns:
        parts = ln.split("\t")
        assert len(parts) >= 3, f"Malformed otool line: {ln}"
        mnemonic = parts[2].strip()
        operands = parts[3].strip() if len(parts) > 3 else ""
        full = f"{mnemonic} {operands}"

        assert "unknown" not in full.lower() and not mnemonic.startswith("."), f"Invalid instruction: {ln}"
        assert not re.search(r"\b[xw]18\b", operands), f"Forbidden Apple x18 register used: {ln}"

        if re.search(r"\bsp\b", operands):
            allowed_sp = (
                mnemonic in ("ldr", "str", "stp", "ldp", "ldur", "stur")
                or (mnemonic in ("add", "sub") and operands.startswith(("sp, sp, #", "x1, sp, #")))
                or (mnemonic == "mov" and operands == "x1, sp")
            )
            assert allowed_sp, f"Suspicious SP usage in ALU/non-stack op: {ln}"
        if re.search(r"\b[xw]zr\b", operands):
            assert "[" not in operands or not re.search(r"\[\s*[xw]zr", operands), f"XZR as base pointer: {ln}"

        if ".2d" in full:
            neon_2d_count += 1
            base_op = mnemonic.split(".")[0]
            neon_mnemonics[base_op] = neon_mnemonics.get(base_op, 0) + 1

    assert neon_2d_count >= 80, f"Expected >= 80 genuine NEON .2d opcodes, got {neon_2d_count}"
    for req_op in ("fmul", "fmla", "fmls", "fmax", "fmin", "fsub", "fabs", "dup"):
        assert req_op in neon_mnemonics, f"Missing expected NEON .2d op '{req_op}': {neon_mnemonics}"

    print(
        f"  PASS: size={size:,} B (<= 65,536 B), insns={len(insns)}, "
        f"NEON .2d ops={neon_2d_count} ({neon_mnemonics}), nm -u empty, otool -L empty, codesign OK"
    )


def test_ulp_accuracy():
    print("[2/7] Measuring direct exp/log ULP error (incl. subnormal exp x in [-744, -708.5])...")
    decimal.getcontext().prec = 60

    rng = np.random.default_rng(20261224)
    exp_subnormal = np.concatenate(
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
            exp_subnormal,
        ]
    )
    log_xs = np.concatenate(
        [
            np.array([1.0, 0.5, 2.0, math.sqrt(2.0), 1.0 / math.sqrt(2.0), math.e, 1e-100, 1e100, 1e-308, 1e-315]),
            np.linspace(0.05, 5.0, 300),
            np.exp(rng.uniform(-200.0, 200.0, 300)),
            rng.uniform(0.5, 2.0, 390),
            np.exp(rng.uniform(-740.0, -709.0, 200)),  # subnormal positive inputs to log_f64
        ]
    )
    assert len(exp_xs) == 1200 and len(log_xs) == 1200

    contracts = [(float(ex), float(lx), 0.0, 0.0, 0.2, 1.0, 0, 1.25) for ex, lx in zip(exp_xs, log_xs, strict=True)]
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "ulp_in.bin"
        out = Path(td) / "ulp_out.bin"
        inp.write_bytes(pack_workload(3, 10, 10, 10, contracts))
        _, outs = _run_bin(BIN_ARM64, inp, out, expected_mode=3, expected_count=len(contracts))

    exp_ulps = []
    exp_sub_ulps = []
    log_ulps = []
    for idx, (ex, lx, o) in enumerate(zip(exp_xs, log_xs, outs, strict=True)):
        ref_exp = float(decimal.Decimal.from_float(float(ex)).exp())
        ref_log = float(decimal.Decimal.from_float(float(lx)).ln())
        ue = ulp_distance(o["am_price"], ref_exp)
        ul = ulp_distance(o["eu_price"], ref_log)
        exp_ulps.append(ue)
        log_ulps.append(ul)
        if idx >= 1000:
            exp_sub_ulps.append(ue)
            assert 0.0 < o["am_price"] < 2.2250738585072014e-308, f"Expected subnormal exp({ex}), got {o['am_price']}"

    max_exp_ulp = max(exp_ulps)
    max_sub_ulp = max(exp_sub_ulps)
    max_log_ulp = max(log_ulps)
    assert max_exp_ulp <= 3, f"exp ULP too large: {max_exp_ulp}"
    assert max_sub_ulp <= 3, f"subnormal exp ULP too large: {max_sub_ulp}"
    assert max_log_ulp <= 3, f"log ULP too large: {max_log_ulp}"
    print(
        f"  PASS: 1,200-point direct binary ULP audit | "
        f"exp max={max_exp_ulp} ULP (subnormal 200 pts max={max_sub_ulp} ULP) | "
        f"log max={max_log_ulp} ULP"
    )


def test_class_a_lattices():
    print("[3/7] Verifying Class A CRR Binomial (N=3, N=1000, N=4000) & Trinomial (N=3, N=500) parity (< 1e-12)...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. N=3 boundary-case Greek parity (minimum allowed n_steps)
        n3_contracts = [(90.0, 100.0, 0.03, 0.0, 0.20, 1.0, 0, 1.25)]
        for mode, fn in ((0, oracle_crr), (1, oracle_trinomial)):
            inp3 = td_p / f"n3_m{mode}.bin"
            inp3.write_bytes(pack_workload(mode, 3, 40, 200, n3_contracts))
            ref3 = fn(90.0, 100.0, 0.03, 0.0, 0.20, 1.0, 0, 3)
            for b in (BIN_ARM64, BIN_C_SIMD, BIN_C_SCALAR):
                _, outs3 = _run_bin(b, inp3, td_p / f"out3_m{mode}_{b.name}.bin", expected_mode=mode, expected_count=1)
                for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                    err = _finite_max_diff(0.0, outs3[0][k], ref3[k], f"N=3 mode={mode} {b.name} {k}")
                    assert err < 1e-12, f"N=3 mismatch on {b.name} mode={mode} {k}: {err}"

        # 2. CRR N=1000 on all 20 LS2001 contracts
        hdr_in, recs = read_input_bin(DATA_DIR / "ls2001_crr.bin")
        assert len(recs) == 20 and hdr_in["mode"] == 0
        _, a_outs = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_crr.bin", td_p / "a_crr.bin", 0, 20)
        _, s_outs = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_crr.bin", td_p / "s_crr.bin", 0, 20)
        _, c_outs = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_crr.bin", td_p / "c_crr.bin", 0, 20)

        max_err_oracle = 0.0
        max_err_c = 0.0
        for rec, ao, so, co in zip(recs, a_outs, s_outs, c_outs, strict=True):
            ref = oracle_crr(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_in["n_steps"])
            for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                max_err_oracle = _finite_max_diff(max_err_oracle, ao[k], ref[k], f"crr_oracle_{k}")
                max_err_c = _finite_max_diff(max_err_c, ao[k], so[k], f"crr_simd_{k}")
                max_err_c = _finite_max_diff(max_err_c, ao[k], co[k], f"crr_scal_{k}")
            bs = black_scholes_european(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"])
            assert abs(ao["eu_price"] - bs) < 3e-3, f"CRR European vs BS drift: {ao['eu_price']} vs {bs}"
        assert max_err_oracle < 1e-12, f"CRR vs oracle error {max_err_oracle}"
        assert max_err_c < 1e-12, f"CRR vs C baselines error {max_err_c}"

        # 3. High-step CRR N=4000 test (Put + Call with q>0)
        high_contracts = [
            (36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25),
            (1573.09, 1575.0, 0.046847, 0.021163, 0.195, 1.0, 1, 1.25),
        ]
        inp_4k = td_p / "crr_4000.bin"
        inp_4k.write_bytes(pack_workload(0, 4000, 400, 200, high_contracts))
        _, a4k = _run_bin(BIN_ARM64, inp_4k, td_p / "a4k.bin", 0, 2)
        max_4k_price_err = 0.0
        max_4k_greek_err = 0.0
        for rec, ao in zip(high_contracts, a4k, strict=True):
            ref = oracle_crr(rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], 4000)
            for k in ("am_price", "eu_price", "ee_premium"):
                max_4k_price_err = _finite_max_diff(max_4k_price_err, ao[k], ref[k], f"4k_{k}")
            for k in ("delta", "gamma", "theta"):
                max_4k_greek_err = _finite_max_diff(max_4k_greek_err, ao[k], ref[k], f"4k_{k}")
        assert max_4k_price_err < 1e-12, f"CRR N=4000 price parity error {max_4k_price_err}"
        assert max_4k_greek_err < 1e-9, f"CRR N=4000 greek parity error {max_4k_greek_err}"

        # 4. Trinomial N=500 on all 20 LS2001 contracts
        hdr_t, recs_t = read_input_bin(DATA_DIR / "ls2001_trinomial.bin")
        assert len(recs_t) == 20 and hdr_t["mode"] == 1
        _, a_tri = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_trinomial.bin", td_p / "a_tri.bin", 1, 20)
        _, s_tri = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_trinomial.bin", td_p / "s_tri.bin", 1, 20)
        _, c_tri = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_trinomial.bin", td_p / "c_tri.bin", 1, 20)
        max_tri_err = 0.0
        max_tri_c = 0.0
        for rec, ao, so, co in zip(recs_t, a_tri, s_tri, c_tri, strict=True):
            ref = oracle_trinomial(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_t["n_steps"])
            for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                max_tri_err = _finite_max_diff(max_tri_err, ao[k], ref[k], f"tri_oracle_{k}")
                max_tri_c = _finite_max_diff(max_tri_c, ao[k], so[k], f"tri_simd_{k}")
                max_tri_c = _finite_max_diff(max_tri_c, ao[k], co[k], f"tri_scal_{k}")
        assert max_tri_err < 1e-12, f"Trinomial vs oracle error {max_tri_err}"
        assert max_tri_c < 1e-12, f"Trinomial vs C baselines error {max_tri_c}"

    print(
        f"  PASS: N=3 exact | CRR N=1000 max_err={max_err_oracle:.2e} (vs C {max_err_c:.2e}) | "
        f"CRR N=4000 price_err={max_4k_price_err:.2e} | Trinomial N=500 max_err={max_tri_err:.2e}"
    )


def test_class_b_cn_psor_and_ls2001():
    print("[4/7] Verifying Class B CN-PSOR (paired & odd-tail), complementarity (<1e-9), S*(t), Bermudan 50/yr & convergence...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        hdr_p, recs_p = read_input_bin(DATA_DIR / "ls2001_pde.bin")
        assert len(recs_p) == 20 and hdr_p["mode"] == 2
        _, a_pde = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_pde.bin", td_p / "a_pde.bin", 2, 20)
        _, s_pde = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_pde.bin", td_p / "s_pde.bin", 2, 20)
        _, c_pde = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_pde.bin", td_p / "c_pde.bin", 2, 20)

        # Also test odd-count batch (n_contracts=3 -> 1 pair + 1 single tail!) to exercise BOTH paths!
        recs_3 = [
            (r["S0"], r["K"], r["r"], r["q"], r["sigma"], r["T"], r["option_type"], r["omega"])
            for r in recs_p[:3]
        ]
        inp_3 = td_p / "pde_3.bin"
        inp_3.write_bytes(pack_workload(2, hdr_p["n_steps"], hdr_p["m_space"], hdr_p["max_psor_iter"], recs_3))
        _, a_pde3 = _run_bin(BIN_ARM64, inp_3, td_p / "a_pde3.bin", 2, 3)
        for idx in range(3):
            for k in ("am_price", "eu_price", "ee_premium"):
                err = _finite_max_diff(0.0, a_pde3[idx][k], s_pde[idx][k], f"pde3_{idx}_{k}")
                assert err < 2e-11, f"Odd-batch Mode 2 price mismatch on idx={idx} {k}: {err}"
            for k in ("delta", "gamma", "theta"):
                err = _finite_max_diff(0.0, a_pde3[idx][k], s_pde[idx][k], f"pde3_{idx}_{k}")
                assert err < 1e-9, f"Odd-batch Mode 2 greek mismatch on idx={idx} {k}: {err}"

        with open(DATA_DIR / "ls2001_table1.csv", "r") as f:
            ls_rows = list(csv.DictReader(f))
        assert len(ls_rows) == 20

        max_pde_oracle_price = 0.0
        max_pde_oracle_greek = 0.0
        max_pde_c_price = 0.0
        max_pde_c_greek = 0.0
        max_comp = 0.0
        max_berm_disc_err = 0.0

        for idx, (rec, ao, so, co, ls_row) in enumerate(zip(recs_p, a_pde, s_pde, c_pde, ls_rows, strict=True)):
            if idx % 4 == 0:
                ref = oracle_cn_psor(
                    rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"],
                    rec["option_type"], hdr_p["n_steps"], hdr_p["m_space"], hdr_p["max_psor_iter"], rec["omega"]
                )
                for k in ("am_price", "eu_price", "ee_premium"):
                    max_pde_oracle_price = _finite_max_diff(max_pde_oracle_price, ao[k], ref[k], f"pde_oracle_{idx}_{k}")
                for k in ("delta", "gamma", "theta"):
                    max_pde_oracle_greek = _finite_max_diff(max_pde_oracle_greek, ao[k], ref[k], f"pde_oracle_{idx}_{k}")
                for b1, b2 in zip(ao["boundary"], ref["boundary"], strict=True):
                    err_b = _finite_max_diff(0.0, b1, b2, f"pde_bnd_{idx}")
                    assert err_b < 1e-7, f"Boundary mismatch: {b1} vs {b2} ({err_b})"

            for k in ("am_price", "eu_price", "ee_premium"):
                max_pde_c_price = _finite_max_diff(max_pde_c_price, ao[k], so[k], f"pde_simd_{idx}_{k}")
                max_pde_c_price = _finite_max_diff(max_pde_c_price, ao[k], co[k], f"pde_scal_{idx}_{k}")
            for k in ("delta", "gamma", "theta"):
                max_pde_c_greek = _finite_max_diff(max_pde_c_greek, ao[k], so[k], f"pde_simd_{idx}_{k}")
                max_pde_c_greek = _finite_max_diff(max_pde_c_greek, ao[k], co[k], f"pde_scal_{idx}_{k}")

            assert math.isfinite(ao["comp_residual"])
            max_comp = max(max_comp, ao["comp_residual"])
            assert ao["comp_residual"] < 1e-9, f"Contract {idx} comp_residual={ao['comp_residual']}"
            assert ao["ee_premium"] > 0.0, f"LS2001 Put {idx} should have positive early-exercise premium"

            # Monotonic smooth-pasting free boundary S*(t) toward K
            bnd = ao["boundary"]
            assert bnd[0] > 0.0 and bnd[-1] <= rec["K"] + 1e-6, f"Bad S*(t) bounds on {idx}: {bnd}"
            for k in range(15):
                assert bnd[k] <= bnd[k + 1] + 1e-9, f"Non-monotonic S*(t) on contract {idx}: {bnd}"

            # Matched 50-exercise-date/year Bermudan CN check isolates exercise-frequency effect from discretization
            berm50 = oracle_cn_bermudan_50(
                rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], 0, hdr_p["n_steps"], hdr_p["m_space"]
            )
            # Continuous American on the same grid MUST strictly dominate 50/yr Bermudan!
            assert ao["am_price"] > berm50, f"Continuous <= Bermudan50 on {idx}: {ao['am_price']} <= {berm50}"
            ls_ref = float(ls_row["ls2001_fd_50ex_yr"])
            max_berm_disc_err = max(max_berm_disc_err, abs(berm50 - ls_ref))
            # Tight exact bound matching docstring: continuous CN-PSOR (400x200) sits within [-0.002, +0.010] of LS2001 FD 50/yr
            gap = ao["am_price"] - ls_ref
            assert -0.002 <= gap <= 0.010, f"LS2001 contract {idx} gap {gap:.4f} outside [-0.002, +0.010]"

        assert max_pde_oracle_price < 2e-11, f"CN-PSOR vs oracle price error {max_pde_oracle_price}"
        assert max_pde_oracle_greek < 1e-9, f"CN-PSOR vs oracle greek error {max_pde_oracle_greek}"
        assert max_pde_c_price < 2e-11, f"CN-PSOR vs C price error {max_pde_c_price}"
        assert max_pde_c_greek < 1e-9, f"CN-PSOR vs C greek error {max_pde_c_greek}"
        assert max_berm_disc_err < 0.007, f"Matched 50/yr Bermudan CN vs LS2001 FD discretization drift too large: {max_berm_disc_err}"

        # Grid-refinement convergence check on S0=36, K=40, r=0.06, q=0, sigma=0.20, T=1
        grids = [(100, 50), (200, 100), (400, 200), (800, 400)]
        prices = []
        for M, N in grids:
            inp_g = td_p / f"conv_{M}_{N}.bin"
            inp_g.write_bytes(pack_workload(2, N, M, 500, [(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25)]))
            _, outs_g = _run_bin(BIN_ARM64, inp_g, td_p / f"conv_{M}_{N}_out.bin", 2, 1)
            assert outs_g[0]["comp_residual"] < 1e-9
            prices.append(outs_g[0]["am_price"])
        ref_fine = oracle_crr(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 10000)["am_price"]
        errs = [abs(p - ref_fine) for p in prices]
        assert errs[0] > errs[1] > errs[2] > errs[3], f"Grid refinement not monotonically convergent: {errs}"
        assert errs[3] < 3e-4, f"Finest CN-PSOR grid error too large: {errs[3]}"

    print(
        f"  PASS: CN-PSOR price_err={max_pde_oracle_price:.2e} (vs C {max_pde_c_price:.2e}), "
        f"greek_err={max_pde_c_greek:.2e} | max comp_residual={max_comp:.2e} (<1e-9) | "
        f"max |Berm50 - LS2001_FD|={max_berm_disc_err:.4f} | grid errs={[round(e, 5) for e in errs]}"
    )


def test_surface_200_sweep():
    print("[5/7] Verifying 200-contract counterfactual SPX/Fed H.15 surface vs C, Python oracle & strike monotonicity...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, mode, price_rel_tol in (
            ("surface200_crr", 0, 2e-12),
            ("surface200_trinomial", 1, 5e-12),
            ("surface200_pde", 2, 1e-10),
        ):
            inp = DATA_DIR / f"{name}.bin"
            hdr_in, recs = read_input_bin(inp)
            assert len(recs) == 200 and hdr_in["mode"] == mode
            _, a_out = _run_bin(BIN_ARM64, inp, td_p / f"a_{name}.bin", mode, 200)
            _, s_out = _run_bin(BIN_C_SIMD, inp, td_p / f"s_{name}.bin", mode, 200)
            _, c_out = _run_bin(BIN_C_SCALAR, inp, td_p / f"c_{name}.bin", mode, 200)

            max_price_abs = 0.0
            max_price_rel = 0.0
            max_greek_abs = 0.0
            max_res = 0.0
            max_oracle_rel = 0.0

            for idx, (rec, ao, so, co) in enumerate(zip(recs, a_out, s_out, c_out, strict=True)):
                assert ao["am_price"] >= ao["eu_price"] - 1e-10
                assert ao["am_price"] >= 0.0
                for k in ("am_price", "eu_price", "ee_premium"):
                    d_s = _finite_max_diff(0.0, ao[k], so[k], f"{name}_{idx}_simd_{k}")
                    d_c = _finite_max_diff(0.0, ao[k], co[k], f"{name}_{idx}_scal_{k}")
                    d = max(d_s, d_c)
                    max_price_abs = max(max_price_abs, d)
                    max_price_rel = max(max_price_rel, d / max(1.0, abs(so[k])))
                for k in ("delta", "gamma", "theta"):
                    max_greek_abs = _finite_max_diff(max_greek_abs, ao[k], so[k], f"{name}_{idx}_greek_{k}")
                    max_greek_abs = _finite_max_diff(max_greek_abs, ao[k], co[k], f"{name}_{idx}_greekc_{k}")
                max_res = max(max_res, ao["comp_residual"])

                # Cross-check against independent Python oracle (spot-check every 10th for CRR/Tri, every 25th for PDE)
                if (mode in (0, 1) and idx % 10 == 0) or (mode == 2 and idx % 25 == 0):
                    if mode == 0:
                        ref = oracle_crr(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_in["n_steps"])
                    elif mode == 1:
                        ref = oracle_trinomial(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_in["n_steps"])
                    else:
                        ref = oracle_cn_psor(
                            rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"],
                            rec["option_type"], hdr_in["n_steps"], hdr_in["m_space"], hdr_in["max_psor_iter"], rec["omega"]
                        )
                    d_o = _finite_max_diff(0.0, ao["am_price"], ref["am_price"], f"{name}_oracle_{idx}")
                    max_oracle_rel = max(max_oracle_rel, d_o / max(1.0, abs(ref["am_price"])))

            assert max_price_rel < price_rel_tol, f"{name}: ARM64 vs C rel price diff {max_price_rel} >= {price_rel_tol}"
            assert max_oracle_rel < price_rel_tol, f"{name}: ARM64 vs Python oracle rel diff {max_oracle_rel} >= {price_rel_tol}"
            assert max_greek_abs < 1e-8, f"{name}: ARM64 vs C greek diff {max_greek_abs}"
            if mode == 2:
                assert max_res < 5e-9, f"{name}: comp_residual {max_res} >= 5e-9"

            # Verify strict vertical-spread strike monotonicity across all 4 maturities (Calls decreasing, Puts increasing)
            for t_yr in (0.25, 0.50, 1.00, 2.00):
                puts = sorted([(r["K"], o["eu_price"], o["am_price"]) for r, o in zip(recs, a_out, strict=True) if r["T"] == t_yr and r["option_type"] == 0])
                calls = sorted([(r["K"], o["eu_price"], o["am_price"]) for r, o in zip(recs, a_out, strict=True) if r["T"] == t_yr and r["option_type"] == 1])
                assert len(puts) == 25 and len(calls) == 25
                for i in range(24):
                    assert puts[i][1] < puts[i + 1][1], f"{name} T={t_yr} Eur put monotonicity violation at K={puts[i][0]}->{puts[i+1][0]}"
                    assert puts[i][2] < puts[i + 1][2], f"{name} T={t_yr} Am put monotonicity violation at K={puts[i][0]}->{puts[i+1][0]}"
                    assert calls[i][1] > calls[i + 1][1], f"{name} T={t_yr} Eur call monotonicity violation at K={calls[i][0]}->{calls[i+1][0]}"
                    assert calls[i][2] > calls[i + 1][2], f"{name} T={t_yr} Am call monotonicity violation at K={calls[i][0]}->{calls[i+1][0]}"

            print(
                f"  PASS: {name} (200 contracts) | max_rel_vs_C={max_price_rel:.2e} | "
                f"max_rel_vs_oracle={max_oracle_rel:.2e} | max_comp_res={max_res:.2e} | 0 strike-monotonicity violations"
            )


def test_hardening_exit_codes():
    print("[6/7] Running deterministic exit-code, domain, finiteness, convergence & aliasing hardening across all 3 binaries...")
    valid_rec = (36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        good_in = td_p / "good.bin"
        good_bytes = pack_workload(0, 100, 100, 100, [valid_rec])
        good_in.write_bytes(good_bytes)
        good_sha = sha256_bytes(good_bytes)

        sym_in = td_p / "sym_good.bin"
        os.symlink(good_in, sym_in)
        hard_in = td_p / "hard_good.bin"
        os.link(good_in, hard_in)

        bad_header_cases = {
            "empty": b"",
            "trunc_hdr": b"ARAM" + b"\x00" * 10,
            "bad_magic": pack_workload(0, 100, 100, 100, [valid_rec], magic=0xDEADBEEF),
            "bad_ver": pack_workload(0, 100, 100, 100, [valid_rec], version=2),
            "zero_n": pack_workload(0, 100, 100, 100, [], n_contracts_override=0),
            "overflow_n": pack_workload(0, 100, 100, 100, [valid_rec], n_contracts_override=65537),
            "trunc_payload": good_bytes[:-8],
            "extra_payload": good_bytes + b"\x00" * 8,
            "nonzero_flags": pack_workload(0, 100, 100, 100, [valid_rec], flags=1),
        }

        nonfinite_cases = {}
        for bad_name, bad_val in (("nan", float("nan")), ("pos_inf", float("inf")), ("neg_inf", float("-inf"))):
            for field_idx, field_name in ((0, "S0"), (1, "K"), (2, "r"), (3, "q"), (4, "sigma"), (5, "T"), (7, "omega")):
                rec = list(valid_rec)
                rec[field_idx] = bad_val
                nonfinite_cases[f"{bad_name}_{field_name}"] = pack_workload(0, 100, 100, 100, [tuple(rec)])

        # Post-compute 0x7FF output finiteness guards!
        nonfinite_cases["ulp_exp_710_overflow"] = pack_workload(3, 10, 10, 10, [(710.0, 1.0, 0.0, 0.0, 0.2, 1.0, 0, 1.25)])
        nonfinite_cases["crr_sigma_1e-20_r0"] = pack_workload(0, 10, 40, 100, [(100.0, 100.0, 0.0, 0.0, 1e-20, 1.0, 0, 1.25)])
        nonfinite_cases["crr_sigma_1e-20_r6"] = pack_workload(0, 10, 40, 100, [(100.0, 100.0, 0.06, 0.0, 1e-20, 1.0, 0, 1.25)])
        nonfinite_cases["tri_sigma_1e-20_r0"] = pack_workload(1, 10, 40, 100, [(100.0, 100.0, 0.0, 0.0, 1e-20, 1.0, 0, 1.25)])

        domain_cases = {
            "S0_zero": pack_workload(0, 100, 100, 100, [(0.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "S0_neg": pack_workload(0, 100, 100, 100, [(-5.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "K_zero": pack_workload(0, 100, 100, 100, [(36.0, 0.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "sig_zero": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.0, 1.0, 0, 1.25)]),
            "T_neg": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, -1.0, 0, 1.25)]),
            "opt_bad": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 2, 1.25)]),
            "steps_1": pack_workload(0, 1, 100, 100, [valid_rec]),
            "steps_2_crr": pack_workload(0, 2, 100, 100, [(90.0, 100.0, 0.03, 0.0, 0.20, 1.0, 0, 1.25)]),
            "steps_2_tri": pack_workload(1, 2, 100, 100, [(90.0, 100.0, 0.03, 0.0, 0.20, 1.0, 0, 1.25)]),
            "steps_2_pde": pack_workload(2, 2, 100, 100, [(90.0, 100.0, 0.03, 0.0, 0.20, 1.0, 0, 1.25)]),
            "steps_high": pack_workload(0, 20000, 100, 100, [valid_rec]),
            "mode_bad": pack_workload(4, 100, 100, 100, [valid_rec]),
            "pde_m_odd": pack_workload(2, 50, 101, 100, [valid_rec]),
            "pde_m_low": pack_workload(2, 50, 2, 100, [valid_rec]),
            "pde_omega_0": pack_workload(2, 50, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 0.0)]),
            "pde_omega_2": pack_workload(2, 50, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 2.0)]),
            "ulp_log_neg": pack_workload(3, 10, 10, 10, [(1.0, -1.0, 0.0, 0.0, 0.2, 1.0, 0, 1.25)]),
            # Explicit audit regression cases: CRR & Trinomial probability domain guards!
            "crr_p_gt1_opus": pack_workload(0, 50, 100, 100, [(100.0, 105.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            "crr_p_gt1_astra": pack_workload(0, 4, 100, 100, [(100.0, 100.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            "tri_pm_neg_astra": pack_workload(1, 4, 100, 100, [(100.0, 100.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            "tri_pm_neg_n49": pack_workload(1, 49, 100, 100, [(100.0, 105.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            # Explicit PDE cell-Peclet / M-matrix violation (single and paired!)
            "pde_peclet_single": pack_workload(2, 50, 100, 200, [(100.0, 105.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            "pde_peclet_pair": pack_workload(2, 50, 100, 200, [valid_rec, (100.0, 105.0, 0.10, 0.0, 0.01, 1.0, 0, 1.25)]),
            "pde_sigma_1e-20_r6": pack_workload(2, 50, 100, 200, [(100.0, 100.0, 0.06, 0.0, 1e-20, 1.0, 0, 1.25)]),
        }

        # PSOR non-convergence (single AND paired!) -> exact EXIT_CONVERGENCE (9)
        conv_cases = {
            "psor_iter1_single": pack_workload(2, 200, 400, 1, [valid_rec]),
            "psor_iter1_pair": pack_workload(2, 200, 400, 1, [valid_rec, (40.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25)]),
        }

        for binary in (BIN_ARM64, BIN_C_SIMD, BIN_C_SCALAR):
            out_ok = td_p / f"out_{binary.name}.bin"

            # EXIT_ARGS (2)
            assert subprocess.run([str(binary)], check=False).returncode == EXIT_ARGS
            assert subprocess.run([str(binary), str(good_in)], check=False).returncode == EXIT_ARGS
            assert subprocess.run([str(binary), str(good_in), str(out_ok), "extra"], check=False).returncode == EXIT_ARGS

            # EXIT_OPEN_IN (3)
            assert subprocess.run([str(binary), str(td_p / "missing.bin"), str(out_ok)], check=False).returncode == EXIT_OPEN_IN

            # EXIT_HEADER (4)
            for cname, payload in bad_header_cases.items():
                p = td_p / f"hdr_{cname}.bin"
                p.write_bytes(payload)
                rc = subprocess.run([str(binary), str(p), str(out_ok)], check=False).returncode
                assert rc == EXIT_HEADER, f"{binary.name} header case {cname}: expected {EXIT_HEADER}, got {rc}"

            # EXIT_NONFINITE (5)
            for cname, payload in nonfinite_cases.items():
                p = td_p / f"nf_{cname}.bin"
                p.write_bytes(payload)
                rc = subprocess.run([str(binary), str(p), str(out_ok)], check=False).returncode
                assert rc == EXIT_NONFINITE, f"{binary.name} nonfinite case {cname}: expected {EXIT_NONFINITE}, got {rc}"

            # EXIT_DOMAIN (6)
            for cname, payload in domain_cases.items():
                p = td_p / f"dom_{cname}.bin"
                p.write_bytes(payload)
                rc = subprocess.run([str(binary), str(p), str(out_ok)], check=False).returncode
                assert rc == EXIT_DOMAIN, f"{binary.name} domain case {cname}: expected {EXIT_DOMAIN}, got {rc}"

            # EXIT_CONVERGENCE (9)
            for cname, payload in conv_cases.items():
                p = td_p / f"conv_{cname}.bin"
                p.write_bytes(payload)
                rc = subprocess.run([str(binary), str(p), str(out_ok)], check=False).returncode
                assert rc == EXIT_CONVERGENCE, f"{binary.name} convergence case {cname}: expected {EXIT_CONVERGENCE}, got {rc}"

            # EXIT_ALIAS (7): same path, symlink, hardlink — verify input SHA-256 untouched!
            for alias_target in (good_in, sym_in, hard_in):
                rc = subprocess.run([str(binary), str(good_in), str(alias_target)], check=False).returncode
                assert rc == EXIT_ALIAS, f"{binary.name} alias {alias_target.name}: expected {EXIT_ALIAS}, got {rc}"
                assert sha256_bytes(good_in.read_bytes()) == good_sha, "Input file was clobbered by aliasing!"

            # EXIT_OUTPUT (8)
            rc = subprocess.run([str(binary), str(good_in), "/nonexistent_dir_xyz/out.bin"], check=False).returncode
            assert rc == EXIT_OUTPUT, f"{binary.name} bad output path: expected {EXIT_OUTPUT}, got {rc}"

    total_checks = 3 * (
        3 + 1 + len(bad_header_cases) + len(nonfinite_cases) + len(domain_cases) + len(conv_cases) + 3 + 1
    )
    print(f"  PASS: {total_checks} exact deterministic exit-code, domain, finiteness, convergence & aliasing checks passed across all 3 binaries")


def test_manifest_fail_closed():
    print("[7/7] Verifying fail-closed exact-15-file manifest verification & mutually-exclusive CLI flags...")
    fetch_py = ROOT / "scripts" / "fetch_data.py"
    real_manifest = json.loads((DATA_DIR / "manifest.json").read_text())

    # 1. Valid manifest passes with bare system python3 (no numpy/scipy needed!)
    r_ok = subprocess.run([sys.executable, str(fetch_py), "--verify"], capture_output=True, text=True, check=False)
    assert r_ok.returncode == 0, f"Valid manifest failed: {r_ok.stderr}"

    # 2. Mutually exclusive flags rejected cleanly
    r_mut = subprocess.run([sys.executable, str(fetch_py), "--verify", "--refresh"], capture_output=True, text=True, check=False)
    assert r_mut.returncode != 0, "Expected --verify --refresh to be rejected as mutually exclusive"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 3. Single-entry truncated manifest must FAIL
        m_one = dict(real_manifest)
        first_k = next(iter(real_manifest["files"]))
        m_one["files"] = {first_k: real_manifest["files"][first_k]}
        p_one = td_p / "m_one.json"
        p_one.write_text(json.dumps(m_one))
        assert subprocess.run([sys.executable, str(fetch_py), "--verify", "--manifest", str(p_one)], capture_output=True, check=False).returncode != 0

        # 4. Missing primary_sources metadata must FAIL
        m_nosrc = dict(real_manifest)
        m_nosrc.pop("primary_sources")
        p_nosrc = td_p / "m_nosrc.json"
        p_nosrc.write_text(json.dumps(m_nosrc))
        assert subprocess.run([sys.executable, str(fetch_py), "--verify", "--manifest", str(p_nosrc)], capture_output=True, check=False).returncode != 0

        # 5. Extra unexpected entry must FAIL
        m_extra = dict(real_manifest)
        m_extra["files"] = dict(real_manifest["files"])
        m_extra["files"]["data/extra_rogue.bin"] = {"sha256": "0" * 64, "bytes": 0}
        p_extra = td_p / "m_extra.json"
        p_extra.write_text(json.dumps(m_extra))
        assert subprocess.run([sys.executable, str(fetch_py), "--verify", "--manifest", str(p_extra)], capture_output=True, check=False).returncode != 0

    print("  PASS: fail-closed exact-15-file manifest & CLI flag checks passed")


def main():
    test_binary_audit()
    test_ulp_accuracy()
    test_class_a_lattices()
    test_class_b_cn_psor_and_ls2001()
    test_surface_200_sweep()
    test_hardening_exit_codes()
    test_manifest_fail_closed()
    print("ALL VERIFICATION GATES PASSED 100%.")


if __name__ == "__main__":
    main()
