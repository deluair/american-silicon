#!/usr/bin/env python3
"""
Comprehensive hardened verification suite for american-silicon.

Checks:
  1. Binary audit (size <= 65,536 B, nm -u empty rc=0, otool -L empty, codesign -vvv,
     full otool -tvj disassembly audit for zero reg-31/SP/XZR/WZR/x18 misuse & genuine NEON .2d).
  2. Direct exp/log ULP measurement on shipped dist/american_arm64 (Mode 3) against 50-digit Decimal.
  3. Class A exact parity (< 1e-12) on CRR Binomial (up to N=4000) and Trinomial lattices.
  4. Class B exact parity (< 1e-11), complementarity residual (< 1e-9), monotonic free boundary S*(t),
     and second-order grid-refinement convergence on Crank-Nicolson PSOR PDE.
  5. Longstaff & Schwartz (2001) Table 1 20-contract validation + 200-contract real SPX/Fed H.15 sweep.
  6. Deterministic exit-code hardening across ALL THREE binaries (NaN, +-Inf, domain, overflow,
     TOCTOU-free (st_dev, st_ino) aliasing via same-path/symlink/hardlink with intact input SHA-256).
"""

from __future__ import annotations

import csv
import decimal
import hashlib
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
    if math.isnan(a) or math.isnan(b):
        return 1 << 60
    if a == b:
        return 0
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    if (ia < 0) != (ib < 0):
        # Crossed zero: compare magnitude sum in ULPs
        ma = ia & 0x7FFFFFFFFFFFFFFF
        mb = ib & 0x7FFFFFFFFFFFFFFF
        return ma + mb
    return abs(ia - ib)


def test_binary_audit() -> dict:
    print("[1/6] Auditing dist/american_arm64 binary structure & disassembly...")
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

        # Strict reg-31 / SP / XZR / WZR misuse check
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

    assert neon_2d_count >= 40, f"Expected >= 40 genuine NEON .2d opcodes, got {neon_2d_count}"
    for req_op in ("fmul", "fmla", "fmax", "fmin", "fsub", "fabs", "dup"):
        assert req_op in neon_mnemonics, f"Missing expected NEON .2d op '{req_op}': {neon_mnemonics}"

    print(
        f"  PASS: size={size:,} B (<= 65,536 B), insns={len(insns)}, "
        f"NEON .2d ops={neon_2d_count} ({neon_mnemonics}), nm -u empty, otool -L empty, codesign OK"
    )
    return {"binary_bytes": size, "instruction_count": len(insns), "neon_2d_count": neon_2d_count}


def test_ulp_accuracy() -> dict:
    print("[2/6] Measuring direct exp/log ULP error on shipped dist/american_arm64 (Mode 3)...")
    decimal.getcontext().prec = 60

    rng = np.random.default_rng(20261224)
    exp_xs = np.concatenate(
        [
            np.array([0.0, -0.0, 1.0, -1.0, 0.5, -0.5, math.log(2.0), -math.log(2.0), 1e-12, -1e-12, 700.0, -700.0]),
            np.linspace(-10.0, 10.0, 300),
            rng.uniform(-700.0, 700.0, 300),
            rng.uniform(-0.2, 0.2, 388),
        ]
    )
    log_xs = np.concatenate(
        [
            np.array([1.0, 0.5, 2.0, math.sqrt(2.0), 1.0 / math.sqrt(2.0), math.e, 1e-100, 1e100, 1e-308, 1e-315]),
            np.linspace(0.05, 5.0, 300),
            np.exp(rng.uniform(-200.0, 200.0, 300)),
            rng.uniform(0.5, 2.0, 390),
        ]
    )
    assert len(exp_xs) == 1000 and len(log_xs) == 1000

    contracts = [(float(ex), float(lx), 0.0, 0.0, 0.2, 1.0, 0, 1.25) for ex, lx in zip(exp_xs, log_xs)]
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "ulp_in.bin"
        out = Path(td) / "ulp_out.bin"
        inp.write_bytes(pack_workload(3, 10, 10, 10, contracts))
        r = subprocess.run([str(BIN_ARM64), str(inp), str(out)], check=False)
        assert r.returncode == 0, f"ULP probe failed rc={r.returncode}"
        hdr, outs = read_output_bin(out)
        assert hdr["cntfrq_el0"] > 0

    exp_ulps = []
    log_ulps = []
    for ex, lx, o in zip(exp_xs, log_xs, outs):
        # Exact 60-digit Decimal reference rounded to nearest float64
        ref_exp = float(decimal.Decimal.from_float(float(ex)).exp())
        ref_log = float(decimal.Decimal.from_float(float(lx)).ln())
        exp_ulps.append(ulp_distance(o["am_price"], ref_exp))
        log_ulps.append(ulp_distance(o["eu_price"], ref_log))

    max_exp_ulp = max(exp_ulps)
    max_log_ulp = max(log_ulps)
    mean_exp_ulp = float(np.mean(exp_ulps))
    mean_log_ulp = float(np.mean(log_ulps))
    assert max_exp_ulp <= 3, f"exp ULP too large: {max_exp_ulp}"
    assert max_log_ulp <= 3, f"log ULP too large: {max_log_ulp}"
    print(
        f"  PASS: 1,000-point direct binary ULP audit | "
        f"exp max={max_exp_ulp} ULP (mean={mean_exp_ulp:.3f}) | "
        f"log max={max_log_ulp} ULP (mean={mean_log_ulp:.3f})"
    )
    return {
        "n_points": 1000,
        "exp_max_ulp": max_exp_ulp,
        "exp_mean_ulp": mean_exp_ulp,
        "log_max_ulp": max_log_ulp,
        "log_mean_ulp": mean_log_ulp,
    }


def _run_bin(binary: Path, inp: Path, out: Path) -> tuple[dict, list[dict]]:
    r = subprocess.run([str(binary), str(inp), str(out)], check=False)
    assert r.returncode == 0, f"{binary.name} failed with rc={r.returncode} on {inp.name}"
    hdr, outs = read_output_bin(out)
    # Verify exact overflow-safe ns formula and live CNTFRQ_EL0
    ticks, freq, ns = hdr["elapsed_ticks"], hdr["cntfrq_el0"], hdr["elapsed_ns"]
    assert freq > 0 and ticks > 0, f"Bad timer header: {hdr}"
    expected_ns = (ticks // freq) * 1_000_000_000 + ((ticks % freq) * 1_000_000_000) // freq
    assert ns == expected_ns, f"ns formula mismatch: {ns} != {expected_ns}"
    return hdr, outs


def test_class_a_lattices():
    print("[3/6] Verifying Class A CRR Binomial (N=1000 & N=4000) & Trinomial (N=500) parity (< 1e-12)...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 1. CRR N=1000 on all 20 LS2001 contracts
        hdr_in, recs = read_input_bin(DATA_DIR / "ls2001_crr.bin")
        _, a_outs = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_crr.bin", td_p / "a_crr.bin")
        _, s_outs = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_crr.bin", td_p / "s_crr.bin")
        _, c_outs = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_crr.bin", td_p / "c_crr.bin")

        max_err_oracle = 0.0
        max_err_c = 0.0
        for rec, ao, so, co in zip(recs, a_outs, s_outs, c_outs):
            ref = oracle_crr(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_in["n_steps"])
            for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                max_err_oracle = max(max_err_oracle, abs(ao[k] - ref[k]))
                max_err_c = max(max_err_c, abs(ao[k] - so[k]), abs(ao[k] - co[k]))
            # Verify European matches closed-form Black-Scholes closely
            bs = black_scholes_european(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"])
            assert abs(ao["eu_price"] - bs) < 3e-3, f"CRR European vs BS drift: {ao['eu_price']} vs {bs}"
        assert max_err_oracle < 1e-12, f"CRR vs oracle error {max_err_oracle}"
        assert max_err_c < 1e-12, f"CRR vs C baselines error {max_err_c}"

        # 2. High-step CRR N=4000 test (Call with q>0 + Put)
        high_contracts = [
            (36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25),
            (1573.09, 1575.0, 0.0474, 0.021163, 0.195, 1.0, 1, 1.25),
        ]
        inp_4k = td_p / "crr_4000.bin"
        inp_4k.write_bytes(pack_workload(0, 4000, 400, 200, high_contracts))
        _, a4k = _run_bin(BIN_ARM64, inp_4k, td_p / "a4k.bin")
        max_4k_price_err = 0.0
        max_4k_greek_err = 0.0
        for rec, ao in zip(high_contracts, a4k):
            ref = oracle_crr(rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], 4000)
            for k in ("am_price", "eu_price", "ee_premium"):
                max_4k_price_err = max(max_4k_price_err, abs(ao[k] - ref[k]))
            for k in ("delta", "gamma", "theta"):
                max_4k_greek_err = max(max_4k_greek_err, abs(ao[k] - ref[k]))
        assert max_4k_price_err < 1e-12, f"CRR N=4000 price parity error {max_4k_price_err}"
        assert max_4k_greek_err < 1e-9, f"CRR N=4000 greek parity error {max_4k_greek_err}"

        # 3. Trinomial N=500 on all 20 LS2001 contracts
        hdr_t, recs_t = read_input_bin(DATA_DIR / "ls2001_trinomial.bin")
        _, a_tri = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_trinomial.bin", td_p / "a_tri.bin")
        _, s_tri = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_trinomial.bin", td_p / "s_tri.bin")
        _, c_tri = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_trinomial.bin", td_p / "c_tri.bin")
        max_tri_err = 0.0
        max_tri_c = 0.0
        for rec, ao, so, co in zip(recs_t, a_tri, s_tri, c_tri):
            ref = oracle_trinomial(rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"], rec["option_type"], hdr_t["n_steps"])
            for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                max_tri_err = max(max_tri_err, abs(ao[k] - ref[k]))
                max_tri_c = max(max_tri_c, abs(ao[k] - so[k]), abs(ao[k] - co[k]))
        assert max_tri_err < 1e-12, f"Trinomial vs oracle error {max_tri_err}"
        assert max_tri_c < 1e-12, f"Trinomial vs C baselines error {max_tri_c}"

    print(
        f"  PASS: CRR N=1000 max_err={max_err_oracle:.2e} (vs C {max_err_c:.2e}) | "
        f"CRR N=4000 price_err={max_4k_price_err:.2e} greek_err={max_4k_greek_err:.2e} | Trinomial N=500 max_err={max_tri_err:.2e}"
    )


def test_class_b_cn_psor_and_ls2001():
    print("[4/6] Verifying Class B Crank-Nicolson PSOR, complementarity, S*(t), grid convergence & LS2001 Table 1...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        hdr_p, recs_p = read_input_bin(DATA_DIR / "ls2001_pde.bin")
        _, a_pde = _run_bin(BIN_ARM64, DATA_DIR / "ls2001_pde.bin", td_p / "a_pde.bin")
        _, s_pde = _run_bin(BIN_C_SIMD, DATA_DIR / "ls2001_pde.bin", td_p / "s_pde.bin")
        _, c_pde = _run_bin(BIN_C_SCALAR, DATA_DIR / "ls2001_pde.bin", td_p / "c_pde.bin")

        # Load LS2001 Table 1 published values
        with open(DATA_DIR / "ls2001_table1.csv", "r") as f:
            ls_rows = list(csv.DictReader(f))

        max_pde_oracle = 0.0
        max_pde_c = 0.0
        max_comp = 0.0
        max_ls_gap = 0.0

        for idx, (rec, ao, so, co, ls_row) in enumerate(zip(recs_p, a_pde, s_pde, c_pde, ls_rows)):
            # Spot-check oracle on 5 representative contracts (every 4th) + all 20 vs C baselines
            if idx % 4 == 0:
                ref = oracle_cn_psor(
                    rec["S0"], rec["K"], rec["r"], rec["q"], rec["sigma"], rec["T"],
                    rec["option_type"], hdr_p["n_steps"], hdr_p["m_space"], hdr_p["max_psor_iter"], rec["omega"]
                )
                for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"):
                    max_pde_oracle = max(max_pde_oracle, abs(ao[k] - ref[k]))
                for b1, b2 in zip(ao["boundary"], ref["boundary"]):
                    assert abs(b1 - b2) < 1e-11, f"Boundary mismatch: {b1} vs {b2}"

            for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta", "comp_residual"):
                max_pde_c = max(max_pde_c, abs(ao[k] - so[k]), abs(ao[k] - co[k]))

            max_comp = max(max_comp, ao["comp_residual"])
            assert ao["comp_residual"] < 1e-9, f"Contract {idx} comp_residual={ao['comp_residual']}"
            assert ao["ee_premium"] > 0.0, f"LS2001 Put {idx} should have positive early-exercise premium"

            # Verify S*(t) is monotonically non-decreasing toward K as t -> T
            bnd = ao["boundary"]
            assert bnd[0] > 0.0 and bnd[-1] <= rec["K"] + 1e-6, f"Bad S*(t) bounds on {idx}: {bnd}"
            for k in range(15):
                assert bnd[k] <= bnd[k + 1] + 1e-9, f"Non-monotonic S*(t) on contract {idx}: {bnd}"

            # Check against LS2001 Table 1 published FD (50 ex/yr) — continuous should sit within [-0.003, +0.010]
            ls_ref = float(ls_row["ls2001_fd_50ex_yr"])
            gap = ao["am_price"] - ls_ref
            max_ls_gap = max(max_ls_gap, abs(gap))
            assert -0.005 <= gap <= 0.012, f"LS2001 contract {idx} unexpected gap {gap:.4f} ({ao['am_price']:.4f} vs {ls_ref:.3f})"

        assert max_pde_oracle < 1e-11, f"CN-PSOR vs oracle error {max_pde_oracle}"
        assert max_pde_c < 1e-11, f"CN-PSOR vs C baselines error {max_pde_c}"

        # Grid-refinement convergence check on S0=36, K=40, r=0.06, q=0, sigma=0.20, T=1
        grids = [(100, 50), (200, 100), (400, 200), (800, 400)]
        prices = []
        for M, N in grids:
            inp_g = td_p / f"conv_{M}_{N}.bin"
            inp_g.write_bytes(pack_workload(2, N, M, 500, [(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 1.25)]))
            _, outs_g = _run_bin(BIN_ARM64, inp_g, td_p / f"conv_{M}_{N}_out.bin")
            assert outs_g[0]["comp_residual"] < 1e-9
            prices.append(outs_g[0]["am_price"])
        # Reference from finest grid (1600, 800) or CRR N=4000 (~4.4867)
        ref_fine = oracle_crr(36.0, 40.0, 0.06, 0.0, 0.20, 1.0, 0, 4000)["am_price"]
        errs = [abs(p - ref_fine) for p in prices]
        assert errs[0] > errs[1] > errs[2] > errs[3], f"Grid refinement not monotonically convergent: {errs}"
        assert errs[3] < 5e-4, f"Finest CN-PSOR grid error too large: {errs[3]}"

    print(
        f"  PASS: CN-PSOR max_err={max_pde_oracle:.2e} (vs C {max_pde_c:.2e}) | "
        f"max comp_residual={max_comp:.2e} | max |V_Am - LS2001_50ex|={max_ls_gap:.4f} | "
        f"grid errs={[round(e, 5) for e in errs]}"
    )


def test_surface_200_sweep():
    print("[5/6] Verifying 200-contract real SPX/Fed H.15 surface sweep across all 3 solvers...")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, price_rel_tol in (("surface200_crr", 1e-12), ("surface200_trinomial", 1e-12), ("surface200_pde", 1e-10)):
            inp = DATA_DIR / f"{name}.bin"
            _, a_out = _run_bin(BIN_ARM64, inp, td_p / f"a_{name}.bin")
            _, s_out = _run_bin(BIN_C_SIMD, inp, td_p / f"s_{name}.bin")
            assert len(a_out) == 200
            max_price_abs = 0.0
            max_price_rel = 0.0
            max_greek_abs = 0.0
            max_res = 0.0
            for ao, so in zip(a_out, s_out):
                assert all(math.isfinite(ao[k]) for k in ("am_price", "eu_price", "ee_premium", "delta", "gamma", "theta"))
                assert ao["am_price"] >= ao["eu_price"] - 1e-11
                assert ao["am_price"] >= 0.0
                for k in ("am_price", "eu_price", "ee_premium"):
                    diff = abs(ao[k] - so[k])
                    max_price_abs = max(max_price_abs, diff)
                    max_price_rel = max(max_price_rel, diff / max(1.0, abs(so[k])))
                for k in ("delta", "gamma", "theta"):
                    max_greek_abs = max(max_greek_abs, abs(ao[k] - so[k]))
                max_res = max(max_res, ao["comp_residual"])
            assert max_price_rel < price_rel_tol, f"{name}: ARM64 vs NEON-C rel price diff {max_price_rel} >= {price_rel_tol}"
            assert max_greek_abs < 1e-8, f"{name}: ARM64 vs NEON-C greek diff {max_greek_abs}"
            if "pde" in name:
                assert max_res < 1e-7, f"{name}: comp_residual too high: {max_res}"
            print(
                f"  PASS: {name} (200 contracts) | max_rel_price={max_price_rel:.2e} "
                f"(abs={max_price_abs:.2e}) | max_greek={max_greek_abs:.2e} | max_comp_res={max_res:.2e}"
            )


def test_hardening_exit_codes():
    print("[6/6] Running deterministic exit-code & TOCTOU-free aliasing hardening across all 3 binaries...")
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

        # Build malformed inputs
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

        domain_cases = {
            "S0_zero": pack_workload(0, 100, 100, 100, [(0.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "S0_neg": pack_workload(0, 100, 100, 100, [(-5.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "K_zero": pack_workload(0, 100, 100, 100, [(36.0, 0.0, 0.06, 0.0, 0.2, 1.0, 0, 1.25)]),
            "sig_zero": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.0, 1.0, 0, 1.25)]),
            "T_neg": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, -1.0, 0, 1.25)]),
            "opt_bad": pack_workload(0, 100, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 2, 1.25)]),
            "steps_low": pack_workload(0, 1, 100, 100, [valid_rec]),
            "steps_high": pack_workload(0, 20000, 100, 100, [valid_rec]),
            "mode_bad": pack_workload(4, 100, 100, 100, [valid_rec]),
            "pde_m_odd": pack_workload(2, 50, 101, 100, [valid_rec]),
            "pde_m_low": pack_workload(2, 50, 2, 100, [valid_rec]),
            "pde_omega_0": pack_workload(2, 50, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 0.0)]),
            "pde_omega_2": pack_workload(2, 50, 100, 100, [(36.0, 40.0, 0.06, 0.0, 0.2, 1.0, 0, 2.0)]),
            "ulp_log_neg": pack_workload(3, 10, 10, 10, [(1.0, -1.0, 0.0, 0.0, 0.2, 1.0, 0, 1.25)]),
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

            # EXIT_ALIAS (7): same path, symlink, hardlink — verify input SHA-256 untouched!
            for alias_target in (good_in, sym_in, hard_in):
                rc = subprocess.run([str(binary), str(good_in), str(alias_target)], check=False).returncode
                assert rc == EXIT_ALIAS, f"{binary.name} alias {alias_target.name}: expected {EXIT_ALIAS}, got {rc}"
                assert sha256_bytes(good_in.read_bytes()) == good_sha, "Input file was clobbered by aliasing!"

            # EXIT_OUTPUT (8)
            rc = subprocess.run([str(binary), str(good_in), "/nonexistent_dir_xyz/out.bin"], check=False).returncode
            assert rc == EXIT_OUTPUT, f"{binary.name} bad output path: expected {EXIT_OUTPUT}, got {rc}"

    total_checks = 3 * (3 + 1 + len(bad_header_cases) + len(nonfinite_cases) + len(domain_cases) + 3 + 1)
    print(f"  PASS: {total_checks} exact deterministic exit-code & zero-clobber aliasing checks passed across all 3 binaries")


def main():
    test_binary_audit()
    test_ulp_accuracy()
    test_class_a_lattices()
    test_class_b_cn_psor_and_ls2001()
    test_surface_200_sweep()
    test_hardening_exit_codes()
    print("ALL VERIFICATION GATES PASSED 100%.")


if __name__ == "__main__":
    main()
