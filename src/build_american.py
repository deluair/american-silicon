#!/usr/bin/env python3
"""
Pure-Python AArch64 + NEON Mach-O compiler for `american-silicon`.

Emits `dist/american_arm64` directly from Python with ZERO C compiler, ZERO libc,
ZERO libm, and ZERO dynamic library imports (`otool -L` and `nm -u` empty).

Algorithms compiled directly to ARM64 + NEON (.2d) machine code:
  - Mode 0: Cox-Ross-Rubinstein (1979) Binomial Lattice (American + European + Greeks)
            with contiguous parity-split payoff tables, 4-wide NEON .2d backward induction,
            and strict risk-neutral probability domain guard 0 < p < 1
  - Mode 1: Kamrad-Ritchken Symmetric Trinomial Lattice (American + European + Greeks)
            with dx = sigma * sqrt(3 * dt), 4-wide NEON .2d backward induction,
            and strict branching probability domain guard 0 < p_u, p_m, p_d < 1
  - Mode 2: Crank-Nicolson Log-Price PDE with Projected Successive Over-Relaxation (PSOR)
            free-boundary complementarity solver, M-matrix / cell-Peclet validation,
            2-contract NEON .2d cross-contract SoA batching + 2-op critical-path PSOR
            scheduling + pre-inverted Thomas pivots, smooth-pasting sub-grid S*(t_k)
            interpolation, and strict PSOR convergence + finiteness guards
  - Mode 3: Internal transcendental ULP probe (`exp_f64`, `log_f64`) directly on shipped binary

Hardened runtime invariants (exact deterministic exit codes):
  0: Success
  2: Invalid CLI argument count (argc != 3)
  3: Input file open/fstat64 failure
  4: Invalid header (magic/version/count/size mismatch/overflow)
  5: Non-finite float64 (NaN or +-Inf via 0x7FF exponent mask) in input or computed output
  6: Invalid domain (S0, K, T, sigma <= 0; n_steps < 3 or bounds; grid/omega bounds;
     CRR p not in (0,1); Trinomial p_u/p_m/p_d not in (0,1); PDE M-matrix / Peclet violation)
  7: Input == Output file aliasing ((st_dev, st_ino) checked on opened fds BEFORE ftruncate)
  8: Output file open/ftruncate/mmap failure
  9: PSOR non-convergence (max_psor_iter exhausted before max_diff < 1e-12)
"""

from __future__ import annotations

import math
import os
import stat
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BIN = ROOT / "dist" / "american_arm64"

# macOS ARM64 Darwin syscall numbers (verified via <sys/syscall.h>)
SYS_EXIT = 1
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# macOS ARM64 constants
O_RDONLY = 0
O_RDWR_CREAT = 2 | 512  # O_RDWR | O_CREAT (NO O_TRUNC: alias check runs before ftruncate!)
PROT_READ = 1
PROT_RW = 3
MAP_SHARED = 1
MAP_PRIVATE = 2
MAP_PRIVATE_ANON = 2 | 4096

# struct stat64 offsets on macOS ARM64 (verified via offsetof)
STAT_SIZE = 144
OFF_ST_DEV = 0   # uint32
OFF_ST_INO = 8   # uint64
OFF_ST_SIZE = 96 # int64

# Binary format constants
MAGIC_IN = 0x4D415241   # "ARAM"
MAGIC_OUT = 0x52414D41  # "AMAR"
HEADER_IN_SIZE = 32
REC_IN_SIZE = 64
HEADER_OUT_SIZE = 48
REC_OUT_SIZE = 192
MAX_CONTRACTS = 65536
MAX_STEPS = 16384
MAX_MSPACE = 2048
SCRATCH_BYTES = 0x200000  # 2 MiB anonymous workspace

# Exit codes
EXIT_OK = 0
EXIT_ARGS = 2
EXIT_OPEN_IN = 3
EXIT_HEADER = 4
EXIT_NONFINITE = 5
EXIT_DOMAIN = 6
EXIT_ALIAS = 7
EXIT_OUTPUT = 8
EXIT_CONVERGENCE = 9

# ARM64 condition codes
COND_EQ = 0x0
COND_NE = 0x1
COND_CS = 0x2  # HS / carry set
COND_CC = 0x3  # LO / carry clear
COND_MI = 0x4  # FP strictly less-than (ordered; false on NaN!)
COND_PL = 0x5  # FP >= or NaN
COND_HI = 0x8
COND_LS = 0x9  # FP <= (ordered; false on NaN!)
COND_GE = 0xA  # FP >= (ordered; false on NaN)
COND_LT = 0xB  # signed int < (NOTE: after FCMP, TRUE on NaN!)
COND_GT = 0xC  # FP > (ordered; false on NaN)
COND_LE = 0xD  # signed int <= (NOTE: after FCMP, TRUE on NaN!)


def _chk_gpr(r: int, allow_zero: bool = False) -> int:
    if r == 18:
        raise ValueError("Forbidden Apple platform register x18")
    if r == 31 and not allow_zero:
        raise ValueError("Forbidden reg 31 in GPR position (use dedicated sp/zr emitter)")
    if not (0 <= r <= 31):
        raise ValueError(f"Invalid GPR {r}")
    return r


def _chk_fpr(r: int) -> int:
    if not (0 <= r <= 31):
        raise ValueError(f"Invalid FPR {r}")
    return r


class Asm:
    """Minimal, strict AArch64 + NEON assembler with literal pool and relocation checks."""

    def __init__(self):
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str]] = []  # (word_idx, kind, label)
        self.f64_consts: dict[str, float] = {}
        self.vec2_consts: dict[str, tuple[float, float]] = {}

    def pc_words(self) -> int:
        return len(self.words)

    def label(self, name: str):
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words)

    def emit(self, w: int):
        self.words.append(w & 0xFFFFFFFF)

    def const_f64(self, name: str, val: float) -> str:
        lbl = f"__c64_{name}"
        if lbl in self.f64_consts:
            if self.f64_consts[lbl] != val:
                raise ValueError(f"Constant conflict for {lbl}")
        else:
            self.f64_consts[lbl] = float(val)
        return lbl

    def const_v2(self, name: str, v0: float, v1: float) -> str:
        lbl = f"__v2_{name}"
        if lbl in self.vec2_consts:
            if self.vec2_consts[lbl] != (v0, v1):
                raise ValueError(f"Vec constant conflict for {lbl}")
        else:
            self.vec2_consts[lbl] = (float(v0), float(v1))
        return lbl

    # --- Control flow ---
    def b(self, lbl: str):
        self.fixups.append((len(self.words), "b26", lbl))
        self.emit(0x14000000)

    def bl(self, lbl: str):
        self.fixups.append((len(self.words), "b26", lbl))
        self.emit(0x94000000)

    def b_cond(self, cond: int, lbl: str):
        self.fixups.append((len(self.words), "b19", lbl))
        self.emit(0x54000000 | (cond & 0xF))

    def cbz(self, xn: int, lbl: str):
        _chk_gpr(xn)
        self.fixups.append((len(self.words), "b19", lbl))
        self.emit(0xB4000000 | xn)

    def cbnz(self, xn: int, lbl: str):
        _chk_gpr(xn)
        self.fixups.append((len(self.words), "b19", lbl))
        self.emit(0xB5000000 | xn)

    def ret(self):
        self.emit(0xD65F03C0)

    def svc(self, imm: int = 0x80):
        self.emit(0xD4000001 | ((imm & 0xFFFF) << 5))

    def isb(self):
        self.emit(0xD5033FDF)

    def mrs_cntvct(self, xd: int):
        _chk_gpr(xd)
        self.emit(0xD53BE040 | xd)

    def mrs_cntfrq(self, xd: int):
        _chk_gpr(xd)
        self.emit(0xD53BE000 | xd)

    # --- GPR moves & immediates ---
    def movz(self, xd: int, imm16: int, shift: int = 0):
        _chk_gpr(xd)
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | xd)

    def movk(self, xd: int, imm16: int, shift: int = 0):
        _chk_gpr(xd)
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | xd)

    def movn(self, xd: int, imm16: int, shift: int = 0):
        _chk_gpr(xd)
        assert shift in (0, 16, 32, 48)
        self.emit(0x92800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | xd)

    def mov_imm64(self, xd: int, val: int):
        _chk_gpr(xd)
        u = val & 0xFFFFFFFFFFFFFFFF
        if val < 0 and (~u & 0xFFFFFFFFFFFF0000) == 0:
            self.movn(xd, (~u) & 0xFFFF, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (first and i == 3):
                if first:
                    self.movz(xd, c, i * 16)
                    first = False
                else:
                    self.movk(xd, c, i * 16)
        if first:
            self.movz(xd, 0, 0)

    def mov(self, xd: int, xm: int):
        _chk_gpr(xd)
        _chk_gpr(xm)
        self.emit(0xAA0003E0 | (xm << 16) | xd)

    # --- Stack pointer specific ops (reg 31 explicitly scoped) ---
    def add_sp_imm(self, xd: int, imm12: int):
        if xd != 31:
            _chk_gpr(xd)
        assert 0 <= imm12 < 4096
        self.emit(0x91000000 | (imm12 << 10) | (31 << 5) | xd)

    def sub_sp_imm(self, imm12: int):
        assert 0 <= imm12 < 4096
        self.emit(0xD1000000 | (imm12 << 10) | (31 << 5) | 31)

    def stp_pre_sp(self, x1: int, x2: int, neg_imm: int):
        _chk_gpr(x1)
        _chk_gpr(x2)
        assert neg_imm < 0 and neg_imm % 8 == 0 and -512 <= neg_imm
        imm7 = (neg_imm // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (x2 << 10) | (31 << 5) | x1)

    def ldp_post_sp(self, x1: int, x2: int, pos_imm: int):
        _chk_gpr(x1)
        _chk_gpr(x2)
        assert pos_imm > 0 and pos_imm % 8 == 0 and pos_imm <= 504
        imm7 = (pos_imm // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (x2 << 10) | (31 << 5) | x1)

    def stp_d_pre_sp(self, d1: int, d2: int, neg_imm: int):
        _chk_fpr(d1)
        _chk_fpr(d2)
        assert neg_imm < 0 and neg_imm % 8 == 0 and -512 <= neg_imm
        imm7 = (neg_imm // 8) & 0x7F
        self.emit(0x6D800000 | (imm7 << 15) | (d2 << 10) | (31 << 5) | d1)

    def ldp_d_post_sp(self, d1: int, d2: int, pos_imm: int):
        _chk_fpr(d1)
        _chk_fpr(d2)
        assert pos_imm > 0 and pos_imm % 8 == 0 and pos_imm <= 504
        imm7 = (pos_imm // 8) & 0x7F
        self.emit(0x6CC00000 | (imm7 << 15) | (d2 << 10) | (31 << 5) | d1)

    def ldr_x_sp(self, xt: int, imm: int = 0):
        _chk_gpr(xt)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xF9400000 | ((imm // 8) << 10) | (31 << 5) | xt)

    def str_x_sp(self, xt: int, imm: int = 0):
        _chk_gpr(xt)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xF9000000 | ((imm // 8) << 10) | (31 << 5) | xt)

    def ldr_w_sp(self, wt: int, imm: int = 0):
        _chk_gpr(wt)
        assert imm >= 0 and imm % 4 == 0 and (imm // 4) < 4096
        self.emit(0xB9400000 | ((imm // 4) << 10) | (31 << 5) | wt)

    def ldr_d_sp(self, dt: int, imm: int = 0):
        _chk_fpr(dt)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xFD400000 | ((imm // 8) << 10) | (31 << 5) | dt)

    def str_d_sp(self, dt: int, imm: int = 0):
        _chk_fpr(dt)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xFD000000 | ((imm // 8) << 10) | (31 << 5) | dt)

    # --- GPR ALU ---
    def add_imm(self, xd: int, xn: int, imm12: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        assert 0 <= imm12 < 4096
        self.emit(0x91000000 | (imm12 << 10) | (xn << 5) | xd)

    def sub_imm(self, xd: int, xn: int, imm12: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        assert 0 <= imm12 < 4096
        self.emit(0xD1000000 | (imm12 << 10) | (xn << 5) | xd)

    def add_reg(self, xd: int, xn: int, xm: int, lsl: int = 0):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | (xm << 16) | (lsl << 10) | (xn << 5) | xd)

    def sub_reg(self, xd: int, xn: int, xm: int, lsl: int = 0):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | (xm << 16) | (lsl << 10) | (xn << 5) | xd)

    def lsl_imm(self, xd: int, xn: int, sh: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        assert 1 <= sh <= 63
        self.emit(0xD3400000 | (((64 - sh) & 63) << 16) | ((63 - sh) << 10) | (xn << 5) | xd)

    def lsr_imm(self, xd: int, xn: int, sh: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (sh << 16) | (xn << 5) | xd)

    def asr_imm(self, xd: int, xn: int, sh: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        assert 1 <= sh <= 63
        self.emit(0x9340FC00 | (sh << 16) | (xn << 5) | xd)

    def and_reg(self, xd: int, xn: int, xm: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0x8A000000 | (xm << 16) | (xn << 5) | xd)

    def orr_reg(self, xd: int, xn: int, xm: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0xAA000000 | (xm << 16) | (xn << 5) | xd)

    def mul(self, xd: int, xn: int, xm: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0x9B007C00 | (xm << 16) | (xn << 5) | xd)

    def udiv(self, xd: int, xn: int, xm: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0x9AC00800 | (xm << 16) | (xn << 5) | xd)

    def msub(self, xd: int, xn: int, xm: int, xa: int):
        _chk_gpr(xd)
        _chk_gpr(xn)
        _chk_gpr(xm)
        _chk_gpr(xa)
        self.emit(0x9B008000 | (xm << 16) | (xa << 10) | (xn << 5) | xd)

    def cmp_reg(self, xn: int, xm: int):
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0xEB00001F | (xm << 16) | (xn << 5))

    def cmp_imm(self, xn: int, imm12: int):
        _chk_gpr(xn)
        assert 0 <= imm12 < 4096
        self.emit(0xF100001F | (imm12 << 10) | (xn << 5))

    def tst_reg(self, xn: int, xm: int):
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0xEA00001F | (xm << 16) | (xn << 5))

    # --- GPR Memory ---
    def ldr_x(self, xt: int, xn: int, imm: int = 0):
        _chk_gpr(xt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xF9400000 | ((imm // 8) << 10) | (xn << 5) | xt)

    def str_x(self, xt: int, xn: int, imm: int = 0):
        _chk_gpr(xt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xF9000000 | ((imm // 8) << 10) | (xn << 5) | xt)

    def ldr_w(self, wt: int, xn: int, imm: int = 0):
        _chk_gpr(wt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 4 == 0 and (imm // 4) < 4096
        self.emit(0xB9400000 | ((imm // 4) << 10) | (xn << 5) | wt)

    def str_w(self, wt: int, xn: int, imm: int = 0):
        _chk_gpr(wt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 4 == 0 and (imm // 4) < 4096
        self.emit(0xB9000000 | ((imm // 4) << 10) | (xn << 5) | wt)

    # --- Scalar FP64 ---
    def ldr_d(self, dt: int, xn: int, imm: int = 0):
        _chk_fpr(dt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xFD400000 | ((imm // 8) << 10) | (xn << 5) | dt)

    def str_d(self, dt: int, xn: int, imm: int = 0):
        _chk_fpr(dt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 8 == 0 and (imm // 8) < 4096
        self.emit(0xFD000000 | ((imm // 8) << 10) | (xn << 5) | dt)

    def ldr_d_idx(self, dt: int, xn: int, xm: int):
        _chk_fpr(dt)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0xFC607800 | (xm << 16) | (xn << 5) | dt)

    def str_d_idx(self, dt: int, xn: int, xm: int):
        _chk_fpr(dt)
        _chk_gpr(xn)
        _chk_gpr(xm)
        self.emit(0xFC207800 | (xm << 16) | (xn << 5) | dt)

    def ldr_d_const(self, dt: int, name: str, val: float):
        _chk_fpr(dt)
        lbl = self.const_f64(name, val)
        self.fixups.append((len(self.words), "lit19", lbl))
        self.emit(0x5C000000 | dt)

    def ldr_q_const(self, qt: int, name: str, v0: float, v1: float):
        _chk_fpr(qt)
        lbl = self.const_v2(name, v0, v1)
        self.fixups.append((len(self.words), "lit19", lbl))
        self.emit(0x9C000000 | qt)

    def fmov_d(self, dd: int, dn: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        self.emit(0x1E604000 | (dn << 5) | dd)

    def fmov_x_d(self, xd: int, dn: int):
        _chk_gpr(xd)
        _chk_fpr(dn)
        self.emit(0x9E660000 | (dn << 5) | xd)

    def fmov_d_x(self, dd: int, xn: int):
        _chk_fpr(dd)
        _chk_gpr(xn)
        self.emit(0x9E670000 | (xn << 5) | dd)

    def scvtf_d_x(self, dd: int, xn: int):
        _chk_fpr(dd)
        _chk_gpr(xn)
        self.emit(0x9E620000 | (xn << 5) | dd)

    def ucvtf_d_x(self, dd: int, xn: int):
        _chk_fpr(dd)
        _chk_gpr(xn)
        self.emit(0x9E630000 | (xn << 5) | dd)

    def fcvtns_x_d(self, xd: int, dn: int):
        _chk_gpr(xd)
        _chk_fpr(dn)
        self.emit(0x9E600000 | (dn << 5) | xd)

    def frintn_d(self, dd: int, dn: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        self.emit(0x1E644000 | (dn << 5) | dd)

    def fabs_d(self, dd: int, dn: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        self.emit(0x1E60C000 | (dn << 5) | dd)

    def fneg_d(self, dd: int, dn: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        self.emit(0x1E614000 | (dn << 5) | dd)

    def fsqrt_d(self, dd: int, dn: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        self.emit(0x1E61C000 | (dn << 5) | dd)

    def fadd_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E602800 | (dm << 16) | (dn << 5) | dd)

    def fsub_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E603800 | (dm << 16) | (dn << 5) | dd)

    def fmul_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E600800 | (dm << 16) | (dn << 5) | dd)

    def fdiv_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E601800 | (dm << 16) | (dn << 5) | dd)

    def fmax_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E604800 | (dm << 16) | (dn << 5) | dd)

    def fmin_d(self, dd: int, dn: int, dm: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E605800 | (dm << 16) | (dn << 5) | dd)

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        _chk_fpr(da)
        self.emit(0x1F400000 | (dm << 16) | (da << 10) | (dn << 5) | dd)

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int):
        _chk_fpr(dd)
        _chk_fpr(dn)
        _chk_fpr(dm)
        _chk_fpr(da)
        self.emit(0x1F408000 | (dm << 16) | (da << 10) | (dn << 5) | dd)

    def fcmp_d(self, dn: int, dm: int):
        _chk_fpr(dn)
        _chk_fpr(dm)
        self.emit(0x1E602000 | (dm << 16) | (dn << 5))

    def fcmp_d_zero(self, dn: int):
        _chk_fpr(dn)
        self.emit(0x1E602008 | (dn << 5))

    # --- Genuine NEON .2d Vector Ops ---
    def ldr_q(self, qt: int, xn: int, imm: int = 0):
        _chk_fpr(qt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 16 == 0 and (imm // 16) < 4096
        self.emit(0x3DC00000 | ((imm // 16) << 10) | (xn << 5) | qt)

    def str_q(self, qt: int, xn: int, imm: int = 0):
        _chk_fpr(qt)
        _chk_gpr(xn)
        assert imm >= 0 and imm % 16 == 0 and (imm // 16) < 4096
        self.emit(0x3D800000 | ((imm // 16) << 10) | (xn << 5) | qt)

    def ldur_q(self, qt: int, xn: int, simm9: int):
        _chk_fpr(qt)
        _chk_gpr(xn)
        assert -256 <= simm9 <= 255
        self.emit(0x3CC00000 | ((simm9 & 0x1FF) << 12) | (xn << 5) | qt)

    def stur_q(self, qt: int, xn: int, simm9: int):
        _chk_fpr(qt)
        _chk_gpr(xn)
        assert -256 <= simm9 <= 255
        self.emit(0x3C800000 | ((simm9 & 0x1FF) << 12) | (xn << 5) | qt)

    def mov_v16b(self, vd: int, vn: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        self.emit(0x4EA01C00 | (vn << 16) | (vn << 5) | vd)

    def dup_2d(self, vd: int, vn: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        self.emit(0x4E080400 | (vn << 5) | vd)

    def fadd_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fmax_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4E60F400 | (vm << 16) | (vn << 5) | vd)

    def fmin_2d(self, vd: int, vn: int, vm: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        _chk_fpr(vm)
        self.emit(0x4EE0F400 | (vm << 16) | (vn << 5) | vd)

    def fabs_2d(self, vd: int, vn: int):
        _chk_fpr(vd)
        _chk_fpr(vn)
        self.emit(0x4EE0F800 | (vn << 5) | vd)

    def finalize(self) -> tuple[bytes, bytes, int]:
        """Link code + 16-byte-aligned constant pool, resolve all PC-relative fixups."""
        code_bytes_len = len(self.words) * 4
        pad_bytes = (16 - (code_bytes_len % 16)) % 16
        const_start_bytes = code_bytes_len + pad_bytes

        const_buf = bytearray()
        const_offsets_words: dict[str, int] = {}

        for lbl, (v0, v1) in self.vec2_consts.items():
            assert len(const_buf) % 16 == 0
            const_offsets_words[lbl] = (const_start_bytes + len(const_buf)) // 4
            const_buf += struct.pack("<dd", v0, v1)

        for lbl, val in self.f64_consts.items():
            assert len(const_buf) % 8 == 0
            const_offsets_words[lbl] = (const_start_bytes + len(const_buf)) // 4
            const_buf += struct.pack("<d", val)

        words = list(self.words)
        for idx, kind, lbl in self.fixups:
            if lbl in self.labels:
                target = self.labels[lbl]
            elif lbl in const_offsets_words:
                target = const_offsets_words[lbl]
            else:
                raise ValueError(f"Unresolved label: {lbl}")
            delta = target - idx
            if kind == "b26":
                assert -(1 << 25) <= delta < (1 << 25)
                words[idx] |= delta & 0x3FFFFFF
            elif kind in ("b19", "lit19"):
                assert -(1 << 18) <= delta < (1 << 18)
                words[idx] |= (delta & 0x7FFFF) << 5
            else:
                raise ValueError(f"Unknown fixup kind {kind}")

        code_bytes = b"".join(struct.pack("<I", w) for w in words)
        return code_bytes, bytes(const_buf), pad_bytes


def emit_chk_f64_finite(a: Asm, d_reg: int, x_tmp: int, x_mask: int, fail_lbl: str):
    """Branch to fail_lbl if float64 in d_reg is NaN or +-Inf (0x7FF exponent mask)."""
    a.fmov_x_d(x_tmp, d_reg)
    a.mov_imm64(x_mask, 0x7FF0000000000000)
    a.and_reg(x_tmp, x_tmp, x_mask)
    a.cmp_reg(x_tmp, x_mask)
    a.b_cond(COND_EQ, fail_lbl)


def emit_exp_f64(a: Asm):
    """
    exp_f64(d0) -> d0
    Cody-Waite range reduction + degree-13 Horner polynomial (fmadd) + IEEE-754 2^k scaling.
    Clobbers: x0-x3, d0-d7. Preserves callee-saved x19-x29, d8-d15, and v16-v31!
    """
    a.label("exp_f64")
    a.ldr_d_const(1, "exp_hi", 709.782712893384)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "exp_overflow")
    a.ldr_d_const(1, "exp_lo", -745.1332191019412)
    a.fcmp_d(0, 1)
    a.b_cond(COND_MI, "exp_underflow")  # Ordered strictly-less-than (false on NaN!)

    a.ldr_d_const(1, "inv_ln2", 1.44269504088896340736)
    a.fmul_d(2, 0, 1)
    a.frintn_d(2, 2)
    a.fcvtns_x_d(0, 2)

    a.ldr_d_const(3, "ln2_hi", 0.69314718036912381649017333984375)
    a.ldr_d_const(4, "ln2_lo", 1.90821492927058770002e-10)
    a.fmsub_d(1, 2, 3, 0)
    a.fmsub_d(1, 2, 4, 1)

    a.ldr_d_const(3, "e_c13", 1.0 / math.factorial(13))
    for k in range(12, 0, -1):
        a.ldr_d_const(4, f"e_c{k}", 1.0 / math.factorial(k))
        a.fmadd_d(3, 3, 1, 4)
    a.ldr_d_const(4, "one", 1.0)
    a.fmadd_d(3, 3, 1, 4)

    a.asr_imm(1, 0, 1)
    a.sub_reg(2, 0, 1)
    a.add_imm(1, 1, 1023)
    a.lsl_imm(1, 1, 52)
    a.fmov_d_x(5, 1)
    a.add_imm(2, 2, 1023)
    a.lsl_imm(2, 2, 52)
    a.fmov_d_x(6, 2)
    a.fmul_d(0, 3, 5)
    a.fmul_d(0, 0, 6)
    a.ret()

    a.label("exp_overflow")
    a.mov_imm64(0, 0x7FF0000000000000)
    a.fmov_d_x(0, 0)
    a.ret()

    a.label("exp_underflow")
    a.ldr_d_const(0, "zero", 0.0)
    a.ret()


def emit_log_f64(a: Asm):
    """
    log_f64(d0) -> d0 (for x > 0)
    Exponent extraction + [1/sqrt(2), sqrt(2)] normalization + artanh series to w^9/19.
    Clobbers: x0-x3, d0-d7. Preserves callee-saved x19-x29, d8-d15, and v16-v31!
    """
    a.label("log_f64")
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.mov_imm64(2, 0x7FF)
    a.and_reg(1, 1, 2)
    a.movz(3, 0)
    a.cbnz(1, "log_normal")
    a.ldr_d_const(1, "two54", float(1 << 54))
    a.fmul_d(0, 0, 1)
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.and_reg(1, 1, 2)
    a.mov_imm64(3, -54)

    a.label("log_normal")
    a.sub_imm(1, 1, 1023)
    a.add_reg(1, 1, 3)

    a.mov_imm64(2, 0x000FFFFFFFFFFFFF)
    a.and_reg(0, 0, 2)
    a.mov_imm64(2, 0x3FF0000000000000)
    a.orr_reg(0, 0, 2)
    a.mov_imm64(2, 0x3FF6A09E667F3BCD)
    a.cmp_reg(0, 2)
    a.b_cond(COND_CC, "log_in_range")
    a.fmov_d_x(0, 0)
    a.ldr_d_const(2, "half", 0.5)
    a.fmul_d(0, 0, 2)
    a.add_imm(1, 1, 1)
    a.b("log_poly")

    a.label("log_in_range")
    a.fmov_d_x(0, 0)

    a.label("log_poly")
    a.ldr_d_const(1, "one", 1.0)
    a.fsub_d(2, 0, 1)
    a.fadd_d(3, 0, 1)
    a.fdiv_d(2, 2, 3)
    a.fmul_d(3, 2, 2)

    a.ldr_d_const(4, "l_c19", 1.0 / 19.0)
    for denom in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_d_const(5, f"l_c{denom}", 1.0 / float(denom))
        a.fmadd_d(4, 4, 3, 5)
    a.fmadd_d(4, 4, 3, 1)
    a.fadd_d(2, 2, 2)
    a.fmul_d(4, 2, 4)

    a.scvtf_d_x(5, 1)
    a.ldr_d_const(6, "ln2_lo", 1.90821492927058770002e-10)
    a.ldr_d_const(7, "ln2_hi", 0.69314718036912381649017333984375)
    a.fmadd_d(4, 5, 6, 4)
    a.fmadd_d(0, 5, 7, 4)
    a.ret()


def emit_boundary_interp(a: Asm):
    """
    extract_boundary_strided(x0=V_am_base, x1=G_base, x2=S_grid_base, x3=M, x4=opt_type, x5=stride_bytes) -> d0

    Smooth-pasting sub-grid free-boundary extractor:
      - Put (opt == 0): finds largest i_star in 1..M-1 with G[i] > 0 and V_am[i] - G[i] <= 1e-10.
        If i_star + 2 <= M, interpolates via sqrt(V - G) linear extrapolation across [i_star, i_star+1].
      - Call (opt == 1): symmetric downward scan from M-1 down to 1, interpolating across [i_star-1, i_star].
    Clobbers: x0-x9, d0-d7. Preserves x19-x29, d8-d15, v16-v31!
    """
    a.label("extract_boundary_strided")
    a.ldr_d_const(7, "b_tol_tight", 1e-10)
    a.ldr_d_const(6, "zero", 0.0)
    a.movz(6, 0)                # x6 = i_star = 0
    a.sub_imm(7, 3, 1)          # x7 = M - 1
    a.cbnz(4, "eb_call_scan")

    # Put scan: i = 1 .. M-1
    a.movz(8, 1)
    a.label("eb_put_loop")
    a.cmp_reg(8, 7)
    a.b_cond(COND_GT, "eb_put_found")
    a.mul(9, 8, 5)              # byte offset = i * stride
    a.add_reg(9, 1, 9)
    a.ldr_d(0, 9, 0)            # G[i]
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "eb_put_found")
    a.mul(9, 8, 5)
    a.add_reg(9, 0, 9)
    a.ldr_d(1, 9, 0)            # V_am[i]
    a.fsub_d(1, 1, 0)           # V_am[i] - G[i]
    a.fcmp_d(1, 7)
    a.b_cond(COND_GT, "eb_put_next")
    a.mov(6, 8)                 # i_star = i
    a.label("eb_put_next")
    a.add_imm(8, 8, 1)
    a.b("eb_put_loop")

    a.label("eb_put_found")
    a.cbz(6, "eb_ret_zero")
    # Load S_grid[i_star] -> d0
    a.mul(9, 6, 5)
    a.add_reg(9, 2, 9)
    a.ldr_d(0, 9, 0)
    # Check i_star + 2 <= M
    a.add_imm(8, 6, 2)
    a.cmp_reg(8, 3)
    a.b_cond(COND_GT, "eb_ret_d0")
    # d1 = max(V[i_star+1] - G[i_star+1], 0), d2 = max(V[i_star+2] - G[i_star+2], 0)
    a.add_imm(8, 6, 1)          # i_star + 1
    a.mul(9, 8, 5)
    a.add_reg(8, 0, 9)
    a.ldr_d(1, 8, 0)
    a.add_reg(8, 1, 9)
    a.ldr_d(2, 8, 0)
    a.fsub_d(1, 1, 2)
    a.fmax_d(1, 1, 6)
    a.fsqrt_d(1, 1)             # s1
    # S_grid[i_star+1] -> d3
    a.add_reg(8, 2, 9)
    a.ldr_d(3, 8, 0)

    a.add_imm(8, 6, 2)          # i_star + 2
    a.mul(9, 8, 5)
    a.add_reg(8, 0, 9)
    a.ldr_d(2, 8, 0)
    a.add_reg(8, 1, 9)
    a.ldr_d(4, 8, 0)
    a.fsub_d(2, 2, 4)
    a.fmax_d(2, 2, 6)
    a.fsqrt_d(2, 2)             # s2

    # frac = clamp(1 - s1 / (s2 - s1), 0, 1) if s2 > s1 else 0.5
    a.ldr_d_const(4, "half", 0.5)
    a.fcmp_d(2, 1)
    a.b_cond(COND_LE, "eb_put_apply")
    a.fsub_d(5, 2, 1)           # s2 - s1
    a.fdiv_d(4, 1, 5)           # s1 / (s2 - s1)
    a.ldr_d_const(5, "one", 1.0)
    a.fsub_d(4, 5, 4)           # 1 - s1/(s2 - s1)
    a.fmax_d(4, 4, 6)           # max(..., 0)
    a.fmin_d(4, 4, 5)           # min(..., 1)
    a.label("eb_put_apply")
    # d0 = S[i_star] + frac * (S[i_star+1] - S[i_star])
    a.fsub_d(3, 3, 0)
    a.fmadd_d(0, 4, 3, 0)
    a.ret()

    # Call scan: i = M-1 down to 1
    a.label("eb_call_scan")
    a.mov(8, 7)
    a.label("eb_call_loop")
    a.cmp_imm(8, 1)
    a.b_cond(COND_LT, "eb_call_found")
    a.mul(9, 8, 5)
    a.add_reg(9, 1, 9)
    a.ldr_d(0, 9, 0)            # G[i]
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "eb_call_found")
    a.mul(9, 8, 5)
    a.add_reg(9, 0, 9)
    a.ldr_d(1, 9, 0)            # V_am[i]
    a.fsub_d(1, 1, 0)
    a.fcmp_d(1, 7)
    a.b_cond(COND_GT, "eb_call_next")
    a.mov(6, 8)
    a.label("eb_call_next")
    a.sub_imm(8, 8, 1)
    a.b("eb_call_loop")

    a.label("eb_call_found")
    a.cbz(6, "eb_ret_zero")
    a.mul(9, 6, 5)
    a.add_reg(9, 2, 9)
    a.ldr_d(0, 9, 0)            # S[i_star]
    a.cmp_imm(6, 2)
    a.b_cond(COND_LT, "eb_ret_d0")
    a.sub_imm(8, 6, 1)          # i_star - 1
    a.mul(9, 8, 5)
    a.add_reg(8, 0, 9)
    a.ldr_d(1, 8, 0)
    a.add_reg(8, 1, 9)
    a.ldr_d(2, 8, 0)
    a.fsub_d(1, 1, 2)
    a.fmax_d(1, 1, 6)
    a.fsqrt_d(1, 1)             # s1
    a.add_reg(8, 2, 9)
    a.ldr_d(3, 8, 0)            # S[i_star - 1]

    a.sub_imm(8, 6, 2)          # i_star - 2
    a.mul(9, 8, 5)
    a.add_reg(8, 0, 9)
    a.ldr_d(2, 8, 0)
    a.add_reg(8, 1, 9)
    a.ldr_d(4, 8, 0)
    a.fsub_d(2, 2, 4)
    a.fmax_d(2, 2, 6)
    a.fsqrt_d(2, 2)             # s2

    a.ldr_d_const(4, "half", 0.5)
    a.fcmp_d(2, 1)
    a.b_cond(COND_LE, "eb_call_apply")
    a.fsub_d(5, 2, 1)
    a.fdiv_d(4, 1, 5)
    a.ldr_d_const(5, "one", 1.0)
    a.fsub_d(4, 5, 4)
    a.fmax_d(4, 4, 6)
    a.fmin_d(4, 4, 5)
    a.label("eb_call_apply")
    # d0 = S[i_star] - frac * (S[i_star] - S[i_star-1])
    a.fsub_d(3, 0, 3)
    a.fmsub_d(0, 4, 3, 0)
    a.ret()

    a.label("eb_ret_zero")
    a.fmov_d(0, 6)
    a.label("eb_ret_d0")
    a.ret()


def emit_crr_solver(a: Asm):
    """
    solve_crr(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x24=scratch_base) -> x0 (status)

    Scratch buffers (stride 0x80000 = 65,536 doubles each):
      buf0 (+0x00000): V_am[0..N]
      buf1 (+0x80000): V_eu[0..N]
      buf2 (+0x100000): Payoff_even[0..N]
      buf3 (+0x180000): Payoff_odd[0..N]
    """
    a.label("solve_crr")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    a.sub_sp_imm(96)

    a.ldr_d(8, 19, 0)           # S0
    a.ldr_d(9, 19, 8)           # K
    a.ldr_d(10, 19, 16)         # r
    a.ldr_d(11, 19, 24)         # q
    a.ldr_d(12, 19, 32)         # sigma
    a.ldr_d(13, 19, 40)         # T
    a.ldr_x(25, 19, 48)         # opt_type
    a.str_d_sp(8, 24)
    a.str_d_sp(9, 32)
    a.str_x_sp(25, 88)

    # dt = T / N
    a.ucvtf_d_x(0, 21)
    a.fdiv_d(14, 13, 0)
    a.str_d_sp(14, 0)

    # u = exp(sigma * sqrt(dt)), d = 1 / u
    a.fsqrt_d(0, 14)
    a.fmul_d(0, 12, 0)
    a.bl("exp_f64")
    a.fmov_d(15, 0)
    a.str_d_sp(15, 8)
    a.ldr_d_const(1, "one", 1.0)
    a.fdiv_d(1, 1, 15)
    a.str_d_sp(1, 16)
    a.fmul_d(2, 15, 15)
    a.str_d_sp(2, 80)

    # disc = exp(-r * dt)
    a.fneg_d(0, 10)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(12, 0)

    # growth = exp((r - q) * dt)
    a.fsub_d(0, 10, 11)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")

    # p = (growth - d) / (u - d)
    a.ldr_d_sp(1, 16)           # d
    a.ldr_d_sp(2, 8)            # u
    a.fsub_d(3, 0, 1)           # growth - d
    a.fsub_d(4, 2, 1)           # u - d
    a.fdiv_d(3, 3, 4)           # p

    # Strict finiteness (0x7FF) on u, d, disc, p -> EXIT_NONFINITE
    emit_chk_f64_finite(a, 2, 0, 1, "crr_ret_nonfinite")
    emit_chk_f64_finite(a, 1, 0, 1, "crr_ret_nonfinite")
    emit_chk_f64_finite(a, 12, 0, 1, "crr_ret_nonfinite")
    emit_chk_f64_finite(a, 3, 0, 1, "crr_ret_nonfinite")

    # Strict risk-neutral probability domain guard: 0.0 < p < 1.0 -> else EXIT_DOMAIN
    a.fcmp_d_zero(3)
    a.b_cond(COND_LE, "crr_ret_domain")
    a.ldr_d_const(4, "one", 1.0)
    a.fcmp_d(3, 4)
    a.b_cond(COND_GE, "crr_ret_domain")

    a.fsub_d(4, 4, 3)           # 1 - p
    a.fmul_d(13, 12, 3)         # dp = disc * p
    a.fmul_d(14, 12, 4)         # dq = disc * (1 - p)
    a.dup_2d(16, 14)
    a.dup_2d(17, 13)

    # step_log = sigma * sqrt(dt)
    a.ldr_d_sp(0, 0)
    a.fsqrt_d(0, 0)
    a.ldr_d(1, 19, 32)
    a.fmul_d(15, 1, 0)

    a.mov_imm64(0, 1)
    a.and_reg(0, 21, 0)
    a.sub_reg(26, 21, 0)        # N_even
    a.mov_imm64(1, 1)
    a.sub_reg(1, 1, 0)
    a.sub_reg(27, 21, 1)        # N_odd

    a.mov_imm64(10, 0x100000)
    a.add_reg(28, 24, 10)
    a.movz(25, 0)
    a.label("crr_fill_even")
    a.cmp_reg(25, 26)
    a.b_cond(COND_GT, "crr_fill_even_done")
    a.add_reg(0, 25, 25)
    a.sub_reg(0, 0, 26)
    a.scvtf_d_x(0, 0)
    a.fmul_d(0, 0, 15)
    a.bl("exp_f64")
    a.fmul_d(0, 8, 0)
    a.ldr_x_sp(1, 88)
    a.cbnz(1, "crr_ev_call")
    a.fsub_d(0, 9, 0)
    a.b("crr_ev_max")
    a.label("crr_ev_call")
    a.fsub_d(0, 0, 9)
    a.label("crr_ev_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 28, 25)
    a.add_imm(25, 25, 1)
    a.b("crr_fill_even")
    a.label("crr_fill_even_done")

    a.mov_imm64(10, 0x180000)
    a.add_reg(28, 24, 10)
    a.movz(25, 0)
    a.label("crr_fill_odd")
    a.cmp_reg(25, 27)
    a.b_cond(COND_GT, "crr_fill_odd_done")
    a.add_reg(0, 25, 25)
    a.sub_reg(0, 0, 27)
    a.scvtf_d_x(0, 0)
    a.fmul_d(0, 0, 15)
    a.bl("exp_f64")
    a.fmul_d(0, 8, 0)
    a.ldr_x_sp(1, 88)
    a.cbnz(1, "crr_od_call")
    a.fsub_d(0, 9, 0)
    a.b("crr_od_max")
    a.label("crr_od_call")
    a.fsub_d(0, 0, 9)
    a.label("crr_od_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 28, 25)
    a.add_imm(25, 25, 1)
    a.b("crr_fill_odd")
    a.label("crr_fill_odd_done")

    a.mov_imm64(10, 0x100000)
    a.mov_imm64(11, 0x180000)
    a.mov_imm64(0, 1)
    a.tst_reg(21, 0)
    a.b_cond(COND_EQ, "crr_init_even")
    a.add_reg(12, 24, 11)
    a.b("crr_init_copy")
    a.label("crr_init_even")
    a.add_reg(12, 24, 10)
    a.label("crr_init_copy")
    a.mov(10, 24)
    a.mov_imm64(11, 0x80000)
    a.add_reg(11, 24, 11)
    a.add_imm(13, 21, 1)
    a.movz(14, 0)
    a.label("crr_init_loop")
    a.cmp_reg(14, 13)
    a.b_cond(COND_GE, "crr_init_done")
    a.ldr_d_idx(0, 12, 14)
    a.str_d_idx(0, 10, 14)
    a.str_d_idx(0, 11, 14)
    a.add_imm(14, 14, 1)
    a.b("crr_init_loop")
    a.label("crr_init_done")

    a.sub_imm(25, 21, 1)
    a.label("crr_step_loop")
    a.mov_imm64(0, 1)
    a.tst_reg(25, 0)
    a.b_cond(COND_NE, "crr_step_odd")
    a.sub_reg(1, 26, 25)
    a.lsr_imm(1, 1, 1)
    a.mov_imm64(2, 0x100000)
    a.add_reg(12, 24, 2)
    a.add_reg(12, 12, 1, lsl=3)
    a.b("crr_step_body")
    a.label("crr_step_odd")
    a.sub_reg(1, 27, 25)
    a.lsr_imm(1, 1, 1)
    a.mov_imm64(2, 0x180000)
    a.add_reg(12, 24, 2)
    a.add_reg(12, 12, 1, lsl=3)

    a.label("crr_step_body")
    a.mov(10, 24)
    a.mov_imm64(2, 0x80000)
    a.add_reg(11, 24, 2)
    a.add_imm(13, 25, 1)

    a.mov(14, 13)
    a.mov(15, 10)
    a.mov(16, 12)
    a.label("crr_am_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "crr_am_vec2")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldur_q(3, 15, 24)
    a.ldr_q(4, 16, 0)
    a.ldr_q(5, 16, 16)
    a.fmul_2d(0, 0, 16)
    a.fmul_2d(2, 2, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(2, 3, 17)
    a.fmax_2d(0, 0, 4)
    a.fmax_2d(2, 2, 5)
    a.str_q(0, 15, 0)
    a.str_q(2, 15, 16)
    a.add_imm(15, 15, 32)
    a.add_imm(16, 16, 32)
    a.sub_imm(14, 14, 4)
    a.b("crr_am_vec4")

    a.label("crr_am_vec2")
    a.cmp_imm(14, 2)
    a.b_cond(COND_LT, "crr_am_tail")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(4, 16, 0)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.fmax_2d(0, 0, 4)
    a.str_q(0, 15, 0)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.sub_imm(14, 14, 2)

    a.label("crr_am_tail")
    a.cbz(14, "crr_am_done")
    a.ldr_d(0, 15, 0)
    a.ldr_d(1, 15, 8)
    a.ldr_d(4, 16, 0)
    a.fmul_d(0, 0, 14)
    a.fmadd_d(0, 1, 13, 0)
    a.fmax_d(0, 0, 4)
    a.str_d(0, 15, 0)
    a.label("crr_am_done")

    a.mov(14, 13)
    a.mov(15, 11)
    a.label("crr_eu_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "crr_eu_vec2")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldur_q(3, 15, 24)
    a.fmul_2d(0, 0, 16)
    a.fmul_2d(2, 2, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(2, 3, 17)
    a.str_q(0, 15, 0)
    a.str_q(2, 15, 16)
    a.add_imm(15, 15, 32)
    a.sub_imm(14, 14, 4)
    a.b("crr_eu_vec4")

    a.label("crr_eu_vec2")
    a.cmp_imm(14, 2)
    a.b_cond(COND_LT, "crr_eu_tail")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.str_q(0, 15, 0)
    a.add_imm(15, 15, 16)
    a.sub_imm(14, 14, 2)

    a.label("crr_eu_tail")
    a.cbz(14, "crr_eu_done")
    a.ldr_d(0, 15, 0)
    a.ldr_d(1, 15, 8)
    a.fmul_d(0, 0, 14)
    a.fmadd_d(0, 1, 13, 0)
    a.str_d(0, 15, 0)
    a.label("crr_eu_done")

    a.cmp_imm(25, 2)
    a.b_cond(COND_NE, "crr_chk_i1")
    a.ldr_d(0, 24, 0)
    a.ldr_d(1, 24, 8)
    a.ldr_d(2, 24, 16)
    a.str_d_sp(0, 40)
    a.str_d_sp(1, 48)
    a.str_d_sp(2, 56)
    a.b("crr_next_i")

    a.label("crr_chk_i1")
    a.cmp_imm(25, 1)
    a.b_cond(COND_NE, "crr_next_i")
    a.ldr_d(0, 24, 0)
    a.ldr_d(1, 24, 8)
    a.str_d_sp(0, 64)
    a.str_d_sp(1, 72)

    a.label("crr_next_i")
    a.cbz(25, "crr_done")
    a.sub_imm(25, 25, 1)
    a.b("crr_step_loop")

    a.label("crr_done")
    a.ldr_d(0, 24, 0)
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d(1, 1, 0)
    a.fsub_d(2, 0, 1)
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    a.ldr_d_sp(3, 24)
    a.ldr_d_sp(4, 8)
    a.ldr_d_sp(5, 16)
    a.fmul_d(6, 3, 4)
    a.fmul_d(7, 3, 5)
    a.ldr_d_sp(8, 72)
    a.ldr_d_sp(9, 64)
    a.fsub_d(10, 8, 9)
    a.fsub_d(11, 6, 7)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 24)

    a.fmul_d(6, 6, 4)
    a.fmul_d(7, 7, 5)
    a.ldr_d_sp(8, 56)
    a.ldr_d_sp(9, 48)
    a.ldr_d_sp(10, 40)
    a.fsub_d(11, 8, 9)
    a.fsub_d(12, 6, 3)
    a.fdiv_d(11, 11, 12)
    a.fsub_d(12, 9, 10)
    a.fsub_d(13, 3, 7)
    a.fdiv_d(12, 12, 13)
    a.fsub_d(11, 11, 12)
    a.fsub_d(12, 6, 7)
    a.ldr_d_const(13, "half", 0.5)
    a.fmul_d(12, 12, 13)
    a.fdiv_d(11, 11, 12)
    a.str_d(11, 20, 32)

    a.fsub_d(11, 9, 0)
    a.ldr_d_sp(12, 0)
    a.fadd_d(12, 12, 12)
    a.fdiv_d(11, 11, 12)
    a.str_d(11, 20, 40)

    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 48)
    a.label("crr_zero_tail")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "crr_ret_ok")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("crr_zero_tail")

    a.label("crr_ret_ok")
    a.movz(0, EXIT_OK)
    a.b("crr_exit")

    a.label("crr_ret_nonfinite")
    a.movz(0, EXIT_NONFINITE)
    a.b("crr_exit")

    a.label("crr_ret_domain")
    a.movz(0, EXIT_DOMAIN)

    a.label("crr_exit")
    a.add_sp_imm(31, 96)
    a.ldp_d_post_sp(14, 15, 16)
    a.ldp_d_post_sp(12, 13, 16)
    a.ldp_d_post_sp(10, 11, 16)
    a.ldp_d_post_sp(8, 9, 16)
    a.ldp_post_sp(27, 28, 16)
    a.ldp_post_sp(25, 26, 16)
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_trinomial_solver(a: Asm):
    """
    solve_trinomial(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x24=scratch_base) -> x0 (status)

    Exact Kamrad-Ritchken log-space trinomial lattice:
      dx = sigma * sqrt(3 * dt)
      pu = 0.5 * ((sigma^2*dt + nu^2*dt^2)/dx^2 + nu*dt/dx)
      pd = 0.5 * ((sigma^2*dt + nu^2*dt^2)/dx^2 - nu*dt/dx)
      pm = 1 - pu - pd
    Strictly requires 0 < pu, pm, pd < 1 (guaranteed iff |nu|*sqrt(dt) < sqrt(2)*sigma);
    otherwise returns EXIT_DOMAIN (6).
    """
    a.label("solve_trinomial")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    a.sub_sp_imm(80)

    a.ldr_d(8, 19, 0)           # S0
    a.ldr_d(9, 19, 8)           # K
    a.ldr_d(10, 19, 16)         # r
    a.ldr_d(11, 19, 24)         # q
    a.ldr_d(12, 19, 32)         # sigma
    a.ldr_d(13, 19, 40)         # T
    a.ldr_x(26, 19, 48)         # opt_type
    a.str_d_sp(8, 16)
    a.str_d_sp(9, 24)

    a.ucvtf_d_x(0, 21)
    a.fdiv_d(14, 13, 0)         # dt
    a.str_d_sp(14, 0)

    # nu = r - q - 0.5 * sigma^2
    a.fmul_d(0, 12, 12)         # sig2
    a.ldr_d_const(1, "half", 0.5)
    a.fmul_d(2, 0, 1)           # 0.5 * sig2
    a.fsub_d(3, 10, 11)         # r - q
    a.fsub_d(3, 3, 2)           # nu

    # Exact Kamrad-Ritchken spacing: dx = sigma * sqrt(3 * dt)
    a.ldr_d_const(4, "three", 3.0)
    a.fmul_d(4, 4, 14)
    a.fsqrt_d(4, 4)
    a.fmul_d(15, 12, 4)         # dx
    a.str_d_sp(15, 8)

    # nu_dt = nu * dt
    a.fmul_d(4, 3, 14)
    a.fmul_d(5, 0, 14)          # sig2 * dt
    a.fmadd_d(5, 4, 4, 5)       # sig2 * dt + nu_dt^2
    a.fmul_d(6, 15, 15)         # dx^2
    a.fdiv_d(5, 5, 6)           # a_term
    a.fdiv_d(6, 4, 15)          # b_term
    a.fadd_d(11, 5, 6)
    a.fmul_d(11, 11, 1)         # pu
    a.fsub_d(12, 5, 6)
    a.fmul_d(12, 12, 1)         # pd
    a.ldr_d_const(7, "one", 1.0)
    a.fsub_d(13, 7, 11)
    a.fsub_d(13, 13, 12)        # pm

    # disc = exp(-r * dt)
    a.fneg_d(0, 10)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")             # d0 = disc

    # Strict finiteness (0x7FF) on dx, pu, pd, pm, disc -> EXIT_NONFINITE
    emit_chk_f64_finite(a, 15, 1, 2, "tri_ret_nonfinite")
    emit_chk_f64_finite(a, 11, 1, 2, "tri_ret_nonfinite")
    emit_chk_f64_finite(a, 12, 1, 2, "tri_ret_nonfinite")
    emit_chk_f64_finite(a, 13, 1, 2, "tri_ret_nonfinite")
    emit_chk_f64_finite(a, 0, 1, 2, "tri_ret_nonfinite")

    # Strict domain guard: 0.0 < pu, pd, pm < 1.0 -> else EXIT_DOMAIN
    a.ldr_d_const(7, "one", 1.0)
    for reg in (11, 12, 13):
        a.fcmp_d_zero(reg)
        a.b_cond(COND_LE, "tri_ret_domain")
        a.fcmp_d(reg, 7)
        a.b_cond(COND_GE, "tri_ret_domain")

    a.fmul_d(12, 0, 12)         # dpd
    a.fmul_d(13, 0, 13)         # dpm
    a.fmul_d(11, 0, 11)         # dpu
    a.str_d_sp(12, 56)
    a.str_d_sp(13, 64)
    a.str_d_sp(11, 72)
    a.dup_2d(16, 12)
    a.dup_2d(17, 13)
    a.dup_2d(18, 11)

    a.add_reg(27, 21, 21)       # 2 * N
    a.mov_imm64(1, 0x100000)
    a.add_reg(28, 24, 1)        # buf2 (Payoff)
    a.movz(25, 0)               # k = 0 .. 2*N
    a.label("tri_fill_loop")
    a.cmp_reg(25, 27)
    a.b_cond(COND_GT, "tri_fill_done")
    a.sub_reg(0, 25, 21)
    a.scvtf_d_x(0, 0)
    a.fmul_d(0, 0, 15)
    a.bl("exp_f64")
    a.fmul_d(0, 8, 0)
    a.cbnz(26, "tri_pay_call")
    a.fsub_d(0, 9, 0)
    a.b("tri_pay_max")
    a.label("tri_pay_call")
    a.fsub_d(0, 0, 9)
    a.label("tri_pay_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 28, 25)
    a.str_d_idx(0, 24, 25)
    a.mov_imm64(2, 0x80000)
    a.add_reg(2, 24, 2)
    a.str_d_idx(0, 2, 25)
    a.add_imm(25, 25, 1)
    a.b("tri_fill_loop")
    a.label("tri_fill_done")

    a.sub_imm(25, 21, 1)
    a.label("tri_step_loop")
    a.add_reg(13, 25, 25)
    a.add_imm(13, 13, 1)
    a.sub_reg(1, 21, 25)
    a.add_reg(12, 28, 1, lsl=3)

    a.mov(14, 13)
    a.mov(15, 24)
    a.mov(16, 12)
    a.label("tri_am_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "tri_am_vec2")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldur_q(3, 15, 24)
    a.ldr_q(4, 15, 32)
    a.ldr_q(5, 16, 0)
    a.ldr_q(6, 16, 16)
    a.fmul_2d(0, 0, 16)
    a.fmul_2d(7, 2, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(7, 3, 17)
    a.fmla_2d(0, 2, 18)
    a.fmla_2d(7, 4, 18)
    a.fmax_2d(0, 0, 5)
    a.fmax_2d(7, 7, 6)
    a.str_q(0, 15, 0)
    a.str_q(7, 15, 16)
    a.add_imm(15, 15, 32)
    a.add_imm(16, 16, 32)
    a.sub_imm(14, 14, 4)
    a.b("tri_am_vec4")

    a.label("tri_am_vec2")
    a.cmp_imm(14, 2)
    a.b_cond(COND_LT, "tri_am_tail")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldr_q(5, 16, 0)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(0, 2, 18)
    a.fmax_2d(0, 0, 5)
    a.str_q(0, 15, 0)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.sub_imm(14, 14, 2)

    a.label("tri_am_tail")
    a.cbz(14, "tri_am_done")
    a.ldr_d(0, 15, 0)
    a.ldr_d(1, 15, 8)
    a.ldr_d(2, 15, 16)
    a.ldr_d(5, 16, 0)
    a.fmul_d(0, 0, 12)
    a.fmadd_d(0, 1, 13, 0)
    a.fmadd_d(0, 2, 11, 0)
    a.fmax_d(0, 0, 5)
    a.str_d(0, 15, 0)
    a.label("tri_am_done")

    a.mov(14, 13)
    a.mov_imm64(15, 0x80000)
    a.add_reg(15, 24, 15)
    a.label("tri_eu_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "tri_eu_vec2")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldur_q(3, 15, 24)
    a.ldr_q(4, 15, 32)
    a.fmul_2d(0, 0, 16)
    a.fmul_2d(7, 2, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(7, 3, 17)
    a.fmla_2d(0, 2, 18)
    a.fmla_2d(7, 4, 18)
    a.str_q(0, 15, 0)
    a.str_q(7, 15, 16)
    a.add_imm(15, 15, 32)
    a.sub_imm(14, 14, 4)
    a.b("tri_eu_vec4")

    a.label("tri_eu_vec2")
    a.cmp_imm(14, 2)
    a.b_cond(COND_LT, "tri_eu_tail")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(0, 2, 18)
    a.str_q(0, 15, 0)
    a.add_imm(15, 15, 16)
    a.sub_imm(14, 14, 2)

    a.label("tri_eu_tail")
    a.cbz(14, "tri_eu_done")
    a.ldr_d(0, 15, 0)
    a.ldr_d(1, 15, 8)
    a.ldr_d(2, 15, 16)
    a.fmul_d(0, 0, 12)
    a.fmadd_d(0, 1, 13, 0)
    a.fmadd_d(0, 2, 11, 0)
    a.str_d(0, 15, 0)
    a.label("tri_eu_done")

    a.cmp_imm(25, 1)
    a.b_cond(COND_NE, "tri_next_i")
    a.ldr_d(0, 24, 0)
    a.ldr_d(1, 24, 8)
    a.ldr_d(2, 24, 16)
    a.str_d_sp(0, 32)
    a.str_d_sp(1, 40)
    a.str_d_sp(2, 48)

    a.label("tri_next_i")
    a.cbz(25, "tri_done")
    a.sub_imm(25, 25, 1)
    a.b("tri_step_loop")

    a.label("tri_done")
    a.ldr_d(0, 24, 0)
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d(1, 1, 0)
    a.fsub_d(2, 0, 1)
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    a.fmov_d(9, 0)
    a.ldr_d_sp(0, 8)
    a.bl("exp_f64")
    a.ldr_d_sp(3, 16)
    a.fmul_d(10, 3, 0)
    a.fdiv_d(11, 3, 0)
    a.ldr_d_sp(4, 32)
    a.ldr_d_sp(5, 40)
    a.ldr_d_sp(6, 48)

    a.fsub_d(7, 6, 4)
    a.fsub_d(8, 10, 11)
    a.fdiv_d(7, 7, 8)
    a.str_d(7, 20, 24)

    a.fsub_d(12, 6, 5)
    a.fsub_d(13, 10, 3)
    a.fdiv_d(12, 12, 13)
    a.fsub_d(13, 5, 4)
    a.fsub_d(14, 3, 11)
    a.fdiv_d(13, 13, 14)
    a.fsub_d(12, 12, 13)
    a.ldr_d_const(13, "half", 0.5)
    a.fmul_d(8, 8, 13)
    a.fdiv_d(12, 12, 8)
    a.str_d(12, 20, 32)

    a.fsub_d(12, 5, 9)
    a.ldr_d_sp(13, 0)
    a.fdiv_d(12, 12, 13)
    a.str_d(12, 20, 40)

    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 48)
    a.label("tri_zero_tail")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "tri_ret_ok")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("tri_zero_tail")

    a.label("tri_ret_ok")
    a.movz(0, EXIT_OK)
    a.b("tri_exit")

    a.label("tri_ret_nonfinite")
    a.movz(0, EXIT_NONFINITE)
    a.b("tri_exit")

    a.label("tri_ret_domain")
    a.movz(0, EXIT_DOMAIN)

    a.label("tri_exit")
    a.add_sp_imm(31, 80)
    a.ldp_d_post_sp(14, 15, 16)
    a.ldp_d_post_sp(12, 13, 16)
    a.ldp_d_post_sp(10, 11, 16)
    a.ldp_d_post_sp(8, 9, 16)
    a.ldp_post_sp(27, 28, 16)
    a.ldp_post_sp(25, 26, 16)
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_cn_psor_solver(a: Asm):
    """
    solve_cn_psor(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x22=m_space, x23=max_psor_iter, x24=scratch_base) -> x0

    Single-contract Crank-Nicolson Log-Price PDE with PSOR complementarity solver:
      - Strict M-matrix / cell-Peclet check (a <= 0, c <= 0, b > 0, b + a + c > 0)
      - 2-instruction critical-path PSOR reformulation (w0 = 1-omega, wr = omega/b, wa = -omega*a/b, wc = -omega*c/b)
      - Pre-inverted Thomas pivots inv_denom[i] = 1/(b - a*c_prime[i-1]) (zero divisions inside time loop!)
      - Explicit EXIT_CONVERGENCE (9) on PSOR non-convergence & EXIT_NONFINITE (5) on NaN/Inf
      - Smooth-pasting sub-grid free-boundary S*(t_k) interpolation via extract_boundary_strided
    Scratch layout:
      +0x00000: V_am[0..M]
      +0x80000: V_eu[0..M]
      +0x100000: G[0..M]
      +0x180000: S_grid[0..M]
      +0x188000: rhs_am[0..M]
      +0x190000: rhs_eu[0..M]
      +0x198000: c_prime[0..M]
      +0x1A0000: d_prime[0..M]
      +0x1A8000: inv_denom[0..M]
      +0x1B0000: scratch vec reduction temp (16B)
    """
    a.label("solve_cn_psor")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    # Local stack frame: 192 bytes
    # [0]=dt, [8]=dx, [16]=a, [24]=b, [32]=c, [40]=w0, [48]=wr, [56]=wa, [64]=wc
    # [72]=neg_a, [80]=two_minus_b, [88]=neg_c, [96]=inv_dt
    # [104]=max_comp_res, [112]=total_psor_iters, [120]=V_prev_center
    # [128]=opt_type, [136]=next_k, [144]=S_min, [152]=S_max
    # [160]=r, [168]=q, [176]=K, [184]=omega
    a.sub_sp_imm(192)

    a.ldr_d(8, 19, 0)           # S0
    a.ldr_d(9, 19, 8)           # K
    a.ldr_d(10, 19, 16)         # r
    a.ldr_d(11, 19, 24)         # q
    a.ldr_d(12, 19, 32)         # sigma
    a.ldr_d(13, 19, 40)         # T
    a.ldr_x(0, 19, 48)          # opt_type
    a.ldr_d(14, 19, 56)         # omega
    a.str_x_sp(0, 128)
    a.str_d_sp(14, 184)
    a.str_d_sp(10, 160)
    a.str_d_sp(11, 168)
    a.str_d_sp(9, 176)

    a.ldr_d_const(0, "zero", 0.0)
    a.str_d_sp(0, 104)          # max_comp_res = 0.0
    a.movz(1, 0)
    a.str_x_sp(1, 112)          # total_psor_iters = 0
    a.movz(1, 15)
    a.str_x_sp(1, 136)          # next_k = 15
    a.movz(1, 64)
    a.label("pde_zero_b")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "pde_zero_b_done")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("pde_zero_b")
    a.label("pde_zero_b_done")

    a.ucvtf_d_x(0, 21)
    a.fdiv_d(14, 13, 0)         # dt
    a.str_d_sp(14, 0)
    a.ldr_d_const(1, "one", 1.0)
    a.fdiv_d(1, 1, 14)          # inv_dt
    a.str_d_sp(1, 96)

    # x0 = log(S0 / K)
    a.fdiv_d(0, 8, 9)
    a.bl("log_f64")
    a.fmov_d(15, 0)             # x0

    # L = 6*sigma*sqrt(T) + |r-q|*T + 0.5; dx = 2*L/M
    a.fsqrt_d(0, 13)
    a.fmul_d(0, 12, 0)
    a.ldr_d_const(1, "six", 6.0)
    a.fmul_d(0, 0, 1)
    a.fsub_d(1, 10, 11)
    a.fabs_d(1, 1)
    a.fmadd_d(0, 1, 13, 0)
    a.ldr_d_const(1, "half", 0.5)
    a.fadd_d(0, 0, 1)
    a.fadd_d(1, 0, 0)
    a.ucvtf_d_x(2, 22)
    a.fdiv_d(1, 1, 2)           # dx
    a.str_d_sp(1, 8)

    # Compute a, b, c and validate M-matrix / cell-Peclet BEFORE grid build!
    a.fmul_d(0, 12, 12)         # sig2
    a.ldr_d_const(4, "half", 0.5)
    a.fmul_d(2, 0, 4)           # 0.5 * sig2
    a.fsub_d(3, 10, 11)         # r - q
    a.fsub_d(3, 3, 2)           # nu
    a.fmul_d(5, 1, 1)           # dx^2
    a.fdiv_d(6, 2, 5)           # 0.5*sig2/dx^2
    a.fmul_d(7, 3, 4)           # 0.5*nu
    a.fdiv_d(7, 7, 1)           # 0.5*nu/dx
    a.fsub_d(2, 6, 7)           # alpha
    a.fadd_d(3, 6, 7)           # gamma
    a.fdiv_d(6, 0, 5)
    a.fadd_d(6, 6, 10)
    a.fneg_d(6, 6)              # beta

    a.fmul_d(7, 14, 4)          # 0.5*dt
    a.fneg_d(5, 7)              # -0.5*dt
    a.fmul_d(2, 5, 2)           # a
    a.ldr_d_const(4, "one", 1.0)
    a.fmadd_d(6, 5, 6, 4)       # b
    a.fmul_d(3, 5, 3)           # c

    emit_chk_f64_finite(a, 1, 0, 1, "pde_ret_nonfinite")
    emit_chk_f64_finite(a, 2, 0, 1, "pde_ret_nonfinite")
    emit_chk_f64_finite(a, 6, 0, 1, "pde_ret_nonfinite")
    emit_chk_f64_finite(a, 3, 0, 1, "pde_ret_nonfinite")

    # Strict M-matrix / cell-Peclet check: a <= 0, c <= 0, b > 0, b + a + c > 0
    a.fcmp_d_zero(2)
    a.b_cond(COND_GT, "pde_ret_domain")
    a.fcmp_d_zero(3)
    a.b_cond(COND_GT, "pde_ret_domain")
    a.fcmp_d_zero(6)
    a.b_cond(COND_LE, "pde_ret_domain")
    a.fadd_d(7, 6, 2)
    a.fadd_d(7, 7, 3)           # b + a + c
    a.fcmp_d_zero(7)
    a.b_cond(COND_LE, "pde_ret_domain")

    # Precompute algebraic PSOR critical-path weights:
    # w0 = 1 - omega, wr = omega / b, wa = -wr * a, wc = -wr * c
    a.ldr_d_sp(5, 184)          # omega
    a.fsub_d(7, 4, 5)           # w0 = 1 - omega
    a.fdiv_d(5, 5, 6)           # wr = omega / b
    a.fmul_d(0, 5, 2)
    a.fneg_d(0, 0)              # wa = -wr * a
    a.fmul_d(1, 5, 3)
    a.fneg_d(1, 1)              # wc = -wr * c
    a.str_d_sp(2, 16)           # a
    a.str_d_sp(6, 24)           # b
    a.str_d_sp(3, 32)           # c
    a.str_d_sp(7, 40)           # w0
    a.str_d_sp(5, 48)           # wr
    a.str_d_sp(0, 56)           # wa
    a.str_d_sp(1, 64)           # wc

    a.fneg_d(0, 2)              # neg_a
    a.ldr_d_const(1, "two", 2.0)
    a.fsub_d(1, 1, 6)           # two_minus_b
    a.fneg_d(4, 3)              # neg_c
    a.str_d_sp(0, 72)
    a.str_d_sp(1, 80)
    a.str_d_sp(4, 88)

    a.dup_2d(16, 0)             # neg_a
    a.dup_2d(17, 1)             # two_minus_b
    a.dup_2d(18, 4)             # neg_c
    a.dup_2d(19, 2)             # a
    a.dup_2d(20, 6)             # b
    a.dup_2d(21, 3)             # c
    a.ldr_d_sp(0, 96)
    a.dup_2d(22, 0)             # inv_dt

    # Precompute Thomas c_prime[1..M-1] (+0x198000) and inv_denom[1..M-1] (+0x1A8000)
    a.mov_imm64(0, 0x198000)
    a.add_reg(10, 24, 0)        # c_prime
    a.mov_imm64(0, 0x1A8000)
    a.add_reg(11, 24, 0)        # inv_denom
    a.ldr_d_const(4, "one", 1.0)
    a.fdiv_d(5, 4, 6)           # inv_denom[1] = 1 / b
    a.str_d(5, 11, 8)
    a.fmul_d(0, 3, 5)           # c_prime[1] = c * inv_denom[1]
    a.str_d(0, 10, 8)
    a.movz(12, 2)
    a.sub_imm(13, 22, 1)
    a.label("pde_thomas_cp")
    a.cmp_reg(12, 13)
    a.b_cond(COND_GT, "pde_thomas_cp_done")
    a.fmsub_d(1, 2, 0, 6)       # denom = b - a * c_prime[i-1]
    a.fdiv_d(5, 4, 1)           # inv_denom[i] = 1 / denom
    a.str_d_idx(5, 11, 12)
    a.fmul_d(0, 3, 5)           # c_prime[i] = c * inv_denom[i]
    a.str_d_idx(0, 10, 12)
    a.add_imm(12, 12, 1)
    a.b("pde_thomas_cp")
    a.label("pde_thomas_cp_done")

    # Build S_grid, G, V_am, V_eu
    a.lsr_imm(26, 22, 1)        # i0 = M / 2
    a.movz(25, 0)
    a.mov_imm64(1, 0x100000)
    a.add_reg(27, 24, 1)        # G
    a.mov_imm64(1, 0x180000)
    a.add_reg(28, 24, 1)        # S_grid
    a.label("pde_grid_loop")
    a.cmp_reg(25, 22)
    a.b_cond(COND_GT, "pde_grid_done")
    a.sub_reg(0, 25, 26)
    a.scvtf_d_x(0, 0)
    a.ldr_d_sp(1, 8)
    a.fmadd_d(0, 0, 1, 15)
    a.bl("exp_f64")
    a.fmul_d(0, 9, 0)
    a.str_d_idx(0, 28, 25)
    a.ldr_x_sp(1, 128)
    a.cbnz(1, "pde_g_call")
    a.fsub_d(0, 9, 0)
    a.b("pde_g_max")
    a.label("pde_g_call")
    a.fsub_d(0, 0, 9)
    a.label("pde_g_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 27, 25)
    a.str_d_idx(0, 24, 25)
    a.mov_imm64(2, 0x80000)
    a.add_reg(2, 24, 2)
    a.str_d_idx(0, 2, 25)
    a.add_imm(25, 25, 1)
    a.b("pde_grid_loop")
    a.label("pde_grid_done")

    a.ldr_d(0, 28, 0)
    a.str_d_sp(0, 144)          # S_min
    a.ldr_d_idx(0, 28, 22)
    a.str_d_sp(0, 152)          # S_max

    # Keep PSOR weights in callee-saved d8..d11 during time loop!
    a.ldr_d_sp(8, 40)           # d8 = w0
    a.ldr_d_sp(9, 48)           # d9 = wr
    a.ldr_d_sp(10, 56)          # d10 = wa
    a.ldr_d_sp(11, 64)          # d11 = wc
    a.ldr_d_const(15, "psor_tol", 1e-12)

    a.movz(25, 1)
    a.label("pde_time_loop")
    a.cmp_reg(25, 21)
    a.b_cond(COND_GT, "pde_time_done")

    a.cmp_reg(25, 21)
    a.b_cond(COND_NE, "pde_skip_save_prev")
    a.ldr_d_idx(0, 24, 26)
    a.str_d_sp(0, 120)
    a.label("pde_skip_save_prev")

    # 1. NEON .2d RHS assembly for V_am and V_eu
    a.mov_imm64(0, 0x188000)
    a.add_reg(10, 24, 0)
    a.add_imm(10, 10, 8)
    a.mov(11, 24)
    a.sub_imm(12, 22, 1)
    a.label("pde_rhs_am_vec")
    a.cmp_imm(12, 2)
    a.b_cond(COND_LT, "pde_rhs_am_tail")
    a.ldr_q(0, 11, 0)
    a.ldur_q(1, 11, 8)
    a.ldr_q(2, 11, 16)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(0, 2, 18)
    a.stur_q(0, 10, 0)
    a.add_imm(11, 11, 16)
    a.add_imm(10, 10, 16)
    a.sub_imm(12, 12, 2)
    a.b("pde_rhs_am_vec")
    a.label("pde_rhs_am_tail")
    a.cbz(12, "pde_rhs_am_done")
    a.ldr_d(0, 11, 0)
    a.ldr_d(1, 11, 8)
    a.ldr_d(2, 11, 16)
    a.ldr_d_sp(3, 72)
    a.ldr_d_sp(4, 80)
    a.ldr_d_sp(5, 88)
    a.fmul_d(0, 0, 3)
    a.fmadd_d(0, 1, 4, 0)
    a.fmadd_d(0, 2, 5, 0)
    a.str_d(0, 10, 0)
    a.label("pde_rhs_am_done")

    a.mov_imm64(0, 0x190000)
    a.add_reg(10, 24, 0)
    a.add_imm(10, 10, 8)
    a.mov_imm64(0, 0x80000)
    a.add_reg(11, 24, 0)
    a.sub_imm(12, 22, 1)
    a.label("pde_rhs_eu_vec")
    a.cmp_imm(12, 2)
    a.b_cond(COND_LT, "pde_rhs_eu_tail")
    a.ldr_q(0, 11, 0)
    a.ldur_q(1, 11, 8)
    a.ldr_q(2, 11, 16)
    a.fmul_2d(0, 0, 16)
    a.fmla_2d(0, 1, 17)
    a.fmla_2d(0, 2, 18)
    a.stur_q(0, 10, 0)
    a.add_imm(11, 11, 16)
    a.add_imm(10, 10, 16)
    a.sub_imm(12, 12, 2)
    a.b("pde_rhs_eu_vec")
    a.label("pde_rhs_eu_tail")
    a.cbz(12, "pde_rhs_eu_done")
    a.ldr_d(0, 11, 0)
    a.ldr_d(1, 11, 8)
    a.ldr_d(2, 11, 16)
    a.ldr_d_sp(3, 72)
    a.ldr_d_sp(4, 80)
    a.ldr_d_sp(5, 88)
    a.fmul_d(0, 0, 3)
    a.fmadd_d(0, 1, 4, 0)
    a.fmadd_d(0, 2, 5, 0)
    a.str_d(0, 10, 0)
    a.label("pde_rhs_eu_done")

    # 2. Boundary conditions at tau = n * dt
    a.ucvtf_d_x(0, 25)
    a.ldr_d_sp(1, 0)
    a.fmul_d(14, 0, 1)          # tau
    a.ldr_d_sp(0, 160)          # r
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(12, 0)             # disc_r
    a.ldr_d_sp(0, 168)          # q
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(13, 0)             # disc_q

    a.mov_imm64(10, 0x80000)
    a.add_reg(10, 24, 10)       # V_eu
    a.ldr_d_sp(5, 176)          # K
    a.ldr_x_sp(0, 128)          # opt_type
    a.cbnz(0, "pde_bc_call")
    a.ldr_d(0, 27, 0)
    a.str_d(0, 24, 0)
    a.ldr_d_const(1, "zero", 0.0)
    a.str_d_idx(1, 24, 22)
    a.fmul_d(2, 5, 12)
    a.ldr_d_sp(3, 144)          # S_min
    a.fmsub_d(2, 3, 13, 2)
    a.fmax_d(2, 2, 1)
    a.str_d(2, 10, 0)
    a.str_d_idx(1, 10, 22)
    a.b("pde_bc_done")

    a.label("pde_bc_call")
    a.ldr_d_const(1, "zero", 0.0)
    a.str_d(1, 24, 0)
    a.str_d(1, 10, 0)
    a.ldr_d_sp(3, 152)          # S_max
    a.fmul_d(2, 3, 13)
    a.fmsub_d(2, 5, 12, 2)
    a.fmax_d(2, 2, 1)
    a.str_d_idx(2, 10, 22)
    a.ldr_d_idx(4, 27, 22)
    a.fmax_d(4, 4, 2)
    a.str_d_idx(4, 24, 22)

    a.label("pde_bc_done")
    a.mov_imm64(11, 0x188000)
    a.add_reg(11, 24, 11)       # rhs_am
    a.mov_imm64(12, 0x190000)
    a.add_reg(12, 24, 12)       # rhs_eu
    a.ldr_d_sp(6, 16)           # a
    a.ldr_d_sp(7, 32)           # c
    a.sub_imm(13, 22, 1)        # M - 1

    a.ldr_d(0, 12, 8)
    a.ldr_d(1, 10, 0)
    a.fmsub_d(0, 6, 1, 0)
    a.str_d(0, 12, 8)
    a.ldr_d_idx(0, 12, 13)
    a.ldr_d_idx(1, 10, 22)
    a.fmsub_d(0, 7, 1, 0)
    a.str_d_idx(0, 12, 13)

    # 3. 2-instruction critical-path PSOR solver on V_am (d8=w0, d9=wr, d10=wa, d11=wc, d15=1e-12)
    a.movz(14, 0)               # iter = 0
    a.label("pde_psor_iter")
    a.cmp_reg(14, 23)
    a.b_cond(COND_GE, "pde_ret_conv")  # Exhausted max_psor_iter without converging -> EXIT_CONVERGENCE!
    a.add_imm(14, 14, 1)
    a.ldr_d_const(13, "zero", 0.0)     # max_diff = 0.0

    a.add_imm(15, 24, 8)        # &V_am[1]
    a.add_imm(16, 11, 8)        # &rhs_am[1]
    a.add_imm(17, 27, 8)        # &G[1]
    a.mov(0, 13)                # count = M - 1
    a.ldr_d(1, 24, 0)           # d1 = V_am[i-1]
    a.label("pde_psor_sweep")
    a.ldr_d(4, 15, 0)           # V_old
    a.ldr_d(2, 16, 0)           # rhs[i]
    a.ldr_d(3, 15, 8)           # V_am[i+1]
    a.ldr_d(5, 17, 0)           # G[i]
    a.fmul_d(0, 4, 8)           # w0 * V_old           (off critical path)
    a.fmadd_d(0, 2, 9, 0)       # + wr * rhs[i]        (off critical path)
    a.fmadd_d(0, 3, 11, 0)      # + wc * V_am[i+1]     (off critical path)
    a.fmadd_d(0, 1, 10, 0)      # + wa * V_am[i-1]     (CRITICAL PATH: 1 FMA)
    a.fmax_d(1, 0, 5)           # V_new = max(cand, G) (CRITICAL PATH: 1 FMAX)
    a.fsub_d(3, 1, 4)
    a.fabs_d(3, 3)
    a.fmax_d(13, 13, 3)         # max_diff (NaN-propagating)
    a.str_d(1, 15, 0)
    a.add_imm(15, 15, 8)
    a.add_imm(16, 16, 8)
    a.add_imm(17, 17, 8)
    a.sub_imm(0, 0, 1)
    a.cbnz(0, "pde_psor_sweep")

    # Fail fast if max_diff is non-finite (NaN or +-Inf)
    emit_chk_f64_finite(a, 13, 0, 1, "pde_ret_nonfinite")
    a.fcmp_d(13, 15)            # max_diff < 1e-12?
    a.b_cond(COND_MI, "pde_psor_converged")  # Ordered strictly-less-than!
    a.b("pde_psor_iter")

    a.label("pde_psor_converged")
    a.ldr_x_sp(0, 112)
    a.add_reg(0, 0, 14)
    a.str_x_sp(0, 112)

    # 4. NEON .2d Complementarity Residual
    a.ldr_q_const(23, "vzero", 0.0, 0.0)
    a.mov(15, 24)
    a.add_imm(16, 11, 8)
    a.add_imm(17, 27, 8)
    a.mov(0, 13)
    a.label("pde_res_vec")
    a.cmp_imm(0, 2)
    a.b_cond(COND_LT, "pde_res_tail")
    a.ldr_q(0, 15, 0)
    a.ldur_q(1, 15, 8)
    a.ldr_q(2, 15, 16)
    a.ldur_q(3, 16, 0)
    a.ldur_q(4, 17, 0)
    a.fmul_2d(0, 0, 19)
    a.fmla_2d(0, 1, 20)
    a.fmla_2d(0, 2, 21)
    a.fsub_2d(0, 0, 3)
    a.fmul_2d(0, 0, 22)
    a.fsub_2d(1, 1, 4)
    a.fmin_2d(0, 1, 0)
    a.fabs_2d(0, 0)
    a.fmax_2d(23, 23, 0)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.add_imm(17, 17, 16)
    a.sub_imm(0, 0, 2)
    a.b("pde_res_vec")

    a.label("pde_res_tail")
    a.mov_imm64(1, 0x1B0000)
    a.add_reg(1, 24, 1)
    a.str_q(23, 1, 0)
    a.ldr_d(13, 1, 0)
    a.ldr_d(14, 1, 8)
    a.fmax_d(13, 13, 14)

    a.cbz(0, "pde_res_done")
    a.ldr_d(0, 15, 0)
    a.ldr_d(1, 15, 8)
    a.ldr_d(2, 15, 16)
    a.ldr_d(3, 16, 0)
    a.ldr_d(4, 17, 0)
    a.ldr_d_sp(5, 24)
    a.fmul_d(0, 0, 6)
    a.fmadd_d(0, 1, 5, 0)
    a.fmadd_d(0, 2, 7, 0)
    a.fsub_d(0, 0, 3)
    a.ldr_d_sp(5, 96)
    a.fmul_d(0, 0, 5)
    a.fsub_d(1, 1, 4)
    a.fmin_d(0, 1, 0)
    a.fabs_d(0, 0)
    a.fmax_d(13, 13, 0)

    a.label("pde_res_done")
    a.ldr_d_sp(0, 104)
    a.fmax_d(0, 0, 13)
    a.str_d_sp(0, 104)

    # 5. European Thomas solve using pre-inverted pivots inv_denom (+0x1A8000) — zero divisions!
    a.mov_imm64(0, 0x198000)
    a.add_reg(15, 24, 0)        # c_prime
    a.mov_imm64(0, 0x1A0000)
    a.add_reg(16, 24, 0)        # d_prime
    a.mov_imm64(0, 0x1A8000)
    a.add_reg(17, 24, 0)        # inv_denom
    a.ldr_d(0, 12, 8)           # rhs_eu[1]
    a.ldr_d(3, 17, 8)           # inv_denom[1]
    a.fmul_d(0, 0, 3)           # d_prime[1]
    a.str_d(0, 16, 8)
    a.movz(1, 2)
    a.label("pde_th_fwd")
    a.cmp_reg(1, 13)
    a.b_cond(COND_GT, "pde_th_bwd_init")
    a.ldr_d_idx(4, 12, 1)       # rhs_eu[i]
    a.ldr_d_idx(3, 17, 1)       # inv_denom[i]
    a.fmsub_d(4, 6, 0, 4)       # rhs_eu[i] - a * d_prime[i-1]
    a.fmul_d(0, 4, 3)           # * inv_denom[i]
    a.str_d_idx(0, 16, 1)
    a.add_imm(1, 1, 1)
    a.b("pde_th_fwd")

    a.label("pde_th_bwd_init")
    a.str_d_idx(0, 10, 13)
    a.sub_imm(1, 13, 1)
    a.label("pde_th_bwd")
    a.cmp_imm(1, 1)
    a.b_cond(COND_LT, "pde_th_done")
    a.ldr_d_idx(2, 16, 1)
    a.ldr_d_idx(3, 15, 1)
    a.fmsub_d(0, 3, 0, 2)
    a.str_d_idx(0, 10, 1)
    a.sub_imm(1, 1, 1)
    a.b("pde_th_bwd")
    a.label("pde_th_done")

    # 6. Sample interpolated free boundary S*(t_k)
    a.label("pde_chk_boundary")
    a.ldr_x_sp(1, 136)
    a.cmp_imm(1, 0)
    a.b_cond(COND_LT, "pde_next_step")
    a.mul(2, 1, 21)
    a.lsr_imm(2, 2, 4)
    a.sub_reg(2, 21, 2)
    a.cmp_reg(25, 2)
    a.b_cond(COND_NE, "pde_next_step")

    a.mov(0, 24)                # V_am
    a.mov(1, 27)                # G
    a.mov(2, 28)                # S_grid
    a.mov(3, 22)                # M
    a.ldr_x_sp(4, 128)          # opt_type
    a.movz(5, 8)                # stride = 8 bytes
    a.bl("extract_boundary_strided")

    a.ldr_x_sp(1, 136)
    a.lsl_imm(2, 1, 3)
    a.add_imm(2, 2, 64)
    a.add_reg(2, 20, 2)
    a.str_d(0, 2, 0)
    a.sub_imm(1, 1, 1)
    a.str_x_sp(1, 136)
    a.b("pde_chk_boundary")

    a.label("pde_next_step")
    a.add_imm(25, 25, 1)
    a.b("pde_time_loop")

    a.label("pde_time_done")
    a.ldr_d_idx(0, 24, 26)
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d_idx(1, 1, 26)
    a.fsub_d(2, 0, 1)
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    a.sub_imm(2, 26, 1)
    a.add_imm(3, 26, 1)
    a.ldr_d_idx(4, 24, 2)
    a.ldr_d_idx(5, 24, 3)
    a.ldr_d_idx(6, 28, 2)
    a.ldr_d_idx(7, 28, 26)
    a.ldr_d_idx(8, 28, 3)

    a.fsub_d(10, 5, 4)
    a.fsub_d(11, 8, 6)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 24)

    a.fsub_d(12, 5, 0)
    a.fsub_d(13, 8, 7)
    a.fdiv_d(12, 12, 13)
    a.fsub_d(13, 0, 4)
    a.fsub_d(14, 7, 6)
    a.fdiv_d(13, 13, 14)
    a.fsub_d(12, 12, 13)
    a.ldr_d_const(13, "half", 0.5)
    a.fmul_d(11, 11, 13)
    a.fdiv_d(12, 12, 11)
    a.str_d(12, 20, 32)

    a.ldr_d_sp(10, 120)
    a.fsub_d(10, 10, 0)
    a.ldr_d_sp(11, 0)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 40)

    a.ldr_d_sp(10, 104)
    a.str_d(10, 20, 48)
    a.ldr_x_sp(0, 112)
    a.ucvtf_d_x(10, 0)
    a.ucvtf_d_x(11, 21)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 56)

    a.movz(0, EXIT_OK)
    a.b("pde_exit")

    a.label("pde_ret_nonfinite")
    a.movz(0, EXIT_NONFINITE)
    a.b("pde_exit")

    a.label("pde_ret_domain")
    a.movz(0, EXIT_DOMAIN)
    a.b("pde_exit")

    a.label("pde_ret_conv")
    a.movz(0, EXIT_CONVERGENCE)

    a.label("pde_exit")
    a.add_sp_imm(31, 192)
    a.ldp_d_post_sp(14, 15, 16)
    a.ldp_d_post_sp(12, 13, 16)
    a.ldp_d_post_sp(10, 11, 16)
    a.ldp_d_post_sp(8, 9, 16)
    a.ldp_post_sp(27, 28, 16)
    a.ldp_post_sp(25, 26, 16)
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_cn_psor_pair_solver(a: Asm):
    """
    solve_cn_psor_pair(x19=rec_in_0, x20=rec_out_0, x21=n_steps, x22=m_space, x23=max_psor_iter, x24=scratch_base) -> x0

    Two-contract NEON .2d cross-contract SoA batched Crank-Nicolson PSOR engine:
      - Lane 0 = contract at [x19 + 0] -> output at [x20 + 0]
      - Lane 1 = contract at [x19 + 64] -> output at [x20 + 192]
      - ALL FOUR O(N*M) / O(N*I*M) hot loops run 100% 16-byte-aligned NEON .2d across both contracts:
        1. RHS assembly (V_am & V_eu)
        2. 2-op critical-path PSOR projected Gauss-Seidel sweep (fmla.2d + fmax.2d!)
        3. Complementarity residual
        4. Pre-inverted Thomas European solve (zero divisions!)
      - Per-lane convergence tracking, M-matrix validation, NaN fail-fast, and smooth-pasting S*(t_k).

    Scratch layout (each array holds M+1 16-byte .2d pairs, stride 0x10000 = 64 KiB):
      +0x00000: V_am       +0x10000: V_eu        +0x20000: G          +0x30000: S_grid
      +0x40000: rhs_am     +0x50000: rhs_eu      +0x60000: c_prime    +0x70000: inv_denom
      +0x80000: d_prime    +0x90000: state block (x28 = x24 + 0x90000)

    State block offsets from x28:
      0x00: v_neg_a        0x10: v_two_minus_b   0x20: v_neg_c        0x30: v_a
      0x40: v_b            0x50: v_c             0x60: v_inv_dt       0x70: v_w0
      0x80: v_wr           0x90: v_wa            0xA0: v_wc           0xB0: v_dt
      0xC0: v_max_comp     0xD0: v_prev_center   0xE0: v_tmp          0xF0: S_min
      0x100: S_max         0x110: K              0x120: r             0x130: q
      0x140: opt_type[2]   0x150: total_iters[2] 0x160: next_k        0x168: conv0
      0x170: conv1
    """
    a.label("solve_cn_psor_pair")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)

    a.mov_imm64(0, 0x90000)
    a.add_reg(28, 24, 0)        # x28 = state block base
    a.lsr_imm(26, 22, 1)        # x26 = i0 = M / 2

    # Zero state accumulators & both output boundary tails
    a.ldr_q_const(0, "vzero", 0.0, 0.0)
    a.str_q(0, 28, 0xC0)        # v_max_comp = [0, 0]
    a.movz(1, 0)
    a.str_x(1, 28, 0x150)       # total_iters[0] = 0
    a.str_x(1, 28, 0x158)       # total_iters[1] = 0
    a.movz(1, 15)
    a.str_x(1, 28, 0x160)       # next_k = 15

    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 64)
    a.label("p2_zero_b")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "p2_zero_b_done")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(2, 2, REC_OUT_SIZE)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("p2_zero_b")
    a.label("p2_zero_b_done")

    # Setup loop for lane = 0, 1 (x25 = lane in {0, 1})
    a.movz(25, 0)
    a.label("p2_setup_lane")
    a.cmp_imm(25, 2)
    a.b_cond(COND_GE, "p2_setup_done")
    # x27 = rec_in_ptr = x19 + lane * 64
    a.lsl_imm(0, 25, 6)
    a.add_reg(27, 19, 0)
    # x29 = lane * 8 (byte offset within 16-byte pair!)
    a.lsl_imm(29, 25, 3)

    a.ldr_d(8, 27, 0)           # S0
    a.ldr_d(9, 27, 8)           # K
    a.ldr_d(10, 27, 16)         # r
    a.ldr_d(11, 27, 24)         # q
    a.ldr_d(12, 27, 32)         # sigma
    a.ldr_d(13, 27, 40)         # T
    a.ldr_x(0, 27, 48)          # opt_type
    a.ldr_d(14, 27, 56)         # omega

    # Store K, r, q, opt_type in state block
    a.add_reg(1, 28, 29)
    a.str_d(9, 1, 0x110)
    a.str_d(10, 1, 0x120)
    a.str_d(11, 1, 0x130)
    a.str_x(0, 1, 0x140)

    # dt = T / N, inv_dt = 1 / dt
    a.ucvtf_d_x(0, 21)
    a.fdiv_d(15, 13, 0)         # d15 = dt
    a.str_d(15, 1, 0xB0)
    a.ldr_d_const(2, "one", 1.0)
    a.fdiv_d(2, 2, 15)          # inv_dt
    a.str_d(2, 1, 0x60)

    # L = 6*sig*sqrt(T) + |r-q|*T + 0.5; dx = 2*L/M
    a.fsqrt_d(0, 13)
    a.fmul_d(0, 12, 0)
    a.ldr_d_const(2, "six", 6.0)
    a.fmul_d(0, 0, 2)
    a.fsub_d(2, 10, 11)
    a.fabs_d(2, 2)
    a.fmadd_d(0, 2, 13, 0)
    a.ldr_d_const(2, "half", 0.5)
    a.fadd_d(0, 0, 2)
    a.fadd_d(0, 0, 0)
    a.ucvtf_d_x(2, 22)
    a.fdiv_d(7, 0, 2)           # d7 = dx

    # Compute a, b, c
    a.fmul_d(0, 12, 12)         # sig2
    a.ldr_d_const(4, "half", 0.5)
    a.fmul_d(2, 0, 4)           # 0.5*sig2
    a.fsub_d(3, 10, 11)         # r - q
    a.fsub_d(3, 3, 2)           # nu
    a.fmul_d(5, 7, 7)           # dx^2
    a.fdiv_d(6, 2, 5)           # 0.5*sig2/dx^2
    a.fmul_d(2, 3, 4)           # 0.5*nu
    a.fdiv_d(2, 2, 7)           # 0.5*nu/dx
    a.fsub_d(3, 6, 2)           # alpha
    a.fadd_d(2, 6, 2)           # gamma
    a.fdiv_d(6, 0, 5)
    a.fadd_d(6, 6, 10)
    a.fneg_d(6, 6)              # beta

    a.fmul_d(5, 15, 4)          # 0.5*dt
    a.fneg_d(5, 5)              # -0.5*dt
    a.fmul_d(3, 5, 3)           # d3 = a
    a.ldr_d_const(4, "one", 1.0)
    a.fmadd_d(6, 5, 6, 4)       # d6 = b
    a.fmul_d(2, 5, 2)           # d2 = c

    # Finiteness + M-matrix / cell-Peclet check
    emit_chk_f64_finite(a, 7, 0, 2, "p2_ret_nonfinite")
    emit_chk_f64_finite(a, 3, 0, 2, "p2_ret_nonfinite")
    emit_chk_f64_finite(a, 6, 0, 2, "p2_ret_nonfinite")
    emit_chk_f64_finite(a, 2, 0, 2, "p2_ret_nonfinite")

    a.fcmp_d_zero(3)
    a.b_cond(COND_GT, "p2_ret_domain")
    a.fcmp_d_zero(2)
    a.b_cond(COND_GT, "p2_ret_domain")
    a.fcmp_d_zero(6)
    a.b_cond(COND_LE, "p2_ret_domain")
    a.fadd_d(5, 6, 3)
    a.fadd_d(5, 5, 2)
    a.fcmp_d_zero(5)
    a.b_cond(COND_LE, "p2_ret_domain")

    # Store all coefficients for this lane into state block [x28 + x29 + ...]
    a.add_reg(1, 28, 29)
    a.str_d(3, 1, 0x30)         # a
    a.str_d(6, 1, 0x40)         # b
    a.str_d(2, 1, 0x50)         # c
    a.fneg_d(0, 3)
    a.str_d(0, 1, 0x00)         # neg_a
    a.ldr_d_const(0, "two", 2.0)
    a.fsub_d(0, 0, 6)
    a.str_d(0, 1, 0x10)         # two_minus_b
    a.fneg_d(0, 2)
    a.str_d(0, 1, 0x20)         # neg_c

    # PSOR weights: w0 = 1 - omega, wr = omega / b, wa = -wr*a, wc = -wr*c
    a.fsub_d(0, 4, 14)
    a.str_d(0, 1, 0x70)         # w0
    a.fdiv_d(5, 14, 6)
    a.str_d(5, 1, 0x80)         # wr
    a.fmul_d(0, 5, 3)
    a.fneg_d(0, 0)
    a.str_d(0, 1, 0x90)         # wa
    a.fmul_d(0, 5, 2)
    a.fneg_d(0, 0)
    a.str_d(0, 1, 0xA0)         # wc

    # Precompute Thomas c_prime (+0x60000) & inv_denom (+0x70000) for this lane (stride 16)
    a.mov_imm64(10, 0x60000)
    a.add_reg(10, 24, 10)
    a.add_reg(10, 10, 29)       # c_prime + lane*8
    a.mov_imm64(11, 0x70000)
    a.add_reg(11, 24, 11)
    a.add_reg(11, 11, 29)       # inv_denom + lane*8
    a.fdiv_d(5, 4, 6)           # inv_denom[1] = 1/b
    a.str_d(5, 11, 16)
    a.fmul_d(0, 2, 5)           # c_prime[1] = c/b
    a.str_d(0, 10, 16)
    a.movz(12, 2)
    a.sub_imm(13, 22, 1)
    a.label("p2_th_cp")
    a.cmp_reg(12, 13)
    a.b_cond(COND_GT, "p2_th_cp_done")
    a.fmsub_d(1, 3, 0, 6)       # denom = b - a*c_prime[i-1]
    a.fdiv_d(5, 4, 1)
    a.lsl_imm(14, 12, 4)        # i * 16
    a.add_reg(15, 11, 14)
    a.str_d(5, 15, 0)
    a.fmul_d(0, 2, 5)
    a.add_reg(15, 10, 14)
    a.str_d(0, 15, 0)
    a.add_imm(12, 12, 1)
    a.b("p2_th_cp")
    a.label("p2_th_cp_done")

    # Build S_grid (+0x30000), G (+0x20000), V_am (+0x00000), V_eu (+0x10000) for this lane!
    # Keep dx in d14, x0 in d15, K in d9!
    a.fmov_d(14, 7)             # d14 = dx
    a.fdiv_d(0, 8, 9)
    a.bl("log_f64")
    a.fmov_d(15, 0)             # d15 = x0

    # Keep opt_type in x27 (rec_in no longer needed for this lane)
    a.ldr_x(27, 27, 48)
    a.movz(10, 0)               # i = 0..M
    a.label("p2_grid_loop")
    a.cmp_reg(10, 22)
    a.b_cond(COND_GT, "p2_grid_done")
    a.sub_reg(0, 10, 26)        # i - M/2
    a.scvtf_d_x(0, 0)
    a.fmadd_d(0, 0, 14, 15)     # x_i = x0 + (i - M/2)*dx
    a.bl("exp_f64")
    a.fmul_d(0, 9, 0)           # S_i = K * exp(x_i)
    a.lsl_imm(11, 10, 4)        # i * 16
    a.add_reg(11, 11, 29)       # i * 16 + lane * 8
    a.mov_imm64(12, 0x30000)
    a.add_reg(12, 24, 12)
    a.add_reg(12, 12, 11)
    a.str_d(0, 12, 0)           # S_grid[i][lane]

    a.cbnz(27, "p2_g_call")
    a.fsub_d(0, 9, 0)
    a.b("p2_g_max")
    a.label("p2_g_call")
    a.fsub_d(0, 0, 9)
    a.label("p2_g_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)

    a.add_reg(12, 24, 11)
    a.str_d(0, 12, 0)           # V_am[i][lane]
    a.mov_imm64(12, 0x10000)
    a.add_reg(12, 24, 12)
    a.add_reg(12, 12, 11)
    a.str_d(0, 12, 0)           # V_eu[i][lane]
    a.mov_imm64(12, 0x20000)
    a.add_reg(12, 24, 12)
    a.add_reg(12, 12, 11)
    a.str_d(0, 12, 0)           # G[i][lane]

    a.add_imm(10, 10, 1)
    a.b("p2_grid_loop")
    a.label("p2_grid_done")

    # Save S_min = S_grid[0][lane], S_max = S_grid[M][lane]
    a.mov_imm64(12, 0x30000)
    a.add_reg(12, 24, 12)
    a.add_reg(12, 12, 29)
    a.ldr_d(0, 12, 0)
    a.add_reg(1, 28, 29)
    a.str_d(0, 1, 0xF0)         # S_min[lane]
    a.lsl_imm(2, 22, 4)
    a.add_reg(12, 12, 2)
    a.ldr_d(0, 12, 0)
    a.str_d(0, 1, 0x100)        # S_max[lane]

    a.add_imm(25, 25, 1)
    a.b("p2_setup_lane")

    a.label("p2_setup_done")
    # Load ALL 11 NEON .2d vector constants into v16..v26 ONCE for the entire time loop!
    # (Preserved across exp_f64 and extract_boundary_strided!)
    a.ldr_q(16, 28, 0x70)       # v16 = w0
    a.ldr_q(17, 28, 0x80)       # v17 = wr
    a.ldr_q(18, 28, 0x90)       # v18 = wa
    a.ldr_q(19, 28, 0xA0)       # v19 = wc
    a.ldr_q(20, 28, 0x30)       # v20 = a
    a.ldr_q(21, 28, 0x40)       # v21 = b
    a.ldr_q(22, 28, 0x50)       # v22 = c
    a.ldr_q(23, 28, 0x60)       # v23 = inv_dt
    a.ldr_q(24, 28, 0x00)       # v24 = neg_a
    a.ldr_q(25, 28, 0x10)       # v25 = two_minus_b
    a.ldr_q(26, 28, 0x20)       # v26 = neg_c
    a.ldr_d_const(15, "psor_tol", 1e-12)

    # Time stepping loop: n = 1 .. N (x25 = n)
    a.movz(25, 1)
    a.label("p2_time_loop")
    a.cmp_reg(25, 21)
    a.b_cond(COND_GT, "p2_time_done")

    # Save V_am[i0] before final step n == N for Theta
    a.cmp_reg(25, 21)
    a.b_cond(COND_NE, "p2_skip_prev")
    a.lsl_imm(0, 26, 4)         # i0 * 16
    a.add_reg(0, 24, 0)
    a.ldr_q(0, 0, 0)
    a.str_q(0, 28, 0xD0)        # v_prev_center
    a.label("p2_skip_prev")

    # 1. NEON .2d RHS assembly for BOTH contracts simultaneously (100% 16B aligned!)
    # Interior i = 1 .. M-1
    a.mov(10, 24)               # &V_am[0]
    a.mov_imm64(0, 0x10000)
    a.add_reg(11, 24, 0)        # &V_eu[0]
    a.mov_imm64(0, 0x40000)
    a.add_reg(12, 24, 0)
    a.add_imm(12, 12, 16)       # &rhs_am[1]
    a.mov_imm64(0, 0x50000)
    a.add_reg(13, 24, 0)
    a.add_imm(13, 13, 16)       # &rhs_eu[1]
    a.sub_imm(14, 22, 1)        # count = M - 1
    a.label("p2_rhs_loop")
    a.ldr_q(0, 10, 0)           # V_am[i-1]
    a.ldr_q(1, 10, 16)          # V_am[i]
    a.ldr_q(2, 10, 32)          # V_am[i+1]
    a.ldr_q(3, 11, 0)           # V_eu[i-1]
    a.ldr_q(4, 11, 16)          # V_eu[i]
    a.ldr_q(5, 11, 32)          # V_eu[i+1]
    a.fmul_2d(0, 0, 24)
    a.fmul_2d(3, 3, 24)
    a.fmla_2d(0, 1, 25)
    a.fmla_2d(3, 4, 25)
    a.fmla_2d(0, 2, 26)
    a.fmla_2d(3, 5, 26)
    a.str_q(0, 12, 0)
    a.str_q(3, 13, 0)
    a.add_imm(10, 10, 16)
    a.add_imm(11, 11, 16)
    a.add_imm(12, 12, 16)
    a.add_imm(13, 13, 16)
    a.sub_imm(14, 14, 1)
    a.cbnz(14, "p2_rhs_loop")

    # 2. Boundary conditions for lane 0 and lane 1 (x27 = lane in {0, 1})
    a.movz(27, 0)
    a.label("p2_bc_lane")
    a.cmp_imm(27, 2)
    a.b_cond(COND_GE, "p2_bc_all_done")
    a.lsl_imm(29, 27, 3)        # lane * 8
    a.add_reg(10, 28, 29)       # state + lane*8

    a.ucvtf_d_x(0, 25)          # n
    a.ldr_d(1, 10, 0xB0)        # dt
    a.fmul_d(14, 0, 1)          # tau
    a.ldr_d(0, 10, 0x120)       # r
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(12, 0)             # disc_r
    a.ldr_d(0, 10, 0x130)       # q
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(13, 0)             # disc_q

    a.add_reg(10, 28, 29)       # reload state + lane*8
    a.ldr_d(8, 10, 0x110)       # K
    a.ldr_x(0, 10, 0x140)       # opt_type

    # Pointers for V_am (+0), V_eu (+0x10000), G (+0x20000) with lane offset
    a.add_reg(11, 24, 29)       # V_am[0][lane]
    a.mov_imm64(1, 0x10000)
    a.add_reg(12, 24, 1)
    a.add_reg(12, 12, 29)       # V_eu[0][lane]
    a.mov_imm64(1, 0x20000)
    a.add_reg(13, 24, 1)
    a.add_reg(13, 13, 29)       # G[0][lane]
    a.lsl_imm(14, 22, 4)        # M * 16

    a.cbnz(0, "p2_bc_call")
    # Put BCs
    a.ldr_d(0, 13, 0)           # G[0]
    a.str_d(0, 11, 0)           # V_am[0] = G[0]
    a.ldr_d_const(1, "zero", 0.0)
    a.add_reg(2, 11, 14)
    a.str_d(1, 2, 0)            # V_am[M] = 0
    a.fmul_d(2, 8, 12)          # K * disc_r
    a.ldr_d(3, 10, 0xF0)        # S_min
    a.fmsub_d(2, 3, 13, 2)
    a.fmax_d(2, 2, 1)
    a.str_d(2, 12, 0)           # V_eu[0]
    a.add_reg(2, 12, 14)
    a.str_d(1, 2, 0)            # V_eu[M] = 0
    a.b("p2_bc_lane_next")

    a.label("p2_bc_call")
    a.ldr_d_const(1, "zero", 0.0)
    a.str_d(1, 11, 0)           # V_am[0] = 0
    a.str_d(1, 12, 0)           # V_eu[0] = 0
    a.ldr_d(3, 10, 0x100)       # S_max
    a.fmul_d(2, 3, 13)          # S_max * disc_q
    a.fmsub_d(2, 8, 12, 2)
    a.fmax_d(2, 2, 1)           # V_eu[M]
    a.add_reg(4, 12, 14)
    a.str_d(2, 4, 0)
    a.add_reg(4, 13, 14)
    a.ldr_d(4, 4, 0)            # G[M]
    a.fmax_d(4, 4, 2)           # V_am[M]
    a.add_reg(5, 11, 14)
    a.str_d(4, 5, 0)

    a.label("p2_bc_lane_next")
    a.add_imm(27, 27, 1)
    a.b("p2_bc_lane")

    a.label("p2_bc_all_done")
    # Subtract boundary contributions from rhs_eu[1] and rhs_eu[M-1] in NEON .2d!
    a.mov_imm64(0, 0x10000)
    a.add_reg(10, 24, 0)        # V_eu
    a.mov_imm64(0, 0x50000)
    a.add_reg(11, 24, 0)        # rhs_eu
    a.ldr_q(0, 11, 16)          # rhs_eu[1]
    a.ldr_q(1, 10, 0)           # V_eu[0]
    a.fmls_2d(0, 20, 1)         # rhs_eu[1] -= a * V_eu[0]
    a.str_q(0, 11, 16)

    a.sub_imm(12, 22, 1)        # M - 1
    a.lsl_imm(13, 12, 4)        # (M-1)*16
    a.add_reg(14, 11, 13)
    a.ldr_q(0, 14, 0)           # rhs_eu[M-1]
    a.add_reg(15, 10, 13)
    a.ldr_q(1, 15, 16)          # V_eu[M]
    a.fmls_2d(0, 22, 1)         # rhs_eu[M-1] -= c * V_eu[M]
    a.str_q(0, 14, 0)

    # 3. 2-Contract NEON .2d PSOR Projected Gauss-Seidel Sweep!
    # v16=w0, v17=wr, v18=wa, v19=wc; v1=V_am[i-1]; v13=max_diff_vec
    a.movz(0, 0)
    a.str_x(0, 28, 0x168)       # conv0 = 0
    a.str_x(0, 28, 0x170)       # conv1 = 0
    a.movz(14, 0)               # iter = 0

    a.mov_imm64(0, 0x40000)
    a.add_reg(11, 24, 0)        # rhs_am
    a.mov_imm64(0, 0x20000)
    a.add_reg(10, 24, 0)        # G

    a.label("p2_psor_iter")
    a.cmp_reg(14, 23)
    a.b_cond(COND_GE, "p2_ret_conv")
    a.add_imm(14, 14, 1)
    a.ldr_q_const(13, "vzero", 0.0, 0.0)  # v13.2d = max_diff = [0, 0]

    a.add_imm(15, 24, 16)       # &V_am[1]
    a.add_imm(16, 11, 16)       # &rhs_am[1]
    a.add_imm(17, 10, 16)       # &G[1]
    a.mov(0, 12)                # count = M - 1
    a.ldr_q(1, 24, 0)           # v1 = V_am[0]
    a.label("p2_psor_sweep")
    a.ldr_q(4, 15, 0)           # V_old
    a.ldr_q(2, 16, 0)           # rhs[i]
    a.ldr_q(3, 15, 16)          # V_am[i+1]
    a.ldr_q(5, 17, 0)           # G[i]
    a.fmul_2d(0, 4, 16)         # w0 * V_old           (off critical path)
    a.fmla_2d(0, 2, 17)         # + wr * rhs[i]        (off critical path)
    a.fmla_2d(0, 3, 19)         # + wc * V_am[i+1]     (off critical path)
    a.fmla_2d(0, 1, 18)         # + wa * V_am[i-1]     (CRITICAL PATH: 1 FMA!)
    a.fmax_2d(1, 0, 5)          # V_new = max(cand, G) (CRITICAL PATH: 1 FMAX!)
    a.fsub_2d(3, 1, 4)
    a.fabs_2d(3, 3)
    a.fmax_2d(13, 13, 3)        # max_diff (NaN-propagating)
    a.str_q(1, 15, 0)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.add_imm(17, 17, 16)
    a.sub_imm(0, 0, 1)
    a.cbnz(0, "p2_psor_sweep")

    # Extract per-lane max_diff via state+0xE0, check 0x7FF finiteness, update conv0/conv1 & iters0/iters1
    a.str_q(13, 28, 0xE0)
    a.ldr_d(0, 28, 0xE0)        # max_diff_0
    a.ldr_d(1, 28, 0xE8)        # max_diff_1
    emit_chk_f64_finite(a, 0, 2, 3, "p2_ret_nonfinite")
    emit_chk_f64_finite(a, 1, 2, 3, "p2_ret_nonfinite")

    # Lane 0 convergence check
    a.ldr_x(2, 28, 0x168)       # conv0
    a.cbnz(2, "p2_chk_c1")
    a.ldr_x(3, 28, 0x150)
    a.add_imm(3, 3, 1)
    a.str_x(3, 28, 0x150)       # total_iters[0]++
    a.fcmp_d(0, 15)             # max_diff_0 < 1e-12?
    a.b_cond(COND_PL, "p2_chk_c1")
    a.movz(2, 1)
    a.str_x(2, 28, 0x168)       # conv0 = 1

    # Lane 1 convergence check
    a.label("p2_chk_c1")
    a.ldr_x(3, 28, 0x170)       # conv1
    a.cbnz(3, "p2_chk_both")
    a.ldr_x(4, 28, 0x158)
    a.add_imm(4, 4, 1)
    a.str_x(4, 28, 0x158)       # total_iters[1]++
    a.fcmp_d(1, 15)             # max_diff_1 < 1e-12?
    a.b_cond(COND_PL, "p2_chk_both")
    a.movz(3, 1)
    a.str_x(3, 28, 0x170)       # conv1 = 1

    a.label("p2_chk_both")
    a.and_reg(4, 2, 3)          # conv0 & conv1
    a.cbz(4, "p2_psor_iter")

    # 4. 2-Contract NEON .2d Complementarity Residual (100% 16B aligned!)
    a.ldr_q(13, 28, 0xC0)       # v_max_comp
    a.mov(15, 24)               # &V_am[0]
    a.add_imm(16, 11, 16)       # &rhs_am[1]
    a.add_imm(17, 10, 16)       # &G[1]
    a.mov(0, 12)                # count = M - 1
    a.label("p2_res_loop")
    a.ldr_q(0, 15, 0)           # V[i-1]
    a.ldr_q(1, 15, 16)          # V[i]
    a.ldr_q(2, 15, 32)          # V[i+1]
    a.ldr_q(3, 16, 0)           # rhs[i]
    a.ldr_q(4, 17, 0)           # G[i]
    a.fmul_2d(0, 0, 20)         # a * V[i-1]
    a.fmla_2d(0, 1, 21)         # + b * V[i]
    a.fmla_2d(0, 2, 22)         # + c * V[i+1]
    a.fsub_2d(0, 0, 3)          # A*V - rhs
    a.fmul_2d(0, 0, 23)         # * inv_dt
    a.fsub_2d(1, 1, 4)          # V[i] - G[i]
    a.fmin_2d(0, 1, 0)
    a.fabs_2d(0, 0)
    a.fmax_2d(13, 13, 0)
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.add_imm(17, 17, 16)
    a.sub_imm(0, 0, 1)
    a.cbnz(0, "p2_res_loop")
    a.str_q(13, 28, 0xC0)

    # 5. 2-Contract NEON .2d Thomas European Solve (pre-inverted pivots, ZERO divisions!)
    a.mov_imm64(0, 0x50000)
    a.add_reg(11, 24, 0)        # rhs_eu
    a.mov_imm64(0, 0x60000)
    a.add_reg(15, 24, 0)        # c_prime
    a.mov_imm64(0, 0x70000)
    a.add_reg(16, 24, 0)        # inv_denom
    a.mov_imm64(0, 0x80000)
    a.add_reg(17, 24, 0)        # d_prime

    # d_prime[1] = rhs_eu[1] * inv_denom[1]
    a.ldr_q(0, 11, 16)
    a.ldr_q(1, 16, 16)
    a.fmul_2d(0, 0, 1)
    a.str_q(0, 17, 16)

    # Forward sweep: i = 2 .. M-1 (walk pointers by +16)
    a.add_imm(1, 11, 32)        # &rhs_eu[2]
    a.add_imm(2, 16, 32)        # &inv_denom[2]
    a.add_imm(3, 17, 32)        # &d_prime[2]
    a.sub_imm(4, 12, 1)         # count = M - 2
    a.label("p2_th_fwd")
    a.ldr_q(1, 1, 0)            # rhs_eu[i]
    a.ldr_q(2, 2, 0)            # inv_denom[i]
    a.fmls_2d(1, 20, 0)         # rhs_eu[i] - a * d_prime[i-1]
    a.fmul_2d(0, 1, 2)          # d_prime[i] = (...) * inv_denom[i]
    a.str_q(0, 3, 0)
    a.add_imm(1, 1, 16)
    a.add_imm(2, 2, 16)
    a.add_imm(3, 3, 16)
    a.sub_imm(4, 4, 1)
    a.cbnz(4, "p2_th_fwd")

    # Back substitution: V_eu[M-1] = d_prime[M-1]; for i = M-2 down to 1
    a.mov_imm64(5, 0x10000)
    a.add_reg(5, 24, 5)         # V_eu
    a.lsl_imm(6, 12, 4)         # (M-1)*16
    a.add_reg(5, 5, 6)          # &V_eu[M-1]
    a.str_q(0, 5, 0)
    a.sub_imm(5, 5, 16)         # &V_eu[M-2]
    a.add_reg(3, 17, 6)
    a.sub_imm(3, 3, 16)         # &d_prime[M-2]
    a.add_reg(2, 15, 6)
    a.sub_imm(2, 2, 16)         # &c_prime[M-2]
    a.sub_imm(4, 12, 1)         # count = M - 2
    a.label("p2_th_bwd")
    a.ldr_q(1, 3, 0)            # d_prime[i]
    a.ldr_q(2, 2, 0)            # c_prime[i]
    a.fmls_2d(1, 2, 0)          # d_prime[i] - c_prime[i] * V_eu[i+1]
    a.mov_v16b(0, 1)
    a.str_q(0, 5, 0)
    a.sub_imm(5, 5, 16)
    a.sub_imm(3, 3, 16)
    a.sub_imm(2, 2, 16)
    a.sub_imm(4, 4, 1)
    a.cbnz(4, "p2_th_bwd")

    # 6. Sample interpolated free boundary S*(t_k) for BOTH lanes when n == N - (next_k * N)//16
    a.label("p2_chk_bnd")
    a.ldr_x(1, 28, 0x160)       # next_k
    a.cmp_imm(1, 0)
    a.b_cond(COND_LT, "p2_next_step")
    a.mul(2, 1, 21)
    a.lsr_imm(2, 2, 4)
    a.sub_reg(2, 21, 2)
    a.cmp_reg(25, 2)
    a.b_cond(COND_NE, "p2_next_step")

    # Lane 0 boundary
    a.mov(0, 24)                # V_am + 0
    a.mov_imm64(1, 0x20000)
    a.add_reg(1, 24, 1)         # G + 0
    a.mov_imm64(2, 0x30000)
    a.add_reg(2, 24, 2)         # S_grid + 0
    a.mov(3, 22)
    a.ldr_x(4, 28, 0x140)       # opt_type[0]
    a.movz(5, 16)               # stride = 16 bytes
    a.bl("extract_boundary_strided")
    a.ldr_x(1, 28, 0x160)
    a.lsl_imm(2, 1, 3)
    a.add_imm(2, 2, 64)
    a.add_reg(2, 20, 2)
    a.str_d(0, 2, 0)

    # Lane 1 boundary
    a.add_imm(0, 24, 8)         # V_am + 8
    a.mov_imm64(1, 0x20000)
    a.add_reg(1, 24, 1)
    a.add_imm(1, 1, 8)          # G + 8
    a.mov_imm64(2, 0x30000)
    a.add_reg(2, 24, 2)
    a.add_imm(2, 2, 8)          # S_grid + 8
    a.mov(3, 22)
    a.ldr_x(4, 28, 0x148)       # opt_type[1]
    a.movz(5, 16)               # stride = 16 bytes
    a.bl("extract_boundary_strided")
    a.ldr_x(1, 28, 0x160)
    a.lsl_imm(2, 1, 3)
    a.add_imm(2, 2, 64 + REC_OUT_SIZE)
    a.add_reg(2, 20, 2)
    a.str_d(0, 2, 0)

    a.sub_imm(1, 1, 1)
    a.str_x(1, 28, 0x160)
    a.b("p2_chk_bnd")

    a.label("p2_next_step")
    a.add_imm(25, 25, 1)
    a.b("p2_time_loop")

    # Write final prices, Greeks, residuals, and iters for lane 0 and lane 1
    a.label("p2_time_done")
    a.movz(25, 0)
    a.label("p2_out_lane")
    a.cmp_imm(25, 2)
    a.b_cond(COND_GE, "p2_ret_ok")
    a.lsl_imm(29, 25, 3)        # lane * 8
    # x27 = rec_out_ptr = x20 + lane * 192
    a.mov_imm64(0, REC_OUT_SIZE)
    a.mul(0, 25, 0)
    a.add_reg(27, 20, 0)

    # Center offsets: i0*16 + lane*8
    a.lsl_imm(1, 26, 4)
    a.add_reg(1, 1, 29)
    a.add_reg(2, 24, 1)
    a.ldr_d(0, 2, 0)            # V_am[i0]
    a.mov_imm64(3, 0x10000)
    a.add_reg(3, 24, 3)
    a.add_reg(3, 3, 1)
    a.ldr_d(1, 3, 0)            # V_eu[i0]
    a.fsub_d(2, 0, 1)           # ee_premium
    a.str_d(0, 27, 0)
    a.str_d(1, 27, 8)
    a.str_d(2, 27, 16)

    # V_m, V_p and S_m, S_c, S_p
    a.sub_imm(3, 2, 16)         # &V_am[i0-1][lane]
    a.ldr_d(4, 3, 0)            # V_m
    a.ldr_d(5, 2, 16)           # V_p
    a.mov_imm64(3, 0x30000)
    a.add_reg(3, 24, 3)
    a.add_reg(3, 3, 1)          # &S_grid[i0][lane]
    a.sub_imm(4, 3, 16)
    a.ldr_d(6, 4, 0)            # S_m
    a.ldr_d(7, 3, 0)            # S_c
    a.ldr_d(8, 3, 16)           # S_p

    # Delta
    a.fsub_d(10, 5, 4)
    a.fsub_d(11, 8, 6)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 27, 24)

    # Gamma
    a.fsub_d(12, 5, 0)
    a.fsub_d(13, 8, 7)
    a.fdiv_d(12, 12, 13)
    a.fsub_d(13, 0, 4)
    a.fsub_d(14, 7, 6)
    a.fdiv_d(13, 13, 14)
    a.fsub_d(12, 12, 13)
    a.ldr_d_const(13, "half", 0.5)
    a.fmul_d(11, 11, 13)
    a.fdiv_d(12, 12, 11)
    a.str_d(12, 27, 32)

    # Theta = (V_prev - V_0) / dt
    a.add_reg(3, 28, 29)
    a.ldr_d(10, 3, 0xD0)
    a.fsub_d(10, 10, 0)
    a.ldr_d(11, 3, 0xB0)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 27, 40)

    # comp_residual & psor_iters_avg
    a.ldr_d(10, 3, 0xC0)
    a.str_d(10, 27, 48)
    a.ldr_x(0, 3, 0x150)
    a.ucvtf_d_x(10, 0)
    a.ucvtf_d_x(11, 21)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 27, 56)

    a.add_imm(25, 25, 1)
    a.b("p2_out_lane")

    a.label("p2_ret_ok")
    a.movz(0, EXIT_OK)
    a.b("p2_exit")

    a.label("p2_ret_nonfinite")
    a.movz(0, EXIT_NONFINITE)
    a.b("p2_exit")

    a.label("p2_ret_domain")
    a.movz(0, EXIT_DOMAIN)
    a.b("p2_exit")

    a.label("p2_ret_conv")
    a.movz(0, EXIT_CONVERGENCE)

    a.label("p2_exit")
    a.ldp_d_post_sp(14, 15, 16)
    a.ldp_d_post_sp(12, 13, 16)
    a.ldp_d_post_sp(10, 11, 16)
    a.ldp_d_post_sp(8, 9, 16)
    a.ldp_post_sp(27, 28, 16)
    a.ldp_post_sp(25, 26, 16)
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_ulp_probe(a: Asm):
    """Mode 3: directly evaluate internal exp_f64(S0) -> am_price, log_f64(K) -> eu_price."""
    a.label("solve_ulp_probe")
    a.stp_pre_sp(29, 30, -16)
    a.ldr_d(0, 19, 0)           # x_exp
    a.bl("exp_f64")
    a.str_d(0, 20, 0)
    a.ldr_d(0, 19, 8)           # x_log
    a.bl("log_f64")
    a.str_d(0, 20, 8)
    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 16)
    a.label("ulp_zero_tail")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "ulp_exit")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("ulp_zero_tail")
    a.label("ulp_exit")
    a.movz(0, EXIT_OK)
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_main(a: Asm):
    """
    Entry point (LC_MAIN): x0 = argc, x1 = argv.
    Strict input validation -> fd-based alias guard -> compute under CNTVCT_EL0
    -> post-compute IEEE-754 0x7FF output finiteness check -> commit output header -> clean exit.
    """
    a.label("_main")
    a.sub_sp_imm(320)

    a.cmp_imm(0, 3)
    a.b_cond(COND_NE, "err_args")

    a.ldr_x(19, 1, 8)
    a.ldr_x(20, 1, 16)

    # 1. open(in_path, O_RDONLY, 0)
    a.mov(0, 19)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond(COND_CS, "err_open_in")
    a.str_x_sp(0, 288)
    a.mov(21, 0)

    # 2. fstat64(in_fd, &in_stat)
    a.mov(0, 21)
    a.add_sp_imm(1, 0)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond(COND_CS, "err_open_in")

    a.ldr_x_sp(22, OFF_ST_SIZE)
    a.str_x_sp(22, 304)
    a.cmp_imm(22, HEADER_IN_SIZE)
    a.b_cond(COND_LT, "err_header")

    # 3. mmap input read-only
    a.movz(0, 0)
    a.mov(1, 22)
    a.movz(2, PROT_READ)
    a.movz(3, MAP_PRIVATE)
    a.mov(4, 21)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond(COND_CS, "err_open_in")
    a.mov(23, 0)

    # 4. Validate input header
    a.ldr_w(0, 23, 0)
    a.mov_imm64(1, MAGIC_IN)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "err_header")

    a.ldr_w(0, 23, 4)
    a.cmp_imm(0, 1)
    a.b_cond(COND_NE, "err_header")

    a.ldr_w(25, 23, 8)          # mode
    a.ldr_w(26, 23, 12)         # n_contracts
    a.cbz(26, "err_header")
    a.mov_imm64(1, MAX_CONTRACTS)
    a.cmp_reg(26, 1)
    a.b_cond(COND_HI, "err_header")

    a.lsl_imm(0, 26, 6)
    a.add_imm(0, 0, HEADER_IN_SIZE)
    a.cmp_reg(0, 22)
    a.b_cond(COND_NE, "err_header")

    a.ldr_w(0, 23, 28)
    a.cbnz(0, "err_header")

    a.cmp_imm(25, 3)
    a.b_cond(COND_HI, "err_domain")

    a.ldr_w(27, 23, 16)         # n_steps
    a.ldr_w(28, 23, 20)         # m_space
    a.ldr_w(29, 23, 24)         # max_psor_iter

    a.cmp_imm(25, 3)
    a.b_cond(COND_EQ, "val_contracts_start")
    # Modes 0, 1, 2: strictly require 3 <= n_steps <= MAX_STEPS (guarantees valid Greek stencil!)
    a.cmp_imm(27, 3)
    a.b_cond(COND_CC, "err_domain")
    a.mov_imm64(1, MAX_STEPS)
    a.cmp_reg(27, 1)
    a.b_cond(COND_HI, "err_domain")
    a.cmp_imm(25, 2)
    a.b_cond(COND_NE, "val_contracts_start")
    a.cmp_imm(28, 4)
    a.b_cond(COND_CC, "err_domain")
    a.mov_imm64(1, MAX_MSPACE)
    a.cmp_reg(28, 1)
    a.b_cond(COND_HI, "err_domain")
    a.mov_imm64(1, 1)
    a.tst_reg(28, 1)
    a.b_cond(COND_NE, "err_domain")
    a.cbz(29, "err_domain")
    a.mov_imm64(1, 10000)
    a.cmp_reg(29, 1)
    a.b_cond(COND_HI, "err_domain")

    # 5. Validate ALL contract records: strict finiteness (0x7FF) + domain
    a.label("val_contracts_start")
    a.add_imm(10, 23, HEADER_IN_SIZE)
    a.mov(11, 26)
    a.mov_imm64(12, 0x7FF0000000000000)
    a.label("val_rec_loop")
    a.cbz(11, "val_rec_done")
    for off in (0, 8, 16, 24, 32, 40, 56):
        a.ldr_x(0, 10, off)
        a.and_reg(0, 0, 12)
        a.cmp_reg(0, 12)
        a.b_cond(COND_EQ, "err_nonfinite")

    a.cmp_imm(25, 3)
    a.b_cond(COND_NE, "val_pricing_domain")
    a.ldr_d(0, 10, 8)           # x_log > 0
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_domain")
    a.b("val_rec_next")

    a.label("val_pricing_domain")
    for off in (0, 8, 32, 40):
        a.ldr_d(0, 10, off)
        a.fcmp_d_zero(0)
        a.b_cond(COND_LE, "err_domain")
    a.ldr_x(0, 10, 48)
    a.cmp_imm(0, 1)
    a.b_cond(COND_HI, "err_domain")
    a.cmp_imm(25, 2)
    a.b_cond(COND_NE, "val_rec_next")
    a.ldr_d(0, 10, 56)
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_domain")
    a.ldr_d_const(1, "two", 2.0)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GE, "err_domain")

    a.label("val_rec_next")
    a.add_imm(10, 10, REC_IN_SIZE)
    a.sub_imm(11, 11, 1)
    a.b("val_rec_loop")
    a.label("val_rec_done")

    # 6. Open output WITHOUT O_TRUNC, fd-based alias check BEFORE ftruncate
    a.mov(0, 20)
    a.movz(1, O_RDWR_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.str_x_sp(0, 296)

    a.add_sp_imm(1, STAT_SIZE)
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond(COND_CS, "err_output")

    a.ldr_w_sp(0, OFF_ST_DEV)
    a.ldr_w_sp(1, STAT_SIZE + OFF_ST_DEV)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "alias_ok")
    a.ldr_x_sp(0, OFF_ST_INO)
    a.ldr_x_sp(1, STAT_SIZE + OFF_ST_INO)
    a.cmp_reg(0, 1)
    a.b_cond(COND_EQ, "err_alias")

    a.label("alias_ok")
    a.mov_imm64(0, REC_OUT_SIZE)
    a.mul(0, 26, 0)
    a.add_imm(0, 0, HEADER_OUT_SIZE)
    a.str_x_sp(0, 312)

    a.ldr_x_sp(1, 312)
    a.ldr_x_sp(0, 296)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond(COND_CS, "err_output")

    a.movz(0, 0)
    a.ldr_x_sp(1, 312)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_SHARED)
    a.ldr_x_sp(4, 296)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.mov(20, 0)

    a.movz(0, 0)
    a.mov_imm64(1, SCRATCH_BYTES)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.mov(24, 0)

    # Save dispatch state: [0]=in_map, [8]=out_map, [16]=mode, [24]=n_contracts, [32]=t_start,
    #                      [40]=rec_in, [48]=rec_out, [56]=remaining
    a.sub_sp_imm(64)
    a.str_x_sp(23, 0)
    a.str_x_sp(20, 8)
    a.str_x_sp(25, 16)
    a.str_x_sp(26, 24)

    a.add_imm(19, 23, HEADER_IN_SIZE)
    a.add_imm(20, 20, HEADER_OUT_SIZE)
    a.str_x_sp(19, 40)
    a.str_x_sp(20, 48)
    a.str_x_sp(26, 56)

    a.mov(21, 27)
    a.mov(22, 28)
    a.mov(23, 29)

    a.isb()
    a.mrs_cntvct(0)
    a.str_x_sp(0, 32)

    a.label("dispatch_loop")
    a.ldr_x_sp(0, 56)           # remaining
    a.cbz(0, "dispatch_done")
    a.ldr_x_sp(19, 40)          # rec_in
    a.ldr_x_sp(20, 48)          # rec_out
    a.ldr_x_sp(1, 16)           # mode

    a.cbz(1, "call_mode0")
    a.cmp_imm(1, 1)
    a.b_cond(COND_EQ, "call_mode1")
    a.cmp_imm(1, 2)
    a.b_cond(COND_EQ, "call_mode2")
    a.bl("solve_ulp_probe")
    a.b("dispatch_check_1")

    a.label("call_mode0")
    a.bl("solve_crr")
    a.b("dispatch_check_1")

    a.label("call_mode1")
    a.bl("solve_trinomial")
    a.b("dispatch_check_1")

    a.label("call_mode2")
    # Pair batching when remaining >= 2!
    a.cmp_imm(0, 2)
    a.b_cond(COND_LT, "call_mode2_single")
    a.bl("solve_cn_psor_pair")
    a.cbnz(0, "err_from_x0")

    # Post-compute 0x7FF IEEE-754 finiteness check on BOTH output records (48 doubles)
    a.ldr_x_sp(10, 48)
    a.movz(11, 48)
    a.mov_imm64(12, 0x7FF0000000000000)
    a.label("chk_out2_loop")
    a.ldr_x(0, 10, 0)
    a.and_reg(0, 0, 12)
    a.cmp_reg(0, 12)
    a.b_cond(COND_EQ, "err_nonfinite")
    a.add_imm(10, 10, 8)
    a.sub_imm(11, 11, 1)
    a.cbnz(11, "chk_out2_loop")

    a.ldr_x_sp(19, 40)
    a.add_imm(19, 19, 2 * REC_IN_SIZE)
    a.str_x_sp(19, 40)
    a.ldr_x_sp(20, 48)
    a.add_imm(20, 20, 2 * REC_OUT_SIZE)
    a.str_x_sp(20, 48)
    a.ldr_x_sp(0, 56)
    a.sub_imm(0, 0, 2)
    a.str_x_sp(0, 56)
    a.b("dispatch_loop")

    a.label("call_mode2_single")
    a.bl("solve_cn_psor")

    a.label("dispatch_check_1")
    a.cbnz(0, "err_from_x0")

    # Post-compute 0x7FF IEEE-754 finiteness check on ALL 24 output doubles!
    a.ldr_x_sp(10, 48)
    a.movz(11, 24)
    a.mov_imm64(12, 0x7FF0000000000000)
    a.label("chk_out1_loop")
    a.ldr_x(0, 10, 0)
    a.and_reg(0, 0, 12)
    a.cmp_reg(0, 12)
    a.b_cond(COND_EQ, "err_nonfinite")
    a.add_imm(10, 10, 8)
    a.sub_imm(11, 11, 1)
    a.cbnz(11, "chk_out1_loop")

    a.ldr_x_sp(19, 40)
    a.add_imm(19, 19, REC_IN_SIZE)
    a.str_x_sp(19, 40)
    a.ldr_x_sp(20, 48)
    a.add_imm(20, 20, REC_OUT_SIZE)
    a.str_x_sp(20, 48)
    a.ldr_x_sp(0, 56)
    a.sub_imm(0, 0, 1)
    a.str_x_sp(0, 56)
    a.b("dispatch_loop")

    a.label("dispatch_done")
    a.isb()
    a.mrs_cntvct(0)
    a.ldr_x_sp(1, 32)
    a.sub_reg(2, 0, 1)
    a.mrs_cntfrq(3)

    a.mov_imm64(4, 1_000_000_000)
    a.udiv(5, 2, 3)
    a.msub(6, 5, 3, 2)
    a.mul(5, 5, 4)
    a.mul(6, 6, 4)
    a.udiv(6, 6, 3)
    a.add_reg(5, 5, 6)

    a.ldr_x_sp(10, 8)
    a.mov_imm64(0, MAGIC_OUT)
    a.str_w(0, 10, 0)
    a.movz(0, 1)
    a.str_w(0, 10, 4)
    a.ldr_x_sp(0, 16)
    a.str_w(0, 10, 8)
    a.ldr_x_sp(0, 24)
    a.str_w(0, 10, 12)
    a.str_x(2, 10, 16)
    a.str_x(3, 10, 24)
    a.str_x(5, 10, 32)
    a.movz(0, 0)
    a.str_x(0, 10, 40)

    a.movz(0, EXIT_OK)
    a.movz(16, SYS_EXIT)
    a.svc()

    a.label("err_from_x0")
    a.movz(16, SYS_EXIT)
    a.svc()

    for name, code in (
        ("err_args", EXIT_ARGS),
        ("err_open_in", EXIT_OPEN_IN),
        ("err_header", EXIT_HEADER),
        ("err_nonfinite", EXIT_NONFINITE),
        ("err_domain", EXIT_DOMAIN),
        ("err_alias", EXIT_ALIAS),
        ("err_output", EXIT_OUTPUT),
    ):
        a.label(name)
        a.movz(0, code)
        a.movz(16, SYS_EXIT)
        a.svc()


def build_macho(code: bytes, const_data: bytes, pad_bytes: int) -> bytes:
    """Wrap raw AArch64 code + const pool into a minimal zero-dylib ARM64 Mach-O."""
    PAGE = 0x4000
    BASE = 0x100000000
    CODE_OFF = 0x400

    total_payload = CODE_OFF + len(code) + pad_bytes + len(const_data)
    text_seg_size = ((total_payload + PAGE - 1) // PAGE) * PAGE
    assert text_seg_size <= 0x8000, f"__TEXT unexpectedly large: {text_seg_size} B"

    def seg64(name, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, sections=b"", nsects=0):
        cmdsize = 72 + len(sections)
        return (
            struct.pack(
                "<II16sQQQQIIII",
                0x19,
                cmdsize,
                name.encode().ljust(16, b"\0"),
                vmaddr,
                vmsize,
                fileoff,
                filesize,
                maxprot,
                initprot,
                nsects,
                0,
            )
            + sections
        )

    def sect64(sectname, segname, addr, size, offset, align, flags):
        return struct.pack(
            "<16s16sQQIIIIIIII",
            sectname.encode().ljust(16, b"\0"),
            segname.encode().ljust(16, b"\0"),
            addr,
            size,
            offset,
            align,
            0,
            0,
            flags,
            0,
            0,
            0,
        )

    def str_cmd(cmd, s):
        b = s.encode() + b"\0"
        pad = (8 - ((12 + len(b)) % 8)) % 8
        return struct.pack("<III", cmd, 12 + len(b) + pad, 12) + b + b"\0" * pad

    const_off = CODE_OFF + len(code) + pad_bytes
    s_text = sect64("__text", "__TEXT", BASE + CODE_OFF, len(code), CODE_OFF, 2, 0x80000400)
    s_const = sect64("__const", "__TEXT", BASE + const_off, len(const_data), const_off, 4, 0x0)

    lc_pagezero = seg64("__PAGEZERO", 0, BASE, 0, 0, 0, 0)
    lc_text = seg64("__TEXT", BASE, text_seg_size, 0, text_seg_size, 5, 5, s_text + s_const, 2)
    lc_linkedit = seg64("__LINKEDIT", BASE + text_seg_size, PAGE, text_seg_size, 0, 1, 1)
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, text_seg_size, 0, text_seg_size, 0)
    lc_dysymtab = struct.pack("<II18I", 0xB, 80, *([0] * 18))
    lc_dylinker = str_cmd(0xE, "/usr/lib/dyld")
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, CODE_OFF, 0)

    cmds = [lc_pagezero, lc_text, lc_linkedit, lc_symtab, lc_dysymtab, lc_dylinker, lc_build, lc_main]
    lcs = b"".join(cmds)
    hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 2, len(cmds), len(lcs), 0x00200085, 0)
    assert len(hdr) + len(lcs) <= CODE_OFF

    buf = bytearray(text_seg_size)
    buf[0 : len(hdr)] = hdr
    buf[len(hdr) : len(hdr) + len(lcs)] = lcs
    buf[CODE_OFF : CODE_OFF + len(code)] = code
    buf[const_off : const_off + len(const_data)] = const_data
    return bytes(buf)


def main():
    a = Asm()
    emit_main(a)
    emit_exp_f64(a)
    emit_log_f64(a)
    emit_boundary_interp(a)
    emit_crr_solver(a)
    emit_trinomial_solver(a)
    emit_cn_psor_solver(a)
    emit_cn_psor_pair_solver(a)
    emit_ulp_probe(a)

    code, const_data, pad_bytes = a.finalize()
    macho = build_macho(code, const_data, pad_bytes)

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    OUT_BIN.write_bytes(macho)
    os.chmod(OUT_BIN, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    subprocess.run(["codesign", "-s", "-", "-f", str(OUT_BIN)], check=True, capture_output=True)
    final_size = OUT_BIN.stat().st_size
    assert final_size <= 65536, f"Binary exceeds 65,536 B limit: {final_size}"
    print(
        f"Built {OUT_BIN.relative_to(ROOT)}: {final_size:,} B "
        f"(code={len(code):,} B, {len(code)//4} instructions, const={len(const_data)} B)"
    )


if __name__ == "__main__":
    main()
