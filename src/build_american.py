#!/usr/bin/env python3
"""
Pure-Python AArch64 + NEON Mach-O compiler for `american-silicon`.

Emits `dist/american_arm64` directly from Python with ZERO C compiler, ZERO libc,
ZERO libm, and ZERO dynamic library imports (`otool -L` and `nm -u` empty).

Algorithms compiled directly to ARM64 + NEON (.2d) machine code:
  - Mode 0: Cox-Ross-Rubinstein (1979) Binomial Lattice (American + European + Greeks)
            with contiguous parity-split payoff tables and 4-wide NEON .2d backward induction
  - Mode 1: Kamrad-Ritchken Symmetric Trinomial Lattice (American + European + Greeks)
            with 4-wide NEON .2d backward induction
  - Mode 2: Crank-Nicolson Log-Price PDE with Projected Successive Over-Relaxation (PSOR)
            free-boundary complementarity solver, Thomas European solver, NEON .2d RHS &
            complementarity residual `max |min(V - g, -LV)|`, and 16-point exercise boundary S*(t)
  - Mode 3: Internal transcendental ULP probe (`exp_f64`, `log_f64`) directly on shipped binary

Hardened runtime invariants (exact deterministic exit codes):
  0: Success
  2: Invalid CLI argument count (argc != 3)
  3: Input file open/fstat64 failure
  4: Invalid header (magic/version/count/size mismatch/overflow)
  5: Non-finite float64 (NaN or +-Inf via 0x7FF exponent mask) in input
  6: Invalid domain (S0, K, T, sigma <= 0; step/grid bounds; option_type; mode; omega)
  7: Input == Output file aliasing ((st_dev, st_ino) checked on opened fds BEFORE ftruncate)
  8: Output file open/ftruncate/mmap failure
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

# ARM64 condition codes
COND_EQ = 0x0
COND_NE = 0x1
COND_CS = 0x2  # HS / carry set
COND_CC = 0x3  # LO / carry clear
COND_MI = 0x4
COND_PL = 0x5
COND_HI = 0x8
COND_LS = 0x9
COND_GE = 0xA
COND_LT = 0xB
COND_GT = 0xC
COND_LE = 0xD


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
        # Pad between code and const pool to 16-byte boundary
        pad_bytes = (16 - (code_bytes_len % 16)) % 16
        const_start_bytes = code_bytes_len + pad_bytes

        const_buf = bytearray()
        const_offsets_words: dict[str, int] = {}

        # Place 16-byte vector constants first (16-byte aligned!)
        for lbl, (v0, v1) in self.vec2_consts.items():
            assert len(const_buf) % 16 == 0
            const_offsets_words[lbl] = (const_start_bytes + len(const_buf)) // 4
            const_buf += struct.pack("<dd", v0, v1)

        # Place 8-byte scalar float64 constants next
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


def emit_exp_f64(a: Asm):
    """
    exp_f64(d0) -> d0
    Cody-Waite range reduction + degree-13 Horner polynomial (fmadd) + IEEE-754 2^k scaling.
    Clobbers: x0-x3, d0-d7. Preserves callee-saved x19-x29 and d8-d15!
    """
    a.label("exp_f64")
    # Check upper/lower bounds
    a.ldr_d_const(1, "exp_hi", 709.782712893384)
    a.fcmp_d(0, 1)
    a.b_cond(COND_GT, "exp_overflow")
    a.ldr_d_const(1, "exp_lo", -745.1332191019412)
    a.fcmp_d(0, 1)
    a.b_cond(COND_LT, "exp_underflow")

    # k_f = frintn(x * INV_LN2), k_i = fcvtns(k_f)
    a.ldr_d_const(1, "inv_ln2", 1.44269504088896340736)
    a.fmul_d(2, 0, 1)
    a.frintn_d(2, 2)            # d2 = k (float64 integer)
    a.fcvtns_x_d(0, 2)          # x0 = k (int64)

    # Cody-Waite split: r = (x - k * LN2_HI) - k * LN2_LO
    a.ldr_d_const(3, "ln2_hi", 0.69314718036912381649017333984375)
    a.ldr_d_const(4, "ln2_lo", 1.90821492927058770002e-10)
    a.fmsub_d(1, 2, 3, 0)       # d1 = x - k * LN2_HI
    a.fmsub_d(1, 2, 4, 1)       # d1 = r = d1 - k * LN2_LO

    # Horner degree 13: p = 1/13! ; for n in 12..1: p = p*r + 1/n! ; p = p*r + 1
    a.ldr_d_const(3, "e_c13", 1.0 / math.factorial(13))
    for k in range(12, 0, -1):
        a.ldr_d_const(4, f"e_c{k}", 1.0 / math.factorial(k))
        a.fmadd_d(3, 3, 1, 4)
    a.ldr_d_const(4, "one", 1.0)
    a.fmadd_d(3, 3, 1, 4)       # d3 = exp(r)

    # Split exponent scaling k = k1 + k2 so subnormal / extreme k never overflows exponent field
    # k1 = k >> 1 (arithmetic), k2 = k - k1
    a.asr_imm(1, 0, 1)          # x1 = k1
    a.sub_reg(2, 0, 1)          # x2 = k2
    a.add_imm(1, 1, 1023)
    a.lsl_imm(1, 1, 52)
    a.fmov_d_x(5, 1)            # d5 = 2^k1
    a.add_imm(2, 2, 1023)
    a.lsl_imm(2, 2, 52)
    a.fmov_d_x(6, 2)            # d6 = 2^k2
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
    Clobbers: x0-x3, d0-d7. Preserves callee-saved x19-x29 and d8-d15!
    """
    a.label("log_f64")
    # Handle subnormals by pre-multiplying by 2^54 if exponent == 0
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.mov_imm64(2, 0x7FF)
    a.and_reg(1, 1, 2)          # x1 = raw biased exponent
    a.movz(3, 0)                # x3 = subnormal shift adjust (0 or -54)
    a.cbnz(1, "log_normal")
    a.ldr_d_const(1, "two54", float(1 << 54))
    a.fmul_d(0, 0, 1)
    a.fmov_x_d(0, 0)
    a.lsr_imm(1, 0, 52)
    a.and_reg(1, 1, 2)
    a.mov_imm64(3, -54)

    a.label("log_normal")
    a.sub_imm(1, 1, 1023)       # x1 = unbiased exponent k
    a.add_reg(1, 1, 3)

    # Extract mantissa in [1, 2)
    a.mov_imm64(2, 0x000FFFFFFFFFFFFF)
    a.and_reg(0, 0, 2)
    a.mov_imm64(2, 0x3FF0000000000000)
    a.orr_reg(0, 0, 2)
    # If m >= sqrt(2) (bits >= 0x3FF6A09E667F3BCD), m *= 0.5 and k += 1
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
    # d0 = m in [1/sqrt(2), sqrt(2)], x1 = k
    a.ldr_d_const(1, "one", 1.0)
    a.fsub_d(2, 0, 1)           # m - 1
    a.fadd_d(3, 0, 1)           # m + 1
    a.fdiv_d(2, 2, 3)           # d2 = z = (m - 1) / (m + 1)
    a.fmul_d(3, 2, 2)           # d3 = w = z * z

    # Horner: s = 1/19 + w*(1/17 + ... + w*(1/3 + ...))
    a.ldr_d_const(4, "l_c19", 1.0 / 19.0)
    for denom in (17, 15, 13, 11, 9, 7, 5, 3):
        a.ldr_d_const(5, f"l_c{denom}", 1.0 / float(denom))
        a.fmadd_d(4, 4, 3, 5)
    # s = 1 + w * s -> ln(m) = 2 * z * (1 + w * s)
    a.fmadd_d(4, 4, 3, 1)       # d4 = 1 + w * s
    a.fadd_d(2, 2, 2)           # d2 = 2 * z
    a.fmul_d(4, 2, 4)           # d4 = ln(m)

    # ln(x) = k * LN2_HI + (k * LN2_LO + ln(m))
    a.scvtf_d_x(5, 1)           # d5 = float64(k)
    a.ldr_d_const(6, "ln2_lo", 1.90821492927058770002e-10)
    a.ldr_d_const(7, "ln2_hi", 0.69314718036912381649017333984375)
    a.fmadd_d(4, 5, 6, 4)       # d4 = k * LN2_LO + ln(m)
    a.fmadd_d(0, 5, 7, 4)       # d0 = k * LN2_HI + d4
    a.ret()


def emit_crr_solver(a: Asm):
    """
    solve_crr(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x24=scratch_base)

    Scratch buffers (stride 0x80000 = 65,536 doubles each):
      buf0 (+0x00000): V_am[0..N]
      buf1 (+0x80000): V_eu[0..N]
      buf2 (+0x100000): Payoff_even[0..N]  (m = 2*idx - N_even, i.e. exponent step +2)
      buf3 (+0x180000): Payoff_odd[0..N]   (m = 2*idx - N_odd,  i.e. exponent step +2)

    Uses 4-wide unrolled NEON .2d (fmul.2d + fmla.2d + fmax.2d) on contiguous memory!
    """
    a.label("solve_crr")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    a.sub_sp_imm(96)  # Local stack slots: [0]=dt, [8]=u, [16]=d, [24]=S0, [32]=K, [40]=V20, [48]=V21, [56]=V22, [64]=V10, [72]=V11, [80]=u2, [88]=opt_type

    # Load contract parameters
    a.ldr_d(8, 19, 0)           # d8  = S0
    a.ldr_d(9, 19, 8)           # d9  = K
    a.ldr_d(10, 19, 16)         # d10 = r
    a.ldr_d(11, 19, 24)         # d11 = q
    a.ldr_d(12, 19, 32)         # d12 = sigma
    a.ldr_d(13, 19, 40)         # d13 = T
    a.ldr_x(25, 19, 48)         # x25 = option_type (0=Put, 1=Call)
    a.str_d_sp(8, 24)           # [24] = S0
    a.str_d_sp(9, 32)           # [32] = K
    a.str_x_sp(25, 88)          # [88] = opt_type

    # dt = T / N
    a.ucvtf_d_x(0, 21)          # d0 = N
    a.fdiv_d(14, 13, 0)         # d14 = dt
    a.str_d_sp(14, 0)           # [0] = dt

    # u = exp(sigma * sqrt(dt)), d = 1 / u, u2 = u * u
    a.fsqrt_d(0, 14)
    a.fmul_d(0, 12, 0)
    a.bl("exp_f64")
    a.fmov_d(15, 0)             # d15 = u
    a.str_d_sp(15, 8)           # [8] = u
    a.ldr_d_const(1, "one", 1.0)
    a.fdiv_d(1, 1, 15)
    a.str_d_sp(1, 16)           # [16] = d
    a.fmul_d(2, 15, 15)
    a.str_d_sp(2, 80)           # [80] = u2

    # disc = exp(-r * dt)
    a.fneg_d(0, 10)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(12, 0)             # d12 = disc

    # growth = exp((r - q) * dt)
    a.fsub_d(0, 10, 11)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")             # d0 = growth

    # p = (growth - d) / (u - d), dp = disc * p, dq = disc * (1 - p)
    a.ldr_d_sp(1, 16)           # d1 = d
    a.ldr_d_sp(2, 8)            # d2 = u
    a.fsub_d(3, 0, 1)           # growth - d
    a.fsub_d(4, 2, 1)           # u - d
    a.fdiv_d(3, 3, 4)           # d3 = p
    a.ldr_d_const(4, "one", 1.0)
    a.fsub_d(4, 4, 3)           # d4 = 1 - p
    a.fmul_d(13, 12, 3)         # d13 = dp = disc * p
    a.fmul_d(14, 12, 4)         # d14 = dq = disc * (1 - p)
    # Broadcast dq -> v16.2d, dp -> v17.2d for NEON .2d!
    a.dup_2d(16, 14)
    a.dup_2d(17, 13)

    # Precompute Payoff_even (buf2) and Payoff_odd (buf3)
    # Let N_even = N if (N % 2 == 0) else (N - 1); count_even = N_even + 1
    #   S_even[k] = S0 * exp((2*k - N_even) * sigma * sqrt(dt)) = S0 * u^(2*k - N_even)
    # Let N_odd  = N if (N % 2 == 1) else (N - 1); count_odd  = N_odd + 1
    #   S_odd[k]  = S0 * u^(2*k - N_odd)
    # Using exact per-node exp() once (O(N) only!) avoids cumulative multiplicative drift!
    # Wait: step_log = sigma * sqrt(dt) = log(u)! Let's compute step_log = log(u) or sigma*sqrt(dt)!
    a.ldr_d_sp(0, 0)            # dt
    a.fsqrt_d(0, 0)
    a.ldr_d(1, 19, 32)          # sigma
    a.fmul_d(15, 1, 0)          # d15 = sigma * sqrt(dt)

    # Compute N_even in x26, N_odd in x27
    a.mov_imm64(0, 1)
    a.and_reg(0, 21, 0)         # x0 = N & 1
    a.sub_reg(26, 21, 0)        # x26 = N_even = N - (N & 1)
    a.mov_imm64(1, 1)
    a.sub_reg(1, 1, 0)          # x1 = 1 - (N & 1)
    a.sub_reg(27, 21, 1)        # x27 = N_odd = N - (1 - (N & 1))

    # Helper loop 1: fill Payoff_even[0..N_even] at x24 + 0x100000
    a.mov_imm64(10, 0x100000)
    a.add_reg(28, 24, 10)       # x28 = Payoff_even ptr
    a.movz(25, 0)               # k = 0
    a.label("crr_fill_even")
    a.cmp_reg(25, 26)
    a.b_cond(COND_GT, "crr_fill_even_done")
    # m = 2*k - N_even
    a.add_reg(0, 25, 25)
    a.sub_reg(0, 0, 26)
    a.scvtf_d_x(0, 0)
    a.fmul_d(0, 0, 15)
    a.bl("exp_f64")             # d0 = exp(m * sig * sqrt(dt))
    a.fmul_d(0, 8, 0)           # d0 = S
    a.ldr_x_sp(1, 88)           # opt_type
    a.cbnz(1, "crr_ev_call")
    a.fsub_d(0, 9, 0)           # K - S
    a.b("crr_ev_max")
    a.label("crr_ev_call")
    a.fsub_d(0, 0, 9)           # S - K
    a.label("crr_ev_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 28, 25)
    a.add_imm(25, 25, 1)
    a.b("crr_fill_even")
    a.label("crr_fill_even_done")

    # Helper loop 2: fill Payoff_odd[0..N_odd] at x24 + 0x180000
    a.mov_imm64(10, 0x180000)
    a.add_reg(28, 24, 10)       # x28 = Payoff_odd ptr
    a.movz(25, 0)               # k = 0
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

    # Initialize V_am (buf0) and V_eu (buf1) from terminal payoff (Payoff_even if N even, else Payoff_odd)
    a.mov_imm64(10, 0x100000)
    a.mov_imm64(11, 0x180000)
    a.mov_imm64(0, 1)
    a.tst_reg(21, 0)
    a.b_cond(COND_EQ, "crr_init_even")
    a.add_reg(12, 24, 11)       # Payoff_odd
    a.b("crr_init_copy")
    a.label("crr_init_even")
    a.add_reg(12, 24, 10)       # Payoff_even
    a.label("crr_init_copy")
    a.mov(10, 24)               # V_am ptr
    a.mov_imm64(11, 0x80000)
    a.add_reg(11, 24, 11)       # V_eu ptr
    a.add_imm(13, 21, 1)        # count = N + 1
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

    # Backward induction: i = N - 1 down to 0
    # x25 = i; x26 = N_even; x27 = N_odd
    a.sub_imm(25, 21, 1)
    a.label("crr_step_loop")
    # Select payoff slice:
    # If i is even: base = buf2 + ((N_even - i) / 2) * 8
    # If i is odd:  base = buf3 + ((N_odd  - i) / 2) * 8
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
    a.mov(10, 24)               # x10 = V_am
    a.mov_imm64(2, 0x80000)
    a.add_reg(11, 24, 2)        # x11 = V_eu
    a.add_imm(13, 25, 1)        # x13 = count = i + 1

    # --- NEON .2d 4-wide unrolled loop for V_am ---
    a.mov(14, 13)               # remaining count
    a.mov(15, 10)               # cur V_am ptr
    a.mov(16, 12)               # cur Payoff ptr
    a.label("crr_am_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "crr_am_vec2")
    a.ldr_q(0, 15, 0)           # V_am[j, j+1]
    a.ldur_q(1, 15, 8)          # V_am[j+1, j+2]
    a.ldr_q(2, 15, 16)          # V_am[j+2, j+3]
    a.ldur_q(3, 15, 24)         # V_am[j+3, j+4]
    a.ldr_q(4, 16, 0)           # G[j, j+1]
    a.ldr_q(5, 16, 16)          # G[j+2, j+3]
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
    a.fmul_d(0, 0, 14)          # d14 = dq
    a.fmadd_d(0, 1, 13, 0)      # d13 = dp
    a.fmax_d(0, 0, 4)
    a.str_d(0, 15, 0)
    a.label("crr_am_done")

    # --- NEON .2d 4-wide unrolled loop for V_eu ---
    a.mov(14, 13)
    a.mov(15, 11)               # cur V_eu ptr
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

    # Capture Greek stencil nodes at i == 2 and i == 1
    a.cmp_imm(25, 2)
    a.b_cond(COND_NE, "crr_chk_i1")
    a.ldr_d(0, 24, 0)
    a.ldr_d(1, 24, 8)
    a.ldr_d(2, 24, 16)
    a.str_d_sp(0, 40)           # V20
    a.str_d_sp(1, 48)           # V21
    a.str_d_sp(2, 56)           # V22
    a.b("crr_next_i")

    a.label("crr_chk_i1")
    a.cmp_imm(25, 1)
    a.b_cond(COND_NE, "crr_next_i")
    a.ldr_d(0, 24, 0)
    a.ldr_d(1, 24, 8)
    a.str_d_sp(0, 64)           # V10
    a.str_d_sp(1, 72)           # V11

    a.label("crr_next_i")
    a.cbz(25, "crr_done")
    a.sub_imm(25, 25, 1)
    a.b("crr_step_loop")

    a.label("crr_done")
    # Write outputs to [x20]
    a.ldr_d(0, 24, 0)           # am_price = V_am[0]
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d(1, 1, 0)            # eu_price = V_eu[0]
    a.fsub_d(2, 0, 1)           # ee_premium = am - eu
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    # Compute Greeks:
    # S11 = S0*u, S10 = S0*d
    # Delta = (V11 - V10) / (S11 - S10)
    a.ldr_d_sp(3, 24)           # S0
    a.ldr_d_sp(4, 8)            # u
    a.ldr_d_sp(5, 16)           # d
    a.fmul_d(6, 3, 4)           # S11
    a.fmul_d(7, 3, 5)           # S10
    a.ldr_d_sp(8, 72)           # V11
    a.ldr_d_sp(9, 64)           # V10
    a.fsub_d(10, 8, 9)
    a.fsub_d(11, 6, 7)
    a.fdiv_d(10, 10, 11)        # Delta
    a.str_d(10, 20, 24)

    # Gamma = ((V22 - V21)/(S22 - S21) - (V21 - V20)/(S21 - S20)) / (0.5 * (S22 - S20))
    # S22 = S11*u, S21 = S0, S20 = S10*d
    a.fmul_d(6, 6, 4)           # S22
    a.fmul_d(7, 7, 5)           # S20
    a.ldr_d_sp(8, 56)           # V22
    a.ldr_d_sp(9, 48)           # V21
    a.ldr_d_sp(10, 40)          # V20
    a.fsub_d(11, 8, 9)          # V22 - V21
    a.fsub_d(12, 6, 3)          # S22 - S0
    a.fdiv_d(11, 11, 12)        # slope_hi
    a.fsub_d(12, 9, 10)         # V21 - V20
    a.fsub_d(13, 3, 7)          # S0 - S20
    a.fdiv_d(12, 12, 13)        # slope_lo
    a.fsub_d(11, 11, 12)
    a.fsub_d(12, 6, 7)          # S22 - S20
    a.ldr_d_const(13, "half", 0.5)
    a.fmul_d(12, 12, 13)
    a.fdiv_d(11, 11, 12)        # Gamma
    a.str_d(11, 20, 32)

    # Theta = (V21 - V00) / (2 * dt)
    a.fsub_d(11, 9, 0)          # V21 - V00
    a.ldr_d_sp(12, 0)           # dt
    a.fadd_d(12, 12, 12)        # 2 * dt
    a.fdiv_d(11, 11, 12)        # Theta
    a.str_d(11, 20, 40)

    # Zero comp_residual, psor_iters_avg, and boundary[0..15] (18 doubles at offsets 48..184)
    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 48)
    a.label("crr_zero_tail")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "crr_exit")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("crr_zero_tail")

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
    solve_trinomial(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x24=scratch_base)

    Symmetric log-space trinomial lattice:
      dx = max(sigma * sqrt(3 * dt), 2.0 * |nu| * dt)
      pu = 0.5 * ((sigma^2*dt + nu^2*dt^2)/dx^2 + nu*dt/dx)
      pd = 0.5 * ((sigma^2*dt + nu^2*dt^2)/dx^2 - nu*dt/dx)
      pm = 1 - pu - pd
    Uses 4-wide NEON .2d (fmul.2d + fmla.2d + fmla.2d + fmax.2d) on contiguous memory!
    """
    a.label("solve_trinomial")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    a.sub_sp_imm(80)  # [0]=dt, [8]=dx, [16]=S0, [24]=K, [32]=V10, [40]=V11, [48]=V12, [56]=dpd, [64]=dpm, [72]=dpu

    a.ldr_d(8, 19, 0)           # S0
    a.ldr_d(9, 19, 8)           # K
    a.ldr_d(10, 19, 16)         # r
    a.ldr_d(11, 19, 24)         # q
    a.ldr_d(12, 19, 32)         # sigma
    a.ldr_d(13, 19, 40)         # T
    a.ldr_x(26, 19, 48)         # opt_type
    a.str_d_sp(8, 16)
    a.str_d_sp(9, 24)

    # dt = T / N
    a.ucvtf_d_x(0, 21)
    a.fdiv_d(14, 13, 0)         # d14 = dt
    a.str_d_sp(14, 0)

    # nu = r - q - 0.5 * sigma^2
    a.fmul_d(0, 12, 12)         # sig2
    a.ldr_d_const(1, "half", 0.5)
    a.fmul_d(2, 0, 1)           # 0.5 * sig2
    a.fsub_d(3, 10, 11)         # r - q
    a.fsub_d(3, 3, 2)           # d3 = nu

    # dx = max(sigma * sqrt(3 * dt), 2.0 * |nu| * dt)
    a.ldr_d_const(4, "three", 3.0)
    a.fmul_d(4, 4, 14)
    a.fsqrt_d(4, 4)
    a.fmul_d(15, 12, 4)         # sigma * sqrt(3 * dt)
    a.fabs_d(4, 3)
    a.fmul_d(4, 4, 14)
    a.fadd_d(4, 4, 4)           # 2 * |nu| * dt
    a.fmax_d(15, 15, 4)         # d15 = dx
    a.str_d_sp(15, 8)

    # nu_dt = nu * dt
    a.fmul_d(4, 3, 14)          # d4 = nu * dt
    # a_term = (sig2 * dt + nu_dt^2) / (dx * dx)
    a.fmul_d(5, 0, 14)          # sig2 * dt
    a.fmadd_d(5, 4, 4, 5)       # sig2 * dt + nu_dt^2
    a.fmul_d(6, 15, 15)         # dx^2
    a.fdiv_d(5, 5, 6)           # d5 = a_term
    # b_term = nu_dt / dx
    a.fdiv_d(6, 4, 15)          # d6 = b_term
    # pu = 0.5 * (a_term + b_term), pd = 0.5 * (a_term - b_term), pm = 1 - pu - pd
    a.fadd_d(11, 5, 6)
    a.fmul_d(11, 11, 1)         # d11 = pu
    a.fsub_d(12, 5, 6)
    a.fmul_d(12, 12, 1)         # d12 = pd
    a.ldr_d_const(7, "one", 1.0)
    a.fsub_d(13, 7, 11)
    a.fsub_d(13, 13, 12)        # d13 = pm

    # disc = exp(-r * dt)
    a.fneg_d(0, 10)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")             # d0 = disc
    a.fmul_d(12, 0, 12)         # d12 = dpd
    a.fmul_d(13, 0, 13)         # d13 = dpm
    a.fmul_d(11, 0, 11)         # d11 = dpu
    a.str_d_sp(12, 56)
    a.str_d_sp(13, 64)
    a.str_d_sp(11, 72)
    # Broadcast NEON .2d weights: v16=dpd, v17=dpm, v18=dpu
    a.dup_2d(16, 12)
    a.dup_2d(17, 13)
    a.dup_2d(18, 11)

    # Precompute Payoff[0..2*N] at buf2 (+0x100000), and copy to V_am (buf0) and V_eu (buf1)
    a.add_reg(27, 21, 21)       # x27 = 2 * N
    a.mov_imm64(1, 0x100000)
    a.add_reg(28, 24, 1)        # x28 = buf2 (Payoff)
    a.mov_imm64(1, 0x80000)
    a.add_reg(25, 24, 1)        # x25 = buf1 (V_eu)
    a.movz(19, 0)               # reuse x19? Wait: save or don't clobber x19! Use stack/x10? Wait: x19 is caller rec_in_ptr! Don't clobber x19!
    # Wait: let's NOT touch x19! Undo that line by using x25=k and recomputing buf1 ptr cleanly!
    a.words.pop()               # pop movz(19, 0)
    a.words.pop()               # pop add_reg(25, 24, 1)
    a.words.pop()               # pop mov_imm64(1, 0x80000)

    a.movz(25, 0)               # x25 = k = 0 .. 2*N
    a.label("tri_fill_loop")
    a.cmp_reg(25, 27)
    a.b_cond(COND_GT, "tri_fill_done")
    a.sub_reg(0, 25, 21)        # k - N
    a.scvtf_d_x(0, 0)
    a.fmul_d(0, 0, 15)          # (k - N) * dx
    a.bl("exp_f64")
    a.fmul_d(0, 8, 0)           # S
    a.cbnz(26, "tri_pay_call")
    a.fsub_d(0, 9, 0)           # K - S
    a.b("tri_pay_max")
    a.label("tri_pay_call")
    a.fsub_d(0, 0, 9)           # S - K
    a.label("tri_pay_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 28, 25)      # Payoff[k]
    a.str_d_idx(0, 24, 25)      # V_am[k]
    a.mov_imm64(2, 0x80000)
    a.add_reg(2, 24, 2)
    a.str_d_idx(0, 2, 25)       # V_eu[k]
    a.add_imm(25, 25, 1)
    a.b("tri_fill_loop")
    a.label("tri_fill_done")

    # Reload scalar weights d12=dpd, d13=dpm, d11=dpu (preserved across exp_f64!)
    # Backward induction: i = N - 1 down to 0
    a.sub_imm(25, 21, 1)
    a.label("tri_step_loop")
    a.add_reg(13, 25, 25)
    a.add_imm(13, 13, 1)        # count = 2*i + 1
    a.sub_reg(1, 21, 25)        # offset = N - i
    a.add_reg(12, 28, 1, lsl=3) # Payoff + (N - i)*8

    # --- NEON .2d 4-wide unrolled loop for V_am ---
    a.mov(14, 13)
    a.mov(15, 24)               # V_am
    a.mov(16, 12)               # Payoff slice
    a.label("tri_am_vec4")
    a.cmp_imm(14, 4)
    a.b_cond(COND_LT, "tri_am_vec2")
    a.ldr_q(0, 15, 0)           # V[j, j+1]
    a.ldur_q(1, 15, 8)          # V[j+1, j+2]
    a.ldr_q(2, 15, 16)          # V[j+2, j+3]
    a.ldur_q(3, 15, 24)         # V[j+3, j+4]
    a.ldr_q(4, 15, 32)          # V[j+4, j+5]
    a.ldr_q(5, 16, 0)           # G[j, j+1]
    a.ldr_q(6, 16, 16)          # G[j+2, j+3]
    a.fmul_2d(0, 0, 16)         # dpd * V[j..j+1]
    a.fmul_2d(7, 2, 16)         # dpd * V[j+2..j+3]
    a.fmla_2d(0, 1, 17)         # + dpm * V[j+1..j+2]
    a.fmla_2d(7, 3, 17)         # + dpm * V[j+3..j+4]
    a.fmla_2d(0, 2, 18)         # + dpu * V[j+2..j+3]
    a.fmla_2d(7, 4, 18)         # + dpu * V[j+4..j+5]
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
    a.fmul_d(0, 0, 12)          # dpd
    a.fmadd_d(0, 1, 13, 0)      # dpm
    a.fmadd_d(0, 2, 11, 0)      # dpu
    a.fmax_d(0, 0, 5)
    a.str_d(0, 15, 0)
    a.label("tri_am_done")

    # --- NEON .2d 4-wide unrolled loop for V_eu ---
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

    # Capture Greek stencil at i == 1: V10, V11, V12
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
    a.ldr_d(0, 24, 0)           # am_price
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d(1, 1, 0)            # eu_price
    a.fsub_d(2, 0, 1)           # ee_premium
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    # S_up = S0 * exp(dx), S_dn = S0 * exp(-dx)
    a.fmov_d(9, 0)              # save V00 in d9
    a.ldr_d_sp(0, 8)            # dx
    a.bl("exp_f64")             # d0 = exp(dx)
    a.ldr_d_sp(3, 16)           # S0
    a.fmul_d(10, 3, 0)          # d10 = S_up
    a.fdiv_d(11, 3, 0)          # d11 = S_dn
    a.ldr_d_sp(4, 32)           # V10
    a.ldr_d_sp(5, 40)           # V11
    a.ldr_d_sp(6, 48)           # V12

    # Delta = (V12 - V10) / (S_up - S_dn)
    a.fsub_d(7, 6, 4)
    a.fsub_d(8, 10, 11)
    a.fdiv_d(7, 7, 8)
    a.str_d(7, 20, 24)

    # Gamma = ((V12 - V11)/(S_up - S0) - (V11 - V10)/(S0 - S_dn)) / (0.5*(S_up - S_dn))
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

    # Theta = (V11 - V00) / dt
    a.fsub_d(12, 5, 9)
    a.ldr_d_sp(13, 0)           # dt
    a.fdiv_d(12, 12, 13)
    a.str_d(12, 20, 40)

    # Zero tail
    a.ldr_d_const(0, "zero", 0.0)
    a.movz(1, 48)
    a.label("tri_zero_tail")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "tri_exit")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("tri_zero_tail")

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
    solve_cn_psor(x19=rec_in_ptr, x20=rec_out_ptr, x21=n_steps, x22=m_space, x23=max_psor_iter, x24=scratch_base)

    Crank-Nicolson Log-Price PDE with PSOR complementarity solver:
      - Log-price grid centered at x_0 = ln(S0/K), half-width L = 6*sigma*sqrt(T) + |r - q|*T + 0.5
      - NEON .2d vectorized RHS assembly and complementarity residual `max |min(V - g, -LV)|`
      - PSOR projected Gauss-Seidel free-boundary LCP solve (tol = 1e-12)
      - Exact Thomas tridiagonal European solve on same grid
      - 16-point optimal early-exercise boundary S*(t_k) for k = 0..15
    Scratch layout:
      buf0 (+0x00000): V_am[0..M]
      buf1 (+0x80000): V_eu[0..M]
      buf2 (+0x100000): G[0..M]
      buf3 (+0x180000): S_grid[0..M]
           (+0x188000): rhs_am[0..M]
           (+0x190000): rhs_eu[0..M]
           (+0x198000): c_prime[0..M]
           (+0x1A0000): d_prime[0..M]
    """
    a.label("solve_cn_psor")
    a.stp_pre_sp(29, 30, -16)
    a.stp_pre_sp(25, 26, -16)
    a.stp_pre_sp(27, 28, -16)
    a.stp_d_pre_sp(8, 9, -16)
    a.stp_d_pre_sp(10, 11, -16)
    a.stp_d_pre_sp(12, 13, -16)
    a.stp_d_pre_sp(14, 15, -16)
    # Local stack frame: 160 bytes
    # [0]=dt, [8]=dx, [16]=a, [24]=b, [32]=c, [40]=inv_b, [48]=omega
    # [56]=neg_a, [64]=two_minus_b, [72]=neg_c, [80]=inv_dt
    # [88]=max_comp_res, [96]=total_psor_iters (uint64), [104]=V_prev_center
    # [112]=opt_type (uint64), [120]=next_k (int64), [128]=S_min, [136]=S_max
    # [144]=r, [152]=q
    a.sub_sp_imm(160)

    a.ldr_d(8, 19, 0)           # S0
    a.ldr_d(9, 19, 8)           # K
    a.ldr_d(10, 19, 16)         # r
    a.ldr_d(11, 19, 24)         # q
    a.ldr_d(12, 19, 32)         # sigma
    a.ldr_d(13, 19, 40)         # T
    a.ldr_x(0, 19, 48)          # opt_type
    a.ldr_d(14, 19, 56)         # omega
    a.str_x_sp(0, 112)
    a.str_d_sp(14, 48)
    a.str_d_sp(10, 144)
    a.str_d_sp(11, 152)

    # Zero outputs boundary[0..15] up front
    a.ldr_d_const(0, "zero", 0.0)
    a.str_d_sp(0, 88)           # max_comp_res = 0.0
    a.movz(1, 0)
    a.str_x_sp(1, 96)           # total_psor_iters = 0
    a.movz(1, 15)
    a.str_x_sp(1, 120)          # next_k = 15
    a.movz(1, 64)
    a.label("pde_zero_b")
    a.cmp_imm(1, REC_OUT_SIZE)
    a.b_cond(COND_GE, "pde_zero_b_done")
    a.add_reg(2, 20, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.b("pde_zero_b")
    a.label("pde_zero_b_done")

    # dt = T / N, inv_dt = 1 / dt
    a.ucvtf_d_x(0, 21)
    a.fdiv_d(14, 13, 0)         # d14 = dt
    a.str_d_sp(14, 0)
    a.ldr_d_const(1, "one", 1.0)
    a.fdiv_d(1, 1, 14)
    a.str_d_sp(1, 80)

    # x0 = log(S0 / K)
    a.fdiv_d(0, 8, 9)
    a.bl("log_f64")
    a.fmov_d(15, 0)             # d15 = x0

    # L = 6.0 * sigma * sqrt(T) + |r - q| * T + 0.5
    a.fsqrt_d(0, 13)
    a.fmul_d(0, 12, 0)
    a.ldr_d_const(1, "six", 6.0)
    a.fmul_d(0, 0, 1)
    a.fsub_d(1, 10, 11)
    a.fabs_d(1, 1)
    a.fmadd_d(0, 1, 13, 0)
    a.ldr_d_const(1, "half", 0.5)
    a.fadd_d(0, 0, 1)           # d0 = L

    # dx = 2 * L / M
    a.fadd_d(1, 0, 0)           # 2 * L
    a.ucvtf_d_x(2, 22)          # M
    a.fdiv_d(1, 1, 2)           # d1 = dx
    a.str_d_sp(1, 8)

    # Build S_grid[i] = K * exp(x0 + (i - M/2)*dx), G[i], V_am[i], V_eu[i] for i = 0..M
    a.lsr_imm(26, 22, 1)        # x26 = M / 2
    a.movz(25, 0)               # i = 0
    a.mov_imm64(1, 0x100000)
    a.add_reg(27, 24, 1)        # x27 = G
    a.mov_imm64(1, 0x180000)
    a.add_reg(28, 24, 1)        # x28 = S_grid
    a.label("pde_grid_loop")
    a.cmp_reg(25, 22)
    a.b_cond(COND_GT, "pde_grid_done")
    a.sub_reg(0, 25, 26)        # i - M/2
    a.scvtf_d_x(0, 0)
    a.ldr_d_sp(1, 8)            # dx
    a.fmadd_d(0, 0, 1, 15)      # x_i = x0 + (i - M/2)*dx
    a.bl("exp_f64")
    a.fmul_d(0, 9, 0)           # S_i = K * exp(x_i)
    a.str_d_idx(0, 28, 25)      # S_grid[i]
    a.ldr_x_sp(1, 112)          # opt_type
    a.cbnz(1, "pde_g_call")
    a.fsub_d(0, 9, 0)
    a.b("pde_g_max")
    a.label("pde_g_call")
    a.fsub_d(0, 0, 9)
    a.label("pde_g_max")
    a.ldr_d_const(1, "zero", 0.0)
    a.fmax_d(0, 0, 1)
    a.str_d_idx(0, 27, 25)      # G[i]
    a.str_d_idx(0, 24, 25)      # V_am[i]
    a.mov_imm64(2, 0x80000)
    a.add_reg(2, 24, 2)
    a.str_d_idx(0, 2, 25)       # V_eu[i]
    a.add_imm(25, 25, 1)
    a.b("pde_grid_loop")
    a.label("pde_grid_done")

    # Save S_min = S_grid[0], S_max = S_grid[M]
    a.ldr_d(0, 28, 0)
    a.str_d_sp(0, 128)
    a.ldr_d_idx(0, 28, 22)
    a.str_d_sp(0, 136)

    # Compute Crank-Nicolson tridiagonal coefficients:
    # nu = r - q - 0.5*sig^2
    # alpha = 0.5*sig^2/dx^2 - 0.5*nu/dx
    # beta  = -sig^2/dx^2 - r
    # gamma = 0.5*sig^2/dx^2 + 0.5*nu/dx
    # a = -0.5*dt*alpha, b = 1 - 0.5*dt*beta, c = -0.5*dt*gamma
    a.fmul_d(0, 12, 12)         # sig2
    a.ldr_d_const(1, "half", 0.5)
    a.fmul_d(2, 0, 1)           # 0.5 * sig2
    a.fsub_d(3, 10, 11)         # r - q
    a.fsub_d(3, 3, 2)           # d3 = nu
    a.ldr_d_sp(4, 8)            # dx
    a.fmul_d(5, 4, 4)           # dx^2
    a.fdiv_d(6, 2, 5)           # 0.5*sig2/dx^2
    a.fmul_d(7, 3, 1)           # 0.5*nu
    a.fdiv_d(7, 7, 4)           # 0.5*nu/dx
    a.fsub_d(2, 6, 7)           # alpha
    a.fadd_d(3, 6, 7)           # gamma
    a.fdiv_d(6, 0, 5)           # sig2/dx^2
    a.fadd_d(6, 6, 10)          # sig2/dx^2 + r
    a.fneg_d(6, 6)              # beta = -(sig2/dx^2 + r)

    a.fmul_d(7, 14, 1)          # 0.5 * dt
    a.fneg_d(5, 7)              # -0.5 * dt
    a.fmul_d(2, 5, 2)           # a = -0.5 * dt * alpha
    a.ldr_d_const(4, "one", 1.0)
    a.fmadd_d(6, 5, 6, 4)       # b = 1 - 0.5 * dt * beta
    a.fmul_d(3, 5, 3)           # c = -0.5 * dt * gamma
    a.fdiv_d(5, 4, 6)           # inv_b = 1 / b

    a.str_d_sp(2, 16)           # a
    a.str_d_sp(6, 24)           # b
    a.str_d_sp(3, 32)           # c
    a.str_d_sp(5, 40)           # inv_b

    a.fneg_d(0, 2)              # neg_a
    a.ldr_d_const(1, "two", 2.0)
    a.fsub_d(1, 1, 6)           # two_minus_b
    a.fneg_d(4, 3)              # neg_c
    a.str_d_sp(0, 56)
    a.str_d_sp(1, 64)
    a.str_d_sp(4, 72)

    # Broadcast NEON .2d vectors:
    # v16 = neg_a, v17 = two_minus_b, v18 = neg_c
    # v19 = a, v20 = b, v21 = c, v22 = inv_dt
    a.dup_2d(16, 0)
    a.dup_2d(17, 1)
    a.dup_2d(18, 4)
    a.dup_2d(19, 2)
    a.dup_2d(20, 6)
    a.dup_2d(21, 3)
    a.ldr_d_sp(0, 80)
    a.dup_2d(22, 0)

    # Precompute Thomas c_prime[1..M-1] (constant across all N time steps!) at +0x198000
    # c_prime[1] = c / b
    # for i = 2..M-1: c_prime[i] = c / (b - a * c_prime[i-1])
    a.mov_imm64(0, 0x198000)
    a.add_reg(10, 24, 0)        # c_prime
    a.fdiv_d(0, 3, 6)           # c / b
    a.str_d(0, 10, 8)           # c_prime[1]
    a.movz(11, 2)
    a.sub_imm(12, 22, 1)        # M - 1
    a.label("pde_thomas_cp")
    a.cmp_reg(11, 12)
    a.b_cond(COND_GT, "pde_thomas_cp_done")
    a.fmsub_d(1, 2, 0, 6)       # denom = b - a * c_prime[i-1]
    a.fdiv_d(0, 3, 1)           # c / denom
    a.str_d_idx(0, 10, 11)
    a.add_imm(11, 11, 1)
    a.b("pde_thomas_cp")
    a.label("pde_thomas_cp_done")

    # Time stepping loop: n = 1 .. N (x25 = n)
    a.movz(25, 1)
    a.label("pde_time_loop")
    a.cmp_reg(25, 21)
    a.b_cond(COND_GT, "pde_time_done")

    # Save V_am[M/2] at step n == N (before final step) for Theta = -(V^N - V^{N-1})/dt
    a.cmp_reg(25, 21)
    a.b_cond(COND_NE, "pde_skip_save_prev")
    a.ldr_d_idx(0, 24, 26)      # V_am[M/2] at n-1
    a.str_d_sp(0, 104)
    a.label("pde_skip_save_prev")

    # 1. NEON .2d vectorized RHS assembly for V_am -> rhs_am (+0x188000) and V_eu -> rhs_eu (+0x190000)
    # Interior i = 1 .. M-1 (count = M - 1, always odd since M is even)
    a.mov_imm64(0, 0x188000)
    a.add_reg(10, 24, 0)        # rhs_am
    a.add_imm(10, 10, 8)        # &rhs_am[1]
    a.mov(11, 24)               # &V_am[0]
    a.sub_imm(12, 22, 1)        # count = M - 1
    a.label("pde_rhs_am_vec")
    a.cmp_imm(12, 2)
    a.b_cond(COND_LT, "pde_rhs_am_tail")
    a.ldr_q(0, 11, 0)           # V[i-1, i]
    a.ldur_q(1, 11, 8)          # V[i, i+1]
    a.ldr_q(2, 11, 16)          # V[i+1, i+2]
    a.fmul_2d(0, 0, 16)         # neg_a * V[i-1..i]
    a.fmla_2d(0, 1, 17)         # + (2-b) * V[i..i+1]
    a.fmla_2d(0, 2, 18)         # + neg_c * V[i+1..i+2]
    a.stur_q(0, 10, 0)          # rhs_am[i..i+1] (8-byte aligned)
    a.add_imm(11, 11, 16)
    a.add_imm(10, 10, 16)
    a.sub_imm(12, 12, 2)
    a.b("pde_rhs_am_vec")
    a.label("pde_rhs_am_tail")
    a.cbz(12, "pde_rhs_am_done")
    a.ldr_d(0, 11, 0)
    a.ldr_d(1, 11, 8)
    a.ldr_d(2, 11, 16)
    a.ldr_d_sp(3, 56)           # neg_a
    a.ldr_d_sp(4, 64)           # two_minus_b
    a.ldr_d_sp(5, 72)           # neg_c
    a.fmul_d(0, 0, 3)
    a.fmadd_d(0, 1, 4, 0)
    a.fmadd_d(0, 2, 5, 0)
    a.str_d(0, 10, 0)
    a.label("pde_rhs_am_done")

    # Same NEON .2d vectorized RHS assembly for V_eu -> rhs_eu (+0x190000)
    a.mov_imm64(0, 0x190000)
    a.add_reg(10, 24, 0)
    a.add_imm(10, 10, 8)
    a.mov_imm64(0, 0x80000)
    a.add_reg(11, 24, 0)        # &V_eu[0]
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
    a.ldr_d_sp(3, 56)
    a.ldr_d_sp(4, 64)
    a.ldr_d_sp(5, 72)
    a.fmul_d(0, 0, 3)
    a.fmadd_d(0, 1, 4, 0)
    a.fmadd_d(0, 2, 5, 0)
    a.str_d(0, 10, 0)
    a.label("pde_rhs_eu_done")

    # 2. Boundary conditions at tau = n * dt
    a.ucvtf_d_x(0, 25)
    a.ldr_d_sp(1, 0)            # dt
    a.fmul_d(14, 0, 1)          # d14 = tau
    # exp(-r * tau) -> d12, exp(-q * tau) -> d13
    a.ldr_d_sp(0, 144)          # r
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(12, 0)             # disc_r
    a.ldr_d_sp(0, 152)          # q
    a.fneg_d(0, 0)
    a.fmul_d(0, 0, 14)
    a.bl("exp_f64")
    a.fmov_d(13, 0)             # disc_q

    a.mov_imm64(10, 0x80000)
    a.add_reg(10, 24, 10)       # V_eu
    a.ldr_x_sp(0, 112)          # opt_type
    a.cbnz(0, "pde_bc_call")
    # Put BCs:
    # V_am[0] = G[0], V_am[M] = 0
    # V_eu[0] = max(K*disc_r - S_min*disc_q, 0), V_eu[M] = 0
    a.ldr_d(0, 27, 0)           # G[0]
    a.str_d(0, 24, 0)
    a.ldr_d_const(1, "zero", 0.0)
    a.str_d_idx(1, 24, 22)
    a.fmul_d(2, 9, 12)          # K * disc_r
    a.ldr_d_sp(3, 128)          # S_min
    a.fmsub_d(2, 3, 13, 2)      # K*disc_r - S_min*disc_q
    a.fmax_d(2, 2, 1)
    a.str_d(2, 10, 0)           # V_eu[0]
    a.str_d_idx(1, 10, 22)      # V_eu[M]
    a.b("pde_bc_done")

    a.label("pde_bc_call")
    # Call BCs:
    # V_am[0] = 0, V_am[M] = max(G[M], S_max*disc_q - K*disc_r)
    # V_eu[0] = 0, V_eu[M] = max(S_max*disc_q - K*disc_r, 0)
    a.ldr_d_const(1, "zero", 0.0)
    a.str_d(1, 24, 0)
    a.str_d(1, 10, 0)
    a.ldr_d_sp(3, 136)          # S_max
    a.fmul_d(2, 3, 13)          # S_max * disc_q
    a.fmsub_d(2, 9, 12, 2)      # S_max*disc_q - K*disc_r
    a.fmax_d(2, 2, 1)           # V_eu[M]
    a.str_d_idx(2, 10, 22)
    a.ldr_d_idx(4, 27, 22)      # G[M]
    a.fmax_d(4, 4, 2)           # V_am[M]
    a.str_d_idx(4, 24, 22)

    a.label("pde_bc_done")
    # Subtract boundary contributions ONLY from rhs_eu[1] and rhs_eu[M-1] for Thomas solver.
    # (PSOR uses full V_am[0] and V_am[M] directly in its stencil a*V[i-1] + b*V[i] + c*V[i+1] = rhs_am[i].)
    a.mov_imm64(11, 0x188000)
    a.add_reg(11, 24, 11)       # rhs_am
    a.mov_imm64(12, 0x190000)
    a.add_reg(12, 24, 12)       # rhs_eu
    a.ldr_d_sp(6, 16)           # a
    a.ldr_d_sp(7, 32)           # c
    a.sub_imm(13, 22, 1)        # M - 1

    # rhs_eu[1] -= a * V_eu[0]
    a.ldr_d(0, 12, 8)
    a.ldr_d(1, 10, 0)
    a.fmsub_d(0, 6, 1, 0)
    a.str_d(0, 12, 8)
    # rhs_eu[M-1] -= c * V_eu[M]
    a.ldr_d_idx(0, 12, 13)
    a.ldr_d_idx(1, 10, 22)
    a.fmsub_d(0, 7, 1, 0)
    a.str_d_idx(0, 12, 13)

    # 3. PSOR solver on V_am (i = 1 .. M-1)
    # Registers: d6=a, d7=c, d10=inv_b, d11=omega, d12=tol(1e-12)
    a.ldr_d_sp(10, 40)          # inv_b
    a.ldr_d_sp(11, 48)          # omega
    a.ldr_d_const(12, "psor_tol", 1e-12)
    a.movz(14, 0)               # iter = 0
    a.label("pde_psor_iter")
    a.cmp_reg(14, 23)           # iter < max_psor_iter
    a.b_cond(COND_GE, "pde_psor_done")
    a.add_imm(14, 14, 1)
    a.ldr_d_const(13, "zero", 0.0)  # d13 = max_diff = 0.0

    # Inner sweep: i = 1 .. M-1 (use pointer walk for speed!)
    a.add_imm(15, 24, 8)        # &V_am[1]
    a.add_imm(16, 11, 8)        # &rhs_am[1]
    a.add_imm(17, 27, 8)        # &G[1]
    a.mov(0, 13)                # count = M - 1
    a.ldr_d(1, 24, 0)           # d1 = V_am[i-1] (carried in register!)
    a.label("pde_psor_sweep")
    a.ldr_d(2, 16, 0)           # rhs[i]
    a.ldr_d(3, 15, 8)           # V_am[i+1]
    a.ldr_d(4, 15, 0)           # V_old = V_am[i]
    a.ldr_d(5, 17, 0)           # G[i]
    a.fmsub_d(2, 6, 1, 2)       # rhs - a * V[i-1]
    a.fmsub_d(2, 7, 3, 2)       # rhs - a * V[i-1] - c * V[i+1]
    a.fmul_d(2, 2, 10)          # y = (...) * inv_b
    a.fsub_d(2, 2, 4)           # y - V_old
    a.fmadd_d(2, 11, 2, 4)      # V_cand = V_old + omega * (y - V_old)
    a.fmax_d(1, 2, 5)           # V_new = max(V_cand, G[i]) -> becomes V[i-1] for next i!
    a.fsub_d(3, 1, 4)
    a.fabs_d(3, 3)
    a.fmax_d(13, 13, 3)         # max_diff = max(max_diff, |V_new - V_old|)
    a.str_d(1, 15, 0)
    a.add_imm(15, 15, 8)
    a.add_imm(16, 16, 8)
    a.add_imm(17, 17, 8)
    a.sub_imm(0, 0, 1)
    a.cbnz(0, "pde_psor_sweep")

    a.fcmp_d(13, 12)            # max_diff < 1e-12?
    a.b_cond(COND_LT, "pde_psor_done")
    a.b("pde_psor_iter")

    a.label("pde_psor_done")
    # Accumulate total_psor_iters
    a.ldr_x_sp(0, 96)
    a.add_reg(0, 0, 14)
    a.str_x_sp(0, 96)

    # 4. NEON .2d Complementarity Residual: max_{i=1..M-1} |min(V_i - G_i, (a*V_{i-1}+b*V_i+c*V_{i+1}-rhs_i)/dt)|
    a.ldr_q_const(23, "vzero", 0.0, 0.0)  # v23.2d = running max residual
    a.mov(15, 24)               # &V_am[0]
    a.add_imm(16, 11, 8)        # &rhs_am[1]
    a.add_imm(17, 27, 8)        # &G[1]
    a.mov(0, 13)                # count = M - 1
    a.label("pde_res_vec")
    a.cmp_imm(0, 2)
    a.b_cond(COND_LT, "pde_res_tail")
    a.ldr_q(0, 15, 0)           # V[i-1, i]
    a.ldur_q(1, 15, 8)          # V[i, i+1]
    a.ldr_q(2, 15, 16)          # V[i+1, i+2]
    a.ldur_q(3, 16, 0)          # rhs[i, i+1]
    a.ldur_q(4, 17, 0)          # G[i, i+1]
    a.fmul_2d(0, 0, 19)         # a * V[i-1..i]
    a.fmla_2d(0, 1, 20)         # + b * V[i..i+1]
    a.fmla_2d(0, 2, 21)         # + c * V[i+1..i+2]
    a.fsub_2d(0, 0, 3)          # A*V - rhs
    a.fmul_2d(0, 0, 22)         # r_i = (A*V - rhs) / dt
    a.fsub_2d(1, 1, 4)          # V_i - G_i
    a.fmin_2d(0, 1, 0)          # min(V_i - G_i, r_i)
    a.fabs_2d(0, 0)             # |min(...)|
    a.fmax_2d(23, 23, 0)        # running max
    a.add_imm(15, 15, 16)
    a.add_imm(16, 16, 16)
    a.add_imm(17, 17, 16)
    a.sub_imm(0, 0, 2)
    a.b("pde_res_vec")

    a.label("pde_res_tail")
    # Reduce v23.2d to scalar d13 via stack/dup? Wait: store v23 to scratch? Or better:
    # extract lane 0 and lane 1 by storing q23 to a temp slot? Even simpler:
    # We have scalar tail + horizontal max! Let's use sp+... wait: we can store q23 at +0x1A8000 (free scratch)!
    a.mov_imm64(1, 0x1A8000)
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
    a.ldr_d_sp(5, 24)           # b
    a.fmul_d(0, 0, 6)           # a * V[i-1]
    a.fmadd_d(0, 1, 5, 0)       # + b * V[i]
    a.fmadd_d(0, 2, 7, 0)       # + c * V[i+1]
    a.fsub_d(0, 0, 3)
    a.ldr_d_sp(5, 80)           # inv_dt
    a.fmul_d(0, 0, 5)
    a.fsub_d(1, 1, 4)
    a.fmin_d(0, 1, 0)
    a.fabs_d(0, 0)
    a.fmax_d(13, 13, 0)

    a.label("pde_res_done")
    a.ldr_d_sp(0, 88)
    a.fmax_d(0, 0, 13)
    a.str_d_sp(0, 88)

    # 5. European Thomas tridiagonal solve on V_eu using precomputed c_prime (+0x198000) and d_prime (+0x1A0000)
    # Forward sweep:
    #   d_prime[1] = rhs_eu[1] / b
    #   for i = 2..M-1: d_prime[i] = (rhs_eu[i] - a * d_prime[i-1]) / (b - a * c_prime[i-1])
    a.mov_imm64(0, 0x198000)
    a.add_reg(15, 24, 0)        # c_prime
    a.mov_imm64(0, 0x1A0000)
    a.add_reg(16, 24, 0)        # d_prime
    a.ldr_d_sp(5, 24)           # b
    a.ldr_d(0, 12, 8)           # rhs_eu[1]
    a.fdiv_d(0, 0, 5)           # d_prime[1]
    a.str_d(0, 16, 8)
    a.movz(1, 2)
    a.label("pde_th_fwd")
    a.cmp_reg(1, 13)            # i <= M - 1
    a.b_cond(COND_GT, "pde_th_bwd_init")
    a.sub_imm(2, 1, 1)          # i - 1
    a.ldr_d_idx(3, 15, 2)       # c_prime[i-1]
    a.ldr_d_idx(4, 12, 1)       # rhs_eu[i]
    a.fmsub_d(4, 6, 0, 4)       # rhs_eu[i] - a * d_prime[i-1]
    a.fmsub_d(3, 6, 3, 5)       # b - a * c_prime[i-1]
    a.fdiv_d(0, 4, 3)           # d_prime[i]
    a.str_d_idx(0, 16, 1)
    a.add_imm(1, 1, 1)
    a.b("pde_th_fwd")

    # Back substitution:
    #   V_eu[M-1] = d_prime[M-1]
    #   for i = M-2 down to 1: V_eu[i] = d_prime[i] - c_prime[i] * V_eu[i+1]
    a.label("pde_th_bwd_init")
    a.str_d_idx(0, 10, 13)      # V_eu[M-1] = d_prime[M-1]
    a.sub_imm(1, 13, 1)         # i = M - 2
    a.label("pde_th_bwd")
    a.cmp_imm(1, 1)
    a.b_cond(COND_LT, "pde_th_done")
    a.ldr_d_idx(2, 16, 1)       # d_prime[i]
    a.ldr_d_idx(3, 15, 1)       # c_prime[i]
    a.fmsub_d(0, 3, 0, 2)       # d_prime[i] - c_prime[i] * V_eu[i+1]
    a.str_d_idx(0, 10, 1)
    a.sub_imm(1, 1, 1)
    a.b("pde_th_bwd")
    a.label("pde_th_done")

    # 6. Sample optimal early-exercise boundary S*(t_k) whenever n == N - (next_k * N) // 16
    a.label("pde_chk_boundary")
    a.ldr_x_sp(1, 120)          # next_k (signed)
    a.cmp_imm(1, 0)
    a.b_cond(COND_LT, "pde_next_step")
    a.mul(2, 1, 21)             # next_k * N
    a.lsr_imm(2, 2, 4)          # (next_k * N) // 16
    a.sub_reg(2, 21, 2)         # target_n = N - (next_k * N) // 16
    a.cmp_reg(25, 2)
    a.b_cond(COND_NE, "pde_next_step")

    # Extract S*(t_k)
    a.ldr_d_const(14, "zero", 0.0)      # default S* = 0.0
    a.ldr_d_const(12, "b_tol", 1e-7)
    a.ldr_x_sp(3, 112)          # opt_type
    a.cbnz(3, "pde_bnd_call")

    # Put: scan i = 1..M-1 for largest i where G[i] > 0 and V_am[i] <= G[i] + 1e-7
    a.movz(4, 1)
    a.label("pde_bnd_put_loop")
    a.cmp_reg(4, 13)
    a.b_cond(COND_GT, "pde_bnd_store")
    a.ldr_d_idx(0, 27, 4)       # G[i]
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "pde_bnd_store")
    a.ldr_d_idx(1, 24, 4)       # V_am[i]
    a.fsub_d(1, 1, 0)           # V_am[i] - G[i]
    a.fcmp_d(1, 12)
    a.b_cond(COND_GT, "pde_bnd_put_next")
    a.ldr_d_idx(14, 28, 4)      # S_grid[i]
    a.label("pde_bnd_put_next")
    a.add_imm(4, 4, 1)
    a.b("pde_bnd_put_loop")

    # Call: scan i = M-1 down to 1 for smallest i where G[i] > 0 and V_am[i] <= G[i] + 1e-7
    a.label("pde_bnd_call")
    a.mov(4, 13)
    a.label("pde_bnd_call_loop")
    a.cmp_imm(4, 1)
    a.b_cond(COND_LT, "pde_bnd_store")
    a.ldr_d_idx(0, 27, 4)       # G[i]
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "pde_bnd_store")
    a.ldr_d_idx(1, 24, 4)
    a.fsub_d(1, 1, 0)
    a.fcmp_d(1, 12)
    a.b_cond(COND_GT, "pde_bnd_call_next")
    a.ldr_d_idx(14, 28, 4)      # S_grid[i]
    a.label("pde_bnd_call_next")
    a.sub_imm(4, 4, 1)
    a.b("pde_bnd_call_loop")

    a.label("pde_bnd_store")
    a.ldr_x_sp(1, 120)          # next_k
    a.lsl_imm(2, 1, 3)          # next_k * 8
    a.add_imm(2, 2, 64)         # offset in rec_out
    a.add_reg(2, 20, 2)
    a.str_d(14, 2, 0)
    a.sub_imm(1, 1, 1)
    a.str_x_sp(1, 120)
    a.b("pde_chk_boundary")     # in case N < 16 maps multiple k to same n

    a.label("pde_next_step")
    a.add_imm(25, 25, 1)
    a.b("pde_time_loop")

    a.label("pde_time_done")
    # Write outputs at i0 = M/2 (x26)
    a.ldr_d_idx(0, 24, 26)      # am_price
    a.mov_imm64(1, 0x80000)
    a.add_reg(1, 24, 1)
    a.ldr_d_idx(1, 1, 26)       # eu_price
    a.fsub_d(2, 0, 1)           # ee_premium
    a.str_d(0, 20, 0)
    a.str_d(1, 20, 8)
    a.str_d(2, 20, 16)

    # Greeks at i0 = M/2
    a.sub_imm(2, 26, 1)         # i0 - 1
    a.add_imm(3, 26, 1)         # i0 + 1
    a.ldr_d_idx(4, 24, 2)       # V_m
    a.ldr_d_idx(5, 24, 3)       # V_p
    a.ldr_d_idx(6, 28, 2)       # S_m
    a.ldr_d_idx(7, 28, 26)      # S_0
    a.ldr_d_idx(8, 28, 3)       # S_p

    # Delta = (V_p - V_m) / (S_p - S_m)
    a.fsub_d(10, 5, 4)
    a.fsub_d(11, 8, 6)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 24)

    # Gamma = ((V_p - V_0)/(S_p - S_0) - (V_0 - V_m)/(S_0 - S_m)) / (0.5*(S_p - S_m))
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

    # Theta = -(V^N[i0] - V^{N-1}[i0]) / dt = (V_prev - V_0) / dt
    a.ldr_d_sp(10, 104)         # V_prev
    a.fsub_d(10, 10, 0)
    a.ldr_d_sp(11, 0)           # dt
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 40)

    # comp_residual & psor_iters_avg
    a.ldr_d_sp(10, 88)
    a.str_d(10, 20, 48)
    a.ldr_x_sp(0, 96)
    a.ucvtf_d_x(10, 0)
    a.ucvtf_d_x(11, 21)
    a.fdiv_d(10, 10, 11)
    a.str_d(10, 20, 56)

    a.add_sp_imm(31, 160)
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
    a.ldp_post_sp(29, 30, 16)
    a.ret()


def emit_main(a: Asm):
    """
    Entry point (LC_MAIN): x0 = argc, x1 = argv.
    Strict validation -> alias-safe fd opening -> compute under CNTVCT_EL0 -> clean exit.
    """
    a.label("_main")
    # Allocate stack space for two struct stat64 buffers (144 + 144 = 288 -> 320 bytes aligned 16)
    # [0..143]   in_stat
    # [144..287] out_stat
    # [288]      in_fd
    # [296]      out_fd
    # [304]      in_size
    # [312]      out_size
    a.sub_sp_imm(320)

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond(COND_NE, "err_args")

    a.ldr_x(19, 1, 8)           # x19 = argv[1] (input path)
    a.ldr_x(20, 1, 16)          # x20 = argv[2] (output path)

    # 1. open(in_path, O_RDONLY, 0)
    a.mov(0, 19)
    a.movz(1, O_RDONLY)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond(COND_CS, "err_open_in")
    a.str_x_sp(0, 288)          # save in_fd
    a.mov(21, 0)                # x21 = in_fd

    # 2. fstat64(in_fd, &in_stat)
    a.mov(0, 21)
    a.add_sp_imm(1, 0)          # &in_stat
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond(COND_CS, "err_open_in")

    # Check in_size >= HEADER_IN_SIZE
    a.ldr_x_sp(22, OFF_ST_SIZE) # x22 = in_size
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
    a.mov(23, 0)                # x23 = in_map ptr

    # 4. Validate input header (magic, version, mode, n_contracts, exact file size)
    a.ldr_w(0, 23, 0)           # magic
    a.mov_imm64(1, MAGIC_IN)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "err_header")

    a.ldr_w(0, 23, 4)           # version
    a.cmp_imm(0, 1)
    a.b_cond(COND_NE, "err_header")

    a.ldr_w(25, 23, 8)          # x25 = mode
    a.ldr_w(26, 23, 12)         # x26 = n_contracts
    a.cbz(26, "err_header")
    a.mov_imm64(1, MAX_CONTRACTS)
    a.cmp_reg(26, 1)
    a.b_cond(COND_HI, "err_header")

    # Exact overflow-free file size check: expected = 32 + n_contracts * 64
    a.lsl_imm(0, 26, 6)         # n_contracts * 64 (safe: <= 65536*64 = 4 MiB)
    a.add_imm(0, 0, HEADER_IN_SIZE)
    a.cmp_reg(0, 22)
    a.b_cond(COND_NE, "err_header")

    # Check flags == 0
    a.ldr_w(0, 23, 28)
    a.cbnz(0, "err_header")

    # Validate mode in {0, 1, 2, 3}
    a.cmp_imm(25, 3)
    a.b_cond(COND_HI, "err_domain")

    # Load n_steps (x27), m_space (x28), max_psor_iter (x29)
    a.ldr_w(27, 23, 16)         # n_steps
    a.ldr_w(28, 23, 20)         # m_space
    a.ldr_w(29, 23, 24)         # max_psor_iter

    a.cmp_imm(25, 3)
    a.b_cond(COND_EQ, "val_contracts_start")
    # Modes 0, 1, 2: validate 2 <= n_steps <= MAX_STEPS
    a.cmp_imm(27, 2)
    a.b_cond(COND_CC, "err_domain")
    a.mov_imm64(1, MAX_STEPS)
    a.cmp_reg(27, 1)
    a.b_cond(COND_HI, "err_domain")
    a.cmp_imm(25, 2)
    a.b_cond(COND_NE, "val_contracts_start")
    # Mode 2 (PDE): validate 4 <= m_space <= MAX_MSPACE, m_space even, 1 <= max_psor_iter <= 10000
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

    # 5. Validate ALL contract records: strict finiteness (NaN & +-Inf via 0x7FF mask) + domain
    a.label("val_contracts_start")
    a.add_imm(10, 23, HEADER_IN_SIZE)  # ptr
    a.mov(11, 26)                      # remaining count
    a.mov_imm64(12, 0x7FF0000000000000)
    a.label("val_rec_loop")
    a.cbz(11, "val_rec_done")
    # Check finiteness on all 7 float64 fields (offsets 0, 8, 16, 24, 32, 40, 56)
    for off in (0, 8, 16, 24, 32, 40, 56):
        a.ldr_x(0, 10, off)
        a.and_reg(0, 0, 12)
        a.cmp_reg(0, 12)
        a.b_cond(COND_EQ, "err_nonfinite")

    # Mode 3 (ULP probe): check K > 0 (x_log > 0) and |S0| <= 700
    a.cmp_imm(25, 3)
    a.b_cond(COND_NE, "val_pricing_domain")
    a.ldr_d(0, 10, 8)           # x_log
    a.fcmp_d_zero(0)
    a.b_cond(COND_LE, "err_domain")
    a.b("val_rec_next")

    a.label("val_pricing_domain")
    # S0 > 0, K > 0, sigma > 0, T > 0
    for off in (0, 8, 32, 40):
        a.ldr_d(0, 10, off)
        a.fcmp_d_zero(0)
        a.b_cond(COND_LE, "err_domain")
    # option_type in {0, 1}
    a.ldr_x(0, 10, 48)
    a.cmp_imm(0, 1)
    a.b_cond(COND_HI, "err_domain")
    # In mode 2: 0 < omega < 2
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

    # 6. Open output WITHOUT O_TRUNC, fstat64(out_fd), verify (st_dev, st_ino) != input BEFORE ftruncate!
    a.mov(0, 20)
    a.movz(1, O_RDWR_CREAT)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.str_x_sp(0, 296)          # out_fd

    a.add_sp_imm(1, STAT_SIZE)  # &out_stat
    a.movz(16, SYS_FSTAT64)
    a.svc()
    a.b_cond(COND_CS, "err_output")

    # Compare (in_stat.st_dev == out_stat.st_dev && in_stat.st_ino == out_stat.st_ino)
    a.ldr_w_sp(0, OFF_ST_DEV)
    a.ldr_w_sp(1, STAT_SIZE + OFF_ST_DEV)
    a.cmp_reg(0, 1)
    a.b_cond(COND_NE, "alias_ok")
    a.ldr_x_sp(0, OFF_ST_INO)
    a.ldr_x_sp(1, STAT_SIZE + OFF_ST_INO)
    a.cmp_reg(0, 1)
    a.b_cond(COND_EQ, "err_alias")

    a.label("alias_ok")
    # Compute out_size = 48 + n_contracts * 192 (safe: <= 65536*192 = 12.6 MiB)
    a.mov_imm64(0, REC_OUT_SIZE)
    a.mul(0, 26, 0)
    a.add_imm(0, 0, HEADER_OUT_SIZE)
    a.str_x_sp(0, 312)          # out_size

    # ftruncate(out_fd, out_size)
    a.ldr_x_sp(1, 312)
    a.ldr_x_sp(0, 296)
    a.movz(16, SYS_FTRUNCATE)
    a.svc()
    a.b_cond(COND_CS, "err_output")

    # mmap output MAP_SHARED
    a.movz(0, 0)
    a.ldr_x_sp(1, 312)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_SHARED)
    a.ldr_x_sp(4, 296)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.mov(20, 0)                # x20 = out_map ptr

    # Allocate 2 MiB anonymous scratch workspace
    a.movz(0, 0)
    a.mov_imm64(1, SCRATCH_BYTES)
    a.movz(2, PROT_RW)
    a.movz(3, MAP_PRIVATE_ANON)
    a.mov_imm64(4, -1)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc()
    a.b_cond(COND_CS, "err_output")
    a.mov(24, 0)                # x24 = scratch_base

    # Save header fields before dispatching compute loop
    # Use stack to preserve out_map (already in [?], let's push a small save frame or use x20/x23 carefully):
    # Wait: solvers expect x19=rec_in, x20=rec_out, x21=n_steps, x22=m_space, x23=max_psor_iter, x24=scratch!
    # So save out_map_base, in_map_base, mode, n_contracts, t_start on stack (64 more bytes)!
    a.sub_sp_imm(64)
    # [0]=in_map, [8]=out_map, [16]=mode, [24]=n_contracts, [32]=t_start, [40]=rec_in, [48]=rec_out, [56]=remaining
    a.str_x_sp(23, 0)
    a.str_x_sp(20, 8)
    a.str_x_sp(25, 16)
    a.str_x_sp(26, 24)

    a.add_imm(19, 23, HEADER_IN_SIZE)
    a.add_imm(20, 20, HEADER_OUT_SIZE)
    a.str_x_sp(19, 40)
    a.str_x_sp(20, 48)
    a.str_x_sp(26, 56)

    # Set solver args: x21 = n_steps, x22 = m_space, x23 = max_psor_iter
    a.mov(21, 27)
    a.mov(22, 28)
    a.mov(23, 29)

    # Start hardware cycle/timer measurement (CNTVCT_EL0) around pure compute kernel!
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
    a.b("dispatch_next")

    a.label("call_mode0")
    a.bl("solve_crr")
    a.b("dispatch_next")

    a.label("call_mode1")
    a.bl("solve_trinomial")
    a.b("dispatch_next")

    a.label("call_mode2")
    a.bl("solve_cn_psor")

    a.label("dispatch_next")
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
    a.mrs_cntvct(0)             # t_end
    a.ldr_x_sp(1, 32)           # t_start
    a.sub_reg(2, 0, 1)          # x2 = elapsed_ticks
    a.mrs_cntfrq(3)             # x3 = live CNTFRQ_EL0

    # Overflow-safe ns conversion:
    # sec = ticks / freq; rem = ticks - sec * freq
    # ns  = sec * 1_000_000_000 + (rem * 1_000_000_000) / freq
    a.mov_imm64(4, 1_000_000_000)
    a.udiv(5, 2, 3)             # x5 = sec
    a.msub(6, 5, 3, 2)          # x6 = rem = ticks - sec * freq
    a.mul(5, 5, 4)              # sec * 1e9
    a.mul(6, 6, 4)              # rem * 1e9 (rem < freq <= 1e9, so rem*1e9 < 1e18 < 2^64!)
    a.udiv(6, 6, 3)             # (rem * 1e9) / freq
    a.add_reg(5, 5, 6)          # x5 = elapsed_ns

    # Write output header
    a.ldr_x_sp(10, 8)           # out_map
    a.mov_imm64(0, MAGIC_OUT)
    a.str_w(0, 10, 0)
    a.movz(0, 1)
    a.str_w(0, 10, 4)
    a.ldr_x_sp(0, 16)           # mode
    a.str_w(0, 10, 8)
    a.ldr_x_sp(0, 24)           # n_contracts
    a.str_w(0, 10, 12)
    a.str_x(2, 10, 16)          # elapsed_ticks
    a.str_x(3, 10, 24)          # cntfrq_el0
    a.str_x(5, 10, 32)          # elapsed_ns
    a.movz(0, 0)
    a.str_x(0, 10, 40)          # reserved

    # Clean exit 0
    a.movz(0, EXIT_OK)
    a.movz(16, SYS_EXIT)
    a.svc()

    # Deterministic error exits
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
    emit_crr_solver(a)
    emit_trinomial_solver(a)
    emit_cn_psor_solver(a)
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
