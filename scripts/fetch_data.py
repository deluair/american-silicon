#!/usr/bin/env python3
"""
Primary-source data fetcher, parser, and SHA-256 manifest verifier for american-silicon.

Defaults to read-only `--verify` mode (offline, stdlib-only, fail-closed on missing,
extra, or mismatched manifest entries).
Use `--refresh` to download primary-source datasets from:
  1. Federal Reserve H.15 / FRED Selected Interest Rates (DGS3MO, H.15 6M RIFLGFCM06_N.B, DGS1, DGS2)
  2. CRAN `RND` v1.2 Cboe S&P 500 SPX Option Chain (`sp500.2013.06.24.rda`)
  3. Canonical Longstaff & Schwartz (2001, RFS, Vol. 14, No. 1, Table 1, p. 127)
     20-contract American Put benchmark specifications.

Data Boundary & Counterfactual Disclosure:
  Cboe restricts automated scraping of live SPY American option quotes.
  Accordingly, we validate against (a) the published Longstaff-Schwartz (2001)
  Table 1 benchmark grid and (b) a hypothetical American-exercise counterfactual
  pairing liquid Cboe SPX (European-style) 53-day implied volatilities and put-call-parity
  dividend yield from CRAN `RND` (2013-06-24) with the latest published Federal Reserve
  H.15 Constant Maturity Treasury curve (converted from semiannual bond-equivalent CMT
  yields to continuous compounding via r = 2 * ln(1 + y_CMT / 2)).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import struct
import sys
import tarfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MAGIC_IN = 0x4D415241  # "ARAM"

# Exact 15-file immutable inventory required by fail-closed --verify
REQUIRED_FILES = (
    "data/raw/fred_DGS3MO.csv",
    "data/raw/fred_DGS1.csv",
    "data/raw/fred_DGS2.csv",
    "data/raw/fed_h15_sample.csv",
    "data/raw/RND_1.2.tar.gz",
    "data/fed_h15_yields.csv",
    "data/spx_2013_06_24_chain.csv",
    "data/ls2001_table1.csv",
    "data/spx_surface_200.csv",
    "data/ls2001_crr.bin",
    "data/ls2001_trinomial.bin",
    "data/ls2001_pde.bin",
    "data/surface200_crr.bin",
    "data/surface200_trinomial.bin",
    "data/surface200_pde.bin",
)

REQUIRED_SOURCE_KEYS = ("fed_h15_fred", "cran_rnd_spx", "longstaff_schwartz_2001")

SOURCES = {
    "fred_DGS3MO.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO",
    "fred_DGS1.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS1",
    "fred_DGS2.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2",
    "fed_h15_sample.csv": (
        "https://www.federalreserve.gov/datadownload/Output.aspx"
        "?rel=H15&series=bf17364827e38702b42a58cf8eaa3f78&lastobs=30"
        "&from=&to=&filetype=csv&label=include&layout=seriescolumn"
    ),
    "RND_1.2.tar.gz": "https://cran.r-project.org/src/contrib/RND_1.2.tar.gz",
}

# Longstaff & Schwartz (2001, RFS 14(1), Table 1, p. 127)
# K = 40, r = 0.06, q = 0.0, 50 exercise dates/year in published FD/LSM columns
LS2001_TABLE1 = [
    (36.0, 0.20, 1.0, 4.478),
    (36.0, 0.20, 2.0, 4.840),
    (36.0, 0.40, 1.0, 7.101),
    (36.0, 0.40, 2.0, 8.508),
    (38.0, 0.20, 1.0, 3.250),
    (38.0, 0.20, 2.0, 3.745),
    (38.0, 0.40, 1.0, 6.148),
    (38.0, 0.40, 2.0, 7.670),
    (40.0, 0.20, 1.0, 2.314),
    (40.0, 0.20, 2.0, 2.885),
    (40.0, 0.40, 1.0, 5.312),
    (40.0, 0.40, 2.0, 6.920),
    (42.0, 0.20, 1.0, 1.617),
    (42.0, 0.20, 2.0, 2.212),
    (42.0, 0.40, 1.0, 4.582),
    (42.0, 0.40, 2.0, 6.248),
    (44.0, 0.20, 1.0, 1.110),
    (44.0, 0.20, 2.0, 1.690),
    (44.0, 0.40, 1.0, 3.948),
    (44.0, 0.40, 2.0, 5.647),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def cmt_to_continuous(y_cmt: float) -> float:
    """Convert semiannual bond-equivalent Federal Reserve H.15 CMT yield to continuous r."""
    return 2.0 * math.log(1.0 + 0.5 * y_cmt)


class RDX2Parser:
    """Minimal pure-Python reader for R RDX2 XDR binary data frames."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0
        self.refs = []

    def read(self, n: int) -> bytes:
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack(">I", self.read(4))[0]

    def i32(self) -> int:
        return struct.unpack(">i", self.read(4))[0]

    def f64(self) -> float:
        return struct.unpack(">d", self.read(8))[0]

    def parse(self):
        hdr = self.read(7)
        if hdr != b"RDX2\nX\n":
            raise ValueError(f"Unsupported RDA header: {hdr!r}")
        self.u32()
        self.u32()
        self.u32()
        return self.read_item()

    def read_item(self):
        flags = self.u32()
        stype = flags & 0xFF
        has_attr = (flags & 0x200) != 0
        has_tag = (flags & 0x400) != 0
        if stype == 254:
            return None
        if stype == 255:
            idx = flags >> 8
            if idx == 0:
                idx = self.u32()
            return self.refs[idx - 1]
        if stype == 1:
            sym = self.read_item()
            self.refs.append(sym)
            return sym
        if stype == 9:
            n = self.i32()
            if n == -1:
                return None
            return self.read(n).decode("utf-8", errors="replace")
        if stype == 2:
            _attr = self.read_item() if has_attr else None
            tag = self.read_item() if has_tag else None
            car = self.read_item()
            cdr = self.read_item()
            return (tag, car, cdr)
        if stype == 13:
            n = self.u32()
            vals = [self.i32() for _ in range(n)]
            attr = self.read_item() if has_attr else None
            return {"type": "int", "vals": vals, "attr": attr}
        if stype == 14:
            n = self.u32()
            vals = [self.f64() for _ in range(n)]
            attr = self.read_item() if has_attr else None
            return {"type": "real", "vals": vals, "attr": attr}
        if stype == 16:
            n = self.u32()
            vals = [self.read_item() for _ in range(n)]
            attr = self.read_item() if has_attr else None
            return {"type": "str", "vals": vals, "attr": attr}
        if stype == 19:
            n = self.u32()
            vals = [self.read_item() for _ in range(n)]
            attr = self.read_item() if has_attr else None
            return {"type": "vec", "vals": vals, "attr": attr}
        raise ValueError(f"Unsupported RDX2 SEXP type {stype}")


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S: float, K: float, r: float, q: float, sigma: float, T: float, is_call: bool) -> float:
    srt = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / srt
    d2 = d1 - srt
    if is_call:
        return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)


def invert_iv(price: float, S: float, K: float, r: float, q: float, T: float, is_call: bool):
    from scipy.optimize import brentq

    intrinsic = (
        max(S * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
        if is_call
        else max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)
    )
    if price <= intrinsic + 1e-6:
        return None
    try:
        return brentq(
            lambda sig: bs_price(S, K, r, q, sig, T, is_call) - price,
            1e-4,
            3.0,
            xtol=1e-10,
            maxiter=200,
        )
    except ValueError:
        return None


def write_workload_bin(
    path: Path,
    mode: int,
    n_steps: int,
    m_space: int,
    max_psor_iter: int,
    contracts: list[dict],
    flags: int = 0,
):
    buf = bytearray()
    buf += struct.pack(
        "<IIIIIIII",
        MAGIC_IN,
        1,
        mode,
        len(contracts),
        n_steps,
        m_space,
        max_psor_iter,
        flags,
    )
    for c in contracts:
        buf += struct.pack(
            "<ddddddQd",
            float(c["S0"]),
            float(c["K"]),
            float(c["r"]),
            float(c["q"]),
            float(c["sigma"]),
            float(c["T"]),
            int(c["option_type"]),
            float(c.get("omega", 1.25)),
        )
    path.write_bytes(buf)


def parse_fred_series(path: Path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for d, v in reader:
            if v and v != ".":
                rows.append((d, float(v) / 100.0))
    return rows


def parse_fed_h15_sample(path: Path) -> dict[str, dict[str, float]]:
    """Parse Federal Reserve H.15 direct download CSV (3M, 6M, 1Y, 2Y CMT yields)."""
    out: dict[str, dict[str, float]] = {}
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        header = None
        for row in reader:
            if row and row[0] == "Time Period":
                header = row
                break
        if header is None:
            raise ValueError("Missing 'Time Period' header in fed_h15_sample.csv")
        idx_3m = header.index("RIFLGFCM03_N.B")
        idx_6m = header.index("RIFLGFCM06_N.B")
        idx_1y = header.index("RIFLGFCY01_N.B")
        idx_2y = header.index("RIFLGFCY02_N.B")
        for row in reader:
            if not row or len(row) <= idx_2y:
                continue
            vals = (row[idx_3m], row[idx_6m], row[idx_1y], row[idx_2y])
            if any(v in ("", "ND") for v in vals):
                continue
            out[row[0]] = {
                "3M": float(vals[0]) / 100.0,
                "6M": float(vals[1]) / 100.0,
                "1Y": float(vals[2]) / 100.0,
                "2Y": float(vals[3]) / 100.0,
            }
    return out


def download_all():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in SOURCES.items():
        dst = RAW_DIR / fname
        req = urllib.request.Request(url, headers={"User-Agent": "american-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())


def build_derived_datasets():
    import numpy as np

    # 1. Parse FRED H.15 series AND direct Fed H.15 sample (including published 6M rate!)
    dgs3m = dict(parse_fred_series(RAW_DIR / "fred_DGS3MO.csv"))
    dgs1 = dict(parse_fred_series(RAW_DIR / "fred_DGS1.csv"))
    dgs2 = dict(parse_fred_series(RAW_DIR / "fred_DGS2.csv"))
    h15_sample = parse_fed_h15_sample(RAW_DIR / "fed_h15_sample.csv")

    common_dates = sorted(set(dgs3m) & set(dgs1) & set(dgs2) & set(h15_sample))
    assert common_dates, "No common date across FRED and Fed H.15 sample"
    latest_date = common_dates[-1]
    hist_date = "2013-06-24"
    assert hist_date in dgs3m and hist_date in dgs1 and hist_date in dgs2

    # Verify FRED and H.15 sample agree on latest_date
    h15_latest = h15_sample[latest_date]
    assert abs(dgs3m[latest_date] - h15_latest["3M"]) < 1e-9
    assert abs(dgs1[latest_date] - h15_latest["1Y"]) < 1e-9
    assert abs(dgs2[latest_date] - h15_latest["2Y"]) < 1e-9

    cmt_3m = h15_latest["3M"]
    cmt_6m = h15_latest["6M"]
    cmt_1y = h15_latest["1Y"]
    cmt_2y = h15_latest["2Y"]

    r_3m = cmt_to_continuous(cmt_3m)
    r_6m = cmt_to_continuous(cmt_6m)
    r_1y = cmt_to_continuous(cmt_1y)
    r_2y = cmt_to_continuous(cmt_2y)

    yields_rows = [
        {
            "date": hist_date,
            "label": "SPX_2013_06_24_matching_CMT",
            "dgs3mo_cmt": round(dgs3m[hist_date], 6),
            "dgs6mo_cmt": "",
            "dgs1_cmt": round(dgs1[hist_date], 6),
            "dgs2_cmt": round(dgs2[hist_date], 6),
            "r3mo_cont": round(cmt_to_continuous(dgs3m[hist_date]), 6),
            "r6mo_cont": "",
            "r1y_cont": round(cmt_to_continuous(dgs1[hist_date]), 6),
            "r2y_cont": round(cmt_to_continuous(dgs2[hist_date]), 6),
        },
        {
            "date": latest_date,
            "label": "Fed_H15_latest_term_structure",
            "dgs3mo_cmt": round(cmt_3m, 6),
            "dgs6mo_cmt": round(cmt_6m, 6),
            "dgs1_cmt": round(cmt_1y, 6),
            "dgs2_cmt": round(cmt_2y, 6),
            "r3mo_cont": round(r_3m, 6),
            "r6mo_cont": round(r_6m, 6),
            "r1y_cont": round(r_1y, 6),
            "r2y_cont": round(r_2y, 6),
        },
    ]
    with open(DATA_DIR / "fed_h15_yields.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "date", "label",
                "dgs3mo_cmt", "dgs6mo_cmt", "dgs1_cmt", "dgs2_cmt",
                "r3mo_cont", "r6mo_cont", "r1y_cont", "r2y_cont",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for row in yields_rows:
            w.writerow(row)

    # 2. Parse CRAN RND sp500.2013.06.24.rda
    with tarfile.open(RAW_DIR / "RND_1.2.tar.gz", "r:gz") as tf:
        raw_rda = tf.extractfile("RND/data/sp500.2013.06.24.rda").read()
    obj = RDX2Parser(gzip.decompress(raw_rda)).parse()
    _name, df, _ = obj

    attrs = {}
    pl = df["attr"]
    while pl is not None:
        tag, car, cdr = pl
        attrs[tag] = car
        pl = cdr
    col_names = attrs["names"]["vals"]
    n_rows = len(df["vals"][0]["vals"])

    S0_spx = 1573.09
    T_spx = 53.0 / 365.0
    r_2013 = cmt_to_continuous(dgs3m[hist_date])  # ~0.000600 on 2013-06-24

    chain_rows = []
    atm_q_estimates = []
    for i in range(n_rows):
        rec = {c: df["vals"][j]["vals"][i] for j, c in enumerate(col_names)}
        K = float(rec["strike"])
        mid_c = 0.5 * (float(rec["bid.c"]) + float(rec["ask.c"]))
        mid_p = 0.5 * (float(rec["bid.p"]) + float(rec["ask.p"]))
        if 1540.0 <= K <= 1605.0 and rec["bid.c"] > 0 and rec["bid.p"] > 0:
            disc_f = (mid_c - mid_p + K * math.exp(-r_2013 * T_spx)) / S0_spx
            if disc_f > 0:
                atm_q_estimates.append(-math.log(disc_f) / T_spx)
        chain_rows.append(
            {
                "strike": K,
                "bid_c": float(rec["bid.c"]),
                "ask_c": float(rec["ask.c"]),
                "mid_c": mid_c,
                "vol_c": int(rec["vol.c"]),
                "openint_c": int(rec["openint.c"]),
                "bid_p": float(rec["bid.p"]),
                "ask_p": float(rec["ask.p"]),
                "mid_p": mid_p,
                "vol_p": int(rec["vol.p"]),
                "openint_p": int(rec["openint.p"]),
            }
        )

    q_spx = float(np.median(atm_q_estimates))
    for row in chain_rows:
        K = row["strike"]
        is_call = K > S0_spx
        mid = row["mid_c"] if is_call else row["mid_p"]
        iv = invert_iv(mid, S0_spx, K, r_2013, q_spx, T_spx, is_call)
        row["implied_vol"] = round(iv, 6) if iv is not None else ""
        row["r_2013"] = round(r_2013, 6)
        row["q_implied"] = round(q_spx, 6)
        row["S0"] = S0_spx
        row["T"] = round(T_spx, 6)

    with open(DATA_DIR / "spx_2013_06_24_chain.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "S0", "T", "r_2013", "q_implied", "strike",
                "bid_c", "ask_c", "mid_c", "vol_c", "openint_c",
                "bid_p", "ask_p", "mid_p", "vol_p", "openint_p",
                "implied_vol",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for row in chain_rows:
            w.writerow(row)

    full_ivs = [float(r["implied_vol"]) for r in chain_rows if r["implied_vol"] != ""]

    # 3. Canonical Longstaff & Schwartz (2001) Table 1 CSV + binary workloads
    ls_contracts = []
    with open(DATA_DIR / "ls2001_table1.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "S0", "K", "r", "q", "sigma", "T", "option_type", "ls2001_fd_50ex_yr"],
            lineterminator="\n",
        )
        w.writeheader()
        for idx, (s0, sig, t_yr, fd_ref) in enumerate(LS2001_TABLE1):
            rec = {
                "id": idx,
                "S0": s0,
                "K": 40.0,
                "r": 0.06,
                "q": 0.0,
                "sigma": sig,
                "T": t_yr,
                "option_type": 0,
                "ls2001_fd_50ex_yr": fd_ref,
            }
            w.writerow(rec)
            ls_contracts.append(rec)

    write_workload_bin(DATA_DIR / "ls2001_crr.bin", 0, 1000, 400, 200, ls_contracts)
    write_workload_bin(DATA_DIR / "ls2001_trinomial.bin", 1, 500, 400, 200, ls_contracts)
    write_workload_bin(DATA_DIR / "ls2001_pde.bin", 2, 200, 400, 250, ls_contracts)

    # 4. Build 200-contract hypothetical American-exercise counterfactual surface:
    #    25 liquid real Cboe SPX strikes (1325..1715, OTM bid >= $0.50 -> zero strike-monotonicity
    #    arbitrage violations across all 4 maturities) x 4 maturities x 2 option types,
    #    paired with actual published Federal Reserve H.15 3M/6M/1Y/2Y CMT yields converted to
    #    continuous compounding via r = 2 * ln(1 + y_CMT / 2).
    liquid_strikes = [
        row
        for row in chain_rows
        if row["implied_vol"] != ""
        and 1325.0 <= row["strike"] <= 1720.0
        and (row["bid_c"] >= 0.50 if row["strike"] > S0_spx else row["bid_p"] >= 0.50)
    ]
    idxs = [round(i * (len(liquid_strikes) - 1) / 24) for i in range(25)]
    selected_25 = [liquid_strikes[i] for i in idxs]

    rate_by_maturity = {
        0.25: (cmt_3m, r_3m),
        0.50: (cmt_6m, r_6m),
        1.00: (cmt_1y, r_1y),
        2.00: (cmt_2y, r_2y),
    }

    # Enforce zero vertical-spread strike-monotonicity violations on European BS prices!
    for t_yr, (_cmt, r_cont) in rate_by_maturity.items():
        prev_c = float("inf")
        prev_p = float("-inf")
        for row in selected_25:
            K = float(row["strike"])
            iv = float(row["implied_vol"])
            c_px = bs_price(S0_spx, K, r_cont, q_spx, iv, t_yr, True)
            p_px = bs_price(S0_spx, K, r_cont, q_spx, iv, t_yr, False)
            assert c_px < prev_c, f"Call strike monotonicity violation at T={t_yr}, K={K}: {c_px} >= {prev_c}"
            assert p_px > prev_p, f"Put strike monotonicity violation at T={t_yr}, K={K}: {p_px} <= {prev_p}"
            prev_c, prev_p = c_px, p_px

    maturities = [0.25, 0.50, 1.00, 2.00]
    surface_contracts = []
    cid = 0
    for row in selected_25:
        for t_yr in maturities:
            y_cmt, r_cont = rate_by_maturity[t_yr]
            for opt_type in (0, 1):
                surface_contracts.append(
                    {
                        "id": cid,
                        "S0": S0_spx,
                        "K": float(row["strike"]),
                        "r": round(r_cont, 6),
                        "r_cmt": round(y_cmt, 6),
                        "q": round(q_spx, 6),
                        "sigma": float(row["implied_vol"]),
                        "T": t_yr,
                        "option_type": opt_type,
                        "yield_date": latest_date,
                        "chain_date": hist_date,
                    }
                )
                cid += 1

    assert len(surface_contracts) == 200
    with open(DATA_DIR / "spx_surface_200.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "id", "S0", "K", "r", "r_cmt", "q", "sigma", "T",
                "option_type", "yield_date", "chain_date",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for row in surface_contracts:
            w.writerow(row)

    write_workload_bin(DATA_DIR / "surface200_crr.bin", 0, 1000, 400, 200, surface_contracts)
    write_workload_bin(DATA_DIR / "surface200_trinomial.bin", 1, 500, 400, 200, surface_contracts)
    write_workload_bin(DATA_DIR / "surface200_pde.bin", 2, 200, 400, 250, surface_contracts)

    # 5. Build immutable exact-15-file SHA-256 manifest
    files_manifest = {}
    for rel in REQUIRED_FILES:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Expected artifact missing: {rel}")
        files_manifest[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    sel_ivs = [float(r["implied_vol"]) for r in selected_25]
    manifest = {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_sources": {
            "fed_h15_fred": {
                "series": ["DGS3MO", "RIFLGFCM06_N.B", "DGS1", "DGS2"],
                "urls": [
                    SOURCES["fred_DGS3MO.csv"],
                    SOURCES["fred_DGS1.csv"],
                    SOURCES["fred_DGS2.csv"],
                    SOURCES["fed_h15_sample.csv"],
                ],
                "historical_match_date": hist_date,
                "latest_yield_date": latest_date,
                "compounding_convention": "H.15 semiannual bond-equivalent CMT yields converted via r_cont = 2 * ln(1 + y_CMT / 2)",
                "latest_cmt_yields_pct": {
                    "3M": round(cmt_3m * 100.0, 4),
                    "6M": round(cmt_6m * 100.0, 4),
                    "1Y": round(cmt_1y * 100.0, 4),
                    "2Y": round(cmt_2y * 100.0, 4),
                },
                "latest_cont_rates_pct": {
                    "3M": round(r_3m * 100.0, 4),
                    "6M": round(r_6m * 100.0, 4),
                    "1Y": round(r_1y * 100.0, 4),
                    "2Y": round(r_2y * 100.0, 4),
                },
            },
            "cran_rnd_spx": {
                "package": "RND 1.2 (CRAN)",
                "dataset": "sp500.2013.06.24",
                "url": SOURCES["RND_1.2.tar.gz"],
                "spot_close": S0_spx,
                "days_to_expiry": 53,
                "n_chain_strikes": len(chain_rows),
                "full_chain_iv_range_pct": [round(min(full_ivs) * 100.0, 4), round(max(full_ivs) * 100.0, 4)],
                "selected_25_strike_range": [float(selected_25[0]["strike"]), float(selected_25[-1]["strike"])],
                "selected_25_iv_range_pct": [round(min(sel_ivs) * 100.0, 4), round(max(sel_ivs) * 100.0, 4)],
                "implied_dividend_yield": round(q_spx, 6),
                "note": "SPX options are European-style; the 200-contract surface is a hypothetical American-exercise counterfactual projecting 53-day liquid SPX IVs across 0.25Y-2.00Y with Dec 2026 Treasury yields and verified zero vertical-spread monotonicity violations.",
            },
            "longstaff_schwartz_2001": {
                "citation": "Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American Options by Simulation: A Simple Least-Squares Approach. Review of Financial Studies, 14(1), 113-147, Table 1 (p. 127).",
                "n_contracts": len(ls_contracts),
                "note": "Table 1 FD column evaluates 50 exercise dates/year (Bermudan); continuous-exercise American prices differ by both exercise-frequency premium and PDE/lattice discretization error.",
            },
        },
        "files": files_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Refreshed {len(files_manifest)} pinned files | "
        f"Fed H.15 latest={latest_date} CMT(3M={cmt_3m*100:.2f}%, 6M={cmt_6m*100:.2f}%, 1Y={cmt_1y*100:.2f}%, 2Y={cmt_2y*100:.2f}%) | "
        f"SPX liquid 25 strikes={selected_25[0]['strike']:.0f}..{selected_25[-1]['strike']:.0f} (q_imp={q_spx*100:.2f}%, 0 monotonicity violations)"
    )


def verify_manifest(manifest_path: Path = MANIFEST_PATH) -> int:
    """Fail-closed exact-set verification against the required 15-file inventory (stdlib-only)."""
    if not manifest_path.is_file():
        print(f"FAIL: manifest missing: {manifest_path}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: manifest unreadable: {exc}", file=sys.stderr)
        return 1

    if not isinstance(manifest, dict):
        print("FAIL: manifest root must be a JSON object", file=sys.stderr)
        return 1

    sources = manifest.get("primary_sources")
    if not isinstance(sources, dict):
        print("FAIL: manifest missing primary_sources provenance metadata", file=sys.stderr)
        return 1
    missing_src = [k for k in REQUIRED_SOURCE_KEYS if not isinstance(sources.get(k), dict) or not sources[k]]
    if missing_src:
        print(f"FAIL: manifest missing required primary_sources keys: {missing_src}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest has no pinned files (fail-closed)", file=sys.stderr)
        return 1

    expected_set = set(REQUIRED_FILES)
    actual_set = set(files.keys())
    missing_entries = sorted(expected_set - actual_set)
    extra_entries = sorted(actual_set - expected_set)
    if missing_entries or extra_entries:
        print(
            f"FAIL: manifest inventory mismatch (fail-closed): "
            f"missing={missing_entries}, extra={extra_entries}",
            file=sys.stderr,
        )
        return 1

    for rel in REQUIRED_FILES:
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"FAIL: malformed metadata for {rel}", file=sys.stderr)
            return 1
        p = ROOT / rel
        if not p.is_file():
            print(f"FAIL: missing pinned file: {rel}", file=sys.stderr)
            return 1
        actual_sha = sha256_file(p)
        actual_bytes = p.stat().st_size
        if actual_sha != meta.get("sha256") or actual_bytes != meta.get("bytes"):
            print(
                f"FAIL: checksum mismatch on {rel} "
                f"(expected {meta.get('sha256')}/{meta.get('bytes')}, got {actual_sha}/{actual_bytes})",
                file=sys.stderr,
            )
            return 1

    print(f"PASS: verified exact {len(REQUIRED_FILES)}-file pinned inventory against {manifest_path.name}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Fetch or verify pinned primary-source datasets.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Read-only offline SHA-256 verification against exact 15-file inventory (default).",
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        default=False,
        help="Download primary sources, rebuild derived CSV/binary workloads, and rewrite manifest.json.",
    )
    group.add_argument(
        "--rebuild-from-raw",
        action="store_true",
        default=False,
        help="Rebuild derived CSV/binary workloads and manifest.json from already-downloaded data/raw/.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Optional alternate manifest path for --verify testing.",
    )
    args = parser.parse_args()

    if args.refresh:
        download_all()
        build_derived_datasets()
        sys.exit(verify_manifest(args.manifest))
    elif args.rebuild_from_raw:
        build_derived_datasets()
        sys.exit(verify_manifest(args.manifest))
    else:
        sys.exit(verify_manifest(args.manifest))


if __name__ == "__main__":
    main()
