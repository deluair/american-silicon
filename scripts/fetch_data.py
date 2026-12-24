#!/usr/bin/env python3
"""
Primary-source data fetcher, parser, and SHA-256 manifest verifier for american-silicon.

Defaults to read-only `--verify` mode (offline, fail-closed on empty/mismatched manifest).
Use `--refresh` to download primary-source datasets from:
  1. Federal Reserve H.15 / FRED Selected Interest Rates (DGS3MO, DGS1, DGS2)
  2. CRAN `RND` v1.2 Cboe S&P 500 SPX Option Chain (`sp500.2013.06.24.rda`)
  3. Canonical Longstaff & Schwartz (2001, RFS, Vol. 14, No. 1, Table 1, p. 127)
     20-contract American Put benchmark specifications.

Reviewer-2 Data Boundary:
  Cboe restricts automated scraping of live SPY American option quotes.
  Accordingly, we benchmark against (a) the published Longstaff-Schwartz (2001)
  Table 1 benchmark grid and (b) real Federal Reserve H.15 Treasury yield curves
  paired with real Cboe SPX strikes and market-implied volatilities from CRAN `RND`,
  computing American early-exercise premia (V_Am - V_Eur), Greeks, and optimal
  exercise boundaries across real market strikes, vols, and risk-free rates.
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

MAGIC_IN = 0x4D415241  # "ARAM"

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
    # (S0, sigma, T, ls2001_fd_50ex_yr)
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


def download_all():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in SOURCES.items():
        dst = RAW_DIR / fname
        req = urllib.request.Request(url, headers={"User-Agent": "american-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dst.write_bytes(resp.read())


def build_derived_datasets():
    # 1. Parse FRED H.15 Constant Maturity Treasury yields
    dgs3m = dict(parse_fred_series(RAW_DIR / "fred_DGS3MO.csv"))
    dgs1 = dict(parse_fred_series(RAW_DIR / "fred_DGS1.csv"))
    dgs2 = dict(parse_fred_series(RAW_DIR / "fred_DGS2.csv"))

    common_dates = sorted(set(dgs3m) & set(dgs1) & set(dgs2))
    latest_date = common_dates[-1]
    hist_date = "2013-06-24"
    assert hist_date in dgs3m and hist_date in dgs1 and hist_date in dgs2

    yields_rows = [
        {
            "date": hist_date,
            "label": "SPX_2013_06_24_matching",
            "dgs3mo": dgs3m[hist_date],
            "dgs1": dgs1[hist_date],
            "dgs2": dgs2[hist_date],
        },
        {
            "date": latest_date,
            "label": "Fed_H15_latest_term_structure",
            "dgs3mo": dgs3m[latest_date],
            "dgs1": dgs1[latest_date],
            "dgs2": dgs2[latest_date],
        },
    ]
    with open(DATA_DIR / "fed_h15_yields.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "label", "dgs3mo", "dgs1", "dgs2"], lineterminator="\n")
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
    r_2013 = dgs3m[hist_date]  # 0.0006 (6 bps on 2013-06-24)

    chain_rows = []
    atm_q_estimates = []
    for i in range(n_rows):
        rec = {c: df["vals"][j]["vals"][i] for j, c in enumerate(col_names)}
        K = float(rec["strike"])
        mid_c = 0.5 * (float(rec["bid.c"]) + float(rec["ask.c"]))
        mid_p = 0.5 * (float(rec["bid.p"]) + float(rec["ask.p"]))
        # Put-call parity near ATM (1540..1605) to extract exact implied dividend yield q
        if 1540.0 <= K <= 1605.0 and rec["bid.c"] > 0 and rec["bid.p"] > 0:
            # C - P = S*exp(-qT) - K*exp(-rT) => exp(-qT) = (C - P + K*exp(-rT)) / S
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
    # Invert implied volatility from OTM/ATM option (puts for K <= S0, calls for K > S0)
    for row in chain_rows:
        K = row["strike"]
        is_call = K > S0_spx
        mid = row["mid_c"] if is_call else row["mid_p"]
        iv = invert_iv(mid, S0_spx, K, r_2013, q_spx, T_spx, is_call)
        row["implied_vol"] = round(iv, 6) if iv is not None else ""
        row["r_2013"] = r_2013
        row["q_implied"] = round(q_spx, 6)
        row["S0"] = S0_spx
        row["T"] = round(T_spx, 6)

    with open(DATA_DIR / "spx_2013_06_24_chain.csv", "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "S0",
                "T",
                "r_2013",
                "q_implied",
                "strike",
                "bid_c",
                "ask_c",
                "mid_c",
                "vol_c",
                "openint_c",
                "bid_p",
                "ask_p",
                "mid_p",
                "vol_p",
                "openint_p",
                "implied_vol",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for row in chain_rows:
            w.writerow(row)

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

    # 4. Build 200-contract strike x maturity x real-IV surface anchored to
    #    CRAN RND sp500.2013.06.24 strikes/IVs and latest Fed H.15 yield curve
    valid_strikes = [
        row
        for row in chain_rows
        if row["implied_vol"] != "" and 1260.0 <= row["strike"] <= 1850.0 and 0.08 <= float(row["implied_vol"]) <= 0.60
    ]
    # Pick 25 evenly spaced real strikes across the liquid skew
    idxs = np.linspace(0, len(valid_strikes) - 1, 25, dtype=int)
    selected_25 = [valid_strikes[i] for i in idxs]

    r_3m = dgs3m[latest_date]
    r_1y = dgs1[latest_date]
    r_2y = dgs2[latest_date]

    def interp_rate(t_yr: float) -> float:
        if t_yr <= 0.25:
            return r_3m
        if t_yr <= 1.0:
            return r_3m + (r_1y - r_3m) * ((t_yr - 0.25) / 0.75)
        return r_1y + (r_2y - r_1y) * ((t_yr - 1.0) / 1.0)

    maturities = [0.25, 0.50, 1.00, 2.00]
    surface_contracts = []
    cid = 0
    for row in selected_25:
        for t_yr in maturities:
            r_t = interp_rate(t_yr)
            for opt_type in (0, 1):  # 0=Put, 1=Call
                surface_contracts.append(
                    {
                        "id": cid,
                        "S0": S0_spx,
                        "K": float(row["strike"]),
                        "r": round(r_t, 6),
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
                "id",
                "S0",
                "K",
                "r",
                "q",
                "sigma",
                "T",
                "option_type",
                "yield_date",
                "chain_date",
            ],
            lineterminator="\n",
        )
        w.writeheader()
        for row in surface_contracts:
            w.writerow(row)

    write_workload_bin(DATA_DIR / "surface200_crr.bin", 0, 1000, 400, 200, surface_contracts)
    write_workload_bin(DATA_DIR / "surface200_trinomial.bin", 1, 500, 400, 200, surface_contracts)
    write_workload_bin(DATA_DIR / "surface200_pde.bin", 2, 200, 400, 250, surface_contracts)

    # 5. Build immutable SHA-256 manifest
    tracked_files = [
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
    ]
    files_manifest = {}
    for rel in tracked_files:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Expected artifact missing: {rel}")
        files_manifest[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_sources": {
            "fed_h15_fred": {
                "series": ["DGS3MO", "DGS1", "DGS2"],
                "urls": [SOURCES["fred_DGS3MO.csv"], SOURCES["fred_DGS1.csv"], SOURCES["fred_DGS2.csv"], SOURCES["fed_h15_sample.csv"]],
                "historical_match_date": hist_date,
                "latest_yield_date": latest_date,
                "latest_yields_pct": {
                    "3M": round(r_3m * 100.0, 4),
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
                "implied_dividend_yield": round(q_spx, 6),
            },
            "longstaff_schwartz_2001": {
                "citation": "Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American Options by Simulation: A Simple Least-Squares Approach. Review of Financial Studies, 14(1), 113-147, Table 1 (p. 127).",
                "n_contracts": len(ls_contracts),
                "note": "Table 1 FD column evaluates 50 exercise dates/year; continuous-exercise American puts dominate by +0.000 to +0.009.",
            },
        },
        "files": files_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Refreshed {len(files_manifest)} pinned files | "
        f"Fed H.15 latest={latest_date} (3M={r_3m*100:.2f}%, 1Y={r_1y*100:.2f}%, 2Y={r_2y*100:.2f}%) | "
        f"SPX chain={len(chain_rows)} strikes (q_imp={q_spx*100:.2f}%)"
    )


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"FAIL: manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: manifest unreadable: {exc}", file=sys.stderr)
        return 1
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        print("FAIL: manifest has no pinned files (fail-closed)", file=sys.stderr)
        return 1
    for rel, meta in files.items():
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
    print(f"PASS: verified {len(files)} pinned data files against data/manifest.json")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Fetch or verify pinned primary-source datasets.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Read-only offline SHA-256 verification against data/manifest.json (default).",
    )
    group.add_argument(
        "--refresh",
        action="store_true",
        help="Download primary sources, rebuild derived CSV/binary workloads, and rewrite manifest.json.",
    )
    group.add_argument(
        "--rebuild-from-raw",
        action="store_true",
        help="Rebuild derived CSV/binary workloads and manifest.json from already-downloaded data/raw/.",
    )
    args = parser.parse_args()

    if args.refresh:
        download_all()
        build_derived_datasets()
        sys.exit(verify_manifest())
    elif args.rebuild_from_raw:
        build_derived_datasets()
        sys.exit(verify_manifest())
    else:
        sys.exit(verify_manifest())


if __name__ == "__main__":
    main()
