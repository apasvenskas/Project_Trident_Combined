"""Export the original Trident's point-in-time FMP fundamentals for QuantConnect's Object Store.

Run from the Project_Trident_Combined_Proposal folder (it reads that project's caches, read-only):

    cd <...>\\Project_Trident_Combined_Proposal
    python <...>\\Project_Trident_v2_QC\\tools\\export_fmp_fundamentals.py <out_dir> [--from 2016-01-01]

Writes one gzip CSV per year, trident_fmp_<YYYY>.csv.gz. Each row is one stock at one month-end
snapshot, exactly as the local engine sees it at the next rebalance (the latest statement known
on that date). Upload the files to the Object Store under the same names and run main.py with the
parameter fundamentals=fmp.

For live trading, re-run this after each month-end (once the local data refresh has run) and
upload the current year's file again before the first trading day of the new month.
"""
import argparse
import gzip
import io
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
os.environ.setdefault("TRIDENT_AMEND", "A3")

from research import pipeline as P  # noqa: E402
from data import pit_fundamentals as pf  # noqa: E402
from features.phase1_fundamentals import sanitize_fund_timestamps  # noqa: E402

# FMP sector name -> Morningstar sector code (what main.py's scoring keys on)
SECTOR_CODE = {
    "Basic Materials": 101, "Consumer Cyclical": 102, "Financial Services": 103, "Real Estate": 104,
    "Consumer Defensive": 205, "Healthcare": 206, "Utilities": 207, "Communication Services": 308,
    "Energy": 309, "Industrials": 310, "Technology": 311,
}
FIELDS = ["revenue_ttm", "revenue_ttm_yoy_prev", "ebit_ttm", "ebitda_ttm", "gross_profit_ttm", "net_income_ttm",
          "net_income", "interest_expense_ttm", "ocf_ttm", "fcf_ttm", "total_assets", "equity", "total_debt",
          "cash_sti", "shares_dil", "shares_basic"]


def industry_codes(industry: str):
    """Same mapping the local replay uses: only the codes the cyclical rule reads matter."""
    ind = str(industry or "").lower()
    group = 31130 if "semiconductor" in ind else 31110
    code = 31120020 if "computer hardware" in ind else (31120040 if "electronic comp" in ind else 0)
    if code:
        group = 31120
    return group, code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--from", dest="start", default="2016-01-01")
    ap.add_argument("--plain", action="store_true", help="also write uncompressed .csv (for the fmp_url route)")
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    m = P.market()
    cols = [s for s in m["members"] if s in m["close"].columns]
    cal = m["close"].index
    me = pd.DatetimeIndex(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).max().values)
    me = me[me >= pd.Timestamp(a.start)]

    f = pf.add_ttm(sanitize_fund_timestamps(pf.load()))
    panel = pd.MultiIndex.from_product([me, cols], names=["rebalance_date", "symbol"]).to_frame(index=False)
    s = pf.pit_latest(f, panel, stable_ties=True)
    s = s[s.period_end.notna()].copy()
    s["cash_sti"] = s["cash_sti"].fillna(s["cash"])

    mem = pd.read_parquet("data/cache/universe/universe_members.parquet").set_index("symbol")
    mc = m["mcap"].reindex(index=cal, columns=cols)
    mc_long = mc.loc[mc.index.isin(me)].stack().rename("mcap").reset_index()
    mc_long.columns = ["rebalance_date", "symbol", "mcap"]
    s = s.merge(mc_long, on=["rebalance_date", "symbol"], how="left")

    s["cik"] = s["symbol"].map(mem["cik"]).fillna("").astype(str).str.lstrip("0")
    s["sec"] = s["symbol"].map(mem["sector"]).map(SECTOR_CODE).fillna(-1).astype(int)
    codes = s["symbol"].map(mem["industry"]).map(industry_codes)
    s["ig"] = codes.map(lambda t: t[0])
    s["ic"] = codes.map(lambda t: t[1])
    s["d"] = s["rebalance_date"].dt.strftime("%Y%m%d")
    s["pe"] = pd.to_datetime(s["period_end"]).dt.strftime("%Y%m%d")
    ka = pd.to_datetime(s["known_at"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    s["ka"] = ka.dt.strftime("%Y%m%d")

    out_cols = ["d", "symbol", "cik", "sec", "ig", "ic", "mcap", "pe", "ka"] + FIELDS
    total = 0
    for yr, g in s.groupby(s["rebalance_date"].dt.year):
        buf = io.StringIO()
        g[out_cols].to_csv(buf, index=False, float_format="%.7g")
        path = os.path.join(a.out_dir, f"trident_fmp_{yr}.csv.gz")
        with gzip.open(path, "wb", compresslevel=9) as fh:
            fh.write(buf.getvalue().encode("utf-8"))
        if a.plain:
            with open(os.path.join(a.out_dir, f"trident_fmp_{yr}.csv"), "w", encoding="utf-8", newline="") as fh:
                fh.write(buf.getvalue())
        size = os.path.getsize(path)
        total += size
        print(f"{path}: {len(g)} rows, {g['d'].nunique()} month-ends, {size / 1e6:.2f} MB")
    print(f"total {total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
