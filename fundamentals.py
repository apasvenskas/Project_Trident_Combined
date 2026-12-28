# region imports
from AlgorithmImports import *
from collections import deque
import gzip
import io
import math
import numpy as np
import pandas as pd
# endregion
from config import _NS, _per


class FmpFundamental:
    """Stands in for a QuantConnect Fundamental object, filled from the original's FMP snapshot row.

    Same field layout as the Morningstar object, so the selection and scoring code runs unchanged.
    """
    has_fundamental_data = True
    split_factor = 1.0
    valuation_ratios = None
    company_profile = None

    def __getattr__(self, name):
        # Anything not taken from FMP (dollar_volume, end_time, ...) comes from QuantConnect's own object
        return getattr(self.__dict__["_qc"], name)

    def __init__(self, f, row):
        self.__dict__["_qc"] = f
        nan = float("nan")
        g = lambda k: (nan if row.get(k) is None or row[k] != row[k] else float(row[k]))
        self.symbol = f.symbol
        self.price = f.price
        self.market_cap = g("mcap")
        self.asset_classification = _NS(
            morningstar_sector_code=int(row["sec"]),
            morningstar_industry_group_code=int(row["ig"]),
            morningstar_industry_code=int(row["ic"]),
        )
        # The original universe is already US common stock with one share class per company
        self.company_reference = _NS(country_id="USA", primary_exchange_id="", company_id=str(row["symbol"]),
                                     legal_name="", cik=str(row.get("cik") or ""))
        self.security_reference = _NS(security_type="ST00000001", is_depositary_receipt=False, is_primary_share=True)
        rev = g("revenue_ttm")
        prev = g("revenue_ttm_yoy_prev")
        self.financial_statements = _NS(
            income_statement=_NS(
                total_revenue=_per(rev), ebit=_per(g("ebit_ttm")), ebitda=_per(g("ebitda_ttm")),
                gross_profit=_per(g("gross_profit_ttm")), net_income=_per(g("net_income_ttm"), g("net_income")),
                interest_expense=_per(g("interest_expense_ttm")),
            ),
            balance_sheet=_NS(
                total_assets=_per(g("total_assets")), stockholders_equity=_per(g("equity")),
                total_debt=_per(g("total_debt")),
                cash_cash_equivalents_and_short_term_investments=_per(g("cash_sti")),
            ),
            cash_flow_statement=_NS(operating_cash_flow=_per(g("ocf_ttm")), free_cash_flow=_per(g("fcf_ttm"))),
            file_date=_per(row["ka_dt"]),
            period_ending_date=_per(row["pe_dt"]),
        )
        self.earning_reports = _NS(diluted_average_shares=_per(g("shares_dil")),
                                   basic_average_shares=_per(g("shares_basic")))
        self.operation_ratios = _NS(revenue_growth=_NS(one_year=(rev / prev - 1.0) if prev > 0 else nan))


# ------------------------------------------------------------------
# Pure Safe Extraction Utilities
# ------------------------------------------------------------------
def num(val, default: float = np.nan) -> float:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return f if math.isfinite(f) else default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def int_code(val, default: int = -1) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except Exception:
        s = str(val)
        return int(s) if s.isdigit() else default


def pos(val) -> float:
    f = num(val, np.nan)
    return f if (np.isfinite(f) and f > 0.0) else np.nan


def stmt(obj, attrs: tuple, periods: tuple, allow_zero: bool = True, allow_bare: bool = True) -> float:
    if obj is None:
        return np.nan
    for attr in attrs:
        field = getattr(obj, attr, None)
        if field is None:
            continue
        for per in periods:
            v = num(getattr(field, per, None))
            if np.isfinite(v) and (allow_zero or v != 0.0):
                return v
        if allow_bare:
            v = num(field)
            if np.isfinite(v) and (allow_zero or v != 0.0):
                return v
    return np.nan


def stmt_period(obj, attrs: tuple, per: str, allow_zero: bool = True) -> float:
    """Strict single-period read: never falls back to bare MultiPeriodField.value."""
    return stmt(obj, attrs, (per,), allow_zero=allow_zero, allow_bare=False)


def date_ord(obj, periods: tuple, allow_bare: bool = False):
    if obj is None:
        return None
    for per in periods:
        cand = getattr(obj, per, None)
        if cand is not None and hasattr(cand, "year") and cand.year >= 2000:
            return (cand.date() if hasattr(cand, "date") else cand).toordinal()
    if allow_bare and hasattr(obj, "year") and obj.year >= 2000:
        return (obj.date() if hasattr(obj, "date") else obj).toordinal()
    return None



class FundamentalEngine:
    """Morningstar rolling 4Q/YTD TTM builder, FMP wrapper, exclusions, dilution & history tracking."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def init_classification_codes(self) -> None:
        self.algo.fin_sector_code = int(getattr(MorningstarSectorCode, "FINANCIAL_SERVICES", 103))
        self.algo.cyclical_sector_codes = {
            int(getattr(MorningstarSectorCode, "BASIC_MATERIALS", 101)),
            int(getattr(MorningstarSectorCode, "CONSUMER_CYCLICAL", 102)),
            int(getattr(MorningstarSectorCode, "FINANCIAL_SERVICES", 103)),
            int(getattr(MorningstarSectorCode, "ENERGY", 309)),
            int(getattr(MorningstarSectorCode, "INDUSTRIALS", 310)),
        }
        # Technology names the local industry keywords treat as cyclical (semiconductor, computer hardware,
        # electronic components). Every other keyword industry already sits in a cyclical sector.
        self.algo.cyclical_ind_group_codes = {31130}
        self.algo.cyclical_industry_codes = {31120020, 31120040}
        self.algo.shell_industry_code = 10350010
        self.algo.asset_mgmt_industry_code = 10310010

    def compute_breadth200(self) -> float:
        above = 0
        valid = 0
        for s in self.algo.last_eligible_symbols:
            buf = self.algo.px_hist.get(s)
            if buf is None or len(buf) < 200:
                continue
            arr = [p for _, p in list(buf)[-200:]]
            sma200 = sum(arr) / 200.0
            if sma200 > 0:
                valid += 1
                if arr[-1] > sma200:
                    above += 1
        if valid < self.algo.BREADTH_MIN_NAMES:
            return np.nan
        return float(above) / float(valid)

    def fmp_load_year(self, yr: int):
        if yr in self.algo._fmp_years or yr in self.algo._fmp_missing:
            return self.algo._fmp_years.get(yr)
        key = f"trident_fmp_{yr}.csv.gz"
        dtypes = {"d": str, "symbol": str, "cik": str, "pe": str, "ka": str}
        df = None
        try:
            if self.algo.object_store.contains_key(key):
                raw = bytes(bytearray(self.algo.object_store.read_bytes(key)))
                df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), dtype=dtypes)
            elif self.algo.fmp_url:
                # Free-tier route: plain CSV files at a private download link (parameter fmp_url)
                text = self.algo.download(f"{self.algo.fmp_url.rstrip('/')}/trident_fmp_{yr}.csv")
                if text and text.startswith("d,"):
                    df = pd.read_csv(io.StringIO(text), dtype=dtypes)
        except Exception as e:
            self.algo.debug(f"FMP fundamentals: could not read {yr}: {e}")
        if df is None:
            self.algo._fmp_missing.add(yr)
            self.algo.debug(f"FMP fundamentals: no file for {yr}")
            return None
        df["pe_dt"] = pd.to_datetime(df["pe"], format="%Y%m%d")
        df["ka_dt"] = pd.to_datetime(df["ka"], format="%Y%m%d")
        snaps = {}
        for d, g in df.groupby("d"):
            recs = g.to_dict("records")
            by_cik = {}
            for r in recs:
                c = str(r.get("cik") or "")
                if c and c != "nan" and c not in by_cik:
                    by_cik[c] = r
            snaps[pd.Timestamp(d).date()] = {"cik": by_cik, "sym": {r["symbol"]: r for r in recs}}
        self.algo._fmp_years = {y: v for y, v in self.algo._fmp_years.items() if y >= yr - 1}
        self.algo._fmp_years[yr] = snaps
        return snaps

    def fmp_snapshot(self):
        """Latest month-end snapshot strictly before today (selection runs at midnight after that close)."""
        today = self.algo.time.date()
        best = None
        for yr in (today.year, today.year - 1):
            snaps = self.algo._fmp_load_year(yr)
            if not snaps:
                continue
            for d in snaps:
                if d < today and (best is None or d > best[0]):
                    best = (d, snaps[d])
            if best is not None:
                break
        return best[1] if best else None

    def fmp_wrap(self, fine):
        """Keep only the original's universe and give each stock the original's FMP fundamentals."""
        snap = self.algo._fmp_snapshot()
        if snap is None:
            return []
        out = []
        for f in fine:
            cik = str(getattr(f.company_reference, "cik", None) or "").lstrip("0")
            row = snap["cik"].get(cik) if cik else None
            if row is None:
                row = snap["sym"].get(f.symbol.value)
            if row is not None:
                out.append(FmpFundamental(f, row))
        return out

    def record_statement_history(self, fine, month_key) -> None:
        """Warm-up only: store monthly share counts and quarterly statements. Never selects or trades."""
        self.algo._warm_month = month_key
        d_ord = self.algo.time.date().toordinal()
        for f in fine:
            if self.algo._exclusion_reason(f):
                continue
            mcap = self.algo._market_cap(f)
            if np.isfinite(mcap) and mcap > 0.0:
                self.algo._extract_fundamental_row(f, f.symbol, mcap, "mid", d_ord, self.algo.time)

    def market_cap(self, f) -> float:
        """Vendor market cap, else shares outstanding x raw price when the vendor field is empty."""
        mcap = self.algo._num(f.market_cap)
        if np.isfinite(mcap) and mcap > 0.0:
            return mcap
        cp = getattr(f, "company_profile", None)
        for attr in ("shares_outstanding", "share_class_level_shares_outstanding"):
            sh = self.algo._num(getattr(cp, attr, None)) if cp is not None else np.nan
            if np.isfinite(sh) and sh > 0.0:
                return sh * float(f.price or 0.0)
        return np.nan

    def exclusion_reason(self, f) -> str:
        """Local universe_builder.exclusion_reason: drop ADRs, non-US, non-common, shells/SPACs, closed-end funds."""
        cr = f.company_reference
        sr = f.security_reference
        country = str(getattr(cr, "country_id", None) or "").upper()
        if country and country not in ("USA", "US"):
            return "non_us"
        sec_type = str(getattr(sr, "security_type", None) or "")
        if sec_type and sec_type != "ST00000001":
            return "not_common"
        if getattr(sr, "is_depositary_receipt", False):
            return "adr"
        ind = self.algo._int_code(getattr(f.asset_classification, "morningstar_industry_code", None))
        name = str(getattr(cr, "legal_name", None) or getattr(cr, "standard_name", None) or "").lower()
        if ind == self.algo.shell_industry_code or "acquisition corp" in name or "blank check" in name:
            return "shell"
        if ind == self.algo.asset_mgmt_industry_code and ("trust" in name or "fund" in name):
            return "closed_end"
        return ""

    def extract_period_flows(self, inc, cf, per: str) -> dict:
        """Strictly extract all flow metrics for a single Morningstar reporting period (never leaks .value)."""
        rev = self.algo._stmt_period(inc, ("total_revenue", "operating_revenue"), per, allow_zero=False)
        ebit = self.algo._stmt_period(inc, ("operating_income", "total_operating_income_as_reported", "ebit"), per)
        ebitda = self.algo._stmt_period(inc, ("ebitda", "normalized_ebitda"), per)
        gp = self.algo._stmt_period(inc, ("gross_profit",), per)
        if not np.isfinite(gp) and np.isfinite(rev):
            cor = self.algo._stmt_period(inc, ("cost_of_revenue",), per)
            if np.isfinite(cor):
                gp = rev - cor
        ni = self.algo._stmt_period(
            inc, ("net_income", "net_income_common_stockholders", "net_income_continuous_operations"), per
        )
        # Keep raw sign here; sum across 4 quarters first, then take abs() on the TTM total.
        int_exp = self.algo._stmt_period(inc, ("interest_expense", "interest_expense_non_operating"), per)
        ocf = self.algo._stmt_period(cf, ("operating_cash_flow", "cash_flow_from_continuing_operating_activities"), per)
        fcf = self.algo._stmt_period(cf, ("free_cash_flow",), per)
        if not np.isfinite(fcf) and np.isfinite(ocf):
            capex = self.algo._stmt_period(cf, ("capital_expenditure",), per)
            if np.isfinite(capex):
                fcf = ocf - abs(capex)
        return {
            "rev": rev, "ebit": ebit, "ebitda": ebitda, "gp": gp,
            "ni": ni, "int_exp": int_exp, "ocf": ocf, "fcf": fcf,
        }

    def merge_flow_bucket(self, dst: dict, src: dict) -> None:
        for k in self.algo.FLOW_KEYS:
            v = src.get(k, np.nan)
            if np.isfinite(v):
                dst[k] = float(v)

    @staticmethod
    def has_finite_flow(d: dict) -> bool:
        return any(np.isfinite(v) for v in d.values())

    def update_and_get_ttm_morningstar(self, sym, fs, inc, cf, er, d_ord: int):
        """Causal rolling 4-quarter TTM builder for QuantConnect Morningstar fundamentals.

        Morningstar `.twelve_months` is the annual 10-K period (updated once a year), not a rolling 4Q TTM.
        This accumulates standalone 3M quarters and 6M/9M/12M YTD/FY filings per symbol, derives missing
        standalone quarters (including YTD-only cash flows and Q4 when `.three_months` stays on Q3), and
        returns `(ttm_dict, ni_q, latest_pe_ord, stale, primary_src)`.
        """
        f3 = self.algo._extract_period_flows(inc, cf, "three_months")
        f6 = self.algo._extract_period_flows(inc, cf, "six_months")
        f9 = self.algo._extract_period_flows(inc, cf, "nine_months")
        f12 = self.algo._extract_period_flows(inc, cf, "twelve_months")

        fs_pe = getattr(fs, "period_ending_date", None)
        er_pe = getattr(er, "period_ending_date", None)
        fs_fd = getattr(fs, "file_date", None)
        er_fd = getattr(er, "file_date", None)

        pe_by_per = {}
        for per in ("three_months", "six_months", "nine_months", "twelve_months"):
            p = self.algo._date_ord(fs_pe, (per,), allow_bare=False)
            if p is None:
                p = self.algo._date_ord(er_pe, (per,), allow_bare=False)
            pe_by_per[per] = p
        pe3 = pe_by_per["three_months"]
        pe6 = pe_by_per["six_months"]
        pe9 = pe_by_per["nine_months"]
        pe12 = pe_by_per["twelve_months"]

        pe_val = self.algo._date_ord(fs_pe, ("value", "three_months", "twelve_months"), allow_bare=True)
        if pe_val is None:
            pe_val = self.algo._date_ord(er_pe, ("value", "three_months", "twelve_months"), allow_bare=True)

        fd_cands = []
        for obj in (fs_fd, er_fd):
            for per in ("three_months", "six_months", "nine_months", "twelve_months", "value"):
                fo = self.algo._date_ord(obj, (per,), allow_bare=False)
                if fo is not None:
                    fd_cands.append(fo)
            fo_bare = self.algo._date_ord(obj, (), allow_bare=True)
            if fo_bare is not None:
                fd_cands.append(fo_bare)
        fd_latest = max(fd_cands) if fd_cands else None

        # Signature-based fallback when Morningstar omits period-specific period_ending_date.<per>
        meta = self.algo.flow_meta.setdefault(sym, {})
        changed = {}
        sig_keys = ("rev", "ebit", "ni", "ocf")
        for b, fd in (("3m", f3), ("6m", f6), ("9m", f9), ("12m", f12)):
            if not self.algo._has_finite_flow(fd):
                changed[b] = False
                continue
            sig = tuple(round(fd[k], 2) if np.isfinite(fd[k]) else None for k in sig_keys)
            if all(v is None for v in sig):
                sig = tuple(round(fd[k], 2) if np.isfinite(fd[k]) else None for k in self.algo.FLOW_KEYS)
            prev_sig = meta.get(f"sig_{b}")
            is_chg = sig != prev_sig
            changed[b] = is_chg
            if is_chg:
                meta[f"sig_{b}"] = sig
                meta["last_change_ord"] = d_ord

        if pe3 is None and self.algo._has_finite_flow(f3):
            last_pe = meta.get("last_3m_pe")
            last_pe_val = meta.get("last_pe_val")
            pe_val_fresh = pe_val is not None and pe_val != pe12 and pe_val != last_pe_val and pe_val != last_pe
            if pe_val_fresh:
                pe3 = pe_val
                meta["last_3m_seen"] = d_ord
            elif changed.get("3m") and (d_ord - meta.get("last_3m_seen", -9999)) >= 60:
                pe3 = min(d_ord, last_pe + 91) if last_pe is not None else (d_ord - 45)
                meta["last_3m_seen"] = d_ord
            else:
                pe3 = last_pe
        elif pe3 is not None and pe3 != meta.get("last_3m_pe"):
            meta["last_3m_seen"] = d_ord
        if pe3 is not None:
            meta["last_3m_pe"] = pe3
        if pe_val is not None:
            meta["last_pe_val"] = pe_val

        if pe12 is None and self.algo._has_finite_flow(f12):
            last_12 = meta.get("last_12m_pe")
            if changed.get("12m"):
                if pe_val is not None and (last_12 is None or pe_val > last_12):
                    pe12 = pe_val
                elif pe3 is not None and (last_12 is None or 320 <= (pe3 - last_12) <= 410):
                    pe12 = pe3
                else:
                    pe12 = min(d_ord, last_12 + 365) if last_12 is not None else (d_ord - 60)
            else:
                pe12 = last_12
        if pe12 is not None:
            meta["last_12m_pe"] = pe12

        if pe6 is None and self.algo._has_finite_flow(f6):
            last_6 = meta.get("last_6m_pe")
            last_12 = meta.get("last_12m_pe")
            if changed.get("6m") and pe3 is not None and (last_6 is None or pe3 > last_6):
                pe6 = pe3
            elif last_6 is None and pe3 is not None and last_12 is not None and 150 <= (pe3 - last_12) <= 215:
                pe6 = pe3
            else:
                pe6 = last_6
        if pe6 is not None:
            meta["last_6m_pe"] = pe6

        if pe9 is None and self.algo._has_finite_flow(f9):
            last_9 = meta.get("last_9m_pe")
            last_12 = meta.get("last_12m_pe")
            if changed.get("9m") and pe3 is not None and (last_9 is None or pe3 > last_9):
                pe9 = pe3
            elif last_9 is None and pe3 is not None and last_12 is not None and 240 <= (pe3 - last_12) <= 305:
                pe9 = pe3
            else:
                pe9 = last_9
        if pe9 is not None:
            meta["last_9m_pe"] = pe9

        # Store raw YTD / FY and standalone 3M buckets
        qmap = self.algo.flow_q.setdefault(sym, {})
        ymap = self.algo.flow_ytd.setdefault(sym, {})
        for pe_b, months, fd in ((pe6, 6, f6), (pe9, 9, f9), (pe12, 12, f12)):
            if pe_b is not None and self.algo._has_finite_flow(fd):
                self.algo._merge_flow_bucket(ymap.setdefault((pe_b, months), {}), fd)
        if pe3 is not None and self.algo._has_finite_flow(f3):
            self.algo._merge_flow_bucket(qmap.setdefault(pe3, {}), f3)

        # Derive missing standalone quarters from YTD/FY (YTD-only cash flows & Q4 when 3M stays on Q3)
        def _closest_q(target_pe: int, lo_gap: int, hi_gap: int, key: str):
            best_p, best_d = None, 9999
            for p, d in qmap.items():
                gap = target_pe - p
                if lo_gap <= gap <= hi_gap and np.isfinite(d.get(key, np.nan)):
                    dist = abs(gap - 91)
                    if dist < best_d:
                        best_d, best_p = dist, p
            return best_p

        def _closest_ytd(target_pe: int, months: int, lo_gap: int, hi_gap: int, key: str):
            best_p, best_d = None, 9999
            for (p, m), d in ymap.items():
                if m != months:
                    continue
                gap = target_pe - p
                if lo_gap <= gap <= hi_gap and np.isfinite(d.get(key, np.nan)):
                    dist = abs(gap - 91)
                    if dist < best_d:
                        best_d, best_p = dist, p
            return best_p

        for k in self.algo.FLOW_KEYS:
            # Q2 from 6M - Q1
            if pe6 is not None and np.isfinite(f6[k]) and not np.isfinite(qmap.get(pe6, {}).get(k, np.nan)):
                p1 = _closest_q(pe6, 70, 115, k)
                if p1 is not None:
                    qmap.setdefault(pe6, {})[k] = float(f6[k] - qmap[p1][k])
            # Q3 from 9M - 6M, else 9M - (Q1 + Q2)
            if pe9 is not None and np.isfinite(f9[k]) and not np.isfinite(qmap.get(pe9, {}).get(k, np.nan)):
                p6 = _closest_ytd(pe9, 6, 70, 115, k)
                if p6 is not None:
                    qmap.setdefault(pe9, {})[k] = float(f9[k] - ymap[(p6, 6)][k])
                else:
                    p2 = _closest_q(pe9, 70, 115, k)
                    p1 = _closest_q(p2, 70, 115, k) if p2 is not None else None
                    if p1 is not None and p2 is not None:
                        qmap.setdefault(pe9, {})[k] = float(f9[k] - (qmap[p1][k] + qmap[p2][k]))
            # Q4 from 12M - 9M, else 12M - (Q1 + Q2 + Q3)
            if pe12 is not None and np.isfinite(f12[k]) and not np.isfinite(qmap.get(pe12, {}).get(k, np.nan)):
                p9 = _closest_ytd(pe12, 9, 70, 115, k)
                if p9 is not None:
                    qmap.setdefault(pe12, {})[k] = float(f12[k] - ymap[(p9, 9)][k])
                else:
                    ps = [p for p in sorted(qmap) if p < pe12 and np.isfinite(qmap[p].get(k, np.nan))]
                    if len(ps) >= 3:
                        p1, p2, p3 = ps[-3], ps[-2], ps[-1]
                        if (
                            60 <= (p2 - p1) <= 125
                            and 60 <= (p3 - p2) <= 125
                            and 60 <= (pe12 - p3) <= 125
                            and 245 <= (pe12 - p1) <= 310
                        ):
                            qmap.setdefault(pe12, {})[k] = float(
                                f12[k] - (qmap[p1][k] + qmap[p2][k] + qmap[p3][k])
                            )

        # Bound per-symbol cache sizes
        if len(qmap) > 20:
            for old_p in sorted(qmap)[:-20]:
                del qmap[old_p]
        if len(ymap) > 16:
            for old_k in sorted(ymap)[:-16]:
                del ymap[old_k]

        latest_q_pe = max(qmap.keys()) if qmap else None
        all_pes = [p for p in (latest_q_pe, pe3, pe6, pe9, pe12) if p is not None]
        latest_pe = max(all_pes) if all_pes else None

        last_change = meta.get("last_change_ord")
        stale = False
        if (
            latest_pe is not None and (d_ord - latest_pe) > self.algo.FUND_STALE_QUARTER_DAYS
            and (fd_latest is None or (d_ord - fd_latest) > self.algo.FUND_STALE_QUARTER_DAYS)
            and (last_change is None or (d_ord - last_change) > self.algo.FUND_STALE_QUARTER_DAYS)
        ):
            stale = True
        elif (
            fd_latest is not None and (d_ord - fd_latest) > self.algo.FUND_STALE_FILE_DAYS
            and (last_change is None or (d_ord - last_change) > self.algo.FUND_STALE_QUARTER_DAYS)
        ):
            stale = True

        prefer_12m = bool(pe12 is not None and (pe3 is None or pe12 >= pe3))

        if stale:
            empty_srcs = {k: "miss" for k in self.algo.FLOW_KEYS}
            return {k: np.nan for k in self.algo.FLOW_KEYS}, np.nan, latest_pe, True, "miss", empty_srcs, prefer_12m

        ytd_cands = sorted(
            [(pe, m, fd) for pe, m, fd in ((pe9, 9, f9), (pe6, 6, f6), (pe3, 3, f3)) if pe is not None],
            key=lambda x: x[0],
            reverse=True,
        )
        ttm = {}
        srcs = {}
        for k in self.algo.FLOW_KEYS:
            val, src = np.nan, "miss"
            # 1. Fresh 10-K (Q4)
            if pe12 is not None and np.isfinite(f12[k]) and (latest_pe is None or pe12 >= latest_pe - 15):
                val, src = float(f12[k]), "q4"
            # 2. Exact rolling 4-quarter sum
            if src == "miss":
                p_list = [p for p in sorted(qmap) if np.isfinite(qmap[p].get(k, np.nan))]
                if len(p_list) >= 4:
                    p0, p1, p2, p3 = p_list[-4], p_list[-3], p_list[-2], p_list[-1]
                    if (
                        245 <= (p3 - p0) <= 310
                        and 60 <= (p1 - p0) <= 125
                        and 60 <= (p2 - p1) <= 125
                        and 60 <= (p3 - p2) <= 125
                        and (latest_pe is None or (latest_pe - p3) <= 120)
                    ):
                        val = float(qmap[p0][k] + qmap[p1][k] + qmap[p2][k] + qmap[p3][k])
                        src = "q4"
            # 3. YTD TTM identity: FY_prev + YTD_curr - YTD_prev
            if src == "miss":
                for pe_c, m_c, fd_c in ytd_cands:
                    if not np.isfinite(fd_c[k]):
                        continue
                    if latest_pe is not None and pe_c < latest_pe - 15:
                        continue
                    best_fy, best_fy_d = None, 9999
                    exp_fy_gap = int(round(m_c * 30.44))
                    for (p_fy, m_fy), d_fy in ymap.items():
                        if m_fy != 12 or not np.isfinite(d_fy.get(k, np.nan)):
                            continue
                        if (pe_c - 310) <= p_fy < (pe_c - 50):
                            dist = abs((pe_c - p_fy) - exp_fy_gap)
                            if dist < best_fy_d:
                                best_fy_d, best_fy = dist, p_fy
                    if best_fy is None:
                        continue
                    prev_val = np.nan
                    best_prev_d = 9999
                    if m_c in (6, 9):
                        for (p_pr, m_pr), d_pr in ymap.items():
                            if m_pr != m_c or not np.isfinite(d_pr.get(k, np.nan)):
                                continue
                            age = pe_c - p_pr
                            if 330 <= age <= 400 and abs(age - 365) < best_prev_d:
                                best_prev_d = abs(age - 365)
                                prev_val = d_pr[k]
                    else:
                        for p_pr, d_pr in qmap.items():
                            if not np.isfinite(d_pr.get(k, np.nan)):
                                continue
                            age = pe_c - p_pr
                            if 330 <= age <= 400 and abs(age - 365) < best_prev_d:
                                best_prev_d = abs(age - 365)
                                prev_val = d_pr[k]
                    if np.isfinite(prev_val):
                        val = float(ymap[(best_fy, 12)][k] + fd_c[k] - prev_val)
                        src = "ytd"
                        break
            # 4. Clean annual 12M fallback (ONLY when <4Q buffered; never .value / 3M)
            if src == "miss" and np.isfinite(f12[k]) and (pe12 is None or (d_ord - pe12) <= self.algo.FUND_STALE_FILE_DAYS):
                val, src = float(f12[k]), "ann"
            ttm[k] = val
            srcs[k] = src

        ni_q = qmap[latest_q_pe].get("ni", np.nan) if latest_q_pe is not None else f3.get("ni", np.nan)
        primary_src = srcs["ebit"]
        if primary_src == "miss":
            primary_src = srcs["rev"] if srcs["rev"] != "miss" else srcs["ni"]
        return ttm, float(ni_q) if np.isfinite(ni_q) else np.nan, latest_pe, False, primary_src, srcs, prefer_12m

    def extract_fundamental_row(self, f, sym, mcap: float, cap_tier: str, d_ord: int, now_dt) -> dict:
        ac = f.asset_classification
        sec_code = self.algo._int_code(getattr(ac, "morningstar_sector_code", None))
        ind_code = self.algo._int_code(getattr(ac, "morningstar_industry_group_code", None))

        is_fin = (sec_code == self.algo.fin_sector_code)
        industry = self.algo._int_code(getattr(ac, "morningstar_industry_code", None))
        is_cyc = (
            sec_code in self.algo.cyclical_sector_codes
            or ind_code in self.algo.cyclical_ind_group_codes
            or industry in self.algo.cyclical_industry_codes
        )

        fs = f.financial_statements
        inc = fs.income_statement
        bs = fs.balance_sheet
        cf = fs.cash_flow_statement
        er = f.earning_reports
        op = f.operation_ratios
        val = getattr(f, "valuation_ratios", None)
        cp = getattr(f, "company_profile", None)
        is_fmp = isinstance(f, FmpFundamental)
        split_f = self.algo._num(getattr(f, "split_factor", None))

        if is_fmp:
            # Preserve the exact FMP snapshot extraction path, checking period_end and file_date separately
            stale = False
            pe_date = None
            fd_date = None
            for dt_attr in ("file_date", "period_ending_date"):
                dt_obj = getattr(fs, dt_attr, None)
                if dt_obj is None:
                    continue
                dt_val = None
                for per in ("three_months", "value", "twelve_months"):
                    cand_dt = getattr(dt_obj, per, None)
                    if cand_dt is not None and hasattr(cand_dt, "year") and cand_dt.year >= 2000:
                        dt_val = cand_dt
                        break
                if dt_val is None and hasattr(dt_obj, "year") and dt_obj.year >= 2000:
                    dt_val = dt_obj
                if dt_val is not None:
                    d_parsed = dt_val.date() if hasattr(dt_val, "date") else dt_val
                    if dt_attr == "file_date":
                        fd_date = d_parsed
                    else:
                        pe_date = d_parsed
            period_end_ord = pe_date.toordinal() if pe_date is not None else (fd_date.toordinal() if fd_date is not None else None)
            if pe_date is not None and (now_dt.date() - pe_date).days > self.algo.FUND_STALE_QUARTER_DAYS:
                stale = True
            elif fd_date is not None and (now_dt.date() - fd_date).days > self.algo.FUND_STALE_FILE_DAYS:
                stale = True

            ttm_periods = ("twelve_months", "value")
            bs_periods = ("value", "three_months", "twelve_months")
            ttm_src = "fmp"
            cf_ttm_src = "fmp"
            ttm_srcs = {k: "fmp" for k in self.algo.FLOW_KEYS}
            if stale:
                ebit_ttm = ebitda_ttm = gp_ttm = ni_ttm = rev_ttm = int_exp = np.nan
                ni_q = ocf_ttm = fcf_ttm = ta = equity = total_debt = cash_sti = np.nan
                shares_dil = shares_basic = np.nan
            else:
                rev_ttm = self.algo._stmt(inc, ("total_revenue", "operating_revenue"), ttm_periods, allow_zero=False)
                ebit_ttm = self.algo._stmt(inc, ("operating_income", "total_operating_income_as_reported", "ebit"), ttm_periods)
                ebitda_ttm = self.algo._stmt(inc, ("ebitda", "normalized_ebitda"), ttm_periods)
                gp_ttm = self.algo._stmt(inc, ("gross_profit",), ttm_periods)
                ni_ttm = self.algo._stmt(inc, ("net_income", "net_income_common_stockholders", "net_income_continuous_operations"), ttm_periods)
                ni_q = self.algo._stmt(inc, ("net_income",), ("three_months",))
                int_exp_raw = self.algo._stmt(inc, ("interest_expense", "interest_expense_non_operating"), ttm_periods)
                int_exp = abs(int_exp_raw) if np.isfinite(int_exp_raw) else np.nan
                ocf_ttm = self.algo._stmt(cf, ("operating_cash_flow", "cash_flow_from_continuing_operating_activities"), ttm_periods)
                fcf_ttm = self.algo._stmt(cf, ("free_cash_flow",), ttm_periods)
                ta = self.algo._stmt(bs, ("total_assets",), bs_periods, allow_zero=False)
                equity = self.algo._stmt(bs, ("stockholders_equity", "common_stock_equity", "total_equity_gross_minority_interest"), bs_periods, allow_zero=False)
                total_debt = self.algo._stmt(bs, ("total_debt",), bs_periods)
                cash_sti = self.algo._stmt(bs, ("cash_cash_equivalents_and_short_term_investments", "cash_and_cash_equivalents"), bs_periods)
                shares_dil = self.algo._stmt(er, ("diluted_average_shares",), ("three_months", "value", "twelve_months"), allow_zero=False)
                shares_basic = self.algo._stmt(er, ("basic_average_shares",), ("three_months", "value", "twelve_months"), allow_zero=False)
                if not (np.isfinite(shares_basic) and shares_basic > 0):
                    shares_basic = shares_dil

            dilution_yoy = self.algo._update_and_get_dilution_by_source(
                sym, d_ord,
                [
                    ("fmp_d", self.algo._split_adjusted_shares(sym, "fmp_d", shares_dil, split_f)),
                    ("fmp_b", self.algo._split_adjusted_shares(sym, "fmp_b", shares_basic, split_f)),
                ],
            )
            rev_g_yoy = self.algo._stmt(op, ("revenue_growth",), ("one_year", "value"))
        else:
            # Native QuantConnect Morningstar: rolling 4-quarter TTM + source-consistent dilution + 220d staleness
            ttm, ni_q, period_end_ord, stale, ttm_src, ttm_srcs, prefer_12m = self.algo._update_and_get_ttm_morningstar(
                sym, fs, inc, cf, er, d_ord
            )
            cf_ttm_src = ttm_srcs.get("ocf", "miss")
            bs_periods = ("twelve_months", "value", "three_months") if prefer_12m else ("three_months", "value", "twelve_months")
            er_sh_periods = ("twelve_months", "three_months") if prefer_12m else ("three_months", "twelve_months")
            bs_sh_periods = ("twelve_months", "three_months", "value") if prefer_12m else ("three_months", "twelve_months", "value")
            if stale:
                ebit_ttm = ebitda_ttm = gp_ttm = ni_ttm = rev_ttm = int_exp = np.nan
                ocf_ttm = fcf_ttm = ta = equity = total_debt = cash_sti = np.nan
                sh_er_d = sh_er_b = sh_bs = sh_cp = np.nan
            else:
                rev_ttm = ttm["rev"]
                ebit_ttm = ttm["ebit"]
                if not np.isfinite(ebit_ttm) and np.isfinite(rev_ttm):
                    op_m = self.algo._stmt(op, ("operation_margin",), ("one_year", "value"))
                    if np.isfinite(op_m):
                        ebit_ttm = rev_ttm * op_m
                ebitda_ttm = ttm["ebitda"]
                gp_ttm = ttm["gp"]
                if not np.isfinite(gp_ttm) and np.isfinite(rev_ttm):
                    gm_r = self.algo._stmt(op, ("gross_margin",), ("one_year", "value"))
                    if np.isfinite(gm_r):
                        gp_ttm = rev_ttm * gm_r
                ni_ttm = ttm["ni"]
                int_exp = abs(ttm["int_exp"]) if np.isfinite(ttm["int_exp"]) else np.nan
                ocf_ttm = ttm["ocf"]
                fcf_ttm = ttm["fcf"]

                ta = self.algo._stmt(bs, ("total_assets",), bs_periods, allow_zero=False)
                equity = self.algo._stmt(bs, ("stockholders_equity", "common_stock_equity", "total_equity_gross_minority_interest"), bs_periods, allow_zero=False)
                total_debt = self.algo._stmt(bs, ("total_debt",), bs_periods)
                if not np.isfinite(total_debt):
                    ltd = self.algo._stmt(bs, ("long_term_debt",), bs_periods)
                    std = self.algo._stmt(bs, ("current_debt_and_capital_lease_obligation", "current_debt"), bs_periods)
                    if np.isfinite(ltd) or np.isfinite(std):
                        total_debt = (ltd if np.isfinite(ltd) else 0.0) + (std if np.isfinite(std) else 0.0)
                cash_sti = self.algo._stmt(
                    bs,
                    ("cash_cash_equivalents_and_short_term_investments", "cash_and_cash_equivalents"),
                    bs_periods,
                )

                # Extract share counts strictly per source tag (never mix definitions YoY)
                sh_er_d = self.algo._stmt(er, ("diluted_average_shares",), er_sh_periods, allow_zero=False, allow_bare=False)
                sh_er_b = self.algo._stmt(er, ("basic_average_shares",), er_sh_periods, allow_zero=False, allow_bare=False)
                sh_bs = self.algo._stmt(bs, ("ordinary_shares_number", "share_issued"), bs_sh_periods, allow_zero=False)
                sh_cp = self.algo._num(getattr(cp, "shares_outstanding", None)) if cp is not None else np.nan
                if not (np.isfinite(sh_cp) and sh_cp > 0):
                    sh_cp = np.nan

            dilution_yoy = self.algo._update_and_get_dilution_by_source(
                sym, d_ord,
                [
                    ("er_d", self.algo._split_adjusted_shares(sym, "er_d", sh_er_d, split_f)),
                    ("er_b", self.algo._split_adjusted_shares(sym, "er_b", sh_er_b, split_f)),
                    ("bs", self.algo._split_adjusted_shares(sym, "bs", sh_bs, split_f)),
                    ("cp", self.algo._split_adjusted_shares(sym, "cp", sh_cp, split_f)),
                ],
            )
            rev_g_yoy = self.algo._compute_ttm_rev_growth(sym, period_end_ord, rev_ttm)
            if not np.isfinite(rev_g_yoy):
                rev_g_yoy = self.algo._stmt(op, ("revenue_growth",), ("one_year", "value"))

        # Record deduplicated PIT quarterly fundamental history & compute history features
        ebit_margin = (ebit_ttm / rev_ttm) if (np.isfinite(ebit_ttm) and np.isfinite(rev_ttm) and rev_ttm > 0) else np.nan
        roa_ttm = (ni_ttm / ta) if (np.isfinite(ni_ttm) and np.isfinite(ta) and ta > 0) else np.nan
        roa_q = (ni_q / ta) if (np.isfinite(ni_q) and np.isfinite(ta) and ta > 0) else np.nan
        q_feats = self.algo._update_quarter_history(
            sym, d_ord, period_end_ord, ebit_ttm, rev_ttm, ebit_margin, roa_ttm, roa_q, rev_g_yoy
        )

        # Enterprise value & Value yields (exact features/phase1_fundamentals.py + Morningstar ratio fallbacks)
        debt_0 = total_debt if np.isfinite(total_debt) else 0.0
        cash_0 = cash_sti if np.isfinite(cash_sti) else 0.0
        ev_raw = mcap + debt_0 - cash_0
        ev = ev_raw if ev_raw > 0.05 * mcap else np.nan
        # Local leaves the EV yields missing when EV <= 5% of market cap (min_valid then decides); no substitutes.

        pe_r = self.algo._pos(getattr(val, "pe_ratio", None)) if val is not None else np.nan
        pb_r = self.algo._pos(getattr(val, "pb_ratio", None)) if val is not None else np.nan
        pcf_r = self.algo._pos(getattr(val, "pcf_ratio", None)) if val is not None else np.nan
        val_ey = self.algo._num(getattr(val, "earning_yield", None)) if val is not None else np.nan
        val_fcf_y = self.algo._num(getattr(val, "fcf_yield", None)) if val is not None else np.nan
        val_cf_y = self.algo._num(getattr(val, "cf_yield", None)) if val is not None else np.nan

        fresh = lambda k: is_fmp or (ttm_srcs.get(k) in ("q4", "ytd"))
        val_ep = val_ey if np.isfinite(val_ey) else (1.0 / pe_r if np.isfinite(pe_r) else np.nan)
        if fresh("ni") and np.isfinite(ni_ttm):
            ep = ni_ttm / mcap
        elif np.isfinite(val_ep):
            ep = val_ep
        elif np.isfinite(ni_ttm):
            ep = ni_ttm / mcap
        else:
            ep = np.nan
        ey = ep if is_fin else ((ebit_ttm / ev) if (np.isfinite(ebit_ttm) and np.isfinite(ev)) else np.nan)

        bp = (equity / mcap) if (np.isfinite(equity) and equity > 0) else (1.0 / pb_r if np.isfinite(pb_r) else np.nan)
        if fresh("fcf") and np.isfinite(fcf_ttm) and (is_fin or np.isfinite(ev)):
            fcf_y = (fcf_ttm / mcap) if is_fin else (fcf_ttm / ev)
        elif np.isfinite(val_fcf_y) and (is_fin or np.isfinite(ev)):
            fcf_y = val_fcf_y if is_fin else (val_fcf_y * mcap / ev)
        elif np.isfinite(fcf_ttm) and (is_fin or np.isfinite(ev)):
            fcf_y = (fcf_ttm / mcap) if is_fin else (fcf_ttm / ev)
        else:
            fcf_y = np.nan
        val_ocf = val_cf_y if np.isfinite(val_cf_y) else (1.0 / pcf_r if np.isfinite(pcf_r) else np.nan)
        if fresh("ocf") and np.isfinite(ocf_ttm):
            ocf_y = ocf_ttm / mcap
        elif np.isfinite(val_ocf):
            ocf_y = val_ocf
        elif np.isfinite(ocf_ttm):
            ocf_y = ocf_ttm / mcap
        else:
            ocf_y = np.nan

        # Quality ratios (V3 clean_quality: GPA, ROE, ROA, CFOA, -dilution + Morningstar ratio fallbacks)
        ta_pos = ta if (np.isfinite(ta) and ta > 0) else np.nan
        gpa = np.nan if is_fin else ((gp_ttm / ta_pos) if (np.isfinite(gp_ttm) and np.isfinite(ta_pos)) else np.nan)
        neg_equity = bool(np.isfinite(equity) and equity <= 0.0)
        op_roe = self.algo._stmt(op, ("roe",), ("one_year", "value")) if not neg_equity else np.nan
        if fresh("ni") and np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0.0:
            roe = ni_ttm / equity
        elif not neg_equity and np.isfinite(op_roe):
            roe = op_roe
        elif np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0.0:
            roe = ni_ttm / equity
        else:
            roe = np.nan
        op_roa = self.algo._stmt(op, ("roa",), ("one_year", "value"))
        if fresh("ni") and np.isfinite(ni_ttm) and np.isfinite(ta_pos):
            roa = ni_ttm / ta_pos
        elif np.isfinite(op_roa):
            roa = op_roa
        elif np.isfinite(ni_ttm) and np.isfinite(ta_pos):
            roa = ni_ttm / ta_pos
        else:
            roa = np.nan
        if fresh("ocf") and np.isfinite(ocf_ttm) and np.isfinite(ta_pos):
            cfoa = ocf_ttm / ta_pos
        elif np.isfinite(ocf_y) and np.isfinite(ta_pos):
            cfoa = ocf_y * mcap / ta_pos
        elif np.isfinite(ocf_ttm) and np.isfinite(ta_pos):
            cfoa = ocf_ttm / ta_pos
        else:
            cfoa = np.nan

        # Small-cap leverage / coverage ratios
        int_cov = (ebit_ttm / int_exp) if (np.isfinite(ebit_ttm) and np.isfinite(int_exp) and int_exp > 0) else self.algo._stmt(op, ("interest_coverage",), ("one_year", "value"))
        net_debt = debt_0 - cash_0
        nd_ebitda = (net_debt / ebitda_ttm) if (np.isfinite(ebitda_ttm) and ebitda_ttm > 0) else np.nan

        # Operating leverage components
        fcb = ((gp_ttm - ebit_ttm) / ta_pos) if (np.isfinite(gp_ttm) and np.isfinite(ebit_ttm) and np.isfinite(ta_pos)) else np.nan
        if np.isfinite(ebit_ttm) and ebit_ttm <= 0:
            gp_to_ebit = math.log1p(50.0)
        elif np.isfinite(gp_ttm) and np.isfinite(ebit_ttm):
            gp_to_ebit = math.log1p(float(np.clip(gp_ttm / max(ebit_ttm, 1e3), 0.0, 50.0)))
        else:
            gp_to_ebit = np.nan

        return {
            "symbol": sym,
            "ticker": sym.value,
            "company_id": str(getattr(f.company_reference, "company_id", None) or sym),
            "sector": str(sec_code),
            "is_fin": is_fin,
            "is_cyc": is_cyc,
            "mcap": mcap,
            "cap_tier": cap_tier,
            "raw_px": float(f.price or 0.0),
            "dv_fallback": float(f.dollar_volume or 0.0),
            "ttm_src": ttm_src,
            "cf_ttm_src": cf_ttm_src,
            "ey": ey,
            "ep": ep,
            "bp": bp,
            "fcf_yield": fcf_y,
            "ocf_yield": ocf_y,
            "gpa": gpa,
            "roe": roe,
            "roa": roa,
            "cfoa": cfoa,
            "neg_dilution": (-dilution_yoy) if np.isfinite(dilution_yoy) else np.nan,
            "dilution_yoy": dilution_yoy,
            "neg_equity": neg_equity,
            "equity_valid": bool(np.isfinite(equity)),
            "ocf_ttm": ocf_ttm,
            "debt": debt_0,
            "net_debt": net_debt,
            "int_exp": int_exp if np.isfinite(int_exp) else 0.0,
            "int_cov": int_cov,
            "ebitda_ttm": ebitda_ttm,
            "netdebt_ebitda": nd_ebitda,
            "ebit_margin": ebit_margin,
            "roa_ttm": roa_ttm,
            "own_margin_pct": q_feats["own_margin_pct"],
            "own_roa_pct": q_feats["own_roa_pct"],
            "rev_growth_chg": q_feats["rev_growth_chg"],
            "margin_mom": q_feats["margin_mom"],
            "fixed_cost_burden": fcb,
            "gp_to_ebit": gp_to_ebit,
            "dol_slope": q_feats["dol_slope"],
            "roa_vol_8q": q_feats["roa_vol_8q"],
        }

    def compute_ttm_rev_growth(self, sym, period_end_ord, rev_ttm: float) -> float:
        if not (np.isfinite(rev_ttm) and period_end_ord is not None):
            return np.nan
        qh = self.algo.q_hist.get(sym)
        if not qh:
            return np.nan
        prev_rev, best_dist = np.nan, 9999
        for q in qh:
            qpe, qrev = q.get("pe"), q.get("rev", np.nan)
            if qpe is None or not (np.isfinite(qrev) and qrev > 0):
                continue
            age = period_end_ord - qpe
            if 320 <= age <= 410 and abs(age - 365) < best_dist:
                best_dist = abs(age - 365)
                prev_rev = qrev
        if np.isfinite(prev_rev) and prev_rev > 0:
            return float(rev_ttm / prev_rev - 1.0)
        return np.nan

    def split_adjusted_shares(self, sym, key: str, shares: float, split_factor: float) -> float:
        """Reported share counts jump on splits (NVDA 10:1 reads as +900% dilution). Restate each newly reported
        count on today's split basis once, when first seen; the same count after a later split keeps its basis."""
        if not (np.isfinite(shares) and shares > 0):
            return np.nan
        last = self.algo.share_last.setdefault(sym, {})
        prev = last.get(key)
        if prev is not None and abs(shares - prev[0]) <= 1e-9 * prev[0]:
            return prev[1]
        sf = split_factor if (np.isfinite(split_factor) and split_factor > 0) else 1.0
        last[key] = (shares, shares / sf)
        return shares / sf

    def update_and_get_dilution_by_source(self, sym, d_ord: int, sources: list) -> float:
        """Track share counts strictly per source tag and compute YoY dilution within a single consistent tag."""
        sym_hist = self.algo.share_hist.setdefault(sym, {})
        best_dil = np.nan
        for tag, val in sources:
            hist = sym_hist.get(tag)
            if hist is None:
                hist = deque(maxlen=24)
                sym_hist[tag] = hist
            prev_val, best_dist = np.nan, 9999
            for o, pv in hist:
                age = d_ord - o
                if 300 <= age <= 430:
                    dist = abs(age - 365)
                    if dist < best_dist:
                        best_dist, prev_val = dist, pv
            if np.isfinite(val) and val > 0:
                if not hist or (d_ord - hist[-1][0]) >= 20:
                    hist.append((d_ord, float(val)))
                if not np.isfinite(best_dil) and np.isfinite(prev_val) and prev_val > 0:
                    best_dil = float(np.clip(val / prev_val - 1.0, -0.5, 2.0))
        return best_dil

    def update_quarter_history(
        self, sym, d_ord: int, period_end_ord, ebit_ttm: float, rev_ttm: float,
        ebit_margin: float, roa_ttm: float, roa_q: float, rev_g_yoy: float
    ) -> dict:
        qh = self.algo.q_hist.get(sym)
        if qh is None:
            qh = deque(maxlen=16)
            self.algo.q_hist[sym] = qh

        is_new_q = False
        if not qh:
            is_new_q = True
        else:
            last = qh[-1]
            if period_end_ord is not None and last["pe"] is not None and period_end_ord > last["pe"]:
                is_new_q = True
            else:
                # the vendor date can stay on the annual filing, so a changed TTM figure also opens a new quarter
                changed = (
                    (np.isfinite(rev_ttm) and np.isfinite(last["rev"]) and abs(rev_ttm - last["rev"]) > 1e-4 * max(abs(last["rev"]), 1.0))
                    or (np.isfinite(ebit_ttm) and np.isfinite(last["ebit"]) and abs(ebit_ttm - last["ebit"]) > 1e-4 * max(abs(last["ebit"]), 1.0))
                )
                is_new_q = changed and ((d_ord - last["ord"]) >= 60)
                if (period_end_ord is None or last["pe"] is None) and (d_ord - last["ord"]) >= 95:
                    is_new_q = True

        if is_new_q and (np.isfinite(ebit_margin) or np.isfinite(roa_ttm) or np.isfinite(rev_ttm)):
            qh.append({
                "ord": d_ord, "pe": period_end_ord, "ebit": ebit_ttm, "rev": rev_ttm,
                "em": ebit_margin, "roa": roa_ttm, "roa_q": roa_q, "rg": rev_g_yoy,
            })

        out = {
            "own_margin_pct": np.nan, "own_roa_pct": np.nan,
            "rev_growth_chg": np.nan, "margin_mom": np.nan,
            "dol_slope": np.nan, "roa_vol_8q": np.nan,
        }
        if not qh:
            return out

        ems = [q["em"] for q in qh if np.isfinite(q["em"])]
        if len(ems) >= 8 and np.isfinite(ebit_margin):
            out["own_margin_pct"] = float(np.mean([v < ebit_margin for v in ems[:-1]])) if len(ems) > 1 else np.nan
        roas = [q["roa"] for q in qh if np.isfinite(q["roa"])]
        if len(roas) >= 8 and np.isfinite(roa_ttm):
            out["own_roa_pct"] = float(np.mean([v < roa_ttm for v in roas[:-1]])) if len(roas) > 1 else np.nan

        if len(qh) >= 2:
            prev = qh[-2]
            if np.isfinite(rev_g_yoy) and np.isfinite(prev["rg"]):
                out["rev_growth_chg"] = rev_g_yoy - prev["rg"]
            if np.isfinite(ebit_margin) and np.isfinite(prev["em"]):
                out["margin_mom"] = ebit_margin - prev["em"]

        # Empirical DOL over up to 12 quarters (min 8)
        dE_list, dR_list = [], []
        q_list = list(qh)
        for i in range(1, len(q_list)):
            e0, e1 = q_list[i - 1]["ebit"], q_list[i]["ebit"]
            r0, r1 = q_list[i - 1]["rev"], q_list[i]["rev"]
            if np.isfinite(e0) and np.isfinite(e1) and np.isfinite(r0) and np.isfinite(r1):
                de = float(np.clip((e1 - e0) / max(abs(e0), 1e-9), -2.0, 2.0))
                dr = float(np.clip((r1 - r0) / max(abs(r0), 1e-9), -1.0, 1.0))
                dE_list.append(de)
                dR_list.append(dr)
        if len(dE_list) >= 8:
            de_arr = np.array(dE_list[-12:], dtype=float)
            dr_arr = np.array(dR_list[-12:], dtype=float)
            vr = float(np.var(dr_arr))
            if vr > 1e-6:
                cov = float(np.mean(de_arr * dr_arr) - np.mean(de_arr) * np.mean(dr_arr))
                out["dol_slope"] = float(np.clip(cov / vr, -20.0, 20.0))

        rq = [q["roa_q"] for q in q_list[-8:] if np.isfinite(q["roa_q"])]
        if len(rq) >= 6:
            out["roa_vol_8q"] = float(np.std(rq, ddof=1))

        return out

    def bootstrap_price_history(self, symbols: list) -> None:
        """Batch-seed adjusted daily close & dollar-volume history for newly seen symbols."""
        for i in range(0, len(symbols), self.algo.BOOTSTRAP_CHUNK):
            chunk = symbols[i:i + self.algo.BOOTSTRAP_CHUNK]
            try:
                hist = self.algo.history(
                    chunk, self.algo.BOOTSTRAP_BARS, Resolution.DAILY,
                    data_normalization_mode=DataNormalizationMode.ADJUSTED,
                )
            except TypeError:
                hist = self.algo.history(chunk, self.algo.BOOTSTRAP_BARS, Resolution.DAILY)
            except Exception as e:
                self.algo.debug(f"Bootstrap history error on chunk {i}: {e}")
                continue
            if hist is None or hist.empty:
                continue

            sym_set = set(chunk)
            sym_by_id = {str(s.id): s for s in chunk}
            sym_by_val = {s.value: s for s in chunk}

            for sym_key, df_s in hist.groupby(level=0):
                s = sym_key if sym_key in sym_set else (sym_by_id.get(str(sym_key)) or sym_by_val.get(str(sym_key)))
                if s is None or "close" not in df_s.columns:
                    continue
                closes = df_s["close"].to_numpy(dtype=float)
                vols = df_s["volume"].to_numpy(dtype=float) if "volume" in df_s.columns else np.zeros(len(closes))
                times = df_s.index.get_level_values(-1)
                pbuf = deque(maxlen=505)
                dbuf = deque(maxlen=25)
                for ts, px, vol in zip(times, closes, vols):
                    if np.isfinite(px) and px > 0.0:
                        t_ord = ts.date().toordinal() if hasattr(ts, "date") else pd.Timestamp(ts).date().toordinal()
                        pbuf.append((t_ord, float(px)))
                        dv = float(px * vol) if (np.isfinite(vol) and vol >= 0.0) else 0.0
                        dbuf.append(dv)
                if pbuf:
                    self.algo.px_hist[s] = pbuf
                    if dbuf:
                        self.algo.dv_hist[s] = dbuf
                    self.algo.last_seen_ord[s] = pbuf[-1][0]

    @staticmethod
    def compute_ivol_126(ords: list, lr: np.ndarray, spy_lret_map: dict, spy_log_rets: list) -> float:
        xs, ms = [], []
        # lr[k] corresponds to return ending at ords[k + 1]
        for k in range(len(lr)):
            m_ret = spy_lret_map.get(ords[k + 1])
            if m_ret is None:
                m_ret = spy_lret_map.get(ords[k + 1] - 1)
            x_ret = lr[k]
            if m_ret is not None and np.isfinite(m_ret) and np.isfinite(x_ret):
                xs.append(x_ret)
                ms.append(m_ret)
        if len(xs) < 100:
            # Fallback to direct trailing-session alignment if timestamp conventions differ
            n = min(len(lr), len(spy_log_rets))
            if n < 100:
                return np.nan
            xa = np.asarray(lr[-n:], dtype=float)
            ma = np.asarray(spy_log_rets[-n:], dtype=float)
            ok = np.isfinite(xa) & np.isfinite(ma)
            if int(ok.sum()) < 100:
                return np.nan
            xa, ma = xa[ok], ma[ok]
        else:
            xa = np.array(xs, dtype=float)
            ma = np.array(ms, dtype=float)
        vm = float(np.var(ma))
        if vm <= 1e-12:
            return np.nan
        vx = float(np.var(xa))
        cxm = float(np.mean((xa - xa.mean()) * (ma - ma.mean())))
        iv = max(0.0, vx - (cxm * cxm) / vm)
        return float(math.sqrt(252.0 * iv))

