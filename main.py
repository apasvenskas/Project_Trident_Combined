# region imports
from AlgorithmImports import *
from collections import deque
import json
import math
import numpy as np
import pandas as pd
import requests
# endregion


class ProjectTridentV2(QCAlgorithm):
    """
    Project Trident v2 (Amendment A2 — Best Performing S3a_+llm_veto_sentiment)
    ---------------------------------------------------------------------------
    3-Phase Systematic US Value + Quality + Regime + Vol-Scaled + LLM Veto Strategy:
      - Phase 1 (Jimmy): Cross-sectional Value + Quality (50% sector-neutral / 50% universe),
        2-tier small-cap distress screen, soft penalties for peak cyclicality & high operating
        leverage, and hard fallen-growth cooling gate.
      - Phase 2 (Haeyun): 3-state causal macro/SPY regime factor rotation (TILTS_V2: Bull/Chop/Bear
        across VQ, 12-1 Momentum, and Low-Vol) + GARCH(1,1) / EWMA unlevered volatility scaling
        (sigma_target=0.20, L_max=1.0, L_min=0.35, monthly cadence + emergency crisis circuit breaker).
      - Phase 3 (Audrius): Optional Gemini Flash-Lite headline trap-veto & turnaround sentiment tilt
        on the top-60 shortlist (gracefully falls back to neutral pass-through if no API key/news).
      - Execution: Top-40 with rank-55 turnover buffer, 5% large/mid cap, 3% small-cap, 25% sector
        cap, and 5% 20-day ADV participation cap.
    """

    # --- Universe & Portfolio Caps ---
    UNIVERSE_SIZE = 800
    MIN_PRICE = 5.0
    MIN_DOLLAR_VOL = 1_000_000.0
    LARGE_CAP_MIN = 10e9
    SMALL_CAP_MAX = 2e9

    TOP_N = 40
    BUFFER_RANK = 55
    SHORTLIST_N = 60

    CAP_LM = 0.05
    CAP_SMALL = 0.03
    CAP_SECTOR = 0.25
    ADV_PARTICIPATION_CAP = 0.05

    # --- Phase 1 v2 Parameters ---
    WINSOR_Q = 0.01
    SECTOR_WEIGHT = 0.50
    SC_INT_COV_MIN = 1.5
    SC_NETDEBT_EBITDA_MAX = 4.0
    SC_DILUTION_MAX = 0.20
    SC_DD_MIN = -0.80
    SC_SOFT_STEP = 0.25
    SC_SOFT_CAP = 0.75
    PEAK_PEN_W = 0.25
    OPLEV_PEN_W = 0.20
    FALLEN_DD = -0.35

    # --- Phase 2 v2 Parameters ---
    TILTS_V2 = {
        "bull": (0.45, 0.40, 0.15),
        "chop": (0.45, 0.30, 0.25),
        "bear": (0.40, 0.20, 0.40),
    }
    SIGMA_TARGET = 0.20
    L_MIN = 0.35
    L_MAX = 1.00
    REGIME_MULT = {"bull": 1.00, "chop": 0.90, "bear": 0.70}
    CRISIS_JUMP = 0.25
    CRISIS_VOL = 0.35

    # --- Phase 3 Optional Gemini Parameters ---
    GEMINI_MODEL = "gemini-3.5-flash-lite"

    def initialize(self) -> None:
        self.set_start_date(2017, 1, 3)
        self.set_end_date(2026, 11, 30)
        self.set_cash(1_000_000)

        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.CASH)
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.data_normalization_mode = DataNormalizationMode.RAW

        # Macro / Vol benchmark
        self.spy = self.add_equity("SPY", Resolution.DAILY, data_normalization_mode=DataNormalizationMode.ADJUSTED).symbol
        self.set_benchmark(self.spy)

        # Optional Gemini API key from QuantConnect Project Parameters ("gemini_api_key")
        self.gemini_api_key = self.get_parameter("gemini_api_key") or ""
        self.enable_llm = bool(self.gemini_api_key.strip())

        # State tracking (strictly causal: updated from prior-close data)
        self.spy_closes = deque(maxlen=260)
        self.garch_var = (0.16 ** 2) / 252.0  # long-run daily variance seed
        self.held_scale = 1.0
        self.last_rebalance_month = None
        self.held_symbols = set()

        # Monthly universe & rebalance caches
        self.fundamental_cache = {}
        self.news_symbols = {}
        self._logged_spy_wait = False
        self._logged_empty_cache = False
        self._logged_no_data = False
        self.add_universe(self.coarse_selection, self.fine_selection)

        # Daily market-open crisis circuit breaker & monthly rebalance
        self.schedule.on(
            self.date_rules.every_day(self.spy),
            self.time_rules.after_market_open(self.spy, 1),
            self.daily_check_and_rebalance,
        )

        self.set_warm_up(260, Resolution.DAILY)

    # ------------------------------------------------------------------
    # Universe Selection (Monthly Refresh on Fine Fundamentals)
    # ------------------------------------------------------------------
    def coarse_selection(self, coarse):
        if self.is_warming_up:
            return []
        month_key = (self.time.year, self.time.month)
        if self.last_rebalance_month == month_key:
            return Universe.UNCHANGED

        filtered = [
            x for x in coarse
            if x.has_fundamental_data
            and x.price >= self.MIN_PRICE
            and x.dollar_volume >= self.MIN_DOLLAR_VOL
        ]
        filtered.sort(key=lambda x: x.dollar_volume, reverse=True)
        return [x.symbol for x in filtered[:self.UNIVERSE_SIZE]]

    def fine_selection(self, fine):
        month_key = (self.time.year, self.time.month)
        if self.last_rebalance_month == month_key:
            return Universe.UNCHANGED

        rows = {}
        for f in fine:
            mcap = float(f.market_cap or 0.0)
            if mcap <= 0:
                continue

            sec_code = str(f.asset_classification.morningstar_sector_code)
            val = f.valuation_ratios
            prof = f.operation_ratios
            bs = f.financial_statements.balance_sheet
            inc = f.financial_statements.income_statement
            cf = f.financial_statements.cash_flow_statement
            er = f.earning_reports

            ev_to_ebitda = self._pos(val.ev_to_ebitda)
            fcf_yield = self._num(val.fcf_yield)
            pe = self._pos(val.pe_ratio)
            pb = self._pos(val.pb_ratio)

            roe = self._num(prof.roe.one_year)
            roa = self._num(prof.roa.one_year)
            roic = self._num(prof.roic.one_year)
            gm = self._num(prof.gross_margin.one_year)
            int_cov = self._num(prof.interest_coverage.one_year)
            rev_g = self._num(prof.revenue_growth.one_year)

            lt_debt = self._num(bs.long_term_debt.twelve_months, 0.0)
            st_debt = self._num(bs.current_debt_and_capital_lease_obligation.twelve_months, 0.0)
            cash = self._num(bs.cash_and_cash_equivalents.twelve_months, 0.0)
            net_debt = (lt_debt + st_debt) - cash

            ebitda = self._num(inc.ebitda.twelve_months, 0.0)
            net_inc = self._num(inc.net_income.twelve_months, np.nan)
            ocf = self._num(cf.operating_cash_flow.twelve_months, np.nan)
            assets = self._num(bs.total_assets.twelve_months, np.nan)
            equity = self._num(bs.stockholders_equity.twelve_months, 0.0)

            shares = self._num(er.diluted_average_shares.twelve_months, 0.0)
            shares_prev = self._num(er.diluted_average_shares.three_months, 0.0)

            nd_ebitda = (net_debt / ebitda) if (np.isfinite(ebitda) and ebitda > 0) else (99.0 if net_debt > 0 else 0.0)
            accruals = ((net_inc - ocf) / assets) if (np.isfinite(net_inc) and np.isfinite(ocf) and np.isfinite(assets) and assets > 0) else np.nan
            dilution = (shares / shares_prev - 1.0) if (shares > 0 and shares_prev > 0) else 0.0

            rows[f.symbol] = {
                "symbol": f.symbol,
                "ticker": f.symbol.value,
                "sector": sec_code,
                "mcap": mcap,
                "cap_tier": "small" if mcap < self.SMALL_CAP_MAX else ("mid" if mcap < self.LARGE_CAP_MIN else "large"),
                "ey": (1.0 / pe) if np.isfinite(pe) else np.nan,
                "fcf_y": fcf_yield,
                "ebit_ev": (1.0 / ev_to_ebitda) if np.isfinite(ev_to_ebitda) else np.nan,
                "bp": (1.0 / pb) if np.isfinite(pb) else np.nan,
                "roe": roe,
                "roa": roa,
                "roic": roic,
                "gm": gm,
                "accruals_neg": -accruals if np.isfinite(accruals) else np.nan,
                "int_cov": int_cov,
                "nd_ebitda": nd_ebitda,
                "neg_equity": equity <= 0,
                "ocf": ocf if np.isfinite(ocf) else 0.0,
                "rev_g": rev_g,
                "dilution": dilution,
            }

        self.fundamental_cache = rows
        selected = set(rows.keys()) | set(self.held_symbols)
        return list(selected)

    @staticmethod
    def _num(val, default: float = np.nan) -> float:
        if val is None or isinstance(val, bool):
            return default
        if isinstance(val, (int, float, np.number)):
            f = float(val)
            return f if math.isfinite(f) else default
        return default

    @staticmethod
    def _pos(val) -> float:
        f = ProjectTridentV2._num(val, np.nan)
        return f if (np.isfinite(f) and f > 0) else np.nan

    def on_securities_changed(self, changes) -> None:
        if self.enable_llm:
            for sec in changes.added_securities:
                if sec.symbol != self.spy and sec.symbol not in self.news_symbols:
                    try:
                        self.news_symbols[sec.symbol] = self.add_data(TiingoNews, sec.symbol).symbol
                    except Exception:
                        pass

    # ------------------------------------------------------------------
    # Causal Regime & GARCH(1,1) Vol Forecaster (SPY, t-1 close)
    # ------------------------------------------------------------------
    def on_data(self, slice: Slice) -> None:
        if slice.bars.contains_key(self.spy):
            bar = slice.bars[self.spy]
            close = float(bar.close)
            if len(self.spy_closes) >= 1:
                r = close / self.spy_closes[-1] - 1.0
                # GARCH(1,1) causal update: omega=2e-6, alpha=0.08, beta=0.90
                self.garch_var = max(1e-8, 2e-6 + 0.08 * (r ** 2) + 0.90 * self.garch_var)
            self.spy_closes.append(close)

    def _regime_probs_and_vol(self):
        if len(self.spy_closes) < 210:
            return {"bull": 1.0, "chop": 0.0, "bear": 0.0}, "bull", 0.16
        arr = np.array(self.spy_closes, dtype=float)
        vol_fc = float(np.sqrt(self.garch_var * 252.0))
        ret_63 = arr[-1] / arr[-64] - 1.0
        sma_200 = arr[-200:].mean()
        trend = arr[-1] / sma_200 - 1.0
        dd_252 = arr[-1] / arr[-252:].max() - 1.0 if len(arr) >= 252 else arr[-1] / arr.max() - 1.0

        # Smooth 3-state softmax proxy calibrated to continuous CJM3 (Bull / Chop / Bear)
        s_bull = 2.5 * ret_63 + 3.0 * trend - 4.0 * max(0.0, vol_fc - 0.18)
        s_bear = -3.0 * ret_63 - 3.5 * trend - 3.0 * dd_252 + 5.0 * max(0.0, vol_fc - 0.22)
        s_chop = 0.2 - 0.5 * abs(s_bull - s_bear)

        exps = np.exp(np.clip([s_bull, s_chop, s_bear], -15.0, 15.0))
        probs = exps / exps.sum()
        p = {"bull": float(probs[0]), "chop": float(probs[1]), "bear": float(probs[2])}
        state = max(p.items(), key=lambda kv: kv[1])[0]
        return p, state, vol_fc

    def _target_scale(self, p, vol_fc: float) -> float:
        reg_mult = sum(p[k] * self.REGIME_MULT[k] for k in ("bull", "chop", "bear"))
        raw = (self.SIGMA_TARGET / max(vol_fc, 0.05)) * reg_mult
        return float(np.clip(raw, self.L_MIN, self.L_MAX))

    # ------------------------------------------------------------------
    # Daily Crisis Brake + Monthly Rebalance Execution
    # ------------------------------------------------------------------
    def daily_check_and_rebalance(self) -> None:
        if self.is_warming_up:
            return
        if len(self.spy_closes) < 210:
            if not self._logged_spy_wait:
                self.debug(f"Waiting for SPY history: {len(self.spy_closes)}/210 bars at {self.time.date()}")
                self._logged_spy_wait = True
            return

        p, state, vol_fc = self._regime_probs_and_vol()
        target_scale = self._target_scale(p, vol_fc)
        month_key = (self.time.year, self.time.month)

        if self.last_rebalance_month != month_key:
            if self._rebalance_monthly(p, target_scale):
                self.last_rebalance_month = month_key
                self.held_scale = target_scale
            return

        # Intra-month emergency crisis circuit breaker (ScaleParams.v2)
        emergency = (
            abs(target_scale - self.held_scale) >= self.CRISIS_JUMP
            or (vol_fc >= self.CRISIS_VOL and target_scale < self.held_scale - 0.05)
        )
        if emergency:
            self.held_scale = target_scale
            self._rescale_existing_positions(self.held_scale)

    def _rescale_existing_positions(self, new_scale: float) -> None:
        invested = [kvp.key for kvp in self.portfolio if kvp.value.invested and kvp.key != self.spy]
        if not invested:
            return
        cur_gross = sum(abs(self.portfolio[s].holdings_value) for s in invested) / max(self.portfolio.total_portfolio_value, 1.0)
        if cur_gross <= 1e-6:
            return
        ratio = new_scale / cur_gross
        for s in invested:
            cur_w = self.portfolio[s].holdings_value / self.portfolio.total_portfolio_value
            self.set_holdings(s, cur_w * ratio)

    # ------------------------------------------------------------------
    # Phase 1 + Phase 2 + Phase 3 Cross-Sectional Monthly Rebalance
    # ------------------------------------------------------------------
    def _rebalance_monthly(self, probs, scale: float) -> bool:
        if not self.fundamental_cache:
            if not self._logged_empty_cache:
                self.debug(f"Skip rebalance {self.time.date()}: fundamental_cache is empty")
                self._logged_empty_cache = True
            return False
        symbols = [s for s in self.fundamental_cache if self.securities.contains_key(s) and self.securities[s].has_data]
        if len(symbols) < 40:
            if not self._logged_no_data:
                self.debug(f"Skip rebalance {self.time.date()}: only {len(symbols)}/{len(self.fundamental_cache)} symbols have data")
                self._logged_no_data = True
            return False

        hist = self.history(symbols, 260, Resolution.DAILY)
        if hist.empty:
            self.debug(f"Skip rebalance {self.time.date()}: history() returned empty for {len(symbols)} symbols")
            return False

        sym_by_id = {str(s.id): s for s in symbols}
        sym_by_val = {s.value: s for s in symbols}
        records = []
        for sym_key, df_s in hist.groupby(level=0):
            s = sym_key if sym_key in self.fundamental_cache else (sym_by_id.get(str(sym_key)) or sym_by_val.get(str(sym_key)))
            if s is None or len(df_s) < 252:
                continue
            closes = df_s["close"].to_numpy(dtype=float)
            vols = df_s["volume"].to_numpy(dtype=float)
            if not np.isfinite(closes[-1]) or closes[-1] <= 0:
                continue

            mom_12_1 = closes[-21] / closes[-252] - 1.0 if closes[-252] > 0 else np.nan
            rets = np.diff(closes[-64:]) / closes[-64:-1]
            low_vol = -float(np.std(rets) * np.sqrt(252.0)) if len(rets) >= 20 else np.nan
            dd_504 = closes[-1] / np.max(closes) - 1.0
            adv20 = float(np.median(closes[-20:] * vols[-20:]))

            row = dict(self.fundamental_cache[s])
            row.update({"mom_12_1": mom_12_1, "low_vol": low_vol, "dd_504": dd_504, "adv20": adv20})
            records.append(row)

        if len(records) < 40:
            self.debug(f"Skip rebalance {self.time.date()}: only {len(records)} records with >=252d history (hist rows={len(hist)})")
            return False

        df = pd.DataFrame(records)
        df["value_z"] = self._composite_z(df, ["ey", "fcf_y", "ebit_ev", "bp"], min_valid=2)
        df["quality_z"] = self._composite_z(df, ["roe", "roa", "roic", "gm", "accruals_neg"], min_valid=3)
        df = df[df["value_z"].notna() & df["quality_z"].notna()].copy()
        if len(df) < 20:
            return False

        df["vq_raw"] = 0.5 * df["value_z"] + 0.5 * df["quality_z"]
        df["mom_z"] = self._zscore(df["mom_12_1"])
        df["lv_z"] = self._zscore(df["low_vol"])

        # Phase 1 v2 2-tier small-cap screen & soft penalties
        is_small = df["cap_tier"] == "small"
        hard_fail = is_small & (
            df["neg_equity"]
            | (df["dd_504"] < self.SC_DD_MIN)
            | (df["dilution"] > self.SC_DILUTION_MAX)
            | ((df["gm"] < 0) & (df["ocf"] < 0))
        )
        df = df[~hard_fail].copy()

        sc_flags = (
            (df["quality_z"] < 0).astype(int)
            + (df["int_cov"].fillna(99.0) < self.SC_INT_COV_MIN).astype(int)
            + (df["nd_ebitda"].fillna(0.0) > self.SC_NETDEBT_EBITDA_MAX).astype(int)
        )
        sc_pen = pd.Series(
            np.where(df["cap_tier"] == "small", np.minimum(sc_flags * self.SC_SOFT_STEP, self.SC_SOFT_CAP), 0.0),
            index=df.index,
        )
        peak_pen = self.PEAK_PEN_W * np.clip(self._zscore(df["gm"]).fillna(0.0), 0.0, 1.5)
        oplev_pen = self.OPLEV_PEN_W * np.clip(self._zscore(df["nd_ebitda"]).fillna(0.0), 0.0, 3.0)
        df["vq_score"] = df["vq_raw"] - sc_pen - peak_pen - oplev_pen

        # Hard fallen-growth cooling gate
        fallen = (df["dd_504"] < self.FALLEN_DD) & (df["mom_z"] < -0.5)
        df = df[~fallen].copy()
        if df.empty:
            return False

        # Phase 2 v2 Regime-Tilted Factor Score
        w_f = np.zeros(3)
        for k in ("bull", "chop", "bear"):
            w_f += probs[k] * np.array(self.TILTS_V2[k])
        df["phase2_score"] = (
            w_f[0] * self._zscore(df["vq_score"]).fillna(0.0)
            + w_f[1] * df["mom_z"].fillna(0.0)
            + w_f[2] * df["lv_z"].fillna(0.0)
        )

        # Phase 3 Shortlist + Optional Gemini Flash-Lite Trap Veto & Sentiment Tilt
        sl = df.sort_values(["phase2_score", "ticker"], ascending=[False, True]).head(self.SHORTLIST_N).copy()
        if self.enable_llm:
            sl = self._apply_gemini_veto_sentiment(sl)

        # Turnover-buffered Top-40 Selection
        score_col = "final_score" if "final_score" in sl.columns else "phase2_score"
        sl = sl.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
        sl["rank"] = np.arange(1, len(sl) + 1)
        keep_syms = {
            sym for sym, rnk in zip(sl["symbol"].tolist(), sl["rank"].tolist())
            if sym in self.held_symbols and int(rnk) <= self.BUFFER_RANK
        }
        if len(keep_syms) > self.TOP_N:
            keep_syms = set(list(keep_syms)[:self.TOP_N])
        for sym in sl["symbol"].tolist():
            if len(keep_syms) >= self.TOP_N:
                break
            keep_syms.add(sym)

        sel = sl[sl["symbol"].isin(keep_syms)].set_index("symbol")
        weights = self._cap_weights(sel, gross=scale)
        self._execute_weights(weights, sel["adv20"])
        self.held_symbols = set(weights.index)
        if self.last_rebalance_month is None:
            self.debug(f"First rebalance {self.time.date()}: cache={len(self.fundamental_cache)} elig={len(df)} pos={len(weights)} scale={scale:.2f}")
        return True

    # ------------------------------------------------------------------
    # Optional Phase 3 Gemini Flash-Lite Scoring (Graceful Offline Fallback)
    # ------------------------------------------------------------------
    def _apply_gemini_veto_sentiment(self, sl: pd.DataFrame) -> pd.DataFrame:
        sl = sl.copy()
        sl["is_trap_veto"] = False
        sl["net_turnaround"] = 0.0
        sl["has_news"] = 0

        for idx, row in sl.iterrows():
            sym = row["symbol"]
            nsym = self.news_symbols.get(sym)
            if nsym is None:
                continue
            try:
                news_hist = self.history(TiingoNews, nsym, 30, Resolution.DAILY)
                if news_hist.empty or "title" not in news_hist.columns:
                    continue
                titles = [str(t) for t in news_hist["title"].dropna().tail(5)]
                if not titles:
                    continue
                sl.at[idx, "has_news"] = 1
                res = self._call_gemini_flash_lite(str(row["cap_tier"]), str(row["sector"]), titles)
                if res:
                    sl.at[idx, "is_trap_veto"] = bool(res.get("is_trap_veto", False))
                    sl.at[idx, "net_turnaround"] = float(res.get("turnaround_prob", 0.5)) - float(res.get("value_trap_risk", 0.5))
            except Exception:
                continue

        sl = sl[~sl["is_trap_veto"]].copy()
        adj = self._zscore(sl["net_turnaround"].where(sl["has_news"] > 0)).fillna(0.0)
        sl["final_score"] = sl["phase2_score"] + 0.5 * adj
        return sl

    def _call_gemini_flash_lite(self, cap_tier: str, sector: str, headlines: list) -> dict:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.GEMINI_MODEL}:generateContent?key={self.gemini_api_key}"
        prompt = (
            f"Context: {cap_tier}-cap, sector: {sector}.\n"
            "Recent headlines:\n" + "\n".join(f"- {h}" for h in headlines) + "\n"
            'Return JSON with keys: {"turnaround_prob": float in [0,1], "value_trap_risk": float in [0,1], "is_trap_veto": bool}. '
            "Set is_trap_veto=true ONLY for severe permanent impairment (insolvency, fraud/restatement, or secular thesis break)."
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        resp = requests.post(url, json=body, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    # ------------------------------------------------------------------
    # Cross-Sectional Z-Scores, Capping & Execution
    # ------------------------------------------------------------------
    def _zscore(self, s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        if x.notna().sum() < 5:
            return x * np.nan
        lo, hi = x.quantile(self.WINSOR_Q), x.quantile(1.0 - self.WINSOR_Q)
        x = x.clip(lo, hi)
        sd = x.std()
        return ((x - x.mean()) / sd).clip(-4.0, 4.0) if sd and np.isfinite(sd) and sd > 0 else x * 0.0

    def _composite_z(self, df: pd.DataFrame, cols: list, min_valid: int) -> pd.Series:
        zs = []
        for c in cols:
            zu = self._zscore(df[c])
            zsec = df.groupby("sector")[c].transform(lambda v: self._zscore(v) if v.notna().sum() >= 5 else v * np.nan).fillna(zu)
            zs.append((self.SECTOR_WEIGHT * zsec + (1.0 - self.SECTOR_WEIGHT) * zu).clip(-4.0, 4.0))
        mat = pd.concat(zs, axis=1)
        valid = mat.notna().sum(axis=1) >= min_valid
        return mat.mean(axis=1).where(valid)

    def _cap_weights(self, sel: pd.DataFrame, gross: float) -> pd.Series:
        w = pd.Series(gross / len(sel), index=sel.index, dtype=float)
        ncap = pd.Series(np.where(sel["cap_tier"] == "small", self.CAP_SMALL, self.CAP_LM) * gross, index=sel.index)
        scap = self.CAP_SECTOR * gross
        sectors = sel["sector"]
        for _ in range(50):
            w = np.minimum(w, ncap)
            sec_tot = w.groupby(sectors).transform("sum")
            over = sec_tot > scap + 1e-12
            if over.any():
                w[over] = w[over] * (scap / sec_tot[over])
            deficit = gross - w.sum()
            if deficit <= 1e-9:
                break
            sec_tot = w.groupby(sectors).transform("sum")
            room = (ncap - w).clip(lower=0.0) * (sec_tot < scap - 1e-12)
            if room.sum() <= 1e-12:
                break
            w = w + room / room.sum() * min(deficit, room.sum())
        return w[w > 0]

    def _execute_weights(self, weights: pd.Series, adv20: pd.Series) -> None:
        eq = max(float(self.portfolio.total_portfolio_value), 1.0)
        for kvp in self.portfolio:
            s = kvp.key
            if kvp.value.invested and s != self.spy and s not in weights.index:
                self.liquidate(s)
        for s, target_w in weights.items():
            cur_w = self.portfolio[s].holdings_value / eq if self.portfolio.contains_key(s) else 0.0
            max_dw = (self.ADV_PARTICIPATION_CAP * float(adv20.get(s, 0.0))) / eq if eq > 0 else 0.0
            if max_dw > 0:
                clipped_w = cur_w + float(np.clip(target_w - cur_w, -max_dw, max_dw))
            else:
                clipped_w = float(target_w)
            if abs(clipped_w - cur_w) >= 0.0025:
                self.set_holdings(s, clipped_w)
