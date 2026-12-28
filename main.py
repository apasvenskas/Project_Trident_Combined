# region imports
from AlgorithmImports import *
from collections import deque
import math
import numpy as np
# endregion
from config import _NS, _per, BOOK_CONFIGS, CONFIG_CONSTANTS, parse_parameters
from fundamentals import FmpFundamental, FundamentalEngine, num, int_code, pos, stmt, stmt_period, date_ord
from scoring import ScoringEngine
from risk_overlay import RiskOverlayEngine
from execution import ResearchCostSlippage, ExecutionEngine


class ProjectTridentV3(QCAlgorithm):
    """
    Project Trident V3 (Amendment A3) — QuantConnect LEAN Implementation
    --------------------------------------------------------------------
    4-Layer Systematic US Equities Strategy faithful to local Amendment A3:
      - Layer 1 (Alpha): Phase1Params.v3() PIT US common-stock multi-cap universe
        (~2,000 names/mo via coarse price tracker + monthly fine scoring, only ~50-60
        subscribed equities), 4-metric Value + clean 5-metric Quality (GPA, ROE, ROA,
        CFOA, -Dilution YoY), 2-tier small-cap anti-junk screen, soft peak-cyclical &
        operating-leverage penalties, static (0.45 VQ / 0.40 Mom / 0.15 LowVol) score,
        top-50 / buffer-150 / shortlist-150, sqrt-inv-vol weighting (vol_63 -> vol_126
        -> 0.35, clip 0.12-1.50), optional Gemini Flash-Lite veto + 0.25 z(sentiment),
        and 5% large/mid, 3% small, 25% sector concentration caps.
      - Layer 2 (Regime): Closed-form causal dual-layer regime S_dual = clip(0.65*S_macro
        + 0.35*S_port, 0, 1) using SPY/IWM MA50/MA200, CBOE VIX9D/VIX & VIX/VIX3M term
        structure, PIT Breadth200, and shadow unscaled portfolio EMA50/EMA100.
      - Layer 3 (Risk): Portfolio-matched causal risk targeting — RiskMetrics EWMA
        (lam=0.94, init=15%) alpha vol, 63d causal rolling beta vs IWM (clip [0.30, 1.35],
        prior 1.0), expanding GJR-GARCH(1,1) SPY vol, deadband=0.04, rescale_from_base.
      - Layer 4 (Hedge & Cash Sweep): Native short SPY/IWM index hedge (deadband=0.04,
        forced on rebalance/scale days) + safe margin-aware idle cash sweep into BIL/SHV.

    QuantConnect Project Parameters:
      - book_mode      : Default "V3_2_Primary_IWM_Neutral"
                         Options: V3_2_Primary_IWM_Neutral | V3_2b_Def60_IWM_Neutral |
                                  V3_3_CapMatched_Neutral | V3_3b_CapMatched_DynRegime |
                                  V3_3c_CapMatched_AlphaCPPI | V3_0_Alpha_Unscaled |
                                  V3_1_LongOnly_AllCap | V3_1b_LongOnly_MidLarge
      - cash_sweep     : Default "BIL" ("BIL" | "SHV" | "NONE")
      - margin_mode    : Default "portfolio_margin" ("portfolio_margin" 4x IBKR PM | "reg_t" 2x Reg-T)
      - scale_mode     : Default "monthly_brake" (monthly reset + 0.18 crash brake, 0.08 hedge db) | "daily" (0.04 db)
      - sigma_target   : Optional float override in (0.02, 0.30] (default V3_2 = 0.10)
      - defensive_blend: Optional float override in [0.0, 1.0] (blend of mom_sharpe_z & low_ivol_z; V3_2 = 0.00)
      - tight_caps     : "on" (4%/2.5%/20%) | "off" (5%/3%/25%); default V3_2 = "on"
      - rev5_cap       : Optional float 5d return cap to defer overextended new entries (<=0 disables; V3_2 = 0.15)
      - rebalance_tranches: "1" | "2" (2 = staggered half-month 50/50 tranches; default V3_2 = 1)
      - mom6_weight    : Optional float in [0.0, 1.0] blending mom_6_1 into mom_12_1 (default V3_2 = 0.00)
      - fund_mom_weight: Optional float in [0.0, 0.5] rewarding margin_mom + rev_growth_chg (default V3_2 = 0.00)
      - short_sleeve_frac: Optional float in [0.0, 1.0] shorting bottom liquid mid/large names (default V3_2 = 0.00)
      - short_stop_loss: Optional float intra-month single-short stop-loss (<=0 disables; default V3_2 = 0.25)
      - alpha_trend_cut: Optional float in [0.0, 0.75] throttling V3_2 gross g when hedged alpha equity < EMA50/EMA100 (0.0 disables; default V3_2 = 0.50)
      - spy_overlay_vol: Optional float in [0.0, 0.30] targeting causal 21d SPY vol funded by idle cash (0.0 disables; default V3_2 = 0.12)
      - spy_overlay_max: Optional float in [0.0, 1.0] max SPY overlay weight (default V3_2 = 0.85)
      - spy_overlay_ma50_mult: Optional float in [0.0, 1.0] multiplier when SPY_prev < MA50_prev while >= MA200_prev (default 1.00)
      - spy_overlay_bear_mult: Optional float in [0.0, 1.0] multiplier when SPY_prev < MA200_prev (default V3_2 = 0.00)
      - spy_overlay_deadband: Optional float in [0.01, 0.50] intra-month rebalance deadband for the SPY overlay (default 0.08)
      - gld_overlay_vol: Optional float in [0.0, 0.30] targeting causal 21d GLD vol funded by idle cash (0.0 disables; default V3_2 = 0.10)
      - gld_overlay_max: Optional float in [0.0, 1.0] max GLD overlay weight (default V3_2 = 0.65)
      - gld_overlay_ma50_mult: Optional float in [0.0, 1.0] multiplier when GLD_prev < MA50_prev while >= MA200_prev (default 1.00)
      - gld_overlay_bear_mult: Optional float in [0.0, 1.0] multiplier when GLD_prev < MA200_prev (default V3_2 = 0.00)
      - gld_overlay_deadband: Optional float in [0.01, 0.50] intra-month rebalance deadband for the GLD overlay (default 0.08)
      - cost_model     : Default "research" (local "realistic" tier costs as slippage, zero fee model) | "none" (IBKR fees only)
      - gemini_api_key : Default "" (empty = offline neutral pass-through)
    """

    for _k, _v in CONFIG_CONSTANTS.items():
        locals()[_k] = _v
    del _k, _v

    # Lazy engine accessors (supports direct unit testing without running full LEAN initialize())
    def _get_fund_engine(self) -> FundamentalEngine:
        eng = getattr(self, "_fund_engine", None)
        if eng is None:
            eng = FundamentalEngine(self)
            self._fund_engine = eng
        return eng

    def _get_score_engine(self) -> ScoringEngine:
        eng = getattr(self, "_score_engine", None)
        if eng is None:
            eng = ScoringEngine(self)
            self._score_engine = eng
        return eng

    def _get_risk_engine(self) -> RiskOverlayEngine:
        eng = getattr(self, "_risk_engine", None)
        if eng is None:
            eng = RiskOverlayEngine(self)
            self._risk_engine = eng
        return eng

    def _get_exec_engine(self) -> ExecutionEngine:
        eng = getattr(self, "_exec_engine", None)
        if eng is None:
            eng = ExecutionEngine(self)
            self._exec_engine = eng
        return eng

    def initialize(self) -> None:
        self.set_start_date(2017, 1, 3)
        self.set_end_date(2026, 11, 30)
        self.set_cash(1_000_000)

        parse_parameters(self)

        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN)
        self.settings.free_portfolio_value_percentage = 0.01
        # LEAN's default drops any set_holdings trade below 0.1% of equity in MARGIN terms, i.e. below 0.4% of equity
        # at 4x leverage. A 0.04 scale step is only ~0.08% per stock, so the de-risking trades never reached the market.
        self.settings.minimum_order_margin_portfolio_percentage = 0

        # ADJUSTED mode fixes V2's RAW split-corruption in momentum/vol/drawdown
        self.universe_settings.resolution = Resolution.DAILY
        self.universe_settings.data_normalization_mode = DataNormalizationMode.ADJUSTED
        self.universe_settings.fill_forward = True
        self.universe_settings.asynchronous = False
        self.universe_settings.leverage = self.equity_leverage

        self._fmp_years = {}       # year -> {snapshot_date: {"cik": {...}, "sym": {...}}}
        self._fmp_missing = set()
        self._books = {}
        self._p1_years = set()
        self.tier_by_symbol = {}    # Symbol -> cap tier at the latest rebalance (drives research costs)
        self.spy = self.iwm = self.gld = self.cash_etf = None

        # Compose helper engines (single-inheritance QCAlgorithm required under pythonnet)
        self._fund_engine = FundamentalEngine(self)
        self._score_engine = ScoringEngine(self)
        self._risk_engine = RiskOverlayEngine(self)
        self._exec_engine = ExecutionEngine(self)

        self._base_security_initializer = BrokerageModelSecurityInitializer(
            self.brokerage_model,
            FuncSecuritySeeder(self.get_last_known_prices),
        )
        self.set_security_initializer(self._custom_security_initializer)

        # --- Core Benchmark, Hedge, Cash-Sweep & CBOE Volatility Feeds ---
        self.spy = self.add_equity(
            "SPY", Resolution.DAILY, data_normalization_mode=DataNormalizationMode.ADJUSTED
        ).symbol
        self.iwm = self.add_equity(
            "IWM", Resolution.DAILY, data_normalization_mode=DataNormalizationMode.ADJUSTED
        ).symbol
        self.set_benchmark(self.spy)

        if self.gld_overlay_vol > 0.0:
            self.gld = self.add_equity(
                "GLD", Resolution.DAILY, data_normalization_mode=DataNormalizationMode.ADJUSTED
            ).symbol

        if self.cash_sweep_ticker != "NONE":
            self.cash_etf = self.add_equity(
                self.cash_sweep_ticker, Resolution.DAILY, data_normalization_mode=DataNormalizationMode.ADJUSTED
            ).symbol

        if self.uses_dual_regime:
            self.vix = self._try_add_cboe("VIX")
            self.vix9d = self._try_add_cboe("VIX9D")
            self.vix3m = self._try_add_cboe("VIX3M")
        else:
            self.vix = self.vix9d = self.vix3m = None

        self.reserved_symbols = {
            s for s in (self.spy, self.iwm, self.gld, self.cash_etf, self.vix, self.vix9d, self.vix3m) if s is not None
        }

        # --- Sector & Industry Classification Codes (Resolved Safely) ---
        self._init_classification_codes()

        # --- Coarse Price/Volume & Quarterly Fundamental Caches ---
        self.px_hist = {}           # Symbol -> deque[(date_ord, adj_price)] maxlen=505
        self.dv_hist = {}           # Symbol -> deque[dollar_volume] maxlen=25
        self.last_seen_ord = {}     # Symbol -> date_ord for periodic stale pruning
        self.q_hist = {}            # Symbol -> deque[dict] maxlen=16 (deduplicated quarters)
        self.flow_q = {}            # Symbol -> dict[pe_ord, dict[flow_key, float]] (standalone quarterly flows)
        self.flow_ytd = {}          # Symbol -> dict[(pe_ord, months), dict[flow_key, float]] (6m/9m/12m YTD/FY)
        self.flow_meta = {}         # Symbol -> dict (signatures & synthetic period-end tracking for Morningstar)
        self.share_hist = {}        # Symbol -> dict[source_tag, deque[(date_ord, split-adj shares)]]
        self.share_last = {}        # Symbol -> dict[source_tag, (as-reported shares, split-adjusted shares)]
        self._warm_month = None     # last month whose statements were recorded during warm-up
        self.funnel = {}            # universe filter counts of the latest selection
        self.last_eligible_symbols = set()
        self.latest_breadth200 = np.nan

        # --- Causal Macro / Market / GARCH State (Strictly <= close(t-1)) ---
        self.spy_closes = deque(maxlen=600)
        self.iwm_closes = deque(maxlen=260)
        self.gld_closes = deque(maxlen=260)
        self.gld_log_rets = deque(maxlen=60)
        self.spy_log_rets = []      # full expanding daily log returns for GJR-GARCH(1,1)
        self.spy_lret_by_ord = {}   # date_ord -> daily SPY log return (for def60 ivol_126)
        self.vix_val = np.nan
        self.vix9d_val = np.nan
        self.vix3m_val = np.nan
        self.garch_params = None
        self.garch_s2 = (0.16 ** 2) / 252.0
        self.vol_garch_spy = 0.16
        self.last_bar_date = None
        self.last_macro_eval_date = None

        # --- Layer 2 Dual-Regime EMA State ---
        self.s_macro_ema = None
        self.s_macro = 0.0
        self.eq_u = 1.0
        self.eq_u_ema50 = None
        self.eq_u_ema100 = None
        self.s_port_ema = None
        self.s_port = 0.0
        self.s_dual = 0.0

        # --- Layer 3 Portfolio-Matched Causal Risk State ---
        self.shadow_w = {}          # Symbol -> drifted unscaled long weight (sum ~1.0)
        self.shadow_short_w = {}    # Symbol -> positive drifted short weight (sum ~short_sleeve_frac)
        self.shadow_prev_px = {}    # Symbol -> prior session adjusted close
        self.shadow_rebalanced_today = False
        self.shadow_prev_w = {}     # pre-rebalance weights: they earn the overnight leg on rebalance day
        self.shadow_prev_short_w = {}
        self.ru_iwm_pairs = deque(maxlen=self.BETA_WIN)
        self.beta_iwm = max(0.0, 1.0 - self.short_sleeve_frac)
        self.ewma_var_alpha_iwm = (self.EWMA_INIT_VOL ** 2) / 252.0
        self.ewma_var_alpha_cm = (self.EWMA_INIT_VOL ** 2) / 252.0
        self.ewma_var_long = (self.EWMA_INIT_VOL ** 2) / 252.0
        self.sigma_alpha_iwm = self.EWMA_INIT_VOL
        self.eq_alpha_iwm = 1.0
        self.eq_alpha_iwm_ema50 = None
        self.eq_alpha_iwm_ema100 = None
        self.s_alpha_iwm_ema = None
        self.s_alpha_iwm = 0.0
        self.sigma_alpha_cm = self.EWMA_INIT_VOL
        self.sigma_long_ewma = self.EWMA_INIT_VOL

        # Shadow V3_3 book state (used strictly by V3_3c_CapMatched_AlphaCPPI)
        self.shadow_v33_eq = 1.0
        self.shadow_v33_peak = 1.0
        self.shadow_v33_g = None
        self.cppi_mult = 1.0

        # --- Active Portfolio & Rebalance State ---
        self.base_targets = {}      # Symbol -> pre-scale base weight (sum <= 1.0)
        self.base_adv20 = {}        # Symbol -> 20d median dollar volume
        self.base_short_targets = {}  # Symbol -> positive unit short weight (sum == 1.0 before g * short_sleeve_frac)
        self.base_short_adv20 = {}    # Symbol -> 20d median dollar volume for short sleeve
        self.held_short_symbols = set()
        self.short_entry_px = {}      # Symbol -> entry price for intra-month short stop-loss
        self.stopped_shorts = set()
        self.short_stop_count = 0
        self._last_short_result = ({}, {})
        self.w_spy_cm = 0.0
        self.w_iwm_cm = 0.0
        self.held_scale = None
        self.last_rebalance_month = None
        self.last_rebalance_key = None
        self.pending_rebalance = None
        self.held_target_symbols = set()
        self.tranche_w = {}         # tranche_idx -> dict[Symbol, float] (each summing to 1.0)
        self.tranche_held = {}      # tranche_idx -> set[Symbol] (independent per-tranche turnover buffer)
        self.tranche_adv20 = {}     # tranche_idx -> dict[Symbol, float]
        self.tranche_tiers = {}     # tranche_idx -> dict[Symbol, str]
        self._daily_eq = []         # (datetime, equity) strictly on SPY trading sessions
        self._last_eq_date = None
        self.news_symbols = {}
        self.rebalance_count = 0
        self.scale_trade_count = 0
        self.hedge_trade_count = 0
        self.spy_overlay_trade_count = 0
        self.gld_overlay_trade_count = 0
        self._diag_stats = []
        self._funnel_sum = {}
        self._ttm_src_sum = {"q4": 0, "ytd": 0, "ann": 0, "miss": 0}
        self._cf_ttm_src_sum = {"q4": 0, "ytd": 0, "ann": 0, "miss": 0}
        self._cap_mix_sum = [0, 0, 0]
        self._year_start_eq = None
        self._year_start_yr = None
        self._year_rets = []
        self._last_prune_year = None
        self._last_plot_week = None

        # --- Universe & Scheduling ---
        self.add_universe(self.coarse_selection, self.fine_selection)
        self.schedule.on(
            self.date_rules.every_day(self.spy),
            self.time_rules.before_market_open(self.spy, self.OPEN_ORDER_LEAD_MIN),
            self.on_market_open,
        )

        # Warm up the static feeds AND the universe trackers (prices, monthly statements, share counts) so that
        # dilution, own-history margins and operating leverage are available from the first rebalance.
        self.set_warm_up(self.WARMUP_SESSIONS, Resolution.DAILY)

        self.debug(
            f"Initialized ProjectTridentV3 | book={self.book_mode} | margin={self.margin_mode}({self.equity_leverage:.0f}x) "
            f"| scale={self.scale_mode} | st={self.cfg['sigma_target']:.2f} | defB={self.defensive_blend:.2f} "
            f"| tr={self.rebalance_tranches} | tight={self.tight_caps} | rev5={self.rev5_cap:.2f} "
            f"| mom6={self.mom6_weight:.2f} | fm={self.fund_mom_weight:.2f} | shF={self.short_sleeve_frac:.2f} "
            f"| shStop={self.short_stop_loss:.2f} | aCut={self.alpha_trend_cut:.2f} "
            f"| spyOv={self.spy_overlay_vol:.2f}(max={self.spy_overlay_max:.2f},m50={self.spy_overlay_ma50_mult:.2f},bm={self.spy_overlay_bear_mult:.2f}) "
            f"| gldOv={self.gld_overlay_vol:.2f}(max={self.gld_overlay_max:.2f},m50={self.gld_overlay_ma50_mult:.2f},bm={self.gld_overlay_bear_mult:.2f}) "
            f"| cash_sweep={self.cash_sweep_ticker} | costs={self.cost_model} | llm={self.enable_llm}"
        )


    def _custom_security_initializer(self, security) -> None:
        self._base_security_initializer.initialize(security)
        if security.type == SecurityType.EQUITY:
            security.set_leverage(self.equity_leverage)
            if self.cost_model == "research":
                security.set_slippage_model(ResearchCostSlippage(self))
                security.set_fee_model(ConstantFeeModel(0))

    def _cost_rt_bps(self, sym) -> float:
        if self.cost_model != "research" or sym == self.cash_etf:
            return 0.0                # the local book holds T-bill cash directly, so the sweep is cost-free
        if sym == self.spy:
            return self.COST_RT_BPS_SPY
        if sym == self.iwm:
            return self.COST_RT_BPS_IWM
        if self.gld is not None and sym == self.gld:
            return self.COST_RT_BPS_GLD
        return self.COST_RT_BPS.get(self.tier_by_symbol.get(sym, "mid"), self.COST_RT_BPS["mid"])

    def _try_add_cboe(self, ticker: str):
        try:
            return self.add_data(CBOE, ticker, Resolution.DAILY).symbol
        except Exception as e:
            self.debug(f"CBOE {ticker} unavailable ({e}); proceeding with neutral fallback")
            return None

    def _target_month_key(self):
        """(year, month) of the session this selection will trade in. Selection runs at midnight after the prior
        close, so on the last close of a month the next session already belongs to the new month."""
        nxt = self.securities[self.spy].exchange.hours.get_next_market_open(self.time, False)
        return (nxt.year, nxt.month)

    def _target_rebal_key(self):
        """(year, month, tranche_idx) for the upcoming execution session (2 tranches split at day 15)."""
        nxt = self.securities[self.spy].exchange.hours.get_next_market_open(self.time, False)
        if self.rebalance_tranches == 2:
            return (nxt.year, nxt.month, 0 if nxt.day < 15 else 1)
        return (nxt.year, nxt.month, 0)

    def coarse_selection(self, coarse):
        d_ord = self.time.date().toordinal()
        px_hist = self.px_hist
        dv_hist = self.dv_hist
        seen_map = self.last_seen_ord

        # Periodic memory hygiene (once per year drop symbols unseen for >120 calendar days)
        yr = self.time.year
        if self._last_prune_year != yr:
            self._last_prune_year = yr
            stale_cut = d_ord - 120
            stale_syms = [
                s for s, lo in list(seen_map.items())
                if lo < stale_cut and s not in self.held_target_symbols and s not in self.held_short_symbols and s not in self.last_eligible_symbols
            ]
            for s in stale_syms:
                px_hist.pop(s, None)
                dv_hist.pop(s, None)
                seen_map.pop(s, None)
                self.q_hist.pop(s, None)
                self.flow_q.pop(s, None)
                self.flow_ytd.pop(s, None)
                self.flow_meta.pop(s, None)
                self.share_hist.pop(s, None)
                self.share_last.pop(s, None)

        month_key = self._target_month_key()
        rebal_key = self._target_rebal_key()
        warming = self.is_warming_up
        if warming:
            need_monthly = self._warm_month != month_key
        else:
            need_monthly = (self.last_rebalance_key != rebal_key) and (self.pending_rebalance is None)
        coarse_candidates = [] if need_monthly else None

        for c in coarse:
            if not c.has_fundamental_data:
                continue
            ap = float(c.adjusted_price or 0.0)
            if not (ap > 0.0 and math.isfinite(ap)):
                continue
            sym = c.symbol
            dv = float(c.dollar_volume or 0.0)
            raw_px = float(c.price or 0.0)
            c_end = getattr(c, "end_time", None) or getattr(c, "time", None)
            bar_ord = c_end.date().toordinal() if (c_end is not None and hasattr(c_end, "date")) else d_ord

            buf = px_hist.get(sym)
            if buf is None:
                min_px = 1.0 if warming else self.PRICE_FLOOR
                min_dv = 100_000.0 if warming else 500_000.0
                if raw_px < min_px or dv < min_dv:
                    continue
                buf = deque(maxlen=505)
                px_hist[sym] = buf
                dv_hist[sym] = deque(maxlen=25)

            # Note: CoarseFundamental.adjusted_price is ALREADY continuously split- and dividend-adjusted
            # across the entire factor file (matching DataNormalizationMode.ADJUSTED). Do NOT multiply by
            # price_scale_factor changes, which step up on every ex-dividend/split date.
            if not buf or buf[-1][0] != bar_ord:
                buf.append((bar_ord, ap))
                dv_hist[sym].append(dv)
            else:
                buf[-1] = (bar_ord, ap)
            seen_map[sym] = d_ord

            if need_monthly:
                if warming:
                    if raw_px >= 1.0 and dv >= 100_000.0:
                        coarse_candidates.append(sym)
                elif raw_px >= self.PRICE_FLOOR:
                    dvb = dv_hist[sym]
                    if dv >= self.COARSE_DV_PREFILTER or (len(dvb) >= 10 and float(np.median(dvb)) >= 1_500_000.0):
                        coarse_candidates.append(sym)

        # Update causal Breadth200 over latest PIT-eligible universe
        if self.uses_dual_regime and self.last_eligible_symbols and not warming:
            self.latest_breadth200 = self._compute_breadth200()

        if not need_monthly:
            return [] if warming else Universe.UNCHANGED

        return coarse_candidates

    def fine_selection(self, fine):
        month_key = self._target_month_key()
        rebal_key = self._target_rebal_key()
        if self.fund_source == "fmp":
            fine = self._fmp_wrap(list(fine))
        if self.is_warming_up:
            self._record_statement_history(fine, month_key)
            return []
        if self.last_rebalance_key == rebal_key or self.pending_rebalance is not None:
            return Universe.UNCHANGED

        d_ord = self.time.date().toordinal()
        now_dt = self.time
        cap_filter = self.cfg["cap_filter"]

        # Step 1: Filter to PIT US common stocks & extract raw Morningstar statements
        candidates = []
        need_bootstrap = []
        fun = self.funnel = {"fine": 0}
        for f in fine:
            fun["fine"] += 1
            reason = self._exclusion_reason(f)
            if reason:
                fun[reason] = fun.get(reason, 0) + 1
                continue
            mcap = self._market_cap(f)
            if not (np.isfinite(mcap) and mcap > 0.0):
                fun["no_mcap"] = fun.get("no_mcap", 0) + 1
                continue
            cap_tier = "small" if mcap < self.SMALL_CAP_MAX else ("mid" if mcap < self.LARGE_CAP_MIN else "large")
            if cap_filter == "mid_large" and cap_tier == "small":
                continue

            sym = f.symbol
            row = self._extract_fundamental_row(f, sym, mcap, cap_tier, d_ord, now_dt)
            candidates.append(row)

            buf = self.px_hist.get(sym)
            if buf is None or len(buf) < (self.MIN_HISTORY_BARS + 1):
                need_bootstrap.append(sym)

        if len(candidates) < 50:
            self.debug(f"Skip fine_selection {self.time.date()}: only {len(candidates)} US common candidates")
            return Universe.UNCHANGED

        # Step 2: Bootstrap price/volume history ONLY for newly seen symbols (<253 bars)
        if need_bootstrap:
            self._bootstrap_price_history(need_bootstrap)

        # Step 3: Attach causal price/liquidity features & enforce PIT eligibility rules
        spy_lret_map = self.spy_lret_by_ord if self.defensive_blend > 0.0 else None
        records = []
        for row in candidates:
            sym = row["symbol"]
            buf = self.px_hist.get(sym)
            dvb = self.dv_hist.get(sym)
            if buf is None or len(buf) < self.MIN_HISTORY_BARS:
                fun["short_hist"] = fun.get("short_hist", 0) + 1
                continue

            ords = [o for o, _ in buf]
            closes = np.array([p for _, p in buf], dtype=float)
            if not np.isfinite(closes[-1]) or closes[-1] <= 0.0:
                continue

            adv20 = float(np.median(list(dvb)[-20:])) if (dvb and len(dvb) >= 15) else row["dv_fallback"]
            adv_floor = self.ADV_FLOOR_SMALL if row["cap_tier"] == "small" else self.ADV_FLOOR_MIDLARGE
            if not (np.isfinite(adv20) and adv20 >= adv_floor):
                fun["low_adv"] = fun.get("low_adv", 0) + 1
                continue

            # Exact Phase 1 price features (features/phase1_fundamentals.py)
            n_px = len(closes)
            if n_px >= 253 and closes[-253] > 0:
                mom_12_1 = float(closes[-22] / closes[-253] - 1.0)
            elif n_px >= 252 and closes[-252] > 0:
                mom_12_1 = float(closes[-21] / closes[-252] - 1.0)
            else:
                mom_12_1 = np.nan
            mom_6_1 = float(closes[-22] / closes[-127] - 1.0) if (n_px >= 127 and closes[-127] > 0.0) else np.nan

            lr = np.diff(np.log(np.maximum(closes, 1e-12)))
            vol_126 = float(np.std(lr[-126:], ddof=1) * math.sqrt(252.0)) if len(lr) >= 100 else np.nan
            vol_63 = float(np.std(lr[-63:], ddof=1) * math.sqrt(252.0)) if len(lr) >= 50 else np.nan
            peak_504 = float(np.max(closes[-504:]))
            dd_504 = float(closes[-1] / peak_504 - 1.0) if peak_504 > 0 else np.nan

            ivol_126 = np.nan
            if spy_lret_map is not None and len(lr) >= 100:
                ivol_126 = self._compute_ivol_126(ords[-127:], lr[-126:], spy_lret_map, self.spy_log_rets)
            ret_5d = float(closes[-1] / closes[-6] - 1.0) if (n_px >= 6 and closes[-6] > 0.0) else np.nan

            row["adv20"] = adv20
            row["mom_12_1"] = mom_12_1
            row["mom_6_1"] = mom_6_1
            row["vol_126"] = vol_126
            row["vol_63"] = vol_63
            row["dd_504"] = dd_504
            row["ivol_126"] = ivol_126
            row["ret_5d"] = ret_5d
            records.append(row)

        # One share class per company, the most liquid one (local drop_secondary_classes). The vendor's
        # is_primary_share flag is NOT used: a missing flag reads as False and would drop the whole company.
        best = {}
        for row in records:
            cur = best.get(row["company_id"])
            if cur is None or row["adv20"] > cur["adv20"]:
                best[row["company_id"]] = row
        fun["second_class"] = len(records) - len(best)
        records = list(best.values())
        eligible_syms = {row["symbol"] for row in records}
        fun["elig"] = len(records)

        if eligible_syms:
            self.last_eligible_symbols = eligible_syms
            if self.uses_dual_regime:
                self.latest_breadth200 = self._compute_breadth200()

        if len(records) < 40:
            self.debug(f"Skip fine_selection {self.time.date()}: only {len(records)} eligible records")
            return Universe.UNCHANGED

        # Step 4: Full V3 Phase 1 + Layer 1 Cross-Sectional Scoring & Weight Construction
        tranche_idx = rebal_key[2]
        held_buf = self.tranche_held.get(tranche_idx, set()) if self.rebalance_tranches == 2 else self.held_target_symbols
        tranche_w, new_adv, new_tier_map, p1_diag = self._score_and_construct_targets(records, held_buf=held_buf)
        if tranche_w.empty:
            self.debug(f"Skip fine_selection {self.time.date()}: empty target weights ({p1_diag})")
            return Universe.UNCHANGED

        tranche_new_w = {s: float(w) for s, w in tranche_w.items()}
        combined_w, adv_map, carried_tiers = self._blend_tranches(
            tranche_idx, tranche_new_w, new_adv, new_tier_map, eligible_syms
        )
        all_tiers = dict(carried_tiers)
        for row in records:
            all_tiers[row["symbol"]] = row["cap_tier"]

        # Retrieve single-stock short sleeve & guarantee zero long/short overlap
        raw_short_w, raw_short_adv = self._last_short_result
        short_w = {}
        short_adv_map = {}
        if self.short_sleeve_frac > 0.0 and raw_short_w:
            for s, w in raw_short_w.items():
                if s not in combined_w and float(w) > 0.0:
                    short_w[s] = float(w)
                    short_adv_map[s] = float(raw_short_adv.get(s, 0.0))
            sh_sum = sum(short_w.values())
            if sh_sum > 1e-9:
                short_w = {s: w / sh_sum for s, w in short_w.items()}
            else:
                short_w, short_adv_map = {}, {}

        # Cap-matched hedge composition from PIT cap tiers of combined target weights
        tot_w = float(sum(combined_w.values()))
        w_large = float(sum(w for s, w in combined_w.items() if all_tiers.get(s) == "large"))
        w_small = float(sum(w for s, w in combined_w.items() if all_tiers.get(s) == "small"))
        w_mid = max(0.0, tot_w - w_large - w_small)
        w_spy_cm = w_large + 0.5 * w_mid
        w_iwm_cm = w_small + 0.5 * w_mid
        n_l = sum(1 for s in combined_w if all_tiers.get(s) == "large")
        n_m = sum(1 for s in combined_w if all_tiers.get(s) == "mid")
        n_s = sum(1 for s in combined_w if all_tiers.get(s) == "small")

        self.pending_rebalance = {
            "month_key": month_key,
            "rebal_key": rebal_key,
            "tranche_idx": tranche_idx,
            "tranche_new_w": tranche_new_w,
            "tranche_new_adv": {s: float(new_adv.get(s, 0.0)) for s in tranche_new_w},
            "tranche_new_tiers": {s: new_tier_map.get(s, "mid") for s in tranche_new_w},
            "base_w": combined_w,
            "adv20": {s: float(adv_map.get(s, 0.0)) for s in combined_w},
            "short_w": short_w,
            "short_adv20": short_adv_map,
            "w_spy_cm": w_spy_cm,
            "w_iwm_cm": w_iwm_cm,
            "tiers": all_tiers,
            "funnel": " ".join(f"{k}={v}" for k, v in fun.items()),
            "funnel_dict": dict(fun),
            "ttm_src": {
                k: sum(1 for row in records if row.get("ttm_src") == k)
                for k in ("q4", "ytd", "ann", "miss")
            },
            "cf_ttm_src": {
                k: sum(1 for row in records if row.get("cf_ttm_src") == k)
                for k in ("q4", "ytd", "ann", "miss")
            },
            "cap_counts": (n_l, n_m, n_s),
            "n_eligible": len(records),
            "p1_diag": p1_diag,
            "cap_mix": f"{n_l}/{n_m}/{n_s}",
        }

        # Subscribe ONLY to target + short + currently invested equities (fast cloud execution!)
        invested_eq = {
            kvp.key for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols
        }
        selected = set(combined_w.keys()) | set(short_w.keys()) | invested_eq | self.held_target_symbols | self.held_short_symbols
        return list(selected)

    def on_securities_changed(self, changes) -> None:
        if self.enable_llm:
            for sec in changes.added_securities:
                if sec.symbol not in self.reserved_symbols and sec.symbol not in self.news_symbols:
                    try:
                        self.news_symbols[sec.symbol] = self.add_data(TiingoNews, sec.symbol).symbol
                    except Exception:
                        pass

    def on_data(self, slice: Slice) -> None:
        if not self.is_warming_up:
            self._track_year_return()
        # Update CBOE VIX term structure
        for attr, sym in (("vix_val", self.vix), ("vix9d_val", self.vix9d), ("vix3m_val", self.vix3m)):
            if sym is not None and slice.contains_key(sym) and slice[sym] is not None:
                v = self._num(getattr(slice[sym], "close", None))
                if not np.isfinite(v):
                    v = self._num(getattr(slice[sym], "value", None))
                if np.isfinite(v) and v > 0.0:
                    setattr(self, attr, v)

        # Update SPY & IWM closes and returns
        r_spy = np.nan
        r_iwm = np.nan
        bar_date = self.time.date()

        # Drop any delisted equity cleanly from shadow, short-sleeve, and tranche state
        delistings = getattr(slice, "delistings", None)
        if delistings:
            for dsym in list(delistings.keys()):
                self.shadow_w.pop(dsym, None)
                self.shadow_short_w.pop(dsym, None)
                self.base_targets.pop(dsym, None)
                self.base_short_targets.pop(dsym, None)
                self.held_target_symbols.discard(dsym)
                self.held_short_symbols.discard(dsym)
                self.short_entry_px.pop(dsym, None)
                for tw in self.tranche_w.values():
                    tw.pop(dsym, None)
                for th in self.tranche_held.values():
                    th.discard(dsym)

        if slice.bars.contains_key(self.spy):
            spy_bar = slice.bars[self.spy]
            spy_c = float(spy_bar.close)
            spy_t = getattr(spy_bar, "time", None)
            spy_ord = spy_t.date().toordinal() if (spy_t is not None and hasattr(spy_t, "date")) else bar_date.toordinal()
            if np.isfinite(spy_c) and spy_c > 0.0:
                if len(self.spy_closes) >= 1 and self.spy_closes[-1] > 0.0:
                    r_spy = spy_c / self.spy_closes[-1] - 1.0
                    lret = math.log(spy_c / self.spy_closes[-1])
                    self.spy_log_rets.append(lret)
                    self.spy_lret_by_ord[spy_ord] = lret
                    if self.uses_garch:
                        self._update_garch_spy(lret)
                self.spy_closes.append(spy_c)

        if slice.bars.contains_key(self.iwm):
            iwm_c = float(slice.bars[self.iwm].close)
            if np.isfinite(iwm_c) and iwm_c > 0.0:
                if len(self.iwm_closes) >= 1 and self.iwm_closes[-1] > 0.0:
                    r_iwm = iwm_c / self.iwm_closes[-1] - 1.0
                self.iwm_closes.append(iwm_c)

        if self.gld is not None and slice.bars.contains_key(self.gld):
            gld_c = float(slice.bars[self.gld].close)
            if np.isfinite(gld_c) and gld_c > 0.0:
                if len(self.gld_closes) >= 1 and self.gld_closes[-1] > 0.0:
                    self.gld_log_rets.append(math.log(gld_c / self.gld_closes[-1]))
                self.gld_closes.append(gld_c)

        if self.is_warming_up:
            return

        # Record strictly SPY-trading-day equity curve for accurate 252-day Sharpe diagnostics
        if slice.bars.contains_key(self.spy) and self._last_eq_date != bar_date:
            self._last_eq_date = bar_date
            self._daily_eq.append((self.time, float(self.portfolio.total_portfolio_value)))

        # Update shadow unscaled long portfolio & Layer 2/3 causal signals on completed session bars
        if self.shadow_w and self.last_bar_date != bar_date and slice.bars.contains_key(self.spy):
            self.last_bar_date = bar_date
            r_u = self._update_shadow_unscaled_book(slice)
            if np.isfinite(r_u):
                self._update_causal_risk_state(r_u, r_spy, r_iwm)

    def on_market_open(self) -> None:
        if self.is_warming_up:
            return
        if len(self.spy_closes) < 200:
            return

        if self.uses_dual_regime:
            self._refresh_macro_dual_stress()

        # Case 1: Monthly Rebalance Open
        if self.pending_rebalance is not None:
            reb = self.pending_rebalance
            self.pending_rebalance = None

            self.base_targets = reb["base_w"]
            self.base_adv20 = reb["adv20"]
            self.w_spy_cm = reb["w_spy_cm"]
            self.w_iwm_cm = reb["w_iwm_cm"]
            self.last_rebalance_month = reb["month_key"]
            rebal_key = reb.get("rebal_key", (*reb["month_key"], 0))
            self.last_rebalance_key = rebal_key
            t_idx = reb.get("tranche_idx", 0)
            if "tranche_new_w" in reb:
                self.tranche_w[t_idx] = dict(reb["tranche_new_w"])
                self.tranche_held[t_idx] = set(reb["tranche_new_w"].keys())
                self.tranche_adv20[t_idx] = dict(reb.get("tranche_new_adv", {}))
                self.tranche_tiers[t_idx] = dict(reb.get("tranche_new_tiers", {}))
            self.tier_by_symbol = reb["tiers"]
            self.held_target_symbols = set(self.base_targets.keys())
            self.base_short_targets = dict(reb.get("short_w", {}))
            self.base_short_adv20 = dict(reb.get("short_adv20", {}))
            self.held_short_symbols = set(self.base_short_targets.keys())
            self.stopped_shorts = set()
            self.short_entry_px = {}
            for s in self.base_short_targets:
                if self.securities.contains_key(s) and float(self.securities[s].price) > 0.0:
                    self.short_entry_px[s] = float(self.securities[s].price)
                else:
                    pbuf = self.px_hist.get(s)
                    if pbuf and pbuf[-1][1] > 0.0:
                        self.short_entry_px[s] = float(pbuf[-1][1])

            g_target, hedges_for = self._compute_target_scale_and_hedges(self.w_spy_cm, self.w_iwm_cm)
            if self.scale_mode == "monthly_brake" or self.held_scale is None or abs(g_target - self.held_scale) >= self.scale_deadband - 1e-12:
                self.held_scale = g_target
            h_spy, h_iwm = hedges_for(self.held_scale)

            # Reset shadow unscaled L/S book to base_targets / base_short_targets & seed prior closes
            self.shadow_prev_w = self.shadow_w
            self.shadow_prev_short_w = self.shadow_short_w
            self.shadow_w = dict(self.base_targets)
            self.shadow_short_w = {s: w * self.short_sleeve_frac for s, w in self.base_short_targets.items() if w > 0.0}
            self.shadow_rebalanced_today = True
            for s in set(self.base_targets) | set(self.shadow_short_w):
                if (s in self.shadow_prev_w or s in self.shadow_prev_short_w) and s in self.shadow_prev_px:
                    continue
                pbuf = self.px_hist.get(s)
                if pbuf and pbuf[-1][1] > 0.0:
                    self.shadow_prev_px[s] = float(pbuf[-1][1])
                elif self.securities.contains_key(s) and self.securities[s].price > 0.0:
                    self.shadow_prev_px[s] = float(self.securities[s].price)

            target_longs = {s: w * self.held_scale for s, w in self.base_targets.items() if w * self.held_scale > 0.0}
            target_shorts = {
                s: w * self.held_scale * self.short_sleeve_frac
                for s, w in self.base_short_targets.items()
                if w * self.held_scale * self.short_sleeve_frac > 0.0
            }
            raw_spy_ov = self._compute_spy_overlay_target()
            raw_gld_ov = self._compute_gld_overlay_target()
            self._execute_portfolio(
                target_longs, h_spy, h_iwm, force_hedge=True, is_rebalance=True,
                target_shorts=target_shorts, spy_overlay_w=raw_spy_ov, gld_overlay_w=raw_gld_ov,
            )

            self.rebalance_count += 1
            tot_l_w = sum(target_longs.values())
            tot_sh_w = sum(target_shorts.values())
            net_spy_w, gld_w = self._compute_overlay_targets(tot_l_w, tot_sh_w, h_spy, h_iwm, raw_spy_ov, raw_gld_ov)
            bil_tgt = self._compute_safe_bil_weight(
                tot_l_w + max(0.0, net_spy_w) + max(0.0, gld_w), tot_sh_w + max(0.0, -net_spy_w) + max(0.0, h_iwm)
            )
            self._diag_stats.append((reb["n_eligible"], self.held_scale, h_iwm, bil_tgt, self.sigma_alpha_iwm, self.beta_iwm, tot_sh_w, net_spy_w, gld_w))
            for k, v in reb.get("funnel_dict", {}).items():
                self._funnel_sum[k] = self._funnel_sum.get(k, 0) + v
            for k, v in reb.get("ttm_src", {}).items():
                self._ttm_src_sum[k] = self._ttm_src_sum.get(k, 0) + v
            for k, v in reb.get("cf_ttm_src", {}).items():
                self._cf_ttm_src_sum[k] = self._cf_ttm_src_sum.get(k, 0) + v
            for i, c in enumerate(reb.get("cap_counts", (0, 0, 0))):
                self._cap_mix_sum[i] += c
            self._publish_diag_stats()
            if self.time.year not in self._p1_years:
                # Factor coverage at the year's first rebalance (runtime stats are cut at 200 characters)
                self._p1_years.add(self.time.year)
                try:
                    self.set_runtime_statistic(
                        f"P1 {self.time.year}",
                        f"elig={reb['n_eligible']} {reb['p1_diag']} LMS={reb['cap_mix']}"[:200],
                    )
                except Exception as e:
                    self.debug(f"p1 stat error: {e}")
            if self.publish_books:
                try:
                    yr = self.time.year
                    names = " ".join(s.value for s, _ in sorted(self.base_targets.items(), key=lambda kv: -kv[1]))
                    self._books.setdefault(yr, []).append(f"{self.time.month:02d}:{names}")
                    self.set_runtime_statistic(f"Book {yr}", " | ".join(self._books[yr]))
                except Exception as e:
                    self.debug(f"book stat error: {e}")
            if self.rebalance_count <= 2 or (self.time.month == 1 and rebal_key[2] == 0):
                ts = reb.get("ttm_src", {})
                ts_str = f"{ts.get('q4',0)}/{ts.get('ytd',0)}/{ts.get('ann',0)}/{ts.get('miss',0)}"
                cts = reb.get("cf_ttm_src", {})
                cts_str = f"{cts.get('q4',0)}/{cts.get('ytd',0)}/{cts.get('ann',0)}/{cts.get('miss',0)}"
                self.debug(
                    f"Rebalance #{self.rebalance_count} {self.time.date()} | elig={reb['n_eligible']} "
                    f"{reb['p1_diag']} ttm={ts_str} cf_ttm={cts_str} L/M/S={reb['cap_mix']} g={self.held_scale:.2f} "
                    f"shS={tot_sh_w:.2f} netSPY={net_spy_w:+.2f} GLD={gld_w:.2f} hIWM={h_iwm:.2f} BIL={bil_tgt:.2f} beta={self.beta_iwm:.2f} sigA={self.sigma_alpha_iwm:.3f}"
                )
                self.debug(f"Universe funnel {self.time.date()} | {reb['funnel']}")
            self._plot_diagnostics(net_spy_w, gld_w, h_iwm)
            return

        # Case 2: Intra-Month Short Stop-Loss, Scale, Hedge, or SPY/GLD Overlay Deadband Check
        if not self.base_targets or self.held_scale is None:
            return

        stopped_any = self._check_short_stop_losses()

        g_target, hedges_for = self._compute_target_scale_and_hedges(self.w_spy_cm, self.w_iwm_cm)
        scale_trade = abs(g_target - self.held_scale) >= self.scale_deadband - 1e-12
        new_scale = g_target if scale_trade else self.held_scale
        h_spy, h_iwm = hedges_for(new_scale)

        eq = max(float(self.portfolio.total_portfolio_value), 1.0)
        cur_long_w = sum(
            max(0.0, float(kvp.value.holdings_value)) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols
        )
        cur_sh_stock_w = sum(
            max(0.0, -float(kvp.value.holdings_value)) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols
        )
        raw_spy_ov = self._compute_spy_overlay_target()
        raw_gld_ov = self._compute_gld_overlay_target()
        net_spy_w, gld_w = self._compute_overlay_targets(cur_long_w, cur_sh_stock_w, h_spy, h_iwm, raw_spy_ov, raw_gld_ov)
        cur_spy_w = float(self.portfolio[self.spy].holdings_value) / eq if self.portfolio.contains_key(self.spy) else 0.0
        cur_gld_w = (
            float(self.portfolio[self.gld].holdings_value) / eq
            if (self.gld is not None and self.portfolio.contains_key(self.gld))
            else 0.0
        )
        cur_h_iwm = max(0.0, -float(self.portfolio[self.iwm].holdings_value) / eq) if self.portfolio.contains_key(self.iwm) else 0.0
        spy_db = self.spy_overlay_deadband if self.spy_overlay_vol > 0.0 else self.hedge_deadband
        spy_trade = (
            abs(net_spy_w - cur_spy_w) >= spy_db - 1e-12
            or (abs(net_spy_w) <= 1e-6 and abs(cur_spy_w) > 0.01)
        )
        gld_trade = (self.gld is not None) and (
            abs(gld_w - cur_gld_w) >= self.gld_overlay_deadband - 1e-12
            or (gld_w <= 1e-6 and abs(cur_gld_w) > 0.01)
        )
        iwm_trade = abs(h_iwm - cur_h_iwm) >= self.hedge_deadband - 1e-12

        if scale_trade:
            self.held_scale = new_scale
            self.scale_trade_count += 1
            target_longs = self._build_rescaled_long_targets(new_scale, eq)
            target_shorts = self._build_rescaled_short_targets(new_scale, eq)
            self._execute_portfolio(
                target_longs, h_spy, h_iwm, force_hedge=True, is_rebalance=False,
                target_shorts=target_shorts, spy_overlay_w=raw_spy_ov, gld_overlay_w=raw_gld_ov,
            )
        elif spy_trade or gld_trade or iwm_trade or stopped_any:
            if spy_trade:
                self.spy_overlay_trade_count += 1
            if gld_trade:
                self.gld_overlay_trade_count += 1
            if iwm_trade:
                self.hedge_trade_count += 1
            self._execute_hedge_and_sweep(
                h_spy, h_iwm, force_hedge=False, spy_overlay_w=raw_spy_ov,
                force_spy=spy_trade, force_iwm=iwm_trade, gld_overlay_w=raw_gld_ov, force_gld=gld_trade,
            )
        elif self.cash_etf is not None and self.portfolio.contains_key(self.cash_etf):
            # Guard intra-month margin drift: trim BIL if total gross exceeds safe cap
            cur_bil = max(0.0, float(self.portfolio[self.cash_etf].holdings_value) / eq)
            if cur_bil > 0.001:
                tot_long_w = cur_long_w + max(0.0, cur_spy_w) + max(0.0, cur_gld_w)
                tot_short_w = cur_sh_stock_w + max(0.0, -cur_spy_w) + cur_h_iwm
                if (tot_long_w + tot_short_w + cur_bil) > self.max_total_gross_with_sweep + 0.05:
                    safe_bil = self._compute_safe_bil_weight(tot_long_w, tot_short_w)
                    if safe_bil <= 1e-6:
                        self._order_to_weight(self.cash_etf, 0.0)
                    elif safe_bil < cur_bil - 0.02:
                        self._order_to_weight(self.cash_etf, safe_bil)

        self._plot_diagnostics(net_spy_w, gld_w, h_iwm)

    def _track_year_return(self) -> None:
        yr = self.time.year
        eq = float(self.portfolio.total_portfolio_value)
        if self._year_start_yr is None:
            self._year_start_yr, self._year_start_eq = yr, eq
        elif yr != self._year_start_yr:
            if self._year_start_eq and self._year_start_eq > 0:
                self._year_rets.append((self._year_start_yr, eq / self._year_start_eq - 1.0))
            self._year_start_yr, self._year_start_eq = yr, eq

    def _publish_diag_stats(self, final: bool = False) -> None:
        """Shows the diagnostics in the backtest's runtime statistics bar, so no log hunting is needed."""
        try:
            n = len(self._diag_stats)
            if n == 0:
                return
            arr = np.array(self._diag_stats, dtype=float)
            fs = self._funnel_sum
            avg = lambda k: f"{fs.get(k, 0) / n:.0f}"
            self.set_runtime_statistic("Avg eligible", f"{arr[:,0].mean():.0f}")
            self.set_runtime_statistic(
                "Funnel avg",
                f"fine {avg('fine')} nonUS {avg('non_us')} notCommon {avg('not_common')} ADR {avg('adr')} "
                f"shell {avg('shell')} CEF {avg('closed_end')} noMcap {avg('no_mcap')} "
                f"shortHist {avg('short_hist')} lowADV {avg('low_adv')} 2ndClass {avg('second_class')}",
            )
            cm = self._cap_mix_sum
            self.set_runtime_statistic("Avg L/M/S held", f"{cm[0]/n:.0f}/{cm[1]/n:.0f}/{cm[2]/n:.0f}")
            ts = self._ttm_src_sum
            if sum(ts.values()) > 0:
                self.set_runtime_statistic(
                    "TTM src q4/ytd/ann/na",
                    f"{ts['q4']/n:.0f}/{ts['ytd']/n:.0f}/{ts['ann']/n:.0f}/{ts['miss']/n:.0f}",
                )
            cts = self._cf_ttm_src_sum
            if sum(cts.values()) > 0:
                self.set_runtime_statistic(
                    "CF TTM q4/ytd/ann/na",
                    f"{cts['q4']/n:.0f}/{cts['ytd']/n:.0f}/{cts['ann']/n:.0f}/{cts['miss']/n:.0f}",
                )
            self.set_runtime_statistic("Avg gross g", f"{arr[:,1].mean():.2f}")
            self.set_runtime_statistic("Avg BIL", f"{arr[:,3].mean():.2f}")
            avg_sh = float(arr[:,6].mean()) if arr.shape[1] >= 7 else 0.0
            avg_spy = float(arr[:,7].mean()) if arr.shape[1] >= 8 else 0.0
            avg_gld = float(arr[:,8].mean()) if arr.shape[1] >= 9 else 0.0
            self.set_runtime_statistic(
                "Avg SPY/GLD/IWM", f"spy={avg_spy:+.2f} gld={avg_gld:.2f} iwm={arr[:,2].mean():.2f} sh={avg_sh:.2f} stops={self.short_stop_count}"
            )
            if self._year_rets:
                self.set_runtime_statistic("Year returns", " ".join(f"{y % 100:02d}:{r*100:+.1f}" for y, r in self._year_rets))
        except Exception as e:
            if final:
                self.debug(f"diag stats error: {e}")

    def _compute_252d_sharpe_diag(self):
        """Compute true SPY-trading-day 252d Sharpe & LEAN risk-free rate to diagnose reporting differences."""
        if len(self._daily_eq) < 20:
            return None
        dts = [dt for dt, _ in self._daily_eq]
        eqs = np.array([eq for _, eq in self._daily_eq], dtype=float)
        if eqs[0] <= 0.0:
            return None
        r = eqs[1:] / np.maximum(eqs[:-1], 1e-9) - 1.0
        n = len(r)
        sd = float(np.std(r, ddof=1))
        ann_vol = sd * math.sqrt(252.0)
        mean_ann = float(np.mean(r)) * 252.0
        cagr = float((eqs[-1] / eqs[0]) ** (252.0 / n) - 1.0)
        raw_sh = (float(np.mean(r)) / sd * math.sqrt(252.0)) if sd > 0.0 else 0.0
        avg_rf = np.nan
        try:
            rf_model = getattr(self, "risk_free_interest_rate_model", None)
            if rf_model is not None:
                rf_vals = [float(rf_model.get_interest_rate(dt)) for dt in dts]
                if rf_vals:
                    avg_rf = float(np.mean(rf_vals))
        except Exception as e:
            self.debug(f"rf diag error: {e}")
        ex_sh = ((mean_ann - avg_rf) / ann_vol) if (np.isfinite(avg_rf) and ann_vol > 0.0) else np.nan
        cagr_ex_sh = ((cagr - avg_rf) / ann_vol) if (np.isfinite(avg_rf) and ann_vol > 0.0) else np.nan
        return {
            "n": n, "cagr": cagr, "mean_ann": mean_ann, "ann_vol": ann_vol,
            "raw_sh": raw_sh, "ex_sh": ex_sh, "cagr_ex_sh": cagr_ex_sh, "avg_rf": avg_rf,
        }

    def on_end_of_algorithm(self) -> None:
        if self._year_start_eq and self._year_start_eq > 0:
            self._year_rets.append((self._year_start_yr, float(self.portfolio.total_portfolio_value) / self._year_start_eq - 1.0))
        self._publish_diag_stats(final=True)
        sd = self._compute_252d_sharpe_diag()
        if sd is not None:
            if np.isfinite(sd["avg_rf"]):
                stat_str = (
                    f"raw={sd['raw_sh']:.2f} ex={sd['ex_sh']:.2f} cagrEx={sd['cagr_ex_sh']:.2f} "
                    f"rf={sd['avg_rf']*100:.2f}% vol={sd['ann_vol']*100:.1f}% n={sd['n']}"
                )
            else:
                stat_str = f"raw={sd['raw_sh']:.2f} rf=na vol={sd['ann_vol']*100:.1f}% n={sd['n']}"
            try:
                self.set_runtime_statistic("252d Sharpe", stat_str[:200])
            except Exception as e:
                self.debug(f"252d stat error: {e}")
            self.debug(
                f"252d Sharpe Diag | CAGR={sd['cagr']*100:.2f}% meanAnn={sd['mean_ann']*100:.2f}% | {stat_str}"
            )
        if self._funnel_sum:
            n = max(len(self._diag_stats), 1)
            self.debug("Funnel average per rebalance | " + " ".join(f"{k}={v / n:.0f}" for k, v in self._funnel_sum.items()))
        if self._year_rets:
            self.debug("Year returns | " + " ".join(f"{y}:{r*100:+.1f}%" for y, r in self._year_rets))
        if self._diag_stats:
            arr = np.array(self._diag_stats, dtype=float)
            n_r = max(len(self._diag_stats), 1)
            ts = self._ttm_src_sum
            ts_str = f"{ts['q4']/n_r:.0f}/{ts['ytd']/n_r:.0f}/{ts['ann']/n_r:.0f}/{ts['miss']/n_r:.0f}"
            cts = self._cf_ttm_src_sum
            cts_str = f"{cts['q4']/n_r:.0f}/{cts['ytd']/n_r:.0f}/{cts['ann']/n_r:.0f}/{cts['miss']/n_r:.0f}"
            avg_sh = float(arr[:,6].mean()) if arr.shape[1] >= 7 else 0.0
            avg_spy = float(arr[:,7].mean()) if arr.shape[1] >= 8 else 0.0
            avg_gld = float(arr[:,8].mean()) if arr.shape[1] >= 9 else 0.0
            self.debug(
                f"V3 Summary ({self.book_mode} | {self.margin_mode} | scale={self.scale_mode} st={self.cfg['sigma_target']:.2f} "
                f"defB={self.defensive_blend:.2f} tr={self.rebalance_tranches} tight={self.tight_caps} rev5={self.rev5_cap:.2f} "
                f"mom6={self.mom6_weight:.2f} fm={self.fund_mom_weight:.2f} shF={self.short_sleeve_frac:.2f} "
                f"aCut={self.alpha_trend_cut:.2f} spyOv={self.spy_overlay_vol:.2f} gldOv={self.gld_overlay_vol:.2f} | sweep={self.cash_sweep_ticker}): "
                f"rebs={self.rebalance_count} scale_days={self.scale_trade_count} hedge_days={self.hedge_trade_count} "
                f"spy_days={self.spy_overlay_trade_count} gld_days={self.gld_overlay_trade_count} sh_stops={self.short_stop_count} | "
                f"avg_elig={arr[:,0].mean():.0f} avg_g={arr[:,1].mean():.2f} avg_shS={avg_sh:.2f} "
                f"avg_netSPY={avg_spy:+.2f} avg_GLD={avg_gld:.2f} avg_hIWM={arr[:,2].mean():.2f} "
                f"avg_BIL={arr[:,3].mean():.2f} avg_sigA={arr[:,4].mean():.3f} avg_beta={arr[:,5].mean():.2f} "
                f"avg_ttm(q4/ytd/ann/na)={ts_str} avg_cf_ttm={cts_str}"
            )

    def _plot_diagnostics(self, net_spy_w: float, gld_w: float, h_iwm: float) -> None:
        iso = self.time.isocalendar()
        wk = (iso[0], iso[1])
        if self._last_plot_week == wk:
            return
        self._last_plot_week = wk
        eq = max(float(self.portfolio.total_portfolio_value), 1.0)
        long_w = sum(
            max(0.0, float(kvp.value.holdings_value)) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols
        )
        short_stock_w = sum(
            max(0.0, -float(kvp.value.holdings_value)) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols
        )
        bil_w = (
            max(0.0, float(self.portfolio[self.cash_etf].holdings_value)) / eq
            if (self.cash_etf is not None and self.portfolio.contains_key(self.cash_etf))
            else 0.0
        )
        self.plot("Trident Exposure", "LongGross", round(long_w, 4))
        self.plot("Trident Exposure", "ShortStock", round(short_stock_w, 4))
        self.plot("Trident Exposure", "NetSPY", round(net_spy_w, 4))
        self.plot("Trident Exposure", "NetGLD", round(gld_w, 4))
        self.plot("Trident Exposure", "HedgeIWM", round(h_iwm, 4))
        self.plot("Trident Exposure", "CashSweep", round(bil_w, 4))
        self.plot("Trident Risk", "S_dual", round(self.s_dual, 4))
        self.plot("Trident Risk", "S_alpha", round(self.s_alpha_iwm, 4))
        self.plot("Trident Risk", "SigmaAlpha", round(self.sigma_alpha_iwm if "iwm" in self.cfg["risk_mode"] else self.sigma_alpha_cm, 4))
        self.plot("Trident Risk", "BetaIWM", round(self.beta_iwm, 4))


    # ------------------------------------------------------------------
    # Pure Extraction Helpers (delegated to fundamentals.py)
    # ------------------------------------------------------------------
    _num = staticmethod(num)
    _int_code = staticmethod(int_code)
    _pos = staticmethod(pos)
    _stmt = staticmethod(stmt)
    _stmt_period = staticmethod(stmt_period)
    _date_ord = staticmethod(date_ord)

    # ------------------------------------------------------------------
    # Composed Engine Delegators (single CLR inheritance for pythonnet)
    # ------------------------------------------------------------------
    def _init_classification_codes(self, *args, **kwargs):
        return self._get_fund_engine().init_classification_codes(*args, **kwargs)

    def _compute_breadth200(self, *args, **kwargs):
        return self._get_fund_engine().compute_breadth200(*args, **kwargs)

    def _fmp_load_year(self, *args, **kwargs):
        return self._get_fund_engine().fmp_load_year(*args, **kwargs)

    def _fmp_snapshot(self, *args, **kwargs):
        return self._get_fund_engine().fmp_snapshot(*args, **kwargs)

    def _fmp_wrap(self, *args, **kwargs):
        return self._get_fund_engine().fmp_wrap(*args, **kwargs)

    def _record_statement_history(self, *args, **kwargs):
        return self._get_fund_engine().record_statement_history(*args, **kwargs)

    def _market_cap(self, *args, **kwargs):
        return self._get_fund_engine().market_cap(*args, **kwargs)

    def _exclusion_reason(self, *args, **kwargs):
        return self._get_fund_engine().exclusion_reason(*args, **kwargs)

    def _extract_period_flows(self, *args, **kwargs):
        return self._get_fund_engine().extract_period_flows(*args, **kwargs)

    def _merge_flow_bucket(self, *args, **kwargs):
        return self._get_fund_engine().merge_flow_bucket(*args, **kwargs)

    @staticmethod
    def _has_finite_flow(d: dict) -> bool:
        return FundamentalEngine.has_finite_flow(d)

    def _update_and_get_ttm_morningstar(self, *args, **kwargs):
        return self._get_fund_engine().update_and_get_ttm_morningstar(*args, **kwargs)

    def _extract_fundamental_row(self, *args, **kwargs):
        return self._get_fund_engine().extract_fundamental_row(*args, **kwargs)

    def _compute_ttm_rev_growth(self, *args, **kwargs):
        return self._get_fund_engine().compute_ttm_rev_growth(*args, **kwargs)

    def _split_adjusted_shares(self, *args, **kwargs):
        return self._get_fund_engine().split_adjusted_shares(*args, **kwargs)

    def _update_and_get_dilution_by_source(self, *args, **kwargs):
        return self._get_fund_engine().update_and_get_dilution_by_source(*args, **kwargs)

    def _update_quarter_history(self, *args, **kwargs):
        return self._get_fund_engine().update_quarter_history(*args, **kwargs)

    def _bootstrap_price_history(self, *args, **kwargs):
        return self._get_fund_engine().bootstrap_price_history(*args, **kwargs)

    @staticmethod
    def _compute_ivol_126(ords: list, lr: np.ndarray, spy_lret_map: dict, spy_log_rets: list) -> float:
        return FundamentalEngine.compute_ivol_126(ords, lr, spy_lret_map, spy_log_rets)


    def _blend_tranches(self, *args, **kwargs):
        return self._get_score_engine().blend_tranches(*args, **kwargs)

    def _score_and_construct_targets(self, *args, **kwargs):
        return self._get_score_engine().score_and_construct_targets(*args, **kwargs)

    def _select_short_targets(self, *args, **kwargs):
        return self._get_score_engine().select_short_targets(*args, **kwargs)

    def _apply_gemini_veto_sentiment(self, *args, **kwargs):
        return self._get_score_engine().apply_gemini_veto_sentiment(*args, **kwargs)

    def _call_gemini_flash_lite(self, *args, **kwargs):
        return self._get_score_engine().call_gemini_flash_lite(*args, **kwargs)

    def _winsorize(self, *args, **kwargs):
        return self._get_score_engine().winsorize(*args, **kwargs)

    @staticmethod
    def _plain_z(s):
        return ScoringEngine.plain_z(s)

    @staticmethod
    def _zscore_clean(x):
        return ScoringEngine.zscore_clean(x)

    def _zscore_winsor(self, *args, **kwargs):
        return self._get_score_engine().zscore_winsor(*args, **kwargs)

    def _blended_z(self, *args, **kwargs):
        return self._get_score_engine().blended_z(*args, **kwargs)

    def _cap_weights(self, *args, **kwargs):
        return self._get_score_engine().cap_weights(*args, **kwargs)


    def _update_garch_spy(self, *args, **kwargs):
        return self._get_risk_engine().update_garch_spy(*args, **kwargs)

    @staticmethod
    def _fit_gjr_garch(x: np.ndarray):
        return RiskOverlayEngine.fit_gjr_garch(x)

    def _update_shadow_unscaled_book(self, *args, **kwargs):
        return self._get_risk_engine().update_shadow_unscaled_book(*args, **kwargs)

    def _shadow_rebalance_day(self, *args, **kwargs):
        return self._get_risk_engine().shadow_rebalance_day(*args, **kwargs)

    def _update_causal_risk_state(self, *args, **kwargs):
        return self._get_risk_engine().update_causal_risk_state(*args, **kwargs)

    def _refresh_macro_dual_stress(self, *args, **kwargs):
        return self._get_risk_engine().refresh_macro_dual_stress(*args, **kwargs)

    def _compute_target_scale_and_hedges(self, *args, **kwargs):
        return self._get_risk_engine().compute_target_scale_and_hedges(*args, **kwargs)

    @staticmethod
    def _compute_dual_trend_overlay_target(closes, log_rets, vol_win: int, vol_tgt: float, max_w: float, ma50_mult: float, bear_mult: float) -> float:
        return RiskOverlayEngine.compute_dual_trend_overlay_target(closes, log_rets, vol_win, vol_tgt, max_w, ma50_mult, bear_mult)

    def _compute_spy_overlay_target(self, *args, **kwargs):
        return self._get_risk_engine().compute_spy_overlay_target(*args, **kwargs)

    def _compute_gld_overlay_target(self, *args, **kwargs):
        return self._get_risk_engine().compute_gld_overlay_target(*args, **kwargs)

    def _compute_overlay_targets(self, *args, **kwargs):
        return self._get_risk_engine().compute_overlay_targets(*args, **kwargs)

    def _compute_net_spy_target(self, *args, **kwargs):
        return self._get_risk_engine().compute_net_spy_target(*args, **kwargs)


    def _check_short_stop_losses(self, *args, **kwargs):
        return self._get_exec_engine().check_short_stop_losses(*args, **kwargs)

    def _build_rescaled_short_targets(self, *args, **kwargs):
        return self._get_exec_engine().build_rescaled_short_targets(*args, **kwargs)

    def _build_rescaled_long_targets(self, *args, **kwargs):
        return self._get_exec_engine().build_rescaled_long_targets(*args, **kwargs)

    def _can_trade(self, *args, **kwargs):
        return self._get_exec_engine().can_trade(*args, **kwargs)

    def _order_to_weight(self, *args, **kwargs):
        return self._get_exec_engine().order_to_weight(*args, **kwargs)

    def _execute_portfolio(self, *args, **kwargs):
        return self._get_exec_engine().execute_portfolio(*args, **kwargs)

    def _execute_hedge_and_sweep(self, *args, **kwargs):
        return self._get_exec_engine().execute_hedge_and_sweep(*args, **kwargs)

    def _apply_signed_leg(self, *args, **kwargs):
        return self._get_exec_engine().apply_signed_leg(*args, **kwargs)

    def _apply_hedge_leg(self, *args, **kwargs):
        return self._get_exec_engine().apply_hedge_leg(*args, **kwargs)

    def _compute_safe_bil_weight(self, *args, **kwargs):
        return self._get_exec_engine().compute_safe_bil_weight(*args, **kwargs)

    def _adv_clipped_weight(self, *args, **kwargs):
        return self._get_exec_engine().adv_clipped_weight(*args, **kwargs)

