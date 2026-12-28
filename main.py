# region imports
from AlgorithmImports import *
from collections import deque
import gzip
import io
import json
import math
import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
# endregion


class ResearchCostSlippage:
    """Half the local research round-trip cost per side (config.COST_BPS_RT "realistic"), applied as slippage."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def get_slippage_approximation(self, asset, order) -> float:
        return float(asset.price) * self.algo._cost_rt_bps(asset.symbol) / 2.0 / 1e4


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _per(v, q=None):
    return _NS(twelve_months=v, three_months=v if q is None else q, value=v, one_year=v)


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

    # --- Universe & Liquidity Rules (data/universe_builder.py) ---
    PRICE_FLOOR = 3.0
    ADV_FLOOR_SMALL = 2_000_000.0
    ADV_FLOOR_MIDLARGE = 10_000_000.0
    COARSE_DV_PREFILTER = 1_000_000.0
    MIN_HISTORY_BARS = 252
    BOOTSTRAP_BARS = 505                # full 504-session window for dd_504, as in the local price panel
    BOOTSTRAP_CHUNK = 300
    LARGE_CAP_MIN = 10e9
    SMALL_CAP_MAX = 2e9
    FUND_STALE_FILE_DAYS = 420
    FUND_STALE_QUARTER_DAYS = 220       # aligned with local V3 200d period_end cutoff + monthly sync cushion
    FLOW_KEYS = ("rev", "ebit", "ebitda", "gp", "ni", "int_exp", "ocf", "fcf")
    WARMUP_SESSIONS = 800               # ~3y of price + statement history before the first trade
    OPEN_ORDER_LEAD_MIN = 20            # orders go out pre-open as market-on-open, filling at the official open

    # Local "realistic" all-in round-trip costs in bps (config.COST_BPS_RT, HedgeParams)
    COST_RT_BPS = {"large": 20.0, "mid": 35.0, "small": 60.0}
    COST_RT_BPS_SPY = 5.0
    COST_RT_BPS_IWM = 8.0
    COST_RT_BPS_GLD = 6.0

    # --- Portfolio Caps & Execution (config.py & portfolio_engine.py) ---
    CAP_LM = 0.05
    CAP_SMALL = 0.03
    CAP_SECTOR = 0.25
    CAP_LM_TIGHT = 0.04
    CAP_SMALL_TIGHT = 0.025
    CAP_SECTOR_TIGHT = 0.20
    ADV_PARTICIPATION_CAP = 0.05
    EQUITY_TRADE_MIN_DW = 0.0002       # $200 on $1M so 0.04 scale trades (~0.0008/stock across 50 names) execute
    EQUITY_TRADE_MIN_DW_MONTHLY = 0.0010  # skip dust trades on carried tranche in monthly_brake mode
    REV5_ENTRY_CAP_DEFAULT = 0.15
    HEDGE_DEADBAND = 0.04
    HEDGE_DEADBAND_MONTHLY = 0.08
    SPY_OVERLAY_VOL_WIN = 21
    SPY_OVERLAY_DEADBAND = 0.08
    GLD_OVERLAY_VOL_WIN = 21
    GLD_OVERLAY_DEADBAND = 0.08
    SWEEP_DEADBAND = 0.03
    CASH_RESERVE_FRAC = 0.05           # keeps >=5% positive cashbook balance (zero margin debit interest)
    CASH_RESERVE_FRAC_PM = 0.015       # tighter cash reserve under 4x portfolio margin to reduce cash drag
    MAX_BIL_WEIGHT_PM = 1.15           # allow BIL to sweep short-sale collateral up to 1.15x in portfolio margin

    # --- Liquid Single-Stock Short Sleeve (Anti-Squeeze Guardrails) ---
    SHORT_MCAP_MIN = 2e9               # mid/large-cap only
    SHORT_ADV_MIN = 15_000_000.0
    SHORT_PRICE_FLOOR = 5.0
    SHORT_MAX_VOL = 0.85               # exclude meme / squeeze volatility outliers
    SHORT_TOP_N = 40
    SHORT_BUF_RANK = 120
    SHORT_CAP_NAME = 0.03              # 1.5% of equity at short_sleeve_frac=0.50
    SHORT_CAP_SECTOR = 0.25            # 12.5% of equity at short_sleeve_frac=0.50
    SHORT_STOP_LOSS_DEFAULT = 0.25     # intra-month +25% rally stop-loss per short

    # --- Phase 1 v3 Parameters (features/phase1_fundamentals.py) ---
    WINSOR_Q = 0.01
    SECTOR_WEIGHT = 0.50
    MIN_VALUE_METRICS = 3
    MIN_QUALITY_METRICS_V3 = 3
    NEG_EQUITY_ROE_Z = -1.0
    SC_QUALITY_MIN = 0.0
    SC_INT_COV_MIN = 1.5
    SC_NETDEBT_EBITDA_MAX = 4.0
    SC_DILUTION_MAX = 0.20
    SC_DD_MIN = -0.80
    SC_SOFT_STEP = 0.25
    SC_SOFT_CAP = 0.75
    PEAK_OWN_PCT = 0.80
    PEAK_PEN_W = 0.25
    OPLEV_PEN_W = 0.20

    # --- Layer 1 Static Factor Weights (V3: rotation=False -> TILTS_V2["bull"]) ---
    W_VQ = 0.45
    W_MOM = 0.40
    W_LOWVOL = 0.15

    # --- Layer 2 Dual-Regime Weights (features/phase2_dual_regime.py) ---
    W_MACRO = 0.65
    W_PORT = 0.35
    MACRO_EMA_SPAN = 3
    PORT_EMA_SPAN = 5
    BREADTH_MIN_NAMES = 50
    BREADTH_THRESHOLD = 0.45

    # --- Layer 3 Causal Risk Parameters (features/phase2_vol_scaling.py) ---
    EWMA_LAM = 0.94
    EWMA_INIT_VOL = 0.15
    BETA_WIN = 63
    BETA_MIN_OBS = 40
    BETA_CLIP_LO = 0.30
    BETA_CLIP_HI = 1.35
    GARCH_REFIT_EVERY = 21
    GARCH_MIN_TRAIN = 504
    GARCH_MULT = 1.05
    H_FLOOR = 0.65
    REGIME_CUT = 0.65
    SCALE_DEADBAND = 0.04
    SCALE_BRAKE_DEADBAND = 0.18
    CPPI_DD_HI = -0.045
    CPPI_DD_LO = -0.095
    CPPI_FLOOR = 0.25

    # --- Phase 3 Optional Gemini Parameters ---
    GEMINI_MODEL = "gemini-3.5-flash-lite"
    LLM_WEIGHT_V3 = 0.25

    # --- V3 Book Specifications (research/amendment_a3.py) ---
    BOOK_CONFIGS = {
        "V3_0_Alpha_Unscaled": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "unscaled", "hedge_mode": "none",
            "sigma_target": 1.00, "l_min": 1.00, "l_max": 1.00,
        },
        "V3_1_LongOnly_AllCap": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "long_only", "hedge_mode": "none",
            "sigma_target": 0.09, "l_min": 0.00, "l_max": 1.00,
        },
        "V3_1b_LongOnly_MidLarge": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "mid_large",
            "risk_mode": "long_only", "hedge_mode": "none",
            "sigma_target": 0.09, "l_min": 0.00, "l_max": 1.00,
        },
        "V3_2_Primary_IWM_Neutral": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "beta_neutral_iwm", "hedge_mode": "iwm_beta",
            "sigma_target": 0.10, "l_min": 0.25, "l_max": 1.00,
            "defensive_blend": 0.00, "tight_caps": True, "rev5_cap": 0.15, "rebalance_tranches": 1,
            "mom6_weight": 0.00, "fund_mom_weight": 0.00, "short_sleeve_frac": 0.00, "short_stop_loss": 0.25,
            "alpha_trend_cut": 0.50,
            "spy_overlay_vol": 0.12, "spy_overlay_max": 0.85, "spy_overlay_ma50_mult": 1.00, "spy_overlay_bear_mult": 0.00,
            "gld_overlay_vol": 0.10, "gld_overlay_max": 0.65, "gld_overlay_ma50_mult": 1.00, "gld_overlay_bear_mult": 0.00,
        },
        "V3_2b_Def60_IWM_Neutral": {
            "top_n": 60, "buffer_rank": 180, "shortlist": 180, "weighting": "inv_vol",
            "defensive_factors": True, "cap_filter": "all",
            "risk_mode": "beta_neutral_iwm", "hedge_mode": "iwm_beta",
            "sigma_target": 0.08, "l_min": 0.25, "l_max": 1.00,
            "defensive_blend": 1.00, "tight_caps": False, "rev5_cap": 0.0, "rebalance_tranches": 1,
        },
        "V3_3_CapMatched_Neutral": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "beta_neutral_cm", "hedge_mode": "cap_matched",
            "sigma_target": 0.08, "l_min": 0.25, "l_max": 1.00,
        },
        "V3_3b_CapMatched_DynRegime": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "dyn_hedged_cm", "hedge_mode": "cap_matched_dyn",
            "sigma_target": 0.09, "l_min": 0.25, "l_max": 1.00,
        },
        "V3_3c_CapMatched_AlphaCPPI": {
            "top_n": 50, "buffer_rank": 150, "shortlist": 150, "weighting": "sqrt_inv_vol",
            "defensive_factors": False, "cap_filter": "all",
            "risk_mode": "cppi_cm", "hedge_mode": "cap_matched",
            "sigma_target": 0.08, "l_min": 0.00, "l_max": 1.00,
        },
    }

    def initialize(self) -> None:
        self.set_start_date(2017, 1, 3)
        self.set_end_date(2026, 11, 30)
        self.set_cash(1_000_000)

        # Margin account fixes V2's CASH T+2 unsettled lockup and enables SPY/IWM short hedges.
        # Default "portfolio_margin" (4x leverage) mirrors IBKR Portfolio Margin on a $1M hedged book
        # so L+H up to 2.24x + full BIL collateral sweep never trigger Reg-T buying power rejections.
        margin_param = (self.get_parameter("margin_mode") or "portfolio_margin").strip().lower()
        self.margin_mode = "reg_t" if margin_param in ("reg_t", "regt", "2x") else "portfolio_margin"
        self.equity_leverage = 2.0 if self.margin_mode == "reg_t" else 4.0
        self.max_core_gross = 1.72 if self.margin_mode == "reg_t" else 2.60
        self.max_total_gross_with_sweep = 1.65 if self.margin_mode == "reg_t" else 3.20
        self.cash_reserve_frac = self.CASH_RESERVE_FRAC if self.margin_mode == "reg_t" else self.CASH_RESERVE_FRAC_PM
        self.max_bil_weight = (1.0 - self.CASH_RESERVE_FRAC) if self.margin_mode == "reg_t" else self.MAX_BIL_WEIGHT_PM
        self.sweep_deadband = 0.02 if self.margin_mode == "portfolio_margin" else self.SWEEP_DEADBAND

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

        # Seed newly added monthly equities with prior-close prices AND apply IBKR Portfolio Margin leverage
        cost_param = (self.get_parameter("cost_model") or "research").strip().lower()
        self.cost_model = "none" if cost_param == "none" else "research"
        # fundamentals: "morningstar" (QuantConnect's own data) | "fmp" (the original's FMP snapshots, uploaded to
        # the Object Store as trident_fmp_<YYYY>.csv.gz by tools/export_fmp_fundamentals.py). Scoring stays dynamic.
        self.fund_source = "fmp" if (self.get_parameter("fundamentals") or "morningstar").strip().lower() == "fmp" else "morningstar"
        self._fmp_years = {}       # year -> {snapshot_date: {"cik": {...}, "sym": {...}}}
        self._fmp_missing = set()
        self.fmp_url = (self.get_parameter("fmp_url") or "").strip()
        # Diagnostic: publish each month's long book (tickers, largest weight first) as runtime statistics
        self.publish_books = (self.get_parameter("publish_books") or "off").strip().lower() == "on"
        self._books = {}
        self._p1_years = set()
        self.tier_by_symbol = {}    # Symbol -> cap tier at the latest rebalance (drives research costs)
        self.spy = self.iwm = self.gld = self.cash_etf = None

        self._base_security_initializer = BrokerageModelSecurityInitializer(
            self.brokerage_model,
            FuncSecuritySeeder(self.get_last_known_prices),
        )
        self.set_security_initializer(self._custom_security_initializer)

        # --- Parse QuantConnect Project Parameters ---
        raw_mode = (self.get_parameter("book_mode") or "V3_2_Primary_IWM_Neutral").strip()
        if raw_mode not in self.BOOK_CONFIGS:
            self.debug(f"Unknown book_mode '{raw_mode}', defaulting to V3_2_Primary_IWM_Neutral")
            raw_mode = "V3_2_Primary_IWM_Neutral"
        self.book_mode = raw_mode
        self.cfg = dict(self.BOOK_CONFIGS[self.book_mode])

        raw_scale_mode = (self.get_parameter("scale_mode") or "monthly_brake").strip().lower()
        self.scale_mode = "daily" if raw_scale_mode == "daily" else "monthly_brake"
        self.scale_deadband = self.SCALE_DEADBAND if self.scale_mode == "daily" else self.SCALE_BRAKE_DEADBAND
        self.hedge_deadband = self.HEDGE_DEADBAND if self.scale_mode == "daily" else self.HEDGE_DEADBAND_MONTHLY
        self.equity_trade_min_dw = self.EQUITY_TRADE_MIN_DW if self.scale_mode == "daily" else self.EQUITY_TRADE_MIN_DW_MONTHLY

        st_param = (self.get_parameter("sigma_target") or "").strip()
        if st_param:
            try:
                st_val = float(st_param)
                if 0.02 < st_val <= 0.30:
                    self.cfg["sigma_target"] = st_val
                else:
                    self.debug(f"Ignoring out-of-range sigma_target='{st_param}' (expected (0.02, 0.30])")
            except ValueError:
                self.debug(f"Ignoring invalid sigma_target='{st_param}'")

        def_default = float(self.cfg.get("defensive_blend", 1.0 if self.cfg["defensive_factors"] else 0.0))
        def_param = (self.get_parameter("defensive_blend") or "").strip()
        self.defensive_blend = def_default
        if def_param:
            try:
                dv = float(def_param)
                if 0.0 <= dv <= 1.0:
                    self.defensive_blend = dv
                else:
                    self.debug(f"Ignoring out-of-range defensive_blend='{def_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid defensive_blend='{def_param}'")

        tc_default = bool(self.cfg.get("tight_caps", False))
        tc_param = (self.get_parameter("tight_caps") or "").strip().lower()
        if tc_param in ("on", "true", "1", "yes"):
            self.tight_caps = True
        elif tc_param in ("off", "false", "0", "no"):
            self.tight_caps = False
        else:
            self.tight_caps = tc_default
        self.cap_lm = self.CAP_LM_TIGHT if self.tight_caps else self.CAP_LM
        self.cap_small = self.CAP_SMALL_TIGHT if self.tight_caps else self.CAP_SMALL
        self.cap_sector = self.CAP_SECTOR_TIGHT if self.tight_caps else self.CAP_SECTOR

        rev5_default = float(self.cfg.get("rev5_cap", 0.0))
        rev5_param = (self.get_parameter("rev5_cap") or "").strip()
        self.rev5_cap = rev5_default
        if rev5_param:
            try:
                rv = float(rev5_param)
                self.rev5_cap = rv if rv > 0.0 else 0.0
            except ValueError:
                self.debug(f"Ignoring invalid rev5_cap='{rev5_param}'")

        tr_default = int(self.cfg.get("rebalance_tranches", 1))
        tr_param = (self.get_parameter("rebalance_tranches") or "").strip()
        if tr_param in ("1", "2"):
            self.rebalance_tranches = int(tr_param)
        else:
            self.rebalance_tranches = 2 if tr_default == 2 else 1

        m6_default = float(self.cfg.get("mom6_weight", 0.0))
        m6_param = (self.get_parameter("mom6_weight") or "").strip()
        self.mom6_weight = m6_default
        if m6_param:
            try:
                mv = float(m6_param)
                if 0.0 <= mv <= 1.0:
                    self.mom6_weight = mv
                else:
                    self.debug(f"Ignoring out-of-range mom6_weight='{m6_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid mom6_weight='{m6_param}'")

        fm_default = float(self.cfg.get("fund_mom_weight", 0.0))
        fm_param = (self.get_parameter("fund_mom_weight") or "").strip()
        self.fund_mom_weight = fm_default
        if fm_param:
            try:
                fv = float(fm_param)
                if 0.0 <= fv <= 0.5:
                    self.fund_mom_weight = fv
                else:
                    self.debug(f"Ignoring out-of-range fund_mom_weight='{fm_param}' (expected [0.0, 0.5])")
            except ValueError:
                self.debug(f"Ignoring invalid fund_mom_weight='{fm_param}'")

        sh_default = float(self.cfg.get("short_sleeve_frac", 0.0))
        sh_param = (self.get_parameter("short_sleeve_frac") or "").strip()
        self.short_sleeve_frac = sh_default
        if sh_param:
            try:
                sv = float(sh_param)
                if 0.0 <= sv <= 1.0:
                    self.short_sleeve_frac = sv
                else:
                    self.debug(f"Ignoring out-of-range short_sleeve_frac='{sh_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid short_sleeve_frac='{sh_param}'")

        ss_default = float(self.cfg.get("short_stop_loss", self.SHORT_STOP_LOSS_DEFAULT))
        ss_param = (self.get_parameter("short_stop_loss") or "").strip()
        self.short_stop_loss = ss_default
        if ss_param:
            try:
                ssv = float(ss_param)
                self.short_stop_loss = ssv if ssv > 0.0 else 0.0
            except ValueError:
                self.debug(f"Ignoring invalid short_stop_loss='{ss_param}'")

        self.beta_clip_lo = 0.0 if self.short_sleeve_frac > 0.0 else self.BETA_CLIP_LO

        atc_default = float(self.cfg.get("alpha_trend_cut", 0.0))
        atc_param = (self.get_parameter("alpha_trend_cut") or "").strip()
        self.alpha_trend_cut = atc_default
        if atc_param:
            try:
                atc_val = float(atc_param)
                if 0.0 <= atc_val <= 0.75:
                    self.alpha_trend_cut = atc_val
                else:
                    self.debug(f"Ignoring out-of-range alpha_trend_cut='{atc_param}' (expected [0.0, 0.75])")
            except ValueError:
                self.debug(f"Ignoring invalid alpha_trend_cut='{atc_param}'")

        sov_default = float(self.cfg.get("spy_overlay_vol", 0.0))
        sov_param = (self.get_parameter("spy_overlay_vol") or "").strip()
        self.spy_overlay_vol = sov_default
        if sov_param:
            try:
                sov_val = float(sov_param)
                if 0.0 <= sov_val <= 0.30:
                    self.spy_overlay_vol = sov_val
                else:
                    self.debug(f"Ignoring out-of-range spy_overlay_vol='{sov_param}' (expected [0.0, 0.30])")
            except ValueError:
                self.debug(f"Ignoring invalid spy_overlay_vol='{sov_param}'")

        som_default = float(self.cfg.get("spy_overlay_max", 1.0 if self.spy_overlay_vol > 0.0 else 0.0))
        som_param = (self.get_parameter("spy_overlay_max") or "").strip()
        self.spy_overlay_max = som_default
        if som_param:
            try:
                som_val = float(som_param)
                if 0.0 <= som_val <= 1.0:
                    self.spy_overlay_max = som_val
                else:
                    self.debug(f"Ignoring out-of-range spy_overlay_max='{som_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid spy_overlay_max='{som_param}'")

        sm50_default = float(self.cfg.get("spy_overlay_ma50_mult", 1.00))
        sm50_param = (self.get_parameter("spy_overlay_ma50_mult") or "").strip()
        self.spy_overlay_ma50_mult = sm50_default
        if sm50_param:
            try:
                sm50_val = float(sm50_param)
                if 0.0 <= sm50_val <= 1.0:
                    self.spy_overlay_ma50_mult = sm50_val
                else:
                    self.debug(f"Ignoring out-of-range spy_overlay_ma50_mult='{sm50_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid spy_overlay_ma50_mult='{sm50_param}'")

        sbm_default = float(self.cfg.get("spy_overlay_bear_mult", 0.00))
        sbm_param = (self.get_parameter("spy_overlay_bear_mult") or "").strip()
        self.spy_overlay_bear_mult = sbm_default
        if sbm_param:
            try:
                sbm_val = float(sbm_param)
                if 0.0 <= sbm_val <= 1.0:
                    self.spy_overlay_bear_mult = sbm_val
                else:
                    self.debug(f"Ignoring out-of-range spy_overlay_bear_mult='{sbm_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid spy_overlay_bear_mult='{sbm_param}'")

        sdb_param = (self.get_parameter("spy_overlay_deadband") or "").strip()
        self.spy_overlay_deadband = self.SPY_OVERLAY_DEADBAND
        if sdb_param:
            try:
                sdb_val = float(sdb_param)
                if 0.01 <= sdb_val <= 0.50:
                    self.spy_overlay_deadband = sdb_val
                else:
                    self.debug(f"Ignoring out-of-range spy_overlay_deadband='{sdb_param}' (expected [0.01, 0.50])")
            except ValueError:
                self.debug(f"Ignoring invalid spy_overlay_deadband='{sdb_param}'")

        gov_default = float(self.cfg.get("gld_overlay_vol", 0.0))
        gov_param = (self.get_parameter("gld_overlay_vol") or "").strip()
        self.gld_overlay_vol = gov_default
        if gov_param:
            try:
                gov_val = float(gov_param)
                if 0.0 <= gov_val <= 0.30:
                    self.gld_overlay_vol = gov_val
                else:
                    self.debug(f"Ignoring out-of-range gld_overlay_vol='{gov_param}' (expected [0.0, 0.30])")
            except ValueError:
                self.debug(f"Ignoring invalid gld_overlay_vol='{gov_param}'")

        gom_default = float(self.cfg.get("gld_overlay_max", 0.65 if self.gld_overlay_vol > 0.0 else 0.0))
        gom_param = (self.get_parameter("gld_overlay_max") or "").strip()
        self.gld_overlay_max = gom_default
        if gom_param:
            try:
                gom_val = float(gom_param)
                if 0.0 <= gom_val <= 1.0:
                    self.gld_overlay_max = gom_val
                else:
                    self.debug(f"Ignoring out-of-range gld_overlay_max='{gom_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid gld_overlay_max='{gom_param}'")

        gm50_default = float(self.cfg.get("gld_overlay_ma50_mult", 1.00))
        gm50_param = (self.get_parameter("gld_overlay_ma50_mult") or "").strip()
        self.gld_overlay_ma50_mult = gm50_default
        if gm50_param:
            try:
                gm50_val = float(gm50_param)
                if 0.0 <= gm50_val <= 1.0:
                    self.gld_overlay_ma50_mult = gm50_val
                else:
                    self.debug(f"Ignoring out-of-range gld_overlay_ma50_mult='{gm50_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid gld_overlay_ma50_mult='{gm50_param}'")

        gbm_default = float(self.cfg.get("gld_overlay_bear_mult", 0.00))
        gbm_param = (self.get_parameter("gld_overlay_bear_mult") or "").strip()
        self.gld_overlay_bear_mult = gbm_default
        if gbm_param:
            try:
                gbm_val = float(gbm_param)
                if 0.0 <= gbm_val <= 1.0:
                    self.gld_overlay_bear_mult = gbm_val
                else:
                    self.debug(f"Ignoring out-of-range gld_overlay_bear_mult='{gbm_param}' (expected [0.0, 1.0])")
            except ValueError:
                self.debug(f"Ignoring invalid gld_overlay_bear_mult='{gbm_param}'")

        gdb_param = (self.get_parameter("gld_overlay_deadband") or "").strip()
        self.gld_overlay_deadband = self.GLD_OVERLAY_DEADBAND
        if gdb_param:
            try:
                gdb_val = float(gdb_param)
                if 0.01 <= gdb_val <= 0.50:
                    self.gld_overlay_deadband = gdb_val
                else:
                    self.debug(f"Ignoring out-of-range gld_overlay_deadband='{gdb_param}' (expected [0.01, 0.50])")
            except ValueError:
                self.debug(f"Ignoring invalid gld_overlay_deadband='{gdb_param}'")

        self.uses_dual_regime = self.cfg["risk_mode"] in ("long_only", "dyn_hedged_cm")
        self.uses_garch = self.cfg["risk_mode"] in ("long_only", "dyn_hedged_cm")
        self.uses_cppi = self.cfg["risk_mode"] == "cppi_cm"

        sweep_param = (self.get_parameter("cash_sweep") or "BIL").strip().upper()
        self.cash_sweep_ticker = sweep_param if sweep_param in ("BIL", "SHV") else "NONE"

        self.gemini_api_key = (self.get_parameter("gemini_api_key") or "").strip()
        enable_llm_param = (self.get_parameter("enable_llm") or "").strip().lower()
        self.enable_llm = bool(self.gemini_api_key) and (enable_llm_param != "false")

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

    def _init_classification_codes(self) -> None:
        self.fin_sector_code = int(getattr(MorningstarSectorCode, "FINANCIAL_SERVICES", 103))
        self.cyclical_sector_codes = {
            int(getattr(MorningstarSectorCode, "BASIC_MATERIALS", 101)),
            int(getattr(MorningstarSectorCode, "CONSUMER_CYCLICAL", 102)),
            int(getattr(MorningstarSectorCode, "FINANCIAL_SERVICES", 103)),
            int(getattr(MorningstarSectorCode, "ENERGY", 309)),
            int(getattr(MorningstarSectorCode, "INDUSTRIALS", 310)),
        }
        # Technology names the local industry keywords treat as cyclical (semiconductor, computer hardware,
        # electronic components). Every other keyword industry already sits in a cyclical sector.
        self.cyclical_ind_group_codes = {31130}
        self.cyclical_industry_codes = {31120020, 31120040}
        self.shell_industry_code = 10350010
        self.asset_mgmt_industry_code = 10310010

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

    # ------------------------------------------------------------------
    # Universe Selection: Daily Coarse Tracker + Monthly Fine V3 Scorer
    # ------------------------------------------------------------------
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

    def _compute_breadth200(self) -> float:
        above = 0
        valid = 0
        for s in self.last_eligible_symbols:
            buf = self.px_hist.get(s)
            if buf is None or len(buf) < 200:
                continue
            arr = [p for _, p in list(buf)[-200:]]
            sma200 = sum(arr) / 200.0
            if sma200 > 0:
                valid += 1
                if arr[-1] > sma200:
                    above += 1
        if valid < self.BREADTH_MIN_NAMES:
            return np.nan
        return float(above) / float(valid)

    def _fmp_load_year(self, yr: int):
        if yr in self._fmp_years or yr in self._fmp_missing:
            return self._fmp_years.get(yr)
        key = f"trident_fmp_{yr}.csv.gz"
        dtypes = {"d": str, "symbol": str, "cik": str, "pe": str, "ka": str}
        df = None
        try:
            if self.object_store.contains_key(key):
                raw = bytes(bytearray(self.object_store.read_bytes(key)))
                df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), dtype=dtypes)
            elif self.fmp_url:
                # Free-tier route: plain CSV files at a private download link (parameter fmp_url)
                text = self.download(f"{self.fmp_url.rstrip('/')}/trident_fmp_{yr}.csv")
                if text and text.startswith("d,"):
                    df = pd.read_csv(io.StringIO(text), dtype=dtypes)
        except Exception as e:
            self.debug(f"FMP fundamentals: could not read {yr}: {e}")
        if df is None:
            self._fmp_missing.add(yr)
            self.debug(f"FMP fundamentals: no file for {yr}")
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
        self._fmp_years = {y: v for y, v in self._fmp_years.items() if y >= yr - 1}
        self._fmp_years[yr] = snaps
        return snaps

    def _fmp_snapshot(self):
        """Latest month-end snapshot strictly before today (selection runs at midnight after that close)."""
        today = self.time.date()
        best = None
        for yr in (today.year, today.year - 1):
            snaps = self._fmp_load_year(yr)
            if not snaps:
                continue
            for d in snaps:
                if d < today and (best is None or d > best[0]):
                    best = (d, snaps[d])
            if best is not None:
                break
        return best[1] if best else None

    def _fmp_wrap(self, fine):
        """Keep only the original's universe and give each stock the original's FMP fundamentals."""
        snap = self._fmp_snapshot()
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

    def _blend_tranches(self, tranche_idx: int, new_w: dict, new_adv: dict, new_tiers: dict, eligible_syms: set):
        """Combine the newly scored tranche with the carried other tranche (50/50 when rebalance_tranches=2)."""
        other_idx = 1 - tranche_idx
        if self.rebalance_tranches != 2 or other_idx not in self.tranche_w:
            return dict(new_w), {s: float(new_adv.get(s, 0.0)) for s in new_w}, dict(new_tiers)
        raw_other = self.tranche_w.get(other_idx) or {}
        other_w = {}
        for s, w in raw_other.items():
            if w <= 0.0:
                continue
            if s in eligible_syms or (self.securities.contains_key(s) and self._can_trade(s)):
                other_w[s] = float(w)
        o_sum = sum(other_w.values())
        if o_sum <= 1e-9:
            return dict(new_w), {s: float(new_adv.get(s, 0.0)) for s in new_w}, dict(new_tiers)
        other_w = {s: w / o_sum for s, w in other_w.items()}
        combined = {}
        for s in set(new_w) | set(other_w):
            w = 0.5 * float(new_w.get(s, 0.0)) + 0.5 * float(other_w.get(s, 0.0))
            if w > 0.0:
                combined[s] = w
        other_adv = self.tranche_adv20.get(other_idx) or {}
        adv_merged = {s: float(new_adv.get(s, other_adv.get(s, 0.0))) for s in combined}
        other_tiers = self.tranche_tiers.get(other_idx) or {}
        tier_merged = dict(other_tiers)
        tier_merged.update(new_tiers)
        return combined, adv_merged, tier_merged

    def _record_statement_history(self, fine, month_key) -> None:
        """Warm-up only: store monthly share counts and quarterly statements. Never selects or trades."""
        self._warm_month = month_key
        d_ord = self.time.date().toordinal()
        for f in fine:
            if self._exclusion_reason(f):
                continue
            mcap = self._market_cap(f)
            if np.isfinite(mcap) and mcap > 0.0:
                self._extract_fundamental_row(f, f.symbol, mcap, "mid", d_ord, self.time)

    def _market_cap(self, f) -> float:
        """Vendor market cap, else shares outstanding x raw price when the vendor field is empty."""
        mcap = self._num(f.market_cap)
        if np.isfinite(mcap) and mcap > 0.0:
            return mcap
        cp = getattr(f, "company_profile", None)
        for attr in ("shares_outstanding", "share_class_level_shares_outstanding"):
            sh = self._num(getattr(cp, attr, None)) if cp is not None else np.nan
            if np.isfinite(sh) and sh > 0.0:
                return sh * float(f.price or 0.0)
        return np.nan

    def _exclusion_reason(self, f) -> str:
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
        ind = self._int_code(getattr(f.asset_classification, "morningstar_industry_code", None))
        name = str(getattr(cr, "legal_name", None) or getattr(cr, "standard_name", None) or "").lower()
        if ind == self.shell_industry_code or "acquisition corp" in name or "blank check" in name:
            return "shell"
        if ind == self.asset_mgmt_industry_code and ("trust" in name or "fund" in name):
            return "closed_end"
        return ""

    def _extract_period_flows(self, inc, cf, per: str) -> dict:
        """Strictly extract all flow metrics for a single Morningstar reporting period (never leaks .value)."""
        rev = self._stmt_period(inc, ("total_revenue", "operating_revenue"), per, allow_zero=False)
        ebit = self._stmt_period(inc, ("operating_income", "total_operating_income_as_reported", "ebit"), per)
        ebitda = self._stmt_period(inc, ("ebitda", "normalized_ebitda"), per)
        gp = self._stmt_period(inc, ("gross_profit",), per)
        if not np.isfinite(gp) and np.isfinite(rev):
            cor = self._stmt_period(inc, ("cost_of_revenue",), per)
            if np.isfinite(cor):
                gp = rev - cor
        ni = self._stmt_period(
            inc, ("net_income", "net_income_common_stockholders", "net_income_continuous_operations"), per
        )
        # Keep raw sign here; sum across 4 quarters first, then take abs() on the TTM total.
        int_exp = self._stmt_period(inc, ("interest_expense", "interest_expense_non_operating"), per)
        ocf = self._stmt_period(cf, ("operating_cash_flow", "cash_flow_from_continuing_operating_activities"), per)
        fcf = self._stmt_period(cf, ("free_cash_flow",), per)
        if not np.isfinite(fcf) and np.isfinite(ocf):
            capex = self._stmt_period(cf, ("capital_expenditure",), per)
            if np.isfinite(capex):
                fcf = ocf - abs(capex)
        return {
            "rev": rev, "ebit": ebit, "ebitda": ebitda, "gp": gp,
            "ni": ni, "int_exp": int_exp, "ocf": ocf, "fcf": fcf,
        }

    def _merge_flow_bucket(self, dst: dict, src: dict) -> None:
        for k in self.FLOW_KEYS:
            v = src.get(k, np.nan)
            if np.isfinite(v):
                dst[k] = float(v)

    @staticmethod
    def _has_finite_flow(d: dict) -> bool:
        return any(np.isfinite(v) for v in d.values())

    def _update_and_get_ttm_morningstar(self, sym, fs, inc, cf, er, d_ord: int):
        """Causal rolling 4-quarter TTM builder for QuantConnect Morningstar fundamentals.

        Morningstar `.twelve_months` is the annual 10-K period (updated once a year), not a rolling 4Q TTM.
        This accumulates standalone 3M quarters and 6M/9M/12M YTD/FY filings per symbol, derives missing
        standalone quarters (including YTD-only cash flows and Q4 when `.three_months` stays on Q3), and
        returns `(ttm_dict, ni_q, latest_pe_ord, stale, primary_src)`.
        """
        f3 = self._extract_period_flows(inc, cf, "three_months")
        f6 = self._extract_period_flows(inc, cf, "six_months")
        f9 = self._extract_period_flows(inc, cf, "nine_months")
        f12 = self._extract_period_flows(inc, cf, "twelve_months")

        fs_pe = getattr(fs, "period_ending_date", None)
        er_pe = getattr(er, "period_ending_date", None)
        fs_fd = getattr(fs, "file_date", None)
        er_fd = getattr(er, "file_date", None)

        pe_by_per = {}
        for per in ("three_months", "six_months", "nine_months", "twelve_months"):
            p = self._date_ord(fs_pe, (per,), allow_bare=False)
            if p is None:
                p = self._date_ord(er_pe, (per,), allow_bare=False)
            pe_by_per[per] = p
        pe3 = pe_by_per["three_months"]
        pe6 = pe_by_per["six_months"]
        pe9 = pe_by_per["nine_months"]
        pe12 = pe_by_per["twelve_months"]

        pe_val = self._date_ord(fs_pe, ("value", "three_months", "twelve_months"), allow_bare=True)
        if pe_val is None:
            pe_val = self._date_ord(er_pe, ("value", "three_months", "twelve_months"), allow_bare=True)

        fd_cands = []
        for obj in (fs_fd, er_fd):
            for per in ("three_months", "six_months", "nine_months", "twelve_months", "value"):
                fo = self._date_ord(obj, (per,), allow_bare=False)
                if fo is not None:
                    fd_cands.append(fo)
            fo_bare = self._date_ord(obj, (), allow_bare=True)
            if fo_bare is not None:
                fd_cands.append(fo_bare)
        fd_latest = max(fd_cands) if fd_cands else None

        # Signature-based fallback when Morningstar omits period-specific period_ending_date.<per>
        meta = self.flow_meta.setdefault(sym, {})
        changed = {}
        sig_keys = ("rev", "ebit", "ni", "ocf")
        for b, fd in (("3m", f3), ("6m", f6), ("9m", f9), ("12m", f12)):
            if not self._has_finite_flow(fd):
                changed[b] = False
                continue
            sig = tuple(round(fd[k], 2) if np.isfinite(fd[k]) else None for k in sig_keys)
            if all(v is None for v in sig):
                sig = tuple(round(fd[k], 2) if np.isfinite(fd[k]) else None for k in self.FLOW_KEYS)
            prev_sig = meta.get(f"sig_{b}")
            is_chg = sig != prev_sig
            changed[b] = is_chg
            if is_chg:
                meta[f"sig_{b}"] = sig
                meta["last_change_ord"] = d_ord

        if pe3 is None and self._has_finite_flow(f3):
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

        if pe12 is None and self._has_finite_flow(f12):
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

        if pe6 is None and self._has_finite_flow(f6):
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

        if pe9 is None and self._has_finite_flow(f9):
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
        qmap = self.flow_q.setdefault(sym, {})
        ymap = self.flow_ytd.setdefault(sym, {})
        for pe_b, months, fd in ((pe6, 6, f6), (pe9, 9, f9), (pe12, 12, f12)):
            if pe_b is not None and self._has_finite_flow(fd):
                self._merge_flow_bucket(ymap.setdefault((pe_b, months), {}), fd)
        if pe3 is not None and self._has_finite_flow(f3):
            self._merge_flow_bucket(qmap.setdefault(pe3, {}), f3)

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

        for k in self.FLOW_KEYS:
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
            latest_pe is not None and (d_ord - latest_pe) > self.FUND_STALE_QUARTER_DAYS
            and (fd_latest is None or (d_ord - fd_latest) > self.FUND_STALE_QUARTER_DAYS)
            and (last_change is None or (d_ord - last_change) > self.FUND_STALE_QUARTER_DAYS)
        ):
            stale = True
        elif (
            fd_latest is not None and (d_ord - fd_latest) > self.FUND_STALE_FILE_DAYS
            and (last_change is None or (d_ord - last_change) > self.FUND_STALE_QUARTER_DAYS)
        ):
            stale = True

        prefer_12m = bool(pe12 is not None and (pe3 is None or pe12 >= pe3))

        if stale:
            empty_srcs = {k: "miss" for k in self.FLOW_KEYS}
            return {k: np.nan for k in self.FLOW_KEYS}, np.nan, latest_pe, True, "miss", empty_srcs, prefer_12m

        ytd_cands = sorted(
            [(pe, m, fd) for pe, m, fd in ((pe9, 9, f9), (pe6, 6, f6), (pe3, 3, f3)) if pe is not None],
            key=lambda x: x[0],
            reverse=True,
        )
        ttm = {}
        srcs = {}
        for k in self.FLOW_KEYS:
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
            if src == "miss" and np.isfinite(f12[k]) and (pe12 is None or (d_ord - pe12) <= self.FUND_STALE_FILE_DAYS):
                val, src = float(f12[k]), "ann"
            ttm[k] = val
            srcs[k] = src

        ni_q = qmap[latest_q_pe].get("ni", np.nan) if latest_q_pe is not None else f3.get("ni", np.nan)
        primary_src = srcs["ebit"]
        if primary_src == "miss":
            primary_src = srcs["rev"] if srcs["rev"] != "miss" else srcs["ni"]
        return ttm, float(ni_q) if np.isfinite(ni_q) else np.nan, latest_pe, False, primary_src, srcs, prefer_12m

    def _extract_fundamental_row(self, f, sym, mcap: float, cap_tier: str, d_ord: int, now_dt) -> dict:
        ac = f.asset_classification
        sec_code = self._int_code(getattr(ac, "morningstar_sector_code", None))
        ind_code = self._int_code(getattr(ac, "morningstar_industry_group_code", None))

        is_fin = (sec_code == self.fin_sector_code)
        industry = self._int_code(getattr(ac, "morningstar_industry_code", None))
        is_cyc = (
            sec_code in self.cyclical_sector_codes
            or ind_code in self.cyclical_ind_group_codes
            or industry in self.cyclical_industry_codes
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
        split_f = self._num(getattr(f, "split_factor", None))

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
            if pe_date is not None and (now_dt.date() - pe_date).days > self.FUND_STALE_QUARTER_DAYS:
                stale = True
            elif fd_date is not None and (now_dt.date() - fd_date).days > self.FUND_STALE_FILE_DAYS:
                stale = True

            ttm_periods = ("twelve_months", "value")
            bs_periods = ("value", "three_months", "twelve_months")
            ttm_src = "fmp"
            cf_ttm_src = "fmp"
            ttm_srcs = {k: "fmp" for k in self.FLOW_KEYS}
            if stale:
                ebit_ttm = ebitda_ttm = gp_ttm = ni_ttm = rev_ttm = int_exp = np.nan
                ni_q = ocf_ttm = fcf_ttm = ta = equity = total_debt = cash_sti = np.nan
                shares_dil = shares_basic = np.nan
            else:
                rev_ttm = self._stmt(inc, ("total_revenue", "operating_revenue"), ttm_periods, allow_zero=False)
                ebit_ttm = self._stmt(inc, ("operating_income", "total_operating_income_as_reported", "ebit"), ttm_periods)
                ebitda_ttm = self._stmt(inc, ("ebitda", "normalized_ebitda"), ttm_periods)
                gp_ttm = self._stmt(inc, ("gross_profit",), ttm_periods)
                ni_ttm = self._stmt(inc, ("net_income", "net_income_common_stockholders", "net_income_continuous_operations"), ttm_periods)
                ni_q = self._stmt(inc, ("net_income",), ("three_months",))
                int_exp_raw = self._stmt(inc, ("interest_expense", "interest_expense_non_operating"), ttm_periods)
                int_exp = abs(int_exp_raw) if np.isfinite(int_exp_raw) else np.nan
                ocf_ttm = self._stmt(cf, ("operating_cash_flow", "cash_flow_from_continuing_operating_activities"), ttm_periods)
                fcf_ttm = self._stmt(cf, ("free_cash_flow",), ttm_periods)
                ta = self._stmt(bs, ("total_assets",), bs_periods, allow_zero=False)
                equity = self._stmt(bs, ("stockholders_equity", "common_stock_equity", "total_equity_gross_minority_interest"), bs_periods, allow_zero=False)
                total_debt = self._stmt(bs, ("total_debt",), bs_periods)
                cash_sti = self._stmt(bs, ("cash_cash_equivalents_and_short_term_investments", "cash_and_cash_equivalents"), bs_periods)
                shares_dil = self._stmt(er, ("diluted_average_shares",), ("three_months", "value", "twelve_months"), allow_zero=False)
                shares_basic = self._stmt(er, ("basic_average_shares",), ("three_months", "value", "twelve_months"), allow_zero=False)
                if not (np.isfinite(shares_basic) and shares_basic > 0):
                    shares_basic = shares_dil

            dilution_yoy = self._update_and_get_dilution_by_source(
                sym, d_ord,
                [
                    ("fmp_d", self._split_adjusted_shares(sym, "fmp_d", shares_dil, split_f)),
                    ("fmp_b", self._split_adjusted_shares(sym, "fmp_b", shares_basic, split_f)),
                ],
            )
            rev_g_yoy = self._stmt(op, ("revenue_growth",), ("one_year", "value"))
        else:
            # Native QuantConnect Morningstar: rolling 4-quarter TTM + source-consistent dilution + 220d staleness
            ttm, ni_q, period_end_ord, stale, ttm_src, ttm_srcs, prefer_12m = self._update_and_get_ttm_morningstar(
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
                    op_m = self._stmt(op, ("operation_margin",), ("one_year", "value"))
                    if np.isfinite(op_m):
                        ebit_ttm = rev_ttm * op_m
                ebitda_ttm = ttm["ebitda"]
                gp_ttm = ttm["gp"]
                if not np.isfinite(gp_ttm) and np.isfinite(rev_ttm):
                    gm_r = self._stmt(op, ("gross_margin",), ("one_year", "value"))
                    if np.isfinite(gm_r):
                        gp_ttm = rev_ttm * gm_r
                ni_ttm = ttm["ni"]
                int_exp = abs(ttm["int_exp"]) if np.isfinite(ttm["int_exp"]) else np.nan
                ocf_ttm = ttm["ocf"]
                fcf_ttm = ttm["fcf"]

                ta = self._stmt(bs, ("total_assets",), bs_periods, allow_zero=False)
                equity = self._stmt(bs, ("stockholders_equity", "common_stock_equity", "total_equity_gross_minority_interest"), bs_periods, allow_zero=False)
                total_debt = self._stmt(bs, ("total_debt",), bs_periods)
                if not np.isfinite(total_debt):
                    ltd = self._stmt(bs, ("long_term_debt",), bs_periods)
                    std = self._stmt(bs, ("current_debt_and_capital_lease_obligation", "current_debt"), bs_periods)
                    if np.isfinite(ltd) or np.isfinite(std):
                        total_debt = (ltd if np.isfinite(ltd) else 0.0) + (std if np.isfinite(std) else 0.0)
                cash_sti = self._stmt(
                    bs,
                    ("cash_cash_equivalents_and_short_term_investments", "cash_and_cash_equivalents"),
                    bs_periods,
                )

                # Extract share counts strictly per source tag (never mix definitions YoY)
                sh_er_d = self._stmt(er, ("diluted_average_shares",), er_sh_periods, allow_zero=False, allow_bare=False)
                sh_er_b = self._stmt(er, ("basic_average_shares",), er_sh_periods, allow_zero=False, allow_bare=False)
                sh_bs = self._stmt(bs, ("ordinary_shares_number", "share_issued"), bs_sh_periods, allow_zero=False)
                sh_cp = self._num(getattr(cp, "shares_outstanding", None)) if cp is not None else np.nan
                if not (np.isfinite(sh_cp) and sh_cp > 0):
                    sh_cp = np.nan

            dilution_yoy = self._update_and_get_dilution_by_source(
                sym, d_ord,
                [
                    ("er_d", self._split_adjusted_shares(sym, "er_d", sh_er_d, split_f)),
                    ("er_b", self._split_adjusted_shares(sym, "er_b", sh_er_b, split_f)),
                    ("bs", self._split_adjusted_shares(sym, "bs", sh_bs, split_f)),
                    ("cp", self._split_adjusted_shares(sym, "cp", sh_cp, split_f)),
                ],
            )
            rev_g_yoy = self._compute_ttm_rev_growth(sym, period_end_ord, rev_ttm)
            if not np.isfinite(rev_g_yoy):
                rev_g_yoy = self._stmt(op, ("revenue_growth",), ("one_year", "value"))

        # Record deduplicated PIT quarterly fundamental history & compute history features
        ebit_margin = (ebit_ttm / rev_ttm) if (np.isfinite(ebit_ttm) and np.isfinite(rev_ttm) and rev_ttm > 0) else np.nan
        roa_ttm = (ni_ttm / ta) if (np.isfinite(ni_ttm) and np.isfinite(ta) and ta > 0) else np.nan
        roa_q = (ni_q / ta) if (np.isfinite(ni_q) and np.isfinite(ta) and ta > 0) else np.nan
        q_feats = self._update_quarter_history(
            sym, d_ord, period_end_ord, ebit_ttm, rev_ttm, ebit_margin, roa_ttm, roa_q, rev_g_yoy
        )

        # Enterprise value & Value yields (exact features/phase1_fundamentals.py + Morningstar ratio fallbacks)
        debt_0 = total_debt if np.isfinite(total_debt) else 0.0
        cash_0 = cash_sti if np.isfinite(cash_sti) else 0.0
        ev_raw = mcap + debt_0 - cash_0
        ev = ev_raw if ev_raw > 0.05 * mcap else np.nan
        # Local leaves the EV yields missing when EV <= 5% of market cap (min_valid then decides); no substitutes.

        pe_r = self._pos(getattr(val, "pe_ratio", None)) if val is not None else np.nan
        pb_r = self._pos(getattr(val, "pb_ratio", None)) if val is not None else np.nan
        pcf_r = self._pos(getattr(val, "pcf_ratio", None)) if val is not None else np.nan
        val_ey = self._num(getattr(val, "earning_yield", None)) if val is not None else np.nan
        val_fcf_y = self._num(getattr(val, "fcf_yield", None)) if val is not None else np.nan
        val_cf_y = self._num(getattr(val, "cf_yield", None)) if val is not None else np.nan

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
        op_roe = self._stmt(op, ("roe",), ("one_year", "value")) if not neg_equity else np.nan
        if fresh("ni") and np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0.0:
            roe = ni_ttm / equity
        elif not neg_equity and np.isfinite(op_roe):
            roe = op_roe
        elif np.isfinite(ni_ttm) and np.isfinite(equity) and equity > 0.0:
            roe = ni_ttm / equity
        else:
            roe = np.nan
        op_roa = self._stmt(op, ("roa",), ("one_year", "value"))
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
        int_cov = (ebit_ttm / int_exp) if (np.isfinite(ebit_ttm) and np.isfinite(int_exp) and int_exp > 0) else self._stmt(op, ("interest_coverage",), ("one_year", "value"))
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

    def _compute_ttm_rev_growth(self, sym, period_end_ord, rev_ttm: float) -> float:
        if not (np.isfinite(rev_ttm) and period_end_ord is not None):
            return np.nan
        qh = self.q_hist.get(sym)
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

    def _split_adjusted_shares(self, sym, key: str, shares: float, split_factor: float) -> float:
        """Reported share counts jump on splits (NVDA 10:1 reads as +900% dilution). Restate each newly reported
        count on today's split basis once, when first seen; the same count after a later split keeps its basis."""
        if not (np.isfinite(shares) and shares > 0):
            return np.nan
        last = self.share_last.setdefault(sym, {})
        prev = last.get(key)
        if prev is not None and abs(shares - prev[0]) <= 1e-9 * prev[0]:
            return prev[1]
        sf = split_factor if (np.isfinite(split_factor) and split_factor > 0) else 1.0
        last[key] = (shares, shares / sf)
        return shares / sf

    def _update_and_get_dilution_by_source(self, sym, d_ord: int, sources: list) -> float:
        """Track share counts strictly per source tag and compute YoY dilution within a single consistent tag."""
        sym_hist = self.share_hist.setdefault(sym, {})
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

    def _update_quarter_history(
        self, sym, d_ord: int, period_end_ord, ebit_ttm: float, rev_ttm: float,
        ebit_margin: float, roa_ttm: float, roa_q: float, rev_g_yoy: float
    ) -> dict:
        qh = self.q_hist.get(sym)
        if qh is None:
            qh = deque(maxlen=16)
            self.q_hist[sym] = qh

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

    def _bootstrap_price_history(self, symbols: list) -> None:
        """Batch-seed adjusted daily close & dollar-volume history for newly seen symbols."""
        for i in range(0, len(symbols), self.BOOTSTRAP_CHUNK):
            chunk = symbols[i:i + self.BOOTSTRAP_CHUNK]
            try:
                hist = self.history(
                    chunk, self.BOOTSTRAP_BARS, Resolution.DAILY,
                    data_normalization_mode=DataNormalizationMode.ADJUSTED,
                )
            except TypeError:
                hist = self.history(chunk, self.BOOTSTRAP_BARS, Resolution.DAILY)
            except Exception as e:
                self.debug(f"Bootstrap history error on chunk {i}: {e}")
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
                    self.px_hist[s] = pbuf
                    if dbuf:
                        self.dv_hist[s] = dbuf
                    self.last_seen_ord[s] = pbuf[-1][0]

    @staticmethod
    def _compute_ivol_126(ords: list, lr: np.ndarray, spy_lret_map: dict, spy_log_rets: list) -> float:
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

    # ------------------------------------------------------------------
    # Exact V3 Phase 1 + Layer 1 Cross-Sectional Scoring & Capping
    # ------------------------------------------------------------------
    def _score_and_construct_targets(self, records: list, held_buf: set = None):
        df = pd.DataFrame(records)
        held_set = self.held_target_symbols if held_buf is None else held_buf

        # 1. Value composite (4 metrics, min 3 valid, 50% sector / 50% universe)
        vcols = ["ey", "bp", "fcf_yield", "ocf_yield"]
        vzs = [self._blended_z(df, c) for c in vcols]
        vmat = pd.concat(vzs, axis=1)
        df["value_z"] = vmat.mean(axis=1).where(vmat.notna().sum(axis=1) >= self.MIN_VALUE_METRICS)

        # 2. V3 Clean Quality composite (5 metrics: GPA, ROE, ROA, CFOA, -Dilution; min 3 valid)
        gpa_z = self._blended_z(df, "gpa")
        roe_z = self._blended_z(df, "roe")
        roe_z = roe_z.mask(df["neg_equity"] & df["equity_valid"], self.NEG_EQUITY_ROE_Z)
        roa_z = self._blended_z(df, "roa")
        cfoa_z = self._blended_z(df, "cfoa")
        ndil_z = self._blended_z(df, "neg_dilution")
        qmat = pd.concat([gpa_z, roe_z, roa_z, cfoa_z, ndil_z], axis=1)
        df["quality_z"] = qmat.mean(axis=1).where(qmat.notna().sum(axis=1) >= self.MIN_QUALITY_METRICS_V3)

        df["vq_score_raw"] = 0.5 * df["value_z"] + 0.5 * df["quality_z"]

        # 3. 2-Tier Small-Cap Anti-Junk Screen (Phase1Params.v3)
        is_small = df["cap_tier"] == "small"
        neg_both = (df["gpa"] < 0) & (df["ocf_ttm"] < 0)
        hard_junk = (
            df["neg_equity"]
            | (df["dd_504"] < self.SC_DD_MIN).fillna(False)
            | (df["dilution_yoy"] > self.SC_DILUTION_MAX).fillna(False)
            | neg_both.fillna(False)
        )
        small_cap_pass = (~hard_junk) | (~is_small)

        low_qual = ~(df["quality_z"] >= self.SC_QUALITY_MIN)
        weak_cov = (df["debt"] > 0) & (df["int_exp"] > 0) & (df["int_cov"] < self.SC_INT_COV_MIN).fillna(False)
        over_lev = (df["net_debt"] > 0) & (
            (df["netdebt_ebitda"] > self.SC_NETDEBT_EBITDA_MAX).fillna(False)
            | (df["ebitda_ttm"] <= 0).fillna(False)
        )
        soft_cnt = low_qual.astype(float) + weak_cov.astype(float) + over_lev.astype(float)
        sc_soft_pen = pd.Series(
            np.where(is_small, np.minimum(self.SC_SOFT_STEP * soft_cnt, self.SC_SOFT_CAP), 0.0),
            index=df.index,
        )

        # 4. Soft Peak-Cycle Cyclical Penalty (exact Phase1Params.v3)
        decel = (df["rev_growth_chg"] < 0).fillna(False) | (df["margin_mom"] < 0).fillna(False)
        ep_pct = df["ep"].rank(pct=True)
        bp_pct = df["bp"].rank(pct=True)
        peak_b = (ep_pct >= 2.0 / 3.0) & (bp_pct <= 1.0 / 3.0)
        peak_score = (
            np.fmax(df["own_margin_pct"].fillna(0.0), df["own_roa_pct"].fillna(0.0)) * decel.astype(float)
            + 0.5 * peak_b.astype(float)
        ) * df["is_cyc"].astype(float)
        peak_pen = self.PEAK_PEN_W * peak_score.clip(0.0, 1.5)

        # 5. Soft High Operating Leverage Penalty (exact Phase1Params.v3)
        ol_cols = []
        for c in ("fixed_cost_burden", "gp_to_ebit", "dol_slope", "roa_vol_8q"):
            ol_cols.append(self._zscore_winsor(df[c]))
        ol_mat = pd.concat(ol_cols, axis=1)
        op_lev_z = ol_mat.mean(axis=1).where(ol_mat.notna().sum(axis=1) >= 2)
        oplev_pen = self.OPLEV_PEN_W * op_lev_z.fillna(0.0).clip(0.0, 3.0)

        df["vq_score"] = df["vq_score_raw"] - sc_soft_pen - peak_pen - oplev_pen

        # 5b. Fundamental Momentum (reward improving margin_mom & rev_growth_chg)
        if self.fund_mom_weight > 0.0:
            mm_z = self._zscore_winsor(df["margin_mom"]).clip(-3.0, 3.0)
            rg_z = self._zscore_winsor(df["rev_growth_chg"]).clip(-3.0, 3.0)
            fm_mat = pd.concat([mm_z, rg_z], axis=1)
            fm_raw = fm_mat.mean(axis=1).where(fm_mat.notna().sum(axis=1) >= 1)
            df["vq_score"] = df["vq_score"] + self.fund_mom_weight * self._plain_z(fm_raw).fillna(0.0)

        # 6. Momentum & Low-Vol Factors (multi-horizon 6-1/12-1 + optional defensive blend)
        db = float(self.defensive_blend)
        if db < 1.0:
            mom_12_z = self._zscore_winsor(df["mom_12_1"]).clip(-4.0, 4.0)
            if self.mom6_weight > 0.0 and "mom_6_1" in df.columns:
                mom_6_z = self._zscore_winsor(df["mom_6_1"]).clip(-4.0, 4.0)
                mom_raw = (1.0 - self.mom6_weight) * mom_12_z + self.mom6_weight * mom_6_z.fillna(mom_12_z)
            else:
                mom_raw = mom_12_z
            lv_raw = self._zscore_winsor(-df["vol_126"]).clip(-4.0, 4.0)
        if db > 0.0:
            df["neg_log_ivol"] = -np.log(df["ivol_126"].where(df["ivol_126"] > 0))
            df["mom_sharpe"] = df["mom_12_1"] / df["vol_126"].clip(lower=0.10)
            mom_def = self._blended_z(df, "mom_sharpe")
            lv_def = self._blended_z(df, "neg_log_ivol")
        if db >= 1.0:
            df["mom_factor"] = mom_def
            df["lv_factor"] = lv_def
        elif db <= 0.0:
            df["mom_factor"] = mom_raw
            df["lv_factor"] = lv_raw
        else:
            df["mom_factor"] = (1.0 - db) * mom_raw + db * mom_def.fillna(mom_raw)
            df["lv_factor"] = (1.0 - db) * lv_raw + db * lv_def.fillna(lv_raw)

        # 7. Phase 1 Pass Filter (V3: fallen_hard=False, never drops fallen-growth!)
        val_ok = df["value_z"].notna()
        qual_ok = df["quality_z"].notna()
        p1_pass = val_ok & qual_ok & small_cap_pass
        c = df[p1_pass].copy()
        n_p1_pass = len(c)
        p1_diag = (
            f"p1={n_p1_pass}(v={int(val_ok.sum())},q={int(qual_ok.sum())},sc={int(small_cap_pass.sum())},"
            f"ey={int(df['ey'].notna().sum())},bp={int(df['bp'].notna().sum())},"
            f"fcf={int(df['fcf_yield'].notna().sum())},ocf={int(df['ocf_yield'].notna().sum())},"
            f"gpa={int(df['gpa'].notna().sum())},cfoa={int(df['cfoa'].notna().sum())})"
        )
        if n_p1_pass < 20:
            return pd.Series(dtype=float), {}, {}, p1_diag

        # 8. Static V3 Factor Composite (0.45 VQ + 0.40 Mom + 0.15 LowVol)
        vq_z = self._plain_z(c["vq_score"])
        mom_z = self._plain_z(c["mom_factor"].fillna(0.0))
        lv_z = self._plain_z(c["lv_factor"].fillna(0.0))
        c["phase2_score"] = self.W_VQ * vq_z + self.W_MOM * mom_z + self.W_LOWVOL * lv_z

        # 9. Shortlist + Optional Phase 3 Gemini Veto & Sentiment (weight=0.25 on sentiment_score)
        sl = c.sort_values(["phase2_score", "ticker"], ascending=[False, True]).head(self.cfg["shortlist"]).copy()
        if self.enable_llm:
            sl = self._apply_gemini_veto_sentiment(sl)
        score_col = "final_score" if "final_score" in sl.columns else "phase2_score"
        sl = sl.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
        if sl.empty:
            return pd.Series(dtype=float), {}, {}, n_p1_pass

        # 10. Turnover-Buffered Top-N Selection + 5d entry reversal guard (never force-sells held winners)
        top_n = self.cfg["top_n"]
        buf_rank = self.cfg["buffer_rank"]
        ranked_syms = sl["symbol"].tolist()
        rank_map = {s: idx + 1 for idx, s in enumerate(ranked_syms)}
        ret5_map = sl.set_index("symbol")["ret_5d"].to_dict() if "ret_5d" in sl.columns else {}
        keep = [
            s for s in ranked_syms
            if s in held_set and rank_map[s] <= buf_rank
        ][:top_n]
        keep_set = set(keep)
        deferred = []
        for s in ranked_syms:
            if len(keep) >= top_n:
                break
            if s in keep_set:
                continue
            r5 = ret5_map.get(s, np.nan)
            if self.rev5_cap > 0.0 and r5 is not None and np.isfinite(r5) and float(r5) > self.rev5_cap:
                deferred.append(s)
                continue
            keep.append(s)
            keep_set.add(s)
        for s in deferred:
            if len(keep) >= top_n:
                break
            keep.append(s)
            keep_set.add(s)

        sli = sl.set_index("symbol").loc[keep]

        # 11. V3 Prior-Close Vol Weighting (vol_63 -> vol_126 -> 0.35, clip 0.12-1.50)
        v = sli["vol_63"].fillna(sli["vol_126"]).fillna(0.35).clip(0.12, 1.50)
        if self.cfg["weighting"] == "sqrt_inv_vol":
            raw_w = 1.0 / np.sqrt(v)
        elif self.cfg["weighting"] == "inv_vol":
            raw_w = 1.0 / v
        else:
            raw_w = pd.Series(1.0, index=sli.index, dtype=float)

        # 12. Iterative Single-Name & Sector Capping at gross=1.0
        base_w = self._cap_weights(raw_w, sli["cap_tier"], sli["sector"], gross=1.0)
        adv_map = sli["adv20"].to_dict()
        tier_map = sli["cap_tier"].to_dict()

        # 13. Liquid Single-Stock Short Sleeve (stored on self to preserve 4-tuple return signature)
        if self.short_sleeve_frac > 0.0:
            sw, s_adv = self._select_short_targets(df, set(base_w.index), self.held_short_symbols)
            self._last_short_result = ({s: float(w) for s, w in sw.items()}, s_adv)
        else:
            self._last_short_result = ({}, {})

        return base_w, adv_map, tier_map, p1_diag

    def _select_short_targets(self, df: pd.DataFrame, long_syms: set, held_short_buf: set):
        """Select bottom-ranked liquid mid/large-cap anti-squeeze short basket summing to 1.0."""
        px_ok = (df["raw_px"] >= self.SHORT_PRICE_FLOOR) if "raw_px" in df.columns else pd.Series(True, index=df.index)
        mask = (
            (~df["symbol"].isin(long_syms))
            & (df["mcap"] >= self.SHORT_MCAP_MIN)
            & (df["adv20"] >= self.SHORT_ADV_MIN)
            & px_ok
            & df["vol_126"].notna()
            & (df["vol_126"] <= self.SHORT_MAX_VOL)
            & df["value_z"].notna()
            & df["quality_z"].notna()
        )
        s_df = df[mask].copy()
        if len(s_df) < 15:
            return pd.Series(dtype=float), {}

        vq_z = self._plain_z(s_df["vq_score"])
        mom_z = self._plain_z(s_df["mom_factor"].fillna(0.0))
        lv_z = self._plain_z(s_df["lv_factor"].fillna(0.0))
        p2_s = self.W_VQ * vq_z + self.W_MOM * mom_z + self.W_LOWVOL * lv_z

        dil_pos = self._zscore_winsor(s_df["dilution_yoy"].clip(lower=0.0)).clip(0.0, 3.0).fillna(0.0)
        neg_eq = s_df["neg_equity"].fillna(False).astype(float)
        s_df["short_score"] = -p2_s + 0.20 * dil_pos + 0.15 * neg_eq

        cand_lim = min(len(s_df), self.SHORT_BUF_RANK + 40)
        sl = s_df.sort_values(["short_score", "ticker"], ascending=[False, True]).head(cand_lim).reset_index(drop=True)
        top_n = min(self.SHORT_TOP_N, len(sl))
        buf_rank = self.SHORT_BUF_RANK
        ranked_syms = sl["symbol"].tolist()
        rank_map = {s: idx + 1 for idx, s in enumerate(ranked_syms)}
        ret5_map = sl.set_index("symbol")["ret_5d"].to_dict() if "ret_5d" in sl.columns else {}

        keep = [
            s for s in ranked_syms
            if s in held_short_buf and rank_map[s] <= buf_rank
        ][:top_n]
        keep_set = set(keep)
        deferred = []
        for s in ranked_syms:
            if len(keep) >= top_n:
                break
            if s in keep_set:
                continue
            r5 = ret5_map.get(s, np.nan)
            if self.rev5_cap > 0.0 and r5 is not None and np.isfinite(r5) and float(r5) < -self.rev5_cap:
                deferred.append(s)
                continue
            keep.append(s)
            keep_set.add(s)
        for s in deferred:
            if len(keep) >= top_n:
                break
            keep.append(s)
            keep_set.add(s)

        sli = sl.set_index("symbol").loc[keep]
        v = sli["vol_63"].fillna(sli["vol_126"]).fillna(0.35).clip(0.12, 1.50)
        raw_w = 1.0 / v
        name_cap = max(self.SHORT_CAP_NAME, 1.0 / max(len(keep), 1) * 1.15) if len(keep) * self.SHORT_CAP_NAME < 1.0 else self.SHORT_CAP_NAME
        sw = self._cap_weights(
            raw_w, sli["cap_tier"], sli["sector"], gross=1.0,
            cap_lm_override=name_cap, cap_small_override=name_cap, cap_sector_override=self.SHORT_CAP_SECTOR,
        )
        sw_sum = float(sw.sum())
        if sw_sum > 1e-9:
            sw = sw / sw_sum
        s_adv = {s: float(val) for s, val in sli["adv20"].to_dict().items() if s in sw.index}
        return sw, s_adv

    # ------------------------------------------------------------------
    # Optional Phase 3 Gemini Flash-Lite Scoring (V3: sentiment_score * 0.25)
    # ------------------------------------------------------------------
    def on_securities_changed(self, changes) -> None:
        if self.enable_llm:
            for sec in changes.added_securities:
                if sec.symbol not in self.reserved_symbols and sec.symbol not in self.news_symbols:
                    try:
                        self.news_symbols[sec.symbol] = self.add_data(TiingoNews, sec.symbol).symbol
                    except Exception:
                        pass

    def _apply_gemini_veto_sentiment(self, sl: pd.DataFrame) -> pd.DataFrame:
        sl = sl.copy()
        sl["is_trap_veto"] = False
        sl["sentiment_score"] = 0.0
        sl["has_news"] = 0

        for idx, row in sl.iterrows():
            sym = row["symbol"]
            nsym = self.news_symbols.get(sym)
            if nsym is None:
                continue
            try:
                news_hist = self.history(TiingoNews, nsym, 30, Resolution.DAILY)
                if news_hist is None or news_hist.empty or "title" not in news_hist.columns:
                    continue
                titles = [str(t) for t in news_hist["title"].dropna().tail(5)]
                if not titles:
                    continue
                sl.at[idx, "has_news"] = 1
                res = self._call_gemini_flash_lite(str(row["cap_tier"]), str(row["sector"]), titles)
                if res:
                    sl.at[idx, "is_trap_veto"] = bool(res.get("is_trap_veto", False))
                    sl.at[idx, "sentiment_score"] = float(np.clip(res.get("sentiment_score", 0.0), -1.0, 1.0))
            except Exception:
                continue

        sl = sl[~sl["is_trap_veto"]].copy()
        adj = self._plain_z(sl["sentiment_score"].where(sl["has_news"] > 0)).fillna(0.0)
        sl["final_score"] = sl["phase2_score"] + self.LLM_WEIGHT_V3 * adj
        return sl

    def _call_gemini_flash_lite(self, cap_tier: str, sector: str, headlines: list) -> dict:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.GEMINI_MODEL}:generateContent?key={self.gemini_api_key}"
        prompt = (
            f"Context: {cap_tier}-cap, sector code: {sector}.\n"
            "Recent headlines:\n" + "\n".join(f"- {h}" for h in headlines) + "\n"
            'Return JSON: {"sentiment_score": float in [-1,1], "is_trap_veto": bool}. '
            "Set is_trap_veto=true ONLY for severe permanent impairment (insolvency, fraud/restatement, secular break)."
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        resp = requests.post(url, json=body, timeout=8)
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)

    # ------------------------------------------------------------------
    # Daily Close Updates: Strictly Causal Market, GARCH, Shadow & Risk State
    # ------------------------------------------------------------------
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

    def _update_garch_spy(self, last_lret: float) -> None:
        """Exact causal expanding-window GJR-GARCH(1,1) matching features/phase2_vol_scaling.py."""
        n = len(self.spy_log_rets)
        if n >= self.GARCH_MIN_TRAIN and (
            self.garch_params is None or (n - self.GARCH_MIN_TRAIN) % self.GARCH_REFIT_EVERY == 0
        ):
            arr = np.array(self.spy_log_rets, dtype=float)
            self.garch_params = self._fit_gjr_garch(arr)

        if self.garch_params is not None:
            w, a, b, g = self.garch_params
            ind = 1.0 if last_lret < 0.0 else 0.0
            self.garch_s2 = max(1e-12, w + (a + g * ind) * (last_lret ** 2) + b * self.garch_s2)
        else:
            self.garch_s2 = max(1e-12, 0.94 * self.garch_s2 + 0.06 * (last_lret ** 2))
        self.vol_garch_spy = float(math.sqrt(252.0 * self.garch_s2))

    @staticmethod
    def _fit_gjr_garch(x: np.ndarray):
        v = float(np.var(x))
        if not np.isfinite(v) or v <= 1e-12:
            return None
        x2 = x * x
        neg = (x < 0.0).astype(float)

        def nll(p):
            w, a, b, g = p
            s2 = np.empty(len(x2))
            s2[0] = v
            for t in range(1, len(x2)):
                s2[t] = w + (a + g * neg[t - 1]) * x2[t - 1] + b * s2[t - 1]
            s2 = np.maximum(s2, 1e-12)
            return 0.5 * float(np.sum(np.log(s2) + x2 / s2))

        x0 = np.array([v * 0.05, 0.06, 0.88, 0.06], dtype=float)
        bounds = [(1e-10, 10.0 * v), (0.0, 0.5), (0.0, 0.999), (0.0, 0.5)]
        cons = [{"type": "ineq", "fun": lambda p: 0.999 - (p[1] + p[2] + 0.5 * p[3])}]
        try:
            res = minimize(nll, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 150, "ftol": 1e-7})
            if res.success and np.all(np.isfinite(res.x)):
                return tuple(float(v_) for v_ in res.x)
        except Exception:
            pass
        return (v * 0.05, 0.06, 0.88, 0.06)

    def _update_shadow_unscaled_book(self, slice: Slice) -> float:
        """Compute daily close-to-close return of the unscaled (g=1.0) base long minus short sleeve."""
        port_ret = 0.0
        new_w = {}
        rebal_day = self.shadow_rebalanced_today
        self.shadow_rebalanced_today = False
        if rebal_day:
            return self._shadow_rebalance_day(slice)

        for s, w in self.shadow_w.items():
            if w <= 0.0:
                continue
            r_i = 0.0
            if slice.bars.contains_key(s):
                bar = slice.bars[s]
                c_now = float(bar.close)
                prev_c = self.shadow_prev_px.get(s)
                if prev_c is not None and prev_c > 0.0 and c_now > 0.0:
                    r_i = c_now / prev_c - 1.0
                if c_now > 0.0 and math.isfinite(c_now):
                    self.shadow_prev_px[s] = c_now
            r_i = float(np.clip(r_i, -0.95, 5.0))
            port_ret += w * r_i
            new_w[s] = w * (1.0 + r_i)

        denom = 1.0 + port_ret
        if denom > 1e-6 and new_w:
            self.shadow_w = {s: w / denom for s, w in new_w.items()}

        short_ret = 0.0
        if self.shadow_short_w:
            s_tot = sum(w for w in self.shadow_short_w.values() if w > 0.0)
            if s_tot > 1e-9:
                new_sw = {}
                for s, w in self.shadow_short_w.items():
                    if w <= 0.0:
                        continue
                    r_i = 0.0
                    if slice.bars.contains_key(s):
                        bar = slice.bars[s]
                        c_now = float(bar.close)
                        prev_c = self.shadow_prev_px.get(s)
                        if prev_c is not None and prev_c > 0.0 and c_now > 0.0:
                            r_i = c_now / prev_c - 1.0
                        if c_now > 0.0 and math.isfinite(c_now):
                            self.shadow_prev_px[s] = c_now
                    r_i = float(np.clip(r_i, -0.95, 5.0))
                    short_ret += w * r_i
                    new_sw[s] = w * (1.0 + r_i)
                s_unit_denom = 1.0 + (short_ret / s_tot)
                if s_unit_denom > 1e-6 and new_sw:
                    self.shadow_short_w = {s: w / s_unit_denom for s, w in new_sw.items()}

        return float(port_ret - short_ret)

    def _shadow_rebalance_day(self, slice: Slice) -> float:
        """Rebalance session as in the local simulator: old weights earn close(t-1)->open(t), costs are paid on the
        traded weight at the open, new weights earn open(t)->close(t). Includes short sleeve when active."""
        def leg(s, use_open_base: bool):
            if not slice.bars.contains_key(s):
                return 0.0
            bar = slice.bars[s]
            o, c = float(bar.open), float(bar.close)
            if use_open_base:
                r = c / o - 1.0 if (o > 0.0 and c > 0.0) else 0.0
            else:
                p = self.shadow_prev_px.get(s)
                r = o / p - 1.0 if (p and o > 0.0) else 0.0
            return float(np.clip(r, -0.95, 5.0))

        overnight_l = {s: w * (1.0 + leg(s, False)) for s, w in self.shadow_prev_w.items()}
        r_on_l = sum(overnight_l.values()) - sum(self.shadow_prev_w.values())
        g_on_l = 1.0 + r_on_l
        drifted_l = {s: v / g_on_l for s, v in overnight_l.items()} if g_on_l > 1e-6 else {}
        cost_l = sum(
            abs(self.shadow_w.get(s, 0.0) - drifted_l.get(s, 0.0)) * self._cost_rt_bps(s) / 2.0 / 1e4
            for s in set(self.shadow_w) | set(drifted_l)
        )

        # Short sleeve overnight & turnover cost
        r_on_s = 0.0
        cost_s = 0.0
        if self.shadow_prev_short_w or self.shadow_short_w:
            overnight_s = {s: w * (1.0 + leg(s, False)) for s, w in self.shadow_prev_short_w.items()}
            r_on_s = sum(overnight_s.values()) - sum(self.shadow_prev_short_w.values())
            prev_s_tot = sum(self.shadow_prev_short_w.values())
            s_on_denom = (1.0 + r_on_s / prev_s_tot) if prev_s_tot > 1e-9 else 1.0
            drifted_s = {s: v / s_on_denom for s, v in overnight_s.items()} if s_on_denom > 1e-6 else {}
            cost_s = sum(
                abs(self.shadow_short_w.get(s, 0.0) - drifted_s.get(s, 0.0)) * self._cost_rt_bps(s) / 2.0 / 1e4
                for s in set(self.shadow_short_w) | set(drifted_s)
            )

        g_on = max(1.0 + r_on_l - r_on_s, 0.0)
        new_w = {s: w * (1.0 + leg(s, True)) for s, w in self.shadow_w.items()}
        r_id_l = sum(new_w.values()) - sum(self.shadow_w.values())
        g_id_l = 1.0 + r_id_l
        if g_id_l > 1e-6:
            self.shadow_w = {s: v / g_id_l for s, v in new_w.items()}

        r_id_s = 0.0
        if self.shadow_short_w:
            new_sw = {s: w * (1.0 + leg(s, True)) for s, w in self.shadow_short_w.items()}
            r_id_s = sum(new_sw.values()) - sum(self.shadow_short_w.values())
            cur_s_tot = sum(self.shadow_short_w.values())
            s_id_denom = (1.0 + r_id_s / cur_s_tot) if cur_s_tot > 1e-9 else 1.0
            if s_id_denom > 1e-6:
                self.shadow_short_w = {s: v / s_id_denom for s, v in new_sw.items()}

        for s in set(self.shadow_w) | set(self.shadow_short_w):
            if slice.bars.contains_key(s) and float(slice.bars[s].close) > 0.0:
                self.shadow_prev_px[s] = float(slice.bars[s].close)
        self.shadow_prev_w = {}
        self.shadow_prev_short_w = {}
        g_id = 1.0 + r_id_l - r_id_s - cost_l - cost_s
        return float(g_on * g_id - 1.0)

    def _update_causal_risk_state(self, r_u: float, r_spy: float, r_iwm: float) -> None:
        """Advance all causal Layer 2 (S_port) and Layer 3 (EWMA vols, rolling beta, CPPI) for session t+1."""
        lam = self.EWMA_LAM

        # 1. Shadow unscaled equity & S_port(t+1)
        self.eq_u *= (1.0 + r_u)
        if self.eq_u_ema50 is None:
            self.eq_u_ema50 = self.eq_u
            self.eq_u_ema100 = self.eq_u
        else:
            self.eq_u_ema50 = (2.0 / 51.0) * self.eq_u + (49.0 / 51.0) * self.eq_u_ema50
            self.eq_u_ema100 = (2.0 / 101.0) * self.eq_u + (99.0 / 101.0) * self.eq_u_ema100

        s_port_raw = 0.5 * float(self.eq_u < self.eq_u_ema50) + 0.5 * float(self.eq_u < self.eq_u_ema100)
        a_p = 2.0 / (self.PORT_EMA_SPAN + 1.0)
        self.s_port_ema = s_port_raw if self.s_port_ema is None else (a_p * s_port_raw + (1.0 - a_p) * self.s_port_ema)
        self.s_port = float(self.s_port_ema)

        # 2. Causal EWMA long vol for session t+1
        self.ewma_var_long = lam * self.ewma_var_long + (1.0 - lam) * (r_u ** 2)
        self.sigma_long_ewma = float(math.sqrt(252.0 * self.ewma_var_long))

        # 3. Causal IWM alpha return & EWMA vol (using prior-session beta_iwm!)
        if np.isfinite(r_iwm):
            alpha_iwm = r_u - self.beta_iwm * r_iwm
            self.ewma_var_alpha_iwm = lam * self.ewma_var_alpha_iwm + (1.0 - lam) * (alpha_iwm ** 2)
            self.sigma_alpha_iwm = float(math.sqrt(252.0 * self.ewma_var_alpha_iwm))
            self.eq_alpha_iwm *= max(1.0 + alpha_iwm, 0.05)
            if self.eq_alpha_iwm_ema50 is None:
                self.eq_alpha_iwm_ema50 = self.eq_alpha_iwm
                self.eq_alpha_iwm_ema100 = self.eq_alpha_iwm
            else:
                self.eq_alpha_iwm_ema50 = (2.0 / 51.0) * self.eq_alpha_iwm + (49.0 / 51.0) * self.eq_alpha_iwm_ema50
                self.eq_alpha_iwm_ema100 = (2.0 / 101.0) * self.eq_alpha_iwm + (99.0 / 101.0) * self.eq_alpha_iwm_ema100
            s_a_raw = 0.5 * float(self.eq_alpha_iwm < self.eq_alpha_iwm_ema50) + 0.5 * float(self.eq_alpha_iwm < self.eq_alpha_iwm_ema100)
            self.s_alpha_iwm_ema = s_a_raw if self.s_alpha_iwm_ema is None else (a_p * s_a_raw + (1.0 - a_p) * self.s_alpha_iwm_ema)
            self.s_alpha_iwm = float(self.s_alpha_iwm_ema)

            # Update 63d causal rolling beta vs IWM for next session (t+1)
            self.ru_iwm_pairs.append((r_u, r_iwm))
            if len(self.ru_iwm_pairs) >= self.BETA_MIN_OBS:
                arr = np.array(self.ru_iwm_pairs, dtype=float)
                p_arr, b_arr = arr[:, 0], arr[:, 1]
                vb = float(np.var(b_arr))
                if vb > 1e-14:
                    cov = float(np.mean((p_arr - p_arr.mean()) * (b_arr - b_arr.mean())))
                    self.beta_iwm = float(np.clip(cov / vb, self.beta_clip_lo, self.BETA_CLIP_HI))

        # 4. Causal Cap-Matched alpha return & EWMA vol (using active w_spy_cm, w_iwm_cm!)
        if np.isfinite(r_spy) and np.isfinite(r_iwm):
            prev_sigma_alpha_cm = self.sigma_alpha_cm
            r_cm = self.w_spy_cm * r_spy + self.w_iwm_cm * r_iwm
            alpha_cm = r_u - r_cm
            self.ewma_var_alpha_cm = lam * self.ewma_var_alpha_cm + (1.0 - lam) * (alpha_cm ** 2)
            self.sigma_alpha_cm = float(math.sqrt(252.0 * self.ewma_var_alpha_cm))

            # 5. Shadow V3_3 equity & causal alpha-CPPI multiplier for session t+1 (uses prior sigma_alpha_cm!)
            if self.uses_cppi:
                g_v33_tgt = float(np.clip(0.08 / max(prev_sigma_alpha_cm, 1e-6), 0.25, 1.0))
                if self.shadow_v33_g is None or abs(g_v33_tgt - self.shadow_v33_g) >= self.SCALE_DEADBAND - 1e-12:
                    self.shadow_v33_g = g_v33_tgt
                r_v33 = self.shadow_v33_g * alpha_cm
                self.shadow_v33_eq *= (1.0 + r_v33)
                self.shadow_v33_peak = max(self.shadow_v33_peak, self.shadow_v33_eq)
                dd = self.shadow_v33_eq / self.shadow_v33_peak - 1.0
                x = float(np.clip((dd - self.CPPI_DD_LO) / (self.CPPI_DD_HI - self.CPPI_DD_LO), 0.0, 1.0))
                self.cppi_mult = self.CPPI_FLOOR + (1.0 - self.CPPI_FLOOR) * x

    def _refresh_macro_dual_stress(self) -> None:
        """Finalize causal S_macro & S_dual once per session from closes <= t-1."""
        today = self.time.date()
        if self.last_macro_eval_date == today:
            return
        self.last_macro_eval_date = today

        spy_arr = np.array(self.spy_closes, dtype=float)
        iwm_arr = np.array(self.iwm_closes, dtype=float)

        f_spy_200 = float(spy_arr[-1] < spy_arr[-200:].mean()) if len(spy_arr) >= 200 else 0.0
        f_iwm_200 = float(iwm_arr[-1] < iwm_arr[-200:].mean()) if len(iwm_arr) >= 200 else 0.0
        f_spy_50 = float(spy_arr[-1] < spy_arr[-50:].mean()) if len(spy_arr) >= 50 else 0.0
        f_iwm_50 = float(iwm_arr[-1] < iwm_arr[-50:].mean()) if len(iwm_arr) >= 50 else 0.0

        f_vix9d = (
            float((self.vix9d_val / self.vix_val) > 1.02)
            if (np.isfinite(self.vix9d_val) and np.isfinite(self.vix_val) and self.vix_val > 0)
            else 0.0
        )
        f_vix3m = (
            float((self.vix_val / self.vix3m_val) > 1.00)
            if (np.isfinite(self.vix_val) and np.isfinite(self.vix3m_val) and self.vix3m_val > 0)
            else 0.0
        )
        f_breadth = float(self.latest_breadth200 < self.BREADTH_THRESHOLD) if np.isfinite(self.latest_breadth200) else 0.0

        s_macro_raw = (
            0.20 * f_spy_200
            + 0.15 * f_iwm_200
            + 0.10 * f_spy_50
            + 0.10 * f_iwm_50
            + 0.15 * f_vix9d
            + 0.15 * f_vix3m
            + 0.15 * f_breadth
        )
        a_m = 2.0 / (self.MACRO_EMA_SPAN + 1.0)
        self.s_macro_ema = s_macro_raw if self.s_macro_ema is None else (a_m * s_macro_raw + (1.0 - a_m) * self.s_macro_ema)
        self.s_macro = float(self.s_macro_ema)
        self.s_dual = float(np.clip(self.W_MACRO * self.s_macro + self.W_PORT * self.s_port, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Daily Open Execution: Monthly Rebalance, Scale Deadband, Hedge & BIL
    # ------------------------------------------------------------------
    def _compute_target_scale_and_hedges(self, w_spy_cm: float, w_iwm_cm: float):
        """Return (g_target, h_spy_fn, h_iwm_fn, hedge_frac) from strictly causal state."""
        rm = self.cfg["risk_mode"]
        st = self.cfg["sigma_target"]
        lmin, lmax = self.cfg["l_min"], self.cfg["l_max"]
        sig_unh = max(self.sigma_long_ewma, self.GARCH_MULT * self.vol_garch_spy)

        hf = 1.0
        if rm == "unscaled":
            g_target = 1.0
        elif rm == "long_only":
            g_target = float(np.clip((st / max(sig_unh, 1e-6)) * (1.0 - self.REGIME_CUT * self.s_dual), lmin, lmax))
        elif rm == "beta_neutral_iwm":
            g_base = float(np.clip(st / max(self.sigma_alpha_iwm, 1e-6), lmin, lmax))
            if self.alpha_trend_cut > 0.0:
                g_target = float(np.clip(g_base * (1.0 - self.alpha_trend_cut * self.s_alpha_iwm), lmin, lmax))
            else:
                g_target = g_base
        elif rm == "beta_neutral_cm":
            g_target = float(np.clip(st / max(self.sigma_alpha_cm, 1e-6), lmin, lmax))
        elif rm == "dyn_hedged_cm":
            hf = float(np.clip(self.H_FLOOR + (1.0 - self.H_FLOOR) * self.s_dual, 0.0, 1.0))
            eff = math.sqrt(self.sigma_alpha_cm ** 2 + ((1.0 - hf) * sig_unh) ** 2)
            g_target = float(np.clip(st / max(eff, 1e-6), lmin, lmax))
        elif rm == "cppi_cm":
            g_v33 = float(np.clip(st / max(self.sigma_alpha_cm, 1e-6), 0.25, lmax))
            g_target = float(np.clip(g_v33 * self.cppi_mult, lmin, lmax))
        else:
            g_target = 1.0

        hm = self.cfg["hedge_mode"]

        def hedges_for(scale_val: float):
            if hm == "iwm_beta":
                h_s, h_i = 0.0, scale_val * self.beta_iwm
            elif hm == "cap_matched":
                h_s, h_i = scale_val * w_spy_cm, scale_val * w_iwm_cm
            elif hm == "cap_matched_dyn":
                h_s, h_i = scale_val * hf * w_spy_cm, scale_val * hf * w_iwm_cm
            else:
                h_s, h_i = 0.0, 0.0
            return h_s, h_i

        # In strict Reg-T 2x mode, cap g cleanly so L + S + H never exceeds safe buying power
        if self.margin_mode == "reg_t" and hm != "none":
            h_s0, h_i0 = hedges_for(1.0)
            gross_per_g = 1.0 + self.short_sleeve_frac + h_s0 + h_i0
            if gross_per_g > 0.0:
                g_target = min(g_target, self.max_core_gross / gross_per_g)

        return g_target, hedges_for

    @staticmethod
    def _compute_dual_trend_overlay_target(
        closes, log_rets, vol_win: int, vol_tgt: float, max_w: float, ma50_mult: float, bear_mult: float
    ) -> float:
        """Strictly causal VolTarget + MA50/MA200 dual-trend overlay weight (uses closes <= t-1)."""
        if vol_tgt <= 0.0 or max_w <= 0.0 or len(closes) < 200 or len(log_rets) < vol_win:
            return 0.0
        vol = float(np.std(list(log_rets)[-vol_win:], ddof=1) * math.sqrt(252.0))
        if not np.isfinite(vol) or vol <= 1e-6:
            return 0.0
        w = float(np.clip(vol_tgt / max(vol, 0.05), 0.0, max_w))
        arr = list(closes)[-200:]
        px = arr[-1]
        ma200 = sum(arr) / 200.0
        ma50 = sum(arr[-50:]) / 50.0
        if px < ma200:
            w *= bear_mult
        elif px < ma50:
            w *= ma50_mult
        return float(np.clip(w, 0.0, max_w))

    def _compute_spy_overlay_target(self) -> float:
        """Strictly causal VolTarget + MA50/MA200 SPY overlay funded by idle cash (uses closes <= t-1)."""
        return self._compute_dual_trend_overlay_target(
            self.spy_closes, self.spy_log_rets, self.SPY_OVERLAY_VOL_WIN,
            self.spy_overlay_vol, self.spy_overlay_max, self.spy_overlay_ma50_mult, self.spy_overlay_bear_mult,
        )

    def _compute_gld_overlay_target(self) -> float:
        """Strictly causal VolTarget + MA50/MA200 GLD overlay funded by idle cash (uses closes <= t-1)."""
        if self.gld is None:
            return 0.0
        return self._compute_dual_trend_overlay_target(
            self.gld_closes, self.gld_log_rets, self.GLD_OVERLAY_VOL_WIN,
            self.gld_overlay_vol, self.gld_overlay_max, self.gld_overlay_ma50_mult, self.gld_overlay_bear_mult,
        )

    def _compute_overlay_targets(
        self, long_w: float, short_stock_w: float, h_spy: float, h_iwm: float, spy_ov: float, gld_ov: float
    ):
        """Return (net_spy_w, gld_w) proportionally scaled to available positive cash and margin headroom."""
        raw_net_spy = float(spy_ov) - max(0.0, float(h_spy))
        raw_gld = max(0.0, float(gld_ov)) if self.gld is not None else 0.0
        pos_spy = max(0.0, raw_net_spy)
        tot_pos_ov = pos_spy + raw_gld
        if tot_pos_ov <= 0.0:
            return (raw_net_spy, 0.0)
        extra_short_spy = max(0.0, -raw_net_spy)
        avail_cash = max(0.0, (1.0 - self.cash_reserve_frac) - long_w + short_stock_w + max(0.0, float(h_iwm)) + extra_short_spy)
        avail_margin = max(0.0, self.max_total_gross_with_sweep - long_w - short_stock_w - max(0.0, float(h_iwm)) - extra_short_spy)
        ov_cap = min(avail_cash, avail_margin)
        if tot_pos_ov > ov_cap:
            scale = ov_cap / tot_pos_ov
            gld_w = raw_gld * scale
            net_spy_w = (pos_spy * scale) if raw_net_spy >= 0.0 else raw_net_spy
        else:
            net_spy_w, gld_w = raw_net_spy, raw_gld
        return (float(net_spy_w), float(gld_w))

    def _compute_net_spy_target(
        self, long_w: float, short_stock_w: float, h_spy: float, h_iwm: float, spy_ov: float
    ) -> float:
        """Backward-compatible wrapper returning capped net SPY target (no GLD overlay)."""
        return self._compute_overlay_targets(long_w, short_stock_w, h_spy, h_iwm, spy_ov, 0.0)[0]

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

    def _check_short_stop_losses(self) -> bool:
        """Cover any single-stock short rallying >= short_stop_loss above entry price intra-month."""
        if self.short_stop_loss <= 0.0 or not self.short_entry_px:
            return False
        stopped_any = False
        for kvp in list(self.portfolio):
            s = kvp.key
            if s in self.reserved_symbols or not kvp.value.invested or kvp.value.quantity >= 0:
                continue
            ep = self.short_entry_px.get(s)
            if not (ep is not None and ep > 0.0):
                continue
            if not self.securities.contains_key(s):
                continue
            cur_px = float(self.securities[s].price or 0.0)
            if cur_px >= ep * (1.0 + self.short_stop_loss):
                self._order_to_weight(s, 0.0)
                self.base_short_targets.pop(s, None)
                self.shadow_short_w.pop(s, None)
                self.short_entry_px.pop(s, None)
                self.stopped_shorts.add(s)
                self.short_stop_count += 1
                stopped_any = True
        return stopped_any

    def _build_rescaled_short_targets(self, new_scale: float, eq: float) -> dict:
        """Preserve drifted relative short weights when rescaling; rebuild from base_short_targets if flat."""
        if self.short_sleeve_frac <= 0.0 or new_scale <= 1e-9 or not self.base_short_targets:
            return {}
        base_s_gross = sum(self.base_short_targets.values()) * self.short_sleeve_frac
        if base_s_gross <= 1e-9:
            return {}
        cur_shorts = {
            kvp.key: -float(kvp.value.holdings_value) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols and kvp.value.holdings_value < 0
            and kvp.key not in self.stopped_shorts
        }
        tot_cur = sum(cur_shorts.values())
        target_gross = base_s_gross * new_scale
        if tot_cur > 0.01:
            ratio = target_gross / tot_cur
            return {s: w * ratio for s, w in cur_shorts.items()}
        return {
            s: w * new_scale * self.short_sleeve_frac
            for s, w in self.base_short_targets.items()
            if w * new_scale * self.short_sleeve_frac > 0.0 and s not in self.stopped_shorts
        }

    def _build_rescaled_long_targets(self, new_scale: float, eq: float) -> dict:
        """Preserve drifted relative weights when rescaling; rebuild from base_targets if currently flat."""
        base_gross = sum(self.base_targets.values())
        if new_scale <= 1e-9 or base_gross <= 1e-9:
            return {}
        cur_longs = {
            kvp.key: float(kvp.value.holdings_value) / eq
            for kvp in self.portfolio
            if kvp.value.invested and kvp.key not in self.reserved_symbols and kvp.value.holdings_value > 0
        }
        tot_cur = sum(cur_longs.values())
        target_gross = base_gross * new_scale
        if tot_cur > 0.01:
            ratio = target_gross / tot_cur
            return {s: w * ratio for s, w in cur_longs.items()}
        # rescale_from_base=True (V3): re-enter from base_targets when coming out of 100% cash
        return {s: w * new_scale for s, w in self.base_targets.items() if w * new_scale > 0.0}

    # ------------------------------------------------------------------
    # 3-Phase Margin-Safe Execution: (1) Sells/Reductions -> (2) Core -> (3) BIL
    # ------------------------------------------------------------------
    def _can_trade(self, sym) -> bool:
        if not self.securities.contains_key(sym):
            return False
        sec = self.securities[sym]
        return bool(sec.is_tradable) and not sec.is_delisted and float(sec.price) > 0.0

    def _order_to_weight(self, sym, target_w: float) -> None:
        """Market-on-open order for the share difference to target_w x equity (fills at the official open, like the
        local simulator). Merged/halted names are skipped; LEAN settles a delisted holding itself."""
        if not self._can_trade(sym):
            return
        self.transactions.cancel_open_orders(sym)
        held = int(self.portfolio[sym].quantity)
        if target_w == 0.0:
            qty = -held
        else:
            qty = int(target_w * float(self.portfolio.total_portfolio_value) / float(self.securities[sym].price)) - held
        if qty != 0:
            self.market_on_open_order(sym, qty)

    def _execute_portfolio(
        self, target_longs: dict, h_spy: float, h_iwm: float, force_hedge: bool, is_rebalance: bool,
        target_shorts: dict = None, spy_overlay_w: float = 0.0, gld_overlay_w: float = 0.0,
    ) -> None:
        eq = max(float(self.portfolio.total_portfolio_value), 1.0)
        target_shorts = target_shorts or {}

        # Keep only tradeable symbols with valid seeded prices
        clean_longs = {}
        for s, w in target_longs.items():
            if self._can_trade(s):
                clean_longs[s] = float(w)
        # Re-normalize slightly if a single symbol lacked data on rebalance day
        if is_rebalance and clean_longs and len(clean_longs) < len(target_longs):
            desired_tot = sum(target_longs.values())
            clean_tot = sum(clean_longs.values())
            if clean_tot > 0.0:
                scale_fix = desired_tot / clean_tot
                clean_longs = {s: w * scale_fix for s, w in clean_longs.items()}

        clean_shorts = {}
        for s, w in target_shorts.items():
            if s not in clean_longs and self._can_trade(s) and float(w) > 0.0:
                clean_shorts[s] = float(w)
        if is_rebalance and clean_shorts and len(clean_shorts) < len(target_shorts):
            desired_sh = sum(target_shorts.values())
            clean_sh = sum(clean_shorts.values())
            if clean_sh > 0.0:
                scale_fix = desired_sh / clean_sh
                clean_shorts = {s: w * scale_fix for s, w in clean_shorts.items()}

        planned_long_w = sum(clean_longs.values())
        planned_short_w = sum(clean_shorts.values())
        net_spy_w, gld_w = self._compute_overlay_targets(
            planned_long_w, planned_short_w, h_spy, h_iwm, spy_overlay_w, gld_overlay_w
        )
        tot_long_w = planned_long_w + max(0.0, net_spy_w) + max(0.0, gld_w)
        tot_short_w = planned_short_w + max(0.0, -net_spy_w) + max(0.0, h_iwm)
        target_bil = self._compute_safe_bil_weight(tot_long_w, tot_short_w)
        spy_db = self.spy_overlay_deadband if self.spy_overlay_vol > 0.0 else self.hedge_deadband

        # --- Phase A: Liquidations & Exposure Reductions FIRST (free cash & margin) ---
        for kvp in self.portfolio:
            s = kvp.key
            if kvp.value.invested and s not in self.reserved_symbols and s not in clean_longs and s not in clean_shorts:
                self._order_to_weight(s, 0.0)

        # Reduce BIL first if we need margin/cash for core portfolio or SPY/GLD overlay
        if self.cash_etf is not None and self.securities.contains_key(self.cash_etf):
            cur_bil = float(self.portfolio[self.cash_etf].holdings_value) / eq
            if cur_bil > target_bil + self.sweep_deadband or (target_bil <= 1e-6 and cur_bil > 0.001):
                if target_bil <= 1e-6:
                    self._order_to_weight(self.cash_etf, 0.0)
                else:
                    self._order_to_weight(self.cash_etf, target_bil)

        # Cover/reduce excess SPY, GLD & IWM legs first
        self._apply_signed_leg(self.spy, net_spy_w, eq, force_hedge, spy_db, reduce_only=True)
        if self.gld is not None:
            self._apply_signed_leg(self.gld, gld_w, eq, force_hedge, self.gld_overlay_deadband, reduce_only=True)
        self._apply_hedge_leg(self.iwm, h_iwm, eq, force_hedge, reduce_only=True)

        # Partial sells on overweight long equities
        buys = []
        for s, target_w in clean_longs.items():
            cur_w = float(self.portfolio[s].holdings_value) / eq if self.portfolio.contains_key(s) else 0.0
            clipped_w = self._adv_clipped_weight(s, cur_w, target_w, eq)
            dw = clipped_w - cur_w
            if dw <= -self.equity_trade_min_dw:
                self._order_to_weight(s, clipped_w)
            elif dw >= self.equity_trade_min_dw:
                buys.append((s, clipped_w))

        # Partial covers on overweight short equities (negative target weights)
        short_opens = []
        for s, target_pos_w in clean_shorts.items():
            cur_w = float(self.portfolio[s].holdings_value) / eq if self.portfolio.contains_key(s) else 0.0
            clipped_neg_w = self._adv_clipped_weight(s, cur_w, -target_pos_w, eq)
            dw = clipped_neg_w - cur_w
            if dw >= self.equity_trade_min_dw:
                # Covering part or all of an overweight short reduces risk -> Phase A
                self._order_to_weight(s, clipped_neg_w)
            elif dw <= -self.equity_trade_min_dw:
                short_opens.append((s, clipped_neg_w))

        # --- Phase B: Core Strategy Buys, Short Entries, SPY Overlay & Short Hedge Increases ---
        for s, clipped_w in buys:
            self._order_to_weight(s, clipped_w)

        for s, clipped_neg_w in short_opens:
            self._order_to_weight(s, clipped_neg_w)

        self._apply_signed_leg(self.spy, net_spy_w, eq, force_hedge, spy_db, reduce_only=False)
        if self.gld is not None:
            self._apply_signed_leg(self.gld, gld_w, eq, force_hedge, self.gld_overlay_deadband, reduce_only=False)
        self._apply_hedge_leg(self.iwm, h_iwm, eq, force_hedge, reduce_only=False)

        # --- Phase C: Idle Cash Sweep into BIL/SHV LAST ---
        if self.cash_etf is not None and self.securities.contains_key(self.cash_etf) and self.securities[self.cash_etf].price > 0.0:
            cur_bil = float(self.portfolio[self.cash_etf].holdings_value) / eq
            if target_bil > cur_bil + self.sweep_deadband:
                self._order_to_weight(self.cash_etf, target_bil)

    def _execute_hedge_and_sweep(
        self, h_spy: float, h_iwm: float, force_hedge: bool,
        spy_overlay_w: float = 0.0, force_spy: bool = None, force_iwm: bool = None,
        gld_overlay_w: float = 0.0, force_gld: bool = None,
    ) -> None:
        eq = max(float(self.portfolio.total_portfolio_value), 1.0)
        f_spy = force_hedge if force_spy is None else force_spy
        f_gld = force_hedge if force_gld is None else force_gld
        f_iwm = force_hedge if force_iwm is None else force_iwm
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
        net_spy_w, gld_w = self._compute_overlay_targets(
            cur_long_w, cur_sh_stock_w, h_spy, h_iwm, spy_overlay_w, gld_overlay_w
        )
        tot_long_w = cur_long_w + max(0.0, net_spy_w) + max(0.0, gld_w)
        tot_short_w = cur_sh_stock_w + max(0.0, -net_spy_w) + max(0.0, h_iwm)
        target_bil = self._compute_safe_bil_weight(tot_long_w, tot_short_w)
        spy_db = self.spy_overlay_deadband if self.spy_overlay_vol > 0.0 else self.hedge_deadband

        if self.cash_etf is not None and self.securities.contains_key(self.cash_etf):
            cur_bil = float(self.portfolio[self.cash_etf].holdings_value) / eq
            if cur_bil > target_bil + self.sweep_deadband or (target_bil <= 1e-6 and cur_bil > 0.001):
                if target_bil <= 1e-6:
                    self._order_to_weight(self.cash_etf, 0.0)
                else:
                    self._order_to_weight(self.cash_etf, target_bil)

        self._apply_signed_leg(self.spy, net_spy_w, eq, f_spy, spy_db, reduce_only=True)
        if self.gld is not None:
            self._apply_signed_leg(self.gld, gld_w, eq, f_gld, self.gld_overlay_deadband, reduce_only=True)
        self._apply_hedge_leg(self.iwm, h_iwm, eq, f_iwm, reduce_only=True)
        self._apply_signed_leg(self.spy, net_spy_w, eq, f_spy, spy_db, reduce_only=False)
        if self.gld is not None:
            self._apply_signed_leg(self.gld, gld_w, eq, f_gld, self.gld_overlay_deadband, reduce_only=False)
        self._apply_hedge_leg(self.iwm, h_iwm, eq, f_iwm, reduce_only=False)

        if self.cash_etf is not None and self.securities.contains_key(self.cash_etf) and self.securities[self.cash_etf].price > 0.0:
            cur_bil = float(self.portfolio[self.cash_etf].holdings_value) / eq
            if target_bil > cur_bil + self.sweep_deadband:
                self._order_to_weight(self.cash_etf, target_bil)

    def _apply_signed_leg(
        self, sym, target_w: float, eq: float, force: bool, deadband: float, reduce_only: bool
    ) -> None:
        if not self.securities.contains_key(sym) or self.securities[sym].price <= 0.0:
            return
        target_w = float(target_w)
        cur_w = float(self.portfolio[sym].holdings_value) / eq if self.portfolio.contains_key(sym) else 0.0
        diff = target_w - cur_w
        if not force and abs(diff) < deadband - 1e-12:
            return
        if abs(target_w) <= 1e-6:
            if reduce_only and abs(cur_w) > 1e-4:
                self._order_to_weight(sym, 0.0)
            return
        is_reduction = abs(target_w) < abs(cur_w) - 0.0025
        if reduce_only:
            if is_reduction:
                self._order_to_weight(sym, target_w)
        elif (not is_reduction) and abs(diff) > 0.0025:
            self._order_to_weight(sym, target_w)

    def _apply_hedge_leg(self, sym, target_short_w: float, eq: float, force: bool, reduce_only: bool) -> None:
        if not self.securities.contains_key(sym) or self.securities[sym].price <= 0.0:
            return
        target_short_w = max(0.0, float(target_short_w))
        cur_w = float(self.portfolio[sym].holdings_value) / eq
        cur_short_w = max(0.0, -cur_w)
        diff = target_short_w - cur_short_w
        if not force and abs(diff) < self.hedge_deadband - 1e-12:
            return
        if target_short_w <= 1e-6:
            if reduce_only and abs(cur_w) > 1e-4:
                self._order_to_weight(sym, 0.0)
            return
        if reduce_only and diff < -0.0025:
            self._order_to_weight(sym, -target_short_w)
        elif (not reduce_only) and diff > 0.0025:
            self._order_to_weight(sym, -target_short_w)

    def _compute_safe_bil_weight(self, long_w: float, hedge_w: float) -> float:
        """Sweep idle cash/short collateral into BIL/SHV while preserving positive cash & margin cushion."""
        if self.cash_etf is None:
            return 0.0
        cash_cap = max(0.0, (1.0 - self.cash_reserve_frac) - long_w + hedge_w)
        margin_cap = max(0.0, self.max_total_gross_with_sweep - long_w - hedge_w)
        return float(min(cash_cap, margin_cap, self.max_bil_weight))

    def _adv_clipped_weight(self, sym, cur_w: float, target_w: float, eq: float) -> float:
        adv = float(self.base_adv20.get(sym, 0.0) or self.base_short_adv20.get(sym, 0.0))
        if adv > 0.0 and eq > 0.0:
            max_dw = (self.ADV_PARTICIPATION_CAP * adv) / eq
            return cur_w + float(np.clip(target_w - cur_w, -max_dw, max_dw))
        return float(target_w)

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
    # Math & Safe Extraction Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _num(val, default: float = np.nan) -> float:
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

    @staticmethod
    def _int_code(val, default: int = -1) -> int:
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except Exception:
            s = str(val)
            return int(s) if s.isdigit() else default

    @staticmethod
    def _pos(val) -> float:
        f = ProjectTridentV3._num(val, np.nan)
        return f if (np.isfinite(f) and f > 0.0) else np.nan

    @classmethod
    def _stmt(cls, obj, attrs: tuple, periods: tuple, allow_zero: bool = True, allow_bare: bool = True) -> float:
        if obj is None:
            return np.nan
        for attr in attrs:
            field = getattr(obj, attr, None)
            if field is None:
                continue
            for per in periods:
                v = cls._num(getattr(field, per, None))
                if np.isfinite(v) and (allow_zero or v != 0.0):
                    return v
            if allow_bare:
                v = cls._num(field)
                if np.isfinite(v) and (allow_zero or v != 0.0):
                    return v
        return np.nan

    @classmethod
    def _stmt_period(cls, obj, attrs: tuple, per: str, allow_zero: bool = True) -> float:
        """Strict single-period read: never falls back to bare MultiPeriodField.value."""
        return cls._stmt(obj, attrs, (per,), allow_zero=allow_zero, allow_bare=False)

    @staticmethod
    def _date_ord(obj, periods: tuple, allow_bare: bool = False):
        if obj is None:
            return None
        for per in periods:
            cand = getattr(obj, per, None)
            if cand is not None and hasattr(cand, "year") and cand.year >= 2000:
                return (cand.date() if hasattr(cand, "date") else cand).toordinal()
        if allow_bare and hasattr(obj, "year") and obj.year >= 2000:
            return (obj.date() if hasattr(obj, "date") else obj).toordinal()
        return None

    def _winsorize(self, s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        if x.notna().sum() < 10:
            return x
        lo, hi = x.quantile(self.WINSOR_Q), x.quantile(1.0 - self.WINSOR_Q)
        return x.clip(lo, hi)

    @staticmethod
    def _plain_z(s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        sd = x.std()
        return (x - x.mean()) / sd if (sd is not None and np.isfinite(sd) and sd > 0.0) else x * 0.0

    @staticmethod
    def _zscore_clean(x: pd.Series) -> pd.Series:
        if x.notna().sum() < 5:
            return x * np.nan
        sd = x.std()
        return ((x - x.mean()) / sd) if (sd is not None and np.isfinite(sd) and sd > 0.0) else x * np.nan

    def _zscore_winsor(self, s: pd.Series) -> pd.Series:
        return self._zscore_clean(self._winsorize(s))

    def _blended_z(self, df: pd.DataFrame, col: str) -> pd.Series:
        x = self._winsorize(df[col])
        zu = self._zscore_clean(x)
        zs = x.groupby(df["sector"]).transform(
            lambda v: ((v - v.mean()) / v.std()) if (v.notna().sum() >= 5 and np.isfinite(v.std()) and v.std() > 0) else v * np.nan
        ).fillna(zu)
        return (self.SECTOR_WEIGHT * zs + (1.0 - self.SECTOR_WEIGHT) * zu).clip(-4.0, 4.0)

    def _cap_weights(
        self, raw_w: pd.Series, tier: pd.Series, sector: pd.Series, gross: float = 1.0,
        cap_lm_override: float = None, cap_small_override: float = None, cap_sector_override: float = None,
    ) -> pd.Series:
        w = raw_w.clip(lower=0.0).astype(float)
        if w.sum() <= 0.0:
            return w * 0.0
        w = w / w.sum() * gross
        c_sm = self.cap_small if cap_small_override is None else cap_small_override
        c_lm = self.cap_lm if cap_lm_override is None else cap_lm_override
        c_sec = self.cap_sector if cap_sector_override is None else cap_sector_override
        ncap = pd.Series(
            np.where(tier.reindex(w.index).astype(str).str.startswith("small"), c_sm, c_lm) * gross,
            index=w.index,
        )
        scap = c_sec * gross
        sec = sector.reindex(w.index)
        for _ in range(50):
            w = np.minimum(w, ncap)
            sec_tot = w.groupby(sec).transform("sum")
            over = sec_tot > scap + 1e-12
            if over.any():
                w[over] = w[over] * (scap / sec_tot[over])
            deficit = gross - float(w.sum())
            if deficit <= 1e-9:
                break
            sec_tot = w.groupby(sec).transform("sum")
            room = (ncap - w).clip(lower=0.0) * (sec_tot < scap - 1e-12)
            rsum = float(room.sum())
            if rsum <= 1e-12:
                break
            w = w + room / rsum * min(deficit, rsum)
        return w[w > 0.0]
