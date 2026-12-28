# region imports
from AlgorithmImports import *
# endregion
"""Configuration constants, book mandates, and parameter parsing for Project Trident V3."""


class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _per(v, q=None):
    return _NS(twelve_months=v, three_months=v if q is None else q, value=v, one_year=v)


# --- Project Trident V3 Constants & Mandate Specifications ---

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

CONFIG_CONSTANTS = {
    "PRICE_FLOOR": PRICE_FLOOR,
    "ADV_FLOOR_SMALL": ADV_FLOOR_SMALL,
    "ADV_FLOOR_MIDLARGE": ADV_FLOOR_MIDLARGE,
    "COARSE_DV_PREFILTER": COARSE_DV_PREFILTER,
    "MIN_HISTORY_BARS": MIN_HISTORY_BARS,
    "BOOTSTRAP_BARS": BOOTSTRAP_BARS,
    "BOOTSTRAP_CHUNK": BOOTSTRAP_CHUNK,
    "LARGE_CAP_MIN": LARGE_CAP_MIN,
    "SMALL_CAP_MAX": SMALL_CAP_MAX,
    "FUND_STALE_FILE_DAYS": FUND_STALE_FILE_DAYS,
    "FUND_STALE_QUARTER_DAYS": FUND_STALE_QUARTER_DAYS,
    "FLOW_KEYS": FLOW_KEYS,
    "WARMUP_SESSIONS": WARMUP_SESSIONS,
    "OPEN_ORDER_LEAD_MIN": OPEN_ORDER_LEAD_MIN,
    "COST_RT_BPS": COST_RT_BPS,
    "COST_RT_BPS_SPY": COST_RT_BPS_SPY,
    "COST_RT_BPS_IWM": COST_RT_BPS_IWM,
    "COST_RT_BPS_GLD": COST_RT_BPS_GLD,
    "CAP_LM": CAP_LM,
    "CAP_SMALL": CAP_SMALL,
    "CAP_SECTOR": CAP_SECTOR,
    "CAP_LM_TIGHT": CAP_LM_TIGHT,
    "CAP_SMALL_TIGHT": CAP_SMALL_TIGHT,
    "CAP_SECTOR_TIGHT": CAP_SECTOR_TIGHT,
    "ADV_PARTICIPATION_CAP": ADV_PARTICIPATION_CAP,
    "EQUITY_TRADE_MIN_DW": EQUITY_TRADE_MIN_DW,
    "EQUITY_TRADE_MIN_DW_MONTHLY": EQUITY_TRADE_MIN_DW_MONTHLY,
    "REV5_ENTRY_CAP_DEFAULT": REV5_ENTRY_CAP_DEFAULT,
    "HEDGE_DEADBAND": HEDGE_DEADBAND,
    "HEDGE_DEADBAND_MONTHLY": HEDGE_DEADBAND_MONTHLY,
    "SPY_OVERLAY_VOL_WIN": SPY_OVERLAY_VOL_WIN,
    "SPY_OVERLAY_DEADBAND": SPY_OVERLAY_DEADBAND,
    "GLD_OVERLAY_VOL_WIN": GLD_OVERLAY_VOL_WIN,
    "GLD_OVERLAY_DEADBAND": GLD_OVERLAY_DEADBAND,
    "SWEEP_DEADBAND": SWEEP_DEADBAND,
    "CASH_RESERVE_FRAC": CASH_RESERVE_FRAC,
    "CASH_RESERVE_FRAC_PM": CASH_RESERVE_FRAC_PM,
    "MAX_BIL_WEIGHT_PM": MAX_BIL_WEIGHT_PM,
    "SHORT_MCAP_MIN": SHORT_MCAP_MIN,
    "SHORT_ADV_MIN": SHORT_ADV_MIN,
    "SHORT_PRICE_FLOOR": SHORT_PRICE_FLOOR,
    "SHORT_MAX_VOL": SHORT_MAX_VOL,
    "SHORT_TOP_N": SHORT_TOP_N,
    "SHORT_BUF_RANK": SHORT_BUF_RANK,
    "SHORT_CAP_NAME": SHORT_CAP_NAME,
    "SHORT_CAP_SECTOR": SHORT_CAP_SECTOR,
    "SHORT_STOP_LOSS_DEFAULT": SHORT_STOP_LOSS_DEFAULT,
    "WINSOR_Q": WINSOR_Q,
    "SECTOR_WEIGHT": SECTOR_WEIGHT,
    "MIN_VALUE_METRICS": MIN_VALUE_METRICS,
    "MIN_QUALITY_METRICS_V3": MIN_QUALITY_METRICS_V3,
    "NEG_EQUITY_ROE_Z": NEG_EQUITY_ROE_Z,
    "SC_QUALITY_MIN": SC_QUALITY_MIN,
    "SC_INT_COV_MIN": SC_INT_COV_MIN,
    "SC_NETDEBT_EBITDA_MAX": SC_NETDEBT_EBITDA_MAX,
    "SC_DILUTION_MAX": SC_DILUTION_MAX,
    "SC_DD_MIN": SC_DD_MIN,
    "SC_SOFT_STEP": SC_SOFT_STEP,
    "SC_SOFT_CAP": SC_SOFT_CAP,
    "PEAK_OWN_PCT": PEAK_OWN_PCT,
    "PEAK_PEN_W": PEAK_PEN_W,
    "OPLEV_PEN_W": OPLEV_PEN_W,
    "W_VQ": W_VQ,
    "W_MOM": W_MOM,
    "W_LOWVOL": W_LOWVOL,
    "W_MACRO": W_MACRO,
    "W_PORT": W_PORT,
    "MACRO_EMA_SPAN": MACRO_EMA_SPAN,
    "PORT_EMA_SPAN": PORT_EMA_SPAN,
    "BREADTH_MIN_NAMES": BREADTH_MIN_NAMES,
    "BREADTH_THRESHOLD": BREADTH_THRESHOLD,
    "EWMA_LAM": EWMA_LAM,
    "EWMA_INIT_VOL": EWMA_INIT_VOL,
    "BETA_WIN": BETA_WIN,
    "BETA_MIN_OBS": BETA_MIN_OBS,
    "BETA_CLIP_LO": BETA_CLIP_LO,
    "BETA_CLIP_HI": BETA_CLIP_HI,
    "GARCH_REFIT_EVERY": GARCH_REFIT_EVERY,
    "GARCH_MIN_TRAIN": GARCH_MIN_TRAIN,
    "GARCH_MULT": GARCH_MULT,
    "H_FLOOR": H_FLOOR,
    "REGIME_CUT": REGIME_CUT,
    "SCALE_DEADBAND": SCALE_DEADBAND,
    "SCALE_BRAKE_DEADBAND": SCALE_BRAKE_DEADBAND,
    "CPPI_DD_HI": CPPI_DD_HI,
    "CPPI_DD_LO": CPPI_DD_LO,
    "CPPI_FLOOR": CPPI_FLOOR,
    "GEMINI_MODEL": GEMINI_MODEL,
    "LLM_WEIGHT_V3": LLM_WEIGHT_V3,
    "BOOK_CONFIGS": BOOK_CONFIGS,
}


def parse_parameters(algo) -> None:
    """Parse QuantConnect Project Parameters onto `algo` with validated defaults."""
    # Margin account fixes V2's CASH T+2 unsettled lockup and enables SPY/IWM short hedges.
    # Default "portfolio_margin" (4x leverage) mirrors IBKR Portfolio Margin on a $1M hedged book
    # so L+H up to 2.24x + full BIL collateral sweep never trigger Reg-T buying power rejections.
    margin_param = (algo.get_parameter("margin_mode") or "portfolio_margin").strip().lower()
    algo.margin_mode = "reg_t" if margin_param in ("reg_t", "regt", "2x") else "portfolio_margin"
    algo.equity_leverage = 2.0 if algo.margin_mode == "reg_t" else 4.0
    algo.max_core_gross = 1.72 if algo.margin_mode == "reg_t" else 2.60
    algo.max_total_gross_with_sweep = 1.65 if algo.margin_mode == "reg_t" else 3.20
    algo.cash_reserve_frac = algo.CASH_RESERVE_FRAC if algo.margin_mode == "reg_t" else algo.CASH_RESERVE_FRAC_PM
    algo.max_bil_weight = (1.0 - algo.CASH_RESERVE_FRAC) if algo.margin_mode == "reg_t" else algo.MAX_BIL_WEIGHT_PM
    algo.sweep_deadband = 0.02 if algo.margin_mode == "portfolio_margin" else algo.SWEEP_DEADBAND

    cost_param = (algo.get_parameter("cost_model") or "research").strip().lower()
    algo.cost_model = "none" if cost_param == "none" else "research"
    # fundamentals: "morningstar" (QuantConnect's own data) | "fmp" (the original's FMP snapshots, uploaded to
    # the Object Store as trident_fmp_<YYYY>.csv.gz by tools/export_fmp_fundamentals.py). Scoring stays dynamic.
    algo.fund_source = "fmp" if (algo.get_parameter("fundamentals") or "morningstar").strip().lower() == "fmp" else "morningstar"
    algo._fmp_years = {}       # year -> {snapshot_date: {"cik": {...}, "sym": {...}}}
    algo._fmp_missing = set()
    algo.fmp_url = (algo.get_parameter("fmp_url") or "").strip()
    # Diagnostic: publish each month's long book (tickers, largest weight first) as runtime statistics
    algo.publish_books = (algo.get_parameter("publish_books") or "off").strip().lower() == "on"
    algo._books = {}

    # --- Parse QuantConnect Project Parameters ---
    raw_mode = (algo.get_parameter("book_mode") or "V3_2_Primary_IWM_Neutral").strip()
    if raw_mode not in algo.BOOK_CONFIGS:
        algo.debug(f"Unknown book_mode '{raw_mode}', defaulting to V3_2_Primary_IWM_Neutral")
        raw_mode = "V3_2_Primary_IWM_Neutral"
    algo.book_mode = raw_mode
    algo.cfg = dict(algo.BOOK_CONFIGS[algo.book_mode])

    raw_scale_mode = (algo.get_parameter("scale_mode") or "monthly_brake").strip().lower()
    algo.scale_mode = "daily" if raw_scale_mode == "daily" else "monthly_brake"
    algo.scale_deadband = algo.SCALE_DEADBAND if algo.scale_mode == "daily" else algo.SCALE_BRAKE_DEADBAND
    algo.hedge_deadband = algo.HEDGE_DEADBAND if algo.scale_mode == "daily" else algo.HEDGE_DEADBAND_MONTHLY
    algo.equity_trade_min_dw = algo.EQUITY_TRADE_MIN_DW if algo.scale_mode == "daily" else algo.EQUITY_TRADE_MIN_DW_MONTHLY

    st_param = (algo.get_parameter("sigma_target") or "").strip()
    if st_param:
        try:
            st_val = float(st_param)
            if 0.02 < st_val <= 0.30:
                algo.cfg["sigma_target"] = st_val
            else:
                algo.debug(f"Ignoring out-of-range sigma_target='{st_param}' (expected (0.02, 0.30])")
        except ValueError:
            algo.debug(f"Ignoring invalid sigma_target='{st_param}'")

    def_default = float(algo.cfg.get("defensive_blend", 1.0 if algo.cfg["defensive_factors"] else 0.0))
    def_param = (algo.get_parameter("defensive_blend") or "").strip()
    algo.defensive_blend = def_default
    if def_param:
        try:
            dv = float(def_param)
            if 0.0 <= dv <= 1.0:
                algo.defensive_blend = dv
            else:
                algo.debug(f"Ignoring out-of-range defensive_blend='{def_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid defensive_blend='{def_param}'")

    tc_default = bool(algo.cfg.get("tight_caps", False))
    tc_param = (algo.get_parameter("tight_caps") or "").strip().lower()
    if tc_param in ("on", "true", "1", "yes"):
        algo.tight_caps = True
    elif tc_param in ("off", "false", "0", "no"):
        algo.tight_caps = False
    else:
        algo.tight_caps = tc_default
    algo.cap_lm = algo.CAP_LM_TIGHT if algo.tight_caps else algo.CAP_LM
    algo.cap_small = algo.CAP_SMALL_TIGHT if algo.tight_caps else algo.CAP_SMALL
    algo.cap_sector = algo.CAP_SECTOR_TIGHT if algo.tight_caps else algo.CAP_SECTOR

    rev5_default = float(algo.cfg.get("rev5_cap", 0.0))
    rev5_param = (algo.get_parameter("rev5_cap") or "").strip()
    algo.rev5_cap = rev5_default
    if rev5_param:
        try:
            rv = float(rev5_param)
            algo.rev5_cap = rv if rv > 0.0 else 0.0
        except ValueError:
            algo.debug(f"Ignoring invalid rev5_cap='{rev5_param}'")

    tr_default = int(algo.cfg.get("rebalance_tranches", 1))
    tr_param = (algo.get_parameter("rebalance_tranches") or "").strip()
    if tr_param in ("1", "2"):
        algo.rebalance_tranches = int(tr_param)
    else:
        algo.rebalance_tranches = 2 if tr_default == 2 else 1

    m6_default = float(algo.cfg.get("mom6_weight", 0.0))
    m6_param = (algo.get_parameter("mom6_weight") or "").strip()
    algo.mom6_weight = m6_default
    if m6_param:
        try:
            mv = float(m6_param)
            if 0.0 <= mv <= 1.0:
                algo.mom6_weight = mv
            else:
                algo.debug(f"Ignoring out-of-range mom6_weight='{m6_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid mom6_weight='{m6_param}'")

    fm_default = float(algo.cfg.get("fund_mom_weight", 0.0))
    fm_param = (algo.get_parameter("fund_mom_weight") or "").strip()
    algo.fund_mom_weight = fm_default
    if fm_param:
        try:
            fv = float(fm_param)
            if 0.0 <= fv <= 0.5:
                algo.fund_mom_weight = fv
            else:
                algo.debug(f"Ignoring out-of-range fund_mom_weight='{fm_param}' (expected [0.0, 0.5])")
        except ValueError:
            algo.debug(f"Ignoring invalid fund_mom_weight='{fm_param}'")

    sh_default = float(algo.cfg.get("short_sleeve_frac", 0.0))
    sh_param = (algo.get_parameter("short_sleeve_frac") or "").strip()
    algo.short_sleeve_frac = sh_default
    if sh_param:
        try:
            sv = float(sh_param)
            if 0.0 <= sv <= 1.0:
                algo.short_sleeve_frac = sv
            else:
                algo.debug(f"Ignoring out-of-range short_sleeve_frac='{sh_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid short_sleeve_frac='{sh_param}'")

    ss_default = float(algo.cfg.get("short_stop_loss", algo.SHORT_STOP_LOSS_DEFAULT))
    ss_param = (algo.get_parameter("short_stop_loss") or "").strip()
    algo.short_stop_loss = ss_default
    if ss_param:
        try:
            ssv = float(ss_param)
            algo.short_stop_loss = ssv if ssv > 0.0 else 0.0
        except ValueError:
            algo.debug(f"Ignoring invalid short_stop_loss='{ss_param}'")

    algo.beta_clip_lo = 0.0 if algo.short_sleeve_frac > 0.0 else algo.BETA_CLIP_LO

    atc_default = float(algo.cfg.get("alpha_trend_cut", 0.0))
    atc_param = (algo.get_parameter("alpha_trend_cut") or "").strip()
    algo.alpha_trend_cut = atc_default
    if atc_param:
        try:
            atc_val = float(atc_param)
            if 0.0 <= atc_val <= 0.75:
                algo.alpha_trend_cut = atc_val
            else:
                algo.debug(f"Ignoring out-of-range alpha_trend_cut='{atc_param}' (expected [0.0, 0.75])")
        except ValueError:
            algo.debug(f"Ignoring invalid alpha_trend_cut='{atc_param}'")

    sov_default = float(algo.cfg.get("spy_overlay_vol", 0.0))
    sov_param = (algo.get_parameter("spy_overlay_vol") or "").strip()
    algo.spy_overlay_vol = sov_default
    if sov_param:
        try:
            sov_val = float(sov_param)
            if 0.0 <= sov_val <= 0.30:
                algo.spy_overlay_vol = sov_val
            else:
                algo.debug(f"Ignoring out-of-range spy_overlay_vol='{sov_param}' (expected [0.0, 0.30])")
        except ValueError:
            algo.debug(f"Ignoring invalid spy_overlay_vol='{sov_param}'")

    som_default = float(algo.cfg.get("spy_overlay_max", 1.0 if algo.spy_overlay_vol > 0.0 else 0.0))
    som_param = (algo.get_parameter("spy_overlay_max") or "").strip()
    algo.spy_overlay_max = som_default
    if som_param:
        try:
            som_val = float(som_param)
            if 0.0 <= som_val <= 1.0:
                algo.spy_overlay_max = som_val
            else:
                algo.debug(f"Ignoring out-of-range spy_overlay_max='{som_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid spy_overlay_max='{som_param}'")

    sm50_default = float(algo.cfg.get("spy_overlay_ma50_mult", 1.00))
    sm50_param = (algo.get_parameter("spy_overlay_ma50_mult") or "").strip()
    algo.spy_overlay_ma50_mult = sm50_default
    if sm50_param:
        try:
            sm50_val = float(sm50_param)
            if 0.0 <= sm50_val <= 1.0:
                algo.spy_overlay_ma50_mult = sm50_val
            else:
                algo.debug(f"Ignoring out-of-range spy_overlay_ma50_mult='{sm50_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid spy_overlay_ma50_mult='{sm50_param}'")

    sbm_default = float(algo.cfg.get("spy_overlay_bear_mult", 0.00))
    sbm_param = (algo.get_parameter("spy_overlay_bear_mult") or "").strip()
    algo.spy_overlay_bear_mult = sbm_default
    if sbm_param:
        try:
            sbm_val = float(sbm_param)
            if 0.0 <= sbm_val <= 1.0:
                algo.spy_overlay_bear_mult = sbm_val
            else:
                algo.debug(f"Ignoring out-of-range spy_overlay_bear_mult='{sbm_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid spy_overlay_bear_mult='{sbm_param}'")

    sdb_param = (algo.get_parameter("spy_overlay_deadband") or "").strip()
    algo.spy_overlay_deadband = algo.SPY_OVERLAY_DEADBAND
    if sdb_param:
        try:
            sdb_val = float(sdb_param)
            if 0.01 <= sdb_val <= 0.50:
                algo.spy_overlay_deadband = sdb_val
            else:
                algo.debug(f"Ignoring out-of-range spy_overlay_deadband='{sdb_param}' (expected [0.01, 0.50])")
        except ValueError:
            algo.debug(f"Ignoring invalid spy_overlay_deadband='{sdb_param}'")

    gov_default = float(algo.cfg.get("gld_overlay_vol", 0.0))
    gov_param = (algo.get_parameter("gld_overlay_vol") or "").strip()
    algo.gld_overlay_vol = gov_default
    if gov_param:
        try:
            gov_val = float(gov_param)
            if 0.0 <= gov_val <= 0.30:
                algo.gld_overlay_vol = gov_val
            else:
                algo.debug(f"Ignoring out-of-range gld_overlay_vol='{gov_param}' (expected [0.0, 0.30])")
        except ValueError:
            algo.debug(f"Ignoring invalid gld_overlay_vol='{gov_param}'")

    gom_default = float(algo.cfg.get("gld_overlay_max", 0.65 if algo.gld_overlay_vol > 0.0 else 0.0))
    gom_param = (algo.get_parameter("gld_overlay_max") or "").strip()
    algo.gld_overlay_max = gom_default
    if gom_param:
        try:
            gom_val = float(gom_param)
            if 0.0 <= gom_val <= 1.0:
                algo.gld_overlay_max = gom_val
            else:
                algo.debug(f"Ignoring out-of-range gld_overlay_max='{gom_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid gld_overlay_max='{gom_param}'")

    gm50_default = float(algo.cfg.get("gld_overlay_ma50_mult", 1.00))
    gm50_param = (algo.get_parameter("gld_overlay_ma50_mult") or "").strip()
    algo.gld_overlay_ma50_mult = gm50_default
    if gm50_param:
        try:
            gm50_val = float(gm50_param)
            if 0.0 <= gm50_val <= 1.0:
                algo.gld_overlay_ma50_mult = gm50_val
            else:
                algo.debug(f"Ignoring out-of-range gld_overlay_ma50_mult='{gm50_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid gld_overlay_ma50_mult='{gm50_param}'")

    gbm_default = float(algo.cfg.get("gld_overlay_bear_mult", 0.00))
    gbm_param = (algo.get_parameter("gld_overlay_bear_mult") or "").strip()
    algo.gld_overlay_bear_mult = gbm_default
    if gbm_param:
        try:
            gbm_val = float(gbm_param)
            if 0.0 <= gbm_val <= 1.0:
                algo.gld_overlay_bear_mult = gbm_val
            else:
                algo.debug(f"Ignoring out-of-range gld_overlay_bear_mult='{gbm_param}' (expected [0.0, 1.0])")
        except ValueError:
            algo.debug(f"Ignoring invalid gld_overlay_bear_mult='{gbm_param}'")

    gdb_param = (algo.get_parameter("gld_overlay_deadband") or "").strip()
    algo.gld_overlay_deadband = algo.GLD_OVERLAY_DEADBAND
    if gdb_param:
        try:
            gdb_val = float(gdb_param)
            if 0.01 <= gdb_val <= 0.50:
                algo.gld_overlay_deadband = gdb_val
            else:
                algo.debug(f"Ignoring out-of-range gld_overlay_deadband='{gdb_param}' (expected [0.01, 0.50])")
        except ValueError:
            algo.debug(f"Ignoring invalid gld_overlay_deadband='{gdb_param}'")

    algo.uses_dual_regime = algo.cfg["risk_mode"] in ("long_only", "dyn_hedged_cm")
    algo.uses_garch = algo.cfg["risk_mode"] in ("long_only", "dyn_hedged_cm")
    algo.uses_cppi = algo.cfg["risk_mode"] == "cppi_cm"

    sweep_param = (algo.get_parameter("cash_sweep") or "BIL").strip().upper()
    algo.cash_sweep_ticker = sweep_param if sweep_param in ("BIL", "SHV") else "NONE"

    algo.gemini_api_key = (algo.get_parameter("gemini_api_key") or "").strip()
    enable_llm_param = (algo.get_parameter("enable_llm") or "").strip().lower()
    algo.enable_llm = bool(algo.gemini_api_key) and (enable_llm_param != "false")
