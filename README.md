# Project Trident V3 (QuantConnect LEAN)

Self-contained QuantConnect LEAN implementation of **Project Trident V3 (Amendment A3)**, defaulting to the beta-neutral flagship **`V3_2_Primary_IWM_Neutral`** with all 8 V3 mandate books switchable via QuantConnect Project Parameters.

## Why V2 Underperformed on QuantConnect (Root-Cause Fixes in V3)

1. **`AccountType.CASH` T+2/T+1 cash lockups:** In V2, liquidating and buying in the same rebalance caused unsettled-cash rejections, stranding ~35–50% of equity in cash (cutting realized vol in half to ~11.4% and beta to 0.585). **Fixed:** V3 uses `AccountType.MARGIN` with 3-phase margin-freeing order sequencing (exits/reductions → core longs & hedges → `BIL` cash sweep last).
2. **`DataNormalizationMode.RAW` split corruption:** In V2, `history()` returned raw prices, turning stock splits (NVDA, AAPL, AMZN, TSLA, AVGO) into fake -75% to -95% crashes that corrupted momentum, volatility, and drawdown screens. **Fixed:** V3 runs `DataNormalizationMode.ADJUSTED` across all feeds and tracks `c.adjusted_price` with a live split-factor continuity guard.
3. **Top-800 dollar-volume truncation:** V2 cut off nearly the entire small/mid-cap value universe (~32% small, ~39% mid in local V3). **Fixed:** V3 tracks daily adjusted prices for the full ~2,000-stock PIT US common-stock universe (`country_id == "USA"`, primary common shares, no ADRs/ETFs, `$3` price floor, `$2M` small / `$10M` mid-large ADV20) inside lightweight `coarse_selection`, scores all ~2,000 names monthly in `fine_selection`, and subscribes LEAN only to the ~50–60 selected + held equities.
4. **Day-1 missing `has_data` drops:** V2 silently skipped newly added monthly equities that had no daily bar yet at 9:31 AM. **Fixed:** V3 attaches `FuncSecuritySeeder(self.get_last_known_prices)` so every newly selected security is immediately seeded and tradeable on rebalance morning.
5. **Inverted dilution & mis-specified penalties:** V2 computed dilution backwards (`12m/3m - 1`), penalized high gross margin across all sectors (hurting quality compounders), and used net-debt/EBITDA for operating leverage. **Fixed:** V3 implements exact `Phase1Params.v3()` fundamentals, clean 5-metric Quality (`GPA`, `ROE`, `ROA`, `CFOA`, `-Dilution YoY`), cyclical-only peak penalties, operating-leverage z-score penalties, and demotes `fallen_growth` to diagnostic-only.

## V3 4-Layer Architecture

1. **Layer 1 — Alpha Engine (`Phase1Params.v3()`):**
   - **Value (4 metrics, min 3):** `EBIT/EV` (`E/P` for Financials), `B/P`, `FCF/EV` (`FCF/MCap` for Financials), `OCF/MCap` — 50% sector-neutral / 50% universe.
   - **Clean Quality (5 metrics, min 3):** `GPA` (`NaN` for Financials), `ROE` (`roe_z = -1.0` if `equity <= 0`), `ROA`, `CFOA`, `-Dilution YoY`.
   - **2-Tier Small-Cap Anti-Junk & Soft Penalties:** Hard-rejects true distress (`neg_equity`, `dd_504 < -80%`, `dilution_yoy > 20%`, or `gpa < 0 & ocf < 0`); soft-penalizes weaker small-cap quality/coverage/leverage, peak-cycle cyclicals, and high operating leverage.
   - **Static Factor Blend & Sizing:** `0.45 VQ + 0.40 Momentum(12-1) + 0.15 LowVol(126d)` (no regime rotation); Top-50 with rank-150 buffer (`Top-60 / buf-180` + `mom_sharpe_z` + `low_ivol_z` for `V3_2b`); `sqrt_inv_vol` weighting (`vol_63 -> vol_126 -> 0.35`, clipped `[0.12, 1.50]`); `5%` large/mid, `3%` small, `25%` sector caps; `5%` 20d ADV participation limit.
   - **Optional Phase 3 LLM:** Off by default (neutral pass-through). When `gemini_api_key` is set, screens shortlist headlines via `gemini-3.5-flash-lite` for hard trap veto + `0.25 * z(sentiment_score)`.

2. **Layer 2 — Closed-Form Causal Dual Regime (`S_dual`):**
   - `S_macro`: `EMA3` of `SPY/IWM < MA50/MA200`, CBOE `VIX9D/VIX > 1.02`, `VIX/VIX3M > 1.00`, and PIT `Breadth200 < 0.45` (shifted 1 session).
   - `S_port`: `EMA5` of shadow unscaled equity `< EMA50 / EMA100` (shifted 1 session).
   - `S_dual = clip(0.65 * S_macro + 0.35 * S_port, 0, 1)`.

3. **Layer 3 — Portfolio-Matched Causal Risk Targeting:**
   - RiskMetrics EWMA (`lam = 0.94`, `init = 15%`) alpha vol, 63d causal rolling beta vs `IWM` (`min_obs = 40`, clipped `[0.30, 1.35]`, prior `1.0`), expanding-window `GJR-GARCH(1,1)` SPY vol, `deadband = 0.04`, and `rescale_from_base = True`.

4. **Layer 4 — Native Index Hedge & Margin-Safe Cash Sweep:**
   - Short `IWM` (and/or `SPY` for cap-matched mandates) with `0.04` deadband (forced on rebalance and scale-trade days).
   - Default `margin_mode = "portfolio_margin"` (`4.0x` leverage mirroring IBKR Portfolio Margin for a `$1M` hedged account) eliminates Reg-T buying-power rejections when `L + H` reaches `2.0x–2.24x` and lets `BIL` safely sweep ~90–95% of idle cash / short collateral (`<= 3.20x` total gross, `>= 5%` positive cashbook cushion so zero margin debit interest). Optional `margin_mode = "reg_t"` enforces strict `2.0x` Reg-T with automatic gross capping.

## Local Research Benchmark (`2017-01-03` → `2026-11-30`, Total Return / `idle=tbill`, Realistic Costs)

> *Note: Per the Amendment A3 disclosure, 2024-01 through 2026-11 was inspected during V3 design; the next clean untouched holdout begins 2026-12.*

| `book_mode` | CAGR | AnnVol | Raw Sharpe | Excess Sharpe (QC) | MaxDD | Calmar | Hedge |
|:---|---:|---:|---:|---:|---:|---:|:---|
| **`V3_2_Primary_IWM_Neutral`** *(default)* | **+9.3%** | **8.1%** | **1.13** | **0.83** | **-11.8%** | **0.78** | Short `IWM` (`g * beta_iwm`) |
| `V3_2b_Def60_IWM_Neutral` | +7.2% | 7.3% | 0.99 | 0.65 | -8.3% | 0.87 | Short `IWM` (`g * beta_iwm`, 60-stock `inv_vol`) |
| `V3_3b_CapMatched_DynRegime` | +7.9% | 9.0% | 0.89 | 0.62 | -19.5% | 0.41 | Dynamic cap-matched `SPY + IWM` (`S_dual`) |
| `V3_3_CapMatched_Neutral` | +6.5% | 8.0% | 0.83 | 0.52 | -18.2% | 0.36 | Full cap-matched `SPY + IWM` |
| `V3_3c_CapMatched_AlphaCPPI` | +4.8% | 6.5% | 0.76 | 0.38 | -12.9% | 0.38 | Cap-matched + alpha-CPPI drawdown throttle |
| `V3_0_Alpha_Unscaled` | +20.2% | 25.8% | 0.84 | 0.75 | -44.0% | 0.46 | None (100% long-only unscaled alpha) |
| `V3_1_LongOnly_AllCap` | +6.1% | 7.9% | 0.79 | 0.48 | -13.5% | 0.45 | None (vol-targeted + `S_dual` cash) |
| `V3_1b_LongOnly_MidLarge` | +6.6% | 7.9% | 0.85 | 0.53 | -11.2% | 0.58 | None (mid/large-cap + `S_dual` cash) |

> *QuantConnect's "Sharpe Ratio" subtracts the dynamic Fed Funds risk-free rate (`InterestRateProvider`, ~2.9%/yr avg over 2017–2026), which corresponds to **Excess Sharpe** above (not Raw Sharpe).*

## Uploading & Configuring in QuantConnect

1. Open your Python project in **QuantConnect** and replace `main.py` with [`main.py`](main.py).
2. Optional **Project Parameters** (leave blank to use defaults):
   - `book_mode`: default `V3_2_Primary_IWM_Neutral` (any value from the table above).
   - `cash_sweep`: default `BIL` (`BIL`, `SHV`, or `NONE` for pure zero-interest testing).
   - `margin_mode`: default `portfolio_margin` (`4x` IBKR Portfolio Margin for `$1M` hedged account) or `reg_t` (`2x` strict Reg-T).
   - `gemini_api_key`: default empty (no external API calls). Set your Google AI Studio key to enable optional Phase 3 `gemini-3.5-flash-lite` headline screening.

## Disclaimer

For educational and research purposes only. Not financial or investment advice.
