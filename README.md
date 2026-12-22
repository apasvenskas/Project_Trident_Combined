# Project Trident V3 (QuantConnect LEAN)

Self-contained QuantConnect LEAN implementation of **Project Trident V3 (Amendment A3)**, defaulting to the beta-neutral flagship **`V3_2_Primary_IWM_Neutral`** with all 8 V3 mandate books switchable via QuantConnect Project Parameters.

## December 22 2026: Morningstar TTM, execution-cost & Sharpe upgrades (no FMP required)

Targeted fixes to run natively on QuantConnect Morningstar (`fundamentals=morningstar`) without FMP and push risk-adjusted performance toward **Sharpe >= 1.0**:

1. **Monthly+crash-brake scaling (`scale_mode=monthly_brake`, default).** Replaces noisy daily `0.04` scale / hedge deadband trading (~418 scale days, ~27k orders) with a monthly rebalance-open scale reset, a `0.18` intra-month emergency brake, and a `0.08` intra-month hedge deadband. Set `scale_mode=daily` to restore the original `0.04` daily deadband.
2. **Higher target volatility (`sigma_target=0.10` default for `V3_2`).** Raises `V3_2_Primary_IWM_Neutral` from `0.08` to `0.10` (still capped at `l_max=1.00`) so alpha excess return scales cleanly over QuantConnect's Fed Funds risk-free rate. Override anytime via the `sigma_target` project parameter (range `(0.02, 0.30]`).
3. **Eliminated double-counted IBKR fees.** Under `cost_model=research`, LEAN now sets `ConstantFeeModel(0)` alongside `ResearchCostSlippage` so IBKR's `$1.00`/order minimum is no longer charged on top of the all-in local `20/35/60 bps` research slippage. (`cost_model=none` retains IBKR's default fee model.)
4. **Tighter `BIL` short-collateral sweep.** In `portfolio_margin` mode (`4x` leverage), `CASH_RESERVE_FRAC_PM` drops from `5%` to `1.5%`, `SWEEP_DEADBAND` tightens to `0.02`, and `BIL` can sweep short-sale collateral up to `1.15x` (within the `3.20x` total gross cap). `reg_t` stays capped at `0.95x` with a `5%` cash reserve.
5. **Morningstar YTD cash-flow & 10-K fixes:**
   - Added `pe6` / `pe9` period-end date inference and fixed `pe12` inference on Q4 10-K filings (where `pe_val == pe3` previously blocked storing `pe12`).
   - Added `prefer_12m` balance-sheet / share-count period ordering when a 10-K is newer than the latest `.three_months` filing.
   - Preferred Morningstar's native TTM `valuation_ratios` / `operation_ratios` (`earning_yield`, `fcf_yield`, `cf_yield`, `roe`, `roa`) over stale annual `"ann"` fallbacks while keeping fresh reconstructed `"q4"` / `"ytd"` TTM primary.
   - Relaxed the warm-up coarse prefilter (`$1` price, `$100k` DV during warm-up only) so small caps accumulate 4+ quarters of history before becoming eligible.
   - Added new **`CF TTM q4/ytd/ann/na`** runtime statistic and log field alongside `TTM src q4/ytd/ann/na` to verify cash-flow TTM coverage directly in QuantConnect Cloud.
6. **Fixed `is_fmp` staleness check.** `file_date` (`420d`) and `period_ending_date` (`220d`) are now evaluated separately instead of short-circuiting after `file_date`.

## December 21 2026: native Morningstar rolling 4-quarter TTM fix

Local A/B testing against the research FMP dataset revealed that most of the gap between QuantConnect Morningstar (~4.9% CAGR) and the local replay (~7.8% CAGR) came from a single period-alignment bug rather than missing FMP data:

1. **Rolling 4-quarter TTM instead of annual-only `.twelve_months`.** QuantConnect's Morningstar `FinancialStatements.*.TwelveMonths` field is the annual 10-K period (updated once a year), not a rolling 4-quarter TTM—and falling back to `.value` silently leaked 3M/6M/9M periods into the same cross-section. On local V3 data, switching from rolling 4Q TTM to annual 10-K-only flows alone dropped `V3_2` from **8.89% CAGR (1.10 Sharpe)** to **6.51% CAGR (0.83 Sharpe)** (`-18.6 bp/mo`, accounting for most of the `-23 bp/mo` cloud gap).
   - **Fix:** `main.py` now accumulates standalone `three_months` quarters and `six_months` / `nine_months` / `twelve_months` YTD/FY snapshots per symbol (during warm-up and monthly selection) using strict single-period reads (never leaking `.value`), derives missing standalone quarters (including YTD-only cash flows and Q4 when `.three_months` stays on Q3), and falls back to the YTD identity (`FY_prev + YTD_curr - YTD_prev`) before using clean annual 12M only when fewer than 4 quarters exist.
   - `revenue_growth` and quarterly history (`q_hist`) now use the reconstructed rolling 4Q TTM and quarterly `period_ending_date`, with a signature-based fallback if Morningstar omits period-specific dates.
2. **Source-consistent YoY dilution.** Share counts are now tracked in separate per-source histories (`er_d`, `er_b`, `bs`, `cp`) so switching between `diluted_average_shares`, `ordinary_shares_number`, and `shares_outstanding` never creates fake dilution spikes or false buybacks.
3. **Tighter quarterly staleness.** Native Morningstar mode now flags filings stale at `220` days (aligned with the local V3 200-day `period_end` cutoff plus monthly sync cushion) instead of `420` days.
4. **New runtime diagnostic:** `TTM src q4/ytd/ann/na` reports the average per-rebalance share of stocks backed by rolling 4Q/fresh 10-K (`q4`), YTD identity (`ytd`), annual-only fallback (`ann`), or missing (`na`).
5. **No FMP required.** `fundamentals=morningstar` (default) is now self-contained; `fundamentals=fmp` remains supported unchanged as an optional override.

## December 20 2026: fixes after the 5.0% CAGR cloud run

Checked against LEAN's public source and by replaying this file on the local research data.

1. **Small trades were silently dropped.** LEAN's `minimum_order_margin_portfolio_percentage` (0.1% of equity, measured in margin) blocks every `set_holdings` trade under 0.4% of equity at 4x leverage. Daily risk scaling needs ~0.08% per stock, so longs stayed put while the IWM hedge moved. Now `0`, with explicit share quantities.
2. **Fills were at the wrong price.** Market orders sent at 9:31 on daily bars wait for that day's bar and fill at its close. The research book trades at the open. Orders now go out 20 minutes pre-open as market-on-open.
3. **Universe was about half the research size** (~1,020 eligible vs ~2,100). The `is_primary_share` flag (a missing value reads as `False`) and the primary-exchange code filter are gone; the most liquid share class per company is kept instead, and an empty market cap falls back to shares x price. **Which filter caused the loss is not yet confirmed:** read the new `Universe funnel` log lines.
4. **Splits looked like dilution.** Share counts are now split-adjusted before the year-over-year comparison.
5. **No history at the start.** Warm-up now records ~3 years of prices, share counts and statements, so dilution, peak-margin and operating-leverage inputs exist from the first rebalances.
6. **Late rebalances.** Months whose first session is a Monday, or follows a holiday, could trade one session late.
7. **Fidelity details.** Same exclusions (shells/SPACs, closed-end funds), no substitute ratios for missing EV yields, 504-session drawdown window, research-style rebalance-day return in the shadow book, merged/untradable names skipped (the PBFX error).
8. **Costs.** `cost_model=research` (default) charges the local "realistic" 20/35/60 bps round trip by cap tier as slippage, on top of IBKR fees. The earlier run had no slippage. `cost_model=none` restores that.

**What this does and does not explain.** Replayed on the local research data (no LLM), the previous file made 8.8% CAGR with LEAN's order minimum (4,821 orders vs 4,957 in the cloud), against 8.9% for the research book without LLM. So code mechanics explain little of the drop to 5.0%; the rest most likely comes from QuantConnect's stock coverage and Morningstar fundamentals. This version replays at 7.8% with full costs and 9.3% without tier costs. It has not been run in the QuantConnect cloud yet.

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
   - `cost_model`: default `research` (local realistic tier costs as slippage) or `none` (IBKR fees only).
   - `gemini_api_key`: default empty (no external API calls). Set your Google AI Studio key to enable optional Phase 3 `gemini-3.5-flash-lite` headline screening.

## Disclaimer

For educational and research purposes only. Not financial or investment advice.

### Diagnostics and findings (December 20 2026, later)
The backtest page's runtime statistics now show:
- **Avg eligible:** the average number of eligible stocks.
- **Funnel avg:** how many stocks each filter removes.
- **Avg L/M/S held, Avg gross g, Avg BIL:** average large/mid/small holdings, gross exposure and cash in BIL.
- **Year returns:** the return for each year.
- **P1 YYYY:** each factor's coverage at the year's first rebalance.

Set the parameter `publish_books=on` to also publish each January's holdings. QuantConnect cuts each value at 200 characters.

Findings from the QuantConnect run versus a local replay of this exact code on the original's FMP data:
- **Same structure:** the universe size, cap mix, exposure, hedge and factor coverage all match.
- **Same monthly pattern, lower level:** monthly returns correlate at 0.82, but QuantConnect trails by about 0.23% a month.
- **Different picks:** only about half of each January's top holdings are the same, because Morningstar and FMP report different fundamental values.
- **The gap is data, not code:** about 4.9% CAGR on QuantConnect versus 7.8% for the replay, both with research costs. No field mapping error was found.

## Running on the original's FMP fundamentals (parameter `fundamentals=fmp`)
This mode keeps selection dynamic: every month the algorithm scores and picks stocks with the same rules. The difference is that it reads each company's fundamentals, sector and market cap from the original's point-in-time FMP snapshots, not from QuantConnect's Morningstar data. Only companies in the original's universe are considered. Companies are matched by CIK, then by ticker. QuantConnect still supplies prices, volume, trading and the liquidity and history filters.

Checked locally: replaying this mode on the original's data gives 7.79% CAGR, the same as the Morningstar-path replay on FMP inputs, so the wrapper changes nothing else.

Setup:
1. **Export the data.** From the `Project_Trident_Combined_Proposal` folder, run `python <QC folder>\tools\export_fmp_fundamentals.py <QC folder>\objectstore`. The output is already in `objectstore\`: `trident_fmp_2016..2026.csv.gz`, about 35 MB.
2. **Get the files into QuantConnect,** either way:
   - **Object Store (paid organizations only):** go to Organization > Object Store, click Upload, and drop in the `.csv.gz` files at the root, so the keys are `trident_fmp_<YYYY>.csv.gz`.
   - **Free tier:** run the exporter with `--plain` and put the `.csv` files at a private direct-download link. Then set the parameter `fmp_url` to the folder URL; the algorithm downloads `<fmp_url>/trident_fmp_<YYYY>.csv`.
3. **Set the parameter** `fundamentals` to `fmp` and run. A year with no file prints `FMP fundamentals: no file for <YYYY>`.

For live trading, re-run the exporter after each month-end data refresh and upload the current year's file again before the first trading day of the new month.
