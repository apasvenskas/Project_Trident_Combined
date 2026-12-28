# Project Trident V3 (QuantConnect LEAN)

Self-contained QuantConnect LEAN implementation of **Project Trident V3 (Amendment A3)**, defaulting to the flagship **`V3_2_Primary_IWM_Neutral`** alpha engine with a **Causal Alpha-Sleeve Trend Brake + `MA200` Multi-Asset Portable Alpha Overlay (`SPY` + `GLD` + `BIL`)** (all 8 V3 mandate books switchable via QuantConnect Project Parameters).

> **V1 Snapshot:** The Pass 3 single-asset `SPY` Portable Alpha implementation (`16.11%` CAGR, `0.718` QC Sharpe, `1.07` true 252d raw / `0.89` excess Sharpe, `-17.8%` MaxDD, `7,767`–`7,793` orders) is preserved unchanged in [`main_v1.py`](main_v1.py).

## Project File Layout (Multi-File QuantConnect Architecture)

`main.py` is split into 6 flat, zero-circular-import modules using **composition** (strictly single-base `class ProjectTridentV3(QCAlgorithm):` for `pythonnet` CLR compatibility). Upload all 6 files to the root of your QuantConnect project:

| File | Responsibility |
|:---|:---|
| [`main.py`](main.py) | Thin `ProjectTridentV3(QCAlgorithm)` orchestrator: lifecycle (`initialize`, `coarse_selection`, `fine_selection`, `on_data`, `on_market_open`, `on_end_of_algorithm`), scheduling, diagnostics & plots |
| [`config.py`](config.py) | `_NS`/`_per` helpers, `BOOK_CONFIGS`, universe/cap/cost/risk constants (`CONFIG_CONSTANTS`), and `parse_parameters(algo)` |
| [`fundamentals.py`](fundamentals.py) | `FmpFundamental`, pure extraction helpers, and `FundamentalEngine` (Morningstar rolling 4Q/YTD TTM, exclusions, source-consistent YoY dilution, `q_hist`, price bootstrap, `ivol_126`) |
| [`scoring.py`](scoring.py) | `ScoringEngine` (Layer 1 Value/Quality/Anti-Junk/Peak/OpLev scoring, momentum/low-vol, turnover buffer, capping, 2-tranche blend, optional short sleeve & Gemini hook) |
| [`risk_overlay.py`](risk_overlay.py) | `RiskOverlayEngine` (Layers 2 & 3: shadow book, EWMA vol, 63d `IWM` beta, causal `alpha_trend_cut`, `GJR-GARCH`, `S_dual`, `SPY`/`GLD` dual-trend overlay & cash/margin budgeting) |
| [`execution.py`](execution.py) | `ResearchCostSlippage` and `ExecutionEngine` (Layer 4: 3-phase margin-safe execution, signed overlay/hedge legs, `BIL` cash sweep & intra-month short stop-losses) |

*(Legacy single-file Pass 3 backup [`main_v1.py`](main_v1.py) stays untouched for reference.)*

## December 27 2026 (Pass 5): Alpha-Sleeve Trend Brake & Un-choked `MA200` `SPY` + `GLD` Overlay

In the Pass 4 run (`Emotional Green Fox`: `14.47%` CAGR, `0.696` QC Sharpe, `1.09` raw / `0.87` excess 252d Sharpe, `vol=13.3%`, `Alpha=0.058`, `Beta=0.22`), `GLD` lifted 2022 (`+7.9%`) and 2025 (`+35.6%`) while shrinking every post-2020 drawdown (`Oct 2026: -14.5% -> -12.6%`, `2025: -10.5% -> -7.0%`, `2022-23: -11.7% -> -9.4%`). Two root causes held back Sharpe and MaxDD:
- The `-17.8%` drawdown (`2018-01-29 -> 2019-06-04`) originated inside unthrottled `V3_2` itself (Run 2 had `-18.5%` with zero overlay).
- `MA50` `0.5x` trims + tight `SPY` caps (`0.08/0.65`) pushed idle `BIL` cash drag up to `34%` and starved `2017` (`+5.1%`) / `2021` (`+21.7%`).

**Fixes applied in Pass 5:**
1. **Strictly causal alpha-sleeve trend brake (`alpha_trend_cut=0.50` default for `V3_2`, range `[0.0, 0.75]`; `0.0` disables).** Tracks `V3_2`'s own hedged alpha equity (`eq_alpha_iwm` driven by `alpha_iwm = r_u - beta_iwm * r_iwm` at `close <= t-1`) against its `EMA50` and `EMA100` (`s_alpha_iwm` smoothed via `EMA5`), scaling `g_target` down by up to `50%` (respecting `l_min`) only during stock-picking alpha drawdowns. Tested locally on `V3_2`: cuts MaxDD `-13.0% -> -8.5%` (`2018-19: -12.6% -> -8.3%`) while improving both Raw (`1.01 -> 1.06`) and Excess (`0.71 -> 0.72`) Sharpe.
2. **`MA200`-only `SPY` + `GLD` overlay defaults (eliminating `MA50` whipsaws & `34%` `BIL` drag):**
   - `SPY`: `spy_overlay_vol=0.12`, `spy_overlay_max=0.85`, `spy_overlay_ma50_mult=1.00`, `spy_overlay_bear_mult=0.00`.
   - `GLD`: `gld_overlay_vol=0.10`, `gld_overlay_max=0.65`, `gld_overlay_ma50_mult=1.00`, `gld_overlay_bear_mult=0.00`.
   - Existing proportional cash scaling automatically blends `SPY + GLD` near full deployment when both are above `MA200`, expands `SPY` up to `85%` when `GLD` is off, and expands `GLD` up to `65%` + `BIL` when `SPY` is off.
3. **Diagnostics & plots:** Logs `aCut` in `initialize()` and `V3 Summary`; plots `S_alpha` on the `Trident Risk` chart.

## December 27 2026 (Pass 4): Dual-Trend (`MA50` + `MA200`) Multi-Asset Portable Alpha (`SPY` + `GLD` + `BIL`)

Following the verified Pass 3 runs (`Upgraded Apricot Guanaco` & `Adaptable Violet Cormorant`), the two largest drawdowns (`-17.8%` in Oct 2018–Jun 2019 and `-14.5%` in Oct–Nov 2026) occurred because `SPY < MA200` alone reacted slowly to sharp pullbacks, `bear_mult=0.50` kept half the `SPY` exposure in bear markets, and the overlay held no uncorrelated non-equity asset (`vol=15.0%`).

1. **Dual-trend (`MA50` + `MA200`) strictly causal step-down** (using closes `<= t-1`, decoupled from `shadow_w` / `beta_iwm` / `sigma_alpha_iwm`):
   - `px >= MA50` and `px >= MA200`: full vol-targeted weight (`clip(vol_tgt / max(vol21, 0.05), 0, max_w)`).
   - `MA200 <= px < MA50`: multiplies weight by `*_ma50_mult` (default `0.50`).
   - `px < MA200`: multiplies weight by `*_bear_mult` (default `0.00`, full exit to `BIL`).
2. **Multi-asset Portable Alpha defaults for `V3_2_Primary_IWM_Neutral`** (other 7 books default to `0.0` unless overridden via Project Parameters):
   - `SPY`: `spy_overlay_vol=0.08`, `spy_overlay_max=0.65`, `spy_overlay_ma50_mult=0.50`, `spy_overlay_bear_mult=0.00`, `spy_overlay_deadband=0.08`.
   - `GLD` (conditionally subscribed only when `gld_overlay_vol > 0.0`, `6 bps` round-trip slippage in `research` cost mode): `gld_overlay_vol=0.06`, `gld_overlay_max=0.55`, `gld_overlay_ma50_mult=0.50`, `gld_overlay_bear_mult=0.00`, `gld_overlay_deadband=0.08`.
3. **Proportional cash- & margin-safe budgeting (`_compute_overlay_targets`).** Net long `SPY` plus `GLD` are proportionally scaled together whenever their sum exceeds available positive cash (`1 - cash_reserve_frac - long_w + short_w`) or gross margin headroom, preserving zero IBKR margin debit interest and Reg-T limits. Phase A executes `BIL`/asset reductions first, Phase B executes increases (`SPY`, `GLD`, `IWM`), and Phase C sweeps remaining idle cash into `BIL`.
4. **Updated diagnostics:** Runtime stat **`Avg SPY/GLD/IWM`** tracks `spy`, `gld`, `iwm`, `sh`, and `stops`; `V3 Summary` logs `gldOv`, `gld_days`, and `avg_GLD`; exposure chart plots `NetGLD`.

## December 22 2026 (Pass 3): Option A — Portable Alpha (`V3_2` + Causal `SPY` Trend/Vol-Target Overlay)

Following the Pass 2 cloud backtest (**6.76% CAGR / -20.6% MaxDD / 0.261 QC Sharpe / 0.42 true 252d ExSharpe**), runtime diagnostics showed `482` intra-month short stop-outs (~4/mo) from shorting `-value_z` mid/large-cap growth stocks during the 2017–2020 bull market (`17:-7.8, 18:-3.5, 19:-9.0, 20:+0.1`, compressing `avg_g` from `~0.88` to `0.72`). Morningstar TTM remained **98.5% rolling 4Q** (`2128/14/15/8` on both income and cash flows).

1. **Reverted Pass 2 regressions to restore Run 2's alpha engine.** Default `V3_2` sets `short_sleeve_frac=0.00`, `mom6_weight=0.00`, and `fund_mom_weight=0.00` (all still toggleable via Project Parameters), while keeping `tight_caps=on` (`4%/2.5%/20%`), `rev5_cap=0.15`, `monthly_brake`, `sigma_target=0.10`, conditional `CBOE` feeds, and `252d Sharpe` diagnostics.
2. **Strictly causal Portable Alpha `SPY` overlay (funded by idle `BIL` cash):**
   - `spy_overlay_vol` (default `V3_2 = 0.12`, range `[0.0, 0.30]`; `0.0` disables): targets 21-day causal `SPY` volatility using prior-session closes (`<= t-1`).
   - `spy_overlay_max` (default `V3_2 = 1.00`, range `[0.0, 1.0]`): caps the `SPY` overlay weight.
   - `spy_overlay_bear_mult` (default `V3_2 = 0.50`, range `[0.0, 1.0]`): cuts the overlay by half when `SPY_prev < MA200_prev`.
   - `spy_overlay_deadband` (default `0.08`, range `[0.01, 0.50]`): intra-month rebalance deadband.
   - Alpha-sleeve risk tracking (`shadow_w`, `beta_iwm`, `sigma_alpha_iwm`) remains fully decoupled from the `SPY` overlay.
3. **Cash- & margin-safe signed `SPY` execution.** `_compute_net_spy_target` nets the overlay against any `SPY` hedge (for cap-matched mandates) and caps net long `SPY` to available positive cash (`1 - cash_reserve_frac - long_w + short_w`) and gross margin headroom, preserving zero IBKR margin debit interest. `_apply_signed_leg` runs risk-reducing trims/exits in Phase A (with `BIL` reduction first) and increases in Phase B before sweeping residual cash to `BIL` in Phase C.
4. **Updated diagnostics:** Runtime stat **`Avg SPY/hIWM`** now tracks `spy`, `iwm`, `sh`, and `stops`; `V3 Summary` logs `spyOv`, `spy_days`, and `avg_netSPY`; exposure chart plots `NetSPY`.
5. **Local strictly causal benchmark (`V3_2` with `-1.0%/yr` Morningstar haircut + `VolTarget(12%) + MA200` `SPY` overlay):** `~16.7%` CAGR, `~14–15%` MaxDD, `~0.98–1.05+` true 252d Excess Sharpe (`~0.72–0.85` on QC's `252/365`-diluted card). *Note: Portfolio Beta moves from `~0.03` to `~0.50–0.60`.*

## December 22 2026 (Pass 2): Liquid single-stock short sleeve, multi-horizon & fundamental momentum

Building on the verified Pass 1 Morningstar diagnostics (**98.5% rolling 4Q TTM** on both income and cash flows, **7.57% CAGR / -15.2% MaxDD / true 252d vol 9.3% / 0.53 true ExSharpe / 0.35 QC Sharpe**):

1. **Reverted Pass 1 drag settings (kept what helped).** Default `V3_2` reverts `defensive_blend=0.00` and `rebalance_tranches=1` (both still overridable via Project Parameters) while keeping `tight_caps=on` (`4%/2.5%/20%`), `rev5_cap=0.15`, `monthly_brake`, `sigma_target=0.10`, conditional `CBOE` feeds, and `252d Sharpe` diagnostics.
2. **Multi-horizon momentum (`mom6_weight=0.35` default for `V3_2`).** Blends `mom_6_1` (trailing 6-1 month) with `mom_12_1` for faster adaptation across regime shifts (2018, 2020, 2026).
3. **Fundamental momentum (`fund_mom_weight=0.15` default for `V3_2`).** Rewards improving `margin_mom` and `rev_growth_chg` inside `vq_score` to avoid melting value traps during value winters (2017–2020).
4. **Liquid single-stock short sleeve (`short_sleeve_frac=0.50`, `short_stop_loss=0.25` default for `V3_2`).** Replaces half of the passive `IWM` hedge with an inverse-vol-weighted short basket of the **bottom 40 liquid mid/large-cap** names (`MCap >= $2B`, `ADV20 >= $15M`, `price >= $5`, `vol_126 <= 0.85` anti-squeeze filter, `+0.20 * dilution_pos + 0.15 * neg_equity`, `<= 3%` per short / `<= 25%` per sector inside the sleeve, `120`-rank buffer, mirror `-15%` 5-day crash deferral). Includes an intra-month **`+25%` single-short stop-loss**, unified causal L/S shadow tracking (`r_LS = r_L - s_frac * r_S`), and automatic residual `IWM` beta hedging (`beta_clip_lo = 0.0`). Set `short_sleeve_frac=0.0` to restore pure `IWM`-only hedging.
5. **New runtime diagnostic:** `Avg shortS/hIWM` reports average single-stock short weight, residual `IWM` hedge weight, and intra-month stop-loss count.

## December 22 2026 (Pass 1): Diagnostics, defensive pure-price blend, tighter caps & staggered tranches

Following the **8.78% CAGR / Beta 0.026 / 0.434 QC Sharpe / -18.5% MaxDD** cloud run (no FMP), Pass 1 adds:

1. **Removed unused `CBOE` feeds & added true 252-day Sharpe diagnostics.** `VIX`, `VIX9D`, and `VIX3M` are now subscribed **only** when `uses_dual_regime=True` (not on `V3_2`). New **`252d Sharpe`** runtime statistic and end-of-run log report true SPY-trading-day `raw`, `ex`, `cagrEx`, `rf` (from LEAN's `risk_free_interest_rate_model`), `vol`, and session count `n` to isolate any reporting/calendar gap versus LEAN's summary card.
2. **Defensive pure-price factor blend (`defensive_blend=0.50` default for `V3_2`).** Blends `V3_2`'s raw `mom_12_1` / `-vol_126` with `V3_2b`'s sector-blended, price-pure `mom_sharpe_z` (`mom_12_1 / vol_126`) and `low_ivol_z` (`-log(ivol_126)`) to cut Morningstar pick noise and momentum crashes (`0.0` = pure `V3_2`, `1.0` = pure `V3_2b`).
3. **Tighter concentration caps (`tight_caps=on` default for `V3_2`).** Single-name and sector caps tighten from `5% / 3% / 25%` to **`4% / 2.5% / 20%`** (`large-mid / small / sector`).
4. **5-day entry reversal guard (`rev5_cap=0.15` default for `V3_2`).** Defers *new* entries that jumped `> 15%` over the trailing 5 sessions (backfilling from deferred names only if needed to reach `top_n`), while never force-selling existing buffered winners. Set `rev5_cap=0` to disable.
5. **2-tranche staggered rebalancing (`rebalance_tranches=2` default for `V3_2`).** Splits into two independent `50%` half-month tranches (day `< 15` and day `>= 15`), each with its own turnover buffer (`tranche_held`), blended 50/50 at execution to cut single-day timing luck. Warm-up still collects statements once per month. Set `rebalance_tranches=1` for single monthly rebalancing.
6. **Reduced dust trades in `monthly_brake` mode.** `EQUITY_TRADE_MIN_DW_MONTHLY = 0.0010` skips tiny carried-tranche dust trades (`daily` mode keeps `0.0002`).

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
