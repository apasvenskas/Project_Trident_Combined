# Project Trident v2 (QuantConnect LEAN)

Self-contained QuantConnect LEAN implementation of **Project Trident v2 (Amendment A2 — `S3a_+llm_veto_sentiment`)**, a 3-phase systematic US equities strategy combining Value + Quality fundamentals, causal regime-tilted factor rotation, unlevered GARCH volatility scaling with a crash circuit breaker, and optional Gemini Flash-Lite news trap-veto scoring.

## Architecture

1. **Phase 1 — Fundamentals & Soft Traps (Jimmy)**
   - Cross-sectional Value (`EY`, `FCF Yield`, `EBIT/EV`, `B/P`) and Quality (`ROE`, `ROA`, `ROIC`, `Gross Margin`, `-Accruals`), blended 50% sector-neutral / 50% universe.
   - 2-tier small-cap screen: hard-rejects true distress/dilution (`neg_equity`, `dd < -80%`, `dilution > 20%`, or negative gross margin + negative OCF), and applies soft z-score penalties for weaker coverage/leverage/quality instead of wiping out the small-cap sleeve.
   - Continuous soft penalties for peak cyclicality and high operating leverage, plus a hard fallen-growth cooling gate.

2. **Phase 2 — Regime Rotation & Vol Scaling (Haeyun)**
   - Smooth 3-state causal regime classifier (**Bull / Chop / Bear**) rotating factor weights (`TILTS_V2`) across Value-Quality, 12-1 Momentum, and Low-Volatility (`bull: 45/40/15`, `chop: 45/30/25`, `bear: 40/20/40`).
   - Unlevered causal `GARCH(1,1)` volatility targeting (`sigma_target = 0.20`, `L_max = 1.00`, `L_min = 0.35`, `regime_mult = 1.0 / 0.90 / 0.70`) updated on a monthly rebalance cadence with an intra-month emergency crisis circuit breaker.

3. **Phase 3 — Optional LLM Trap Veto & Sentiment (Audrius)**
   - Screens the top-60 shortlist with `gemini-3.5-flash-lite` over recent `TiingoNews` headlines to veto severe permanent-impairment value traps (`is_trap_veto`) and apply a `0.5 * z(net_turnaround_score)` tilt.
   - If no `gemini_api_key` parameter is set in QuantConnect, Phase 3 cleanly falls back to neutral pass-through (`S2_phase2_full`).

4. **Portfolio Construction**
   - Top-40 selection with rank-55 turnover buffer, `5%` large/mid-cap cap, `3%` small-cap cap, `25%` sector cap, and `5%` 20-day ADV participation limit.

## Research Benchmark Performance (`2017-01-03` -> `2026-11-30`, `$1M` start, realistic costs)

- **Ending Equity:** `$4,691,217` (`+$3,691,217` / `+369.1%`)
- **CAGR / Sharpe / Excess Sharpe:** `+16.9%` / `0.81` / `0.70`
- **Max Drawdown / Calmar:** `-29.2%` / `0.58`
- **SPY Alpha (Beta):** `+5.2%` (`0.82`) | **IWM Alpha:** `+9.4%` (`t = 2.18`)

> *Note: Research figures above were produced on our local point-in-time FMP/Alpaca/FRED/Gemini cache (`amendment_A2`). In QuantConnect LEAN (`main.py`), fundamentals use Morningstar PIT data and the 3-state regime model uses a causal SPY-based proxy calibrated to the CJM3 tilts.*

## Uploading to QuantConnect

1. Create a new Python project in **QuantConnect**.
2. Replace `main.py` with [`main.py`](main.py) from this repository.
3. *(Optional)* To enable Phase 3 LLM trap-veto + sentiment scoring in live/backtest runs with Tiingo News, add a Project Parameter named `gemini_api_key` with your Google AI Studio API key. Leave it unset to run `S2_phase2_full` with zero API calls.

## Disclaimer

For educational and research purposes only. Not financial or investment advice.
