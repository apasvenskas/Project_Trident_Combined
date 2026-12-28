# region imports
from AlgorithmImports import *
import json
import math
import numpy as np
import pandas as pd
import requests
# endregion


class ScoringEngine:
    """Layer 1 cross-sectional factor scoring, anti-junk screens, capping, tranches, short sleeve & optional LLM."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def blend_tranches(self, tranche_idx: int, new_w: dict, new_adv: dict, new_tiers: dict, eligible_syms: set):
        """Combine the newly scored tranche with the carried other tranche (50/50 when rebalance_tranches=2)."""
        other_idx = 1 - tranche_idx
        if self.algo.rebalance_tranches != 2 or other_idx not in self.algo.tranche_w:
            return dict(new_w), {s: float(new_adv.get(s, 0.0)) for s in new_w}, dict(new_tiers)
        raw_other = self.algo.tranche_w.get(other_idx) or {}
        other_w = {}
        for s, w in raw_other.items():
            if w <= 0.0:
                continue
            if s in eligible_syms or (self.algo.securities.contains_key(s) and self.algo._can_trade(s)):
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
        other_adv = self.algo.tranche_adv20.get(other_idx) or {}
        adv_merged = {s: float(new_adv.get(s, other_adv.get(s, 0.0))) for s in combined}
        other_tiers = self.algo.tranche_tiers.get(other_idx) or {}
        tier_merged = dict(other_tiers)
        tier_merged.update(new_tiers)
        return combined, adv_merged, tier_merged

    def score_and_construct_targets(self, records: list, held_buf: set = None):
        df = pd.DataFrame(records)
        held_set = self.algo.held_target_symbols if held_buf is None else held_buf

        # 1. Value composite (4 metrics, min 3 valid, 50% sector / 50% universe)
        vcols = ["ey", "bp", "fcf_yield", "ocf_yield"]
        vzs = [self.algo._blended_z(df, c) for c in vcols]
        vmat = pd.concat(vzs, axis=1)
        df["value_z"] = vmat.mean(axis=1).where(vmat.notna().sum(axis=1) >= self.algo.MIN_VALUE_METRICS)

        # 2. V3 Clean Quality composite (5 metrics: GPA, ROE, ROA, CFOA, -Dilution; min 3 valid)
        gpa_z = self.algo._blended_z(df, "gpa")
        roe_z = self.algo._blended_z(df, "roe")
        roe_z = roe_z.mask(df["neg_equity"] & df["equity_valid"], self.algo.NEG_EQUITY_ROE_Z)
        roa_z = self.algo._blended_z(df, "roa")
        cfoa_z = self.algo._blended_z(df, "cfoa")
        ndil_z = self.algo._blended_z(df, "neg_dilution")
        qmat = pd.concat([gpa_z, roe_z, roa_z, cfoa_z, ndil_z], axis=1)
        df["quality_z"] = qmat.mean(axis=1).where(qmat.notna().sum(axis=1) >= self.algo.MIN_QUALITY_METRICS_V3)

        df["vq_score_raw"] = 0.5 * df["value_z"] + 0.5 * df["quality_z"]

        # 3. 2-Tier Small-Cap Anti-Junk Screen (Phase1Params.v3)
        is_small = df["cap_tier"] == "small"
        neg_both = (df["gpa"] < 0) & (df["ocf_ttm"] < 0)
        hard_junk = (
            df["neg_equity"]
            | (df["dd_504"] < self.algo.SC_DD_MIN).fillna(False)
            | (df["dilution_yoy"] > self.algo.SC_DILUTION_MAX).fillna(False)
            | neg_both.fillna(False)
        )
        small_cap_pass = (~hard_junk) | (~is_small)

        low_qual = ~(df["quality_z"] >= self.algo.SC_QUALITY_MIN)
        weak_cov = (df["debt"] > 0) & (df["int_exp"] > 0) & (df["int_cov"] < self.algo.SC_INT_COV_MIN).fillna(False)
        over_lev = (df["net_debt"] > 0) & (
            (df["netdebt_ebitda"] > self.algo.SC_NETDEBT_EBITDA_MAX).fillna(False)
            | (df["ebitda_ttm"] <= 0).fillna(False)
        )
        soft_cnt = low_qual.astype(float) + weak_cov.astype(float) + over_lev.astype(float)
        sc_soft_pen = pd.Series(
            np.where(is_small, np.minimum(self.algo.SC_SOFT_STEP * soft_cnt, self.algo.SC_SOFT_CAP), 0.0),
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
        peak_pen = self.algo.PEAK_PEN_W * peak_score.clip(0.0, 1.5)

        # 5. Soft High Operating Leverage Penalty (exact Phase1Params.v3)
        ol_cols = []
        for c in ("fixed_cost_burden", "gp_to_ebit", "dol_slope", "roa_vol_8q"):
            ol_cols.append(self.algo._zscore_winsor(df[c]))
        ol_mat = pd.concat(ol_cols, axis=1)
        op_lev_z = ol_mat.mean(axis=1).where(ol_mat.notna().sum(axis=1) >= 2)
        oplev_pen = self.algo.OPLEV_PEN_W * op_lev_z.fillna(0.0).clip(0.0, 3.0)

        df["vq_score"] = df["vq_score_raw"] - sc_soft_pen - peak_pen - oplev_pen

        # 5b. Fundamental Momentum (reward improving margin_mom & rev_growth_chg)
        if self.algo.fund_mom_weight > 0.0:
            mm_z = self.algo._zscore_winsor(df["margin_mom"]).clip(-3.0, 3.0)
            rg_z = self.algo._zscore_winsor(df["rev_growth_chg"]).clip(-3.0, 3.0)
            fm_mat = pd.concat([mm_z, rg_z], axis=1)
            fm_raw = fm_mat.mean(axis=1).where(fm_mat.notna().sum(axis=1) >= 1)
            df["vq_score"] = df["vq_score"] + self.algo.fund_mom_weight * self.algo._plain_z(fm_raw).fillna(0.0)

        # 6. Momentum & Low-Vol Factors (multi-horizon 6-1/12-1 + optional defensive blend)
        db = float(self.algo.defensive_blend)
        if db < 1.0:
            mom_12_z = self.algo._zscore_winsor(df["mom_12_1"]).clip(-4.0, 4.0)
            if self.algo.mom6_weight > 0.0 and "mom_6_1" in df.columns:
                mom_6_z = self.algo._zscore_winsor(df["mom_6_1"]).clip(-4.0, 4.0)
                mom_raw = (1.0 - self.algo.mom6_weight) * mom_12_z + self.algo.mom6_weight * mom_6_z.fillna(mom_12_z)
            else:
                mom_raw = mom_12_z
            lv_raw = self.algo._zscore_winsor(-df["vol_126"]).clip(-4.0, 4.0)
        if db > 0.0:
            df["neg_log_ivol"] = -np.log(df["ivol_126"].where(df["ivol_126"] > 0))
            df["mom_sharpe"] = df["mom_12_1"] / df["vol_126"].clip(lower=0.10)
            mom_def = self.algo._blended_z(df, "mom_sharpe")
            lv_def = self.algo._blended_z(df, "neg_log_ivol")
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
        vq_z = self.algo._plain_z(c["vq_score"])
        mom_z = self.algo._plain_z(c["mom_factor"].fillna(0.0))
        lv_z = self.algo._plain_z(c["lv_factor"].fillna(0.0))
        c["phase2_score"] = self.algo.W_VQ * vq_z + self.algo.W_MOM * mom_z + self.algo.W_LOWVOL * lv_z

        # 9. Shortlist + Optional Phase 3 Gemini Veto & Sentiment (weight=0.25 on sentiment_score)
        sl = c.sort_values(["phase2_score", "ticker"], ascending=[False, True]).head(self.algo.cfg["shortlist"]).copy()
        if self.algo.enable_llm:
            sl = self.algo._apply_gemini_veto_sentiment(sl)
        score_col = "final_score" if "final_score" in sl.columns else "phase2_score"
        sl = sl.sort_values([score_col, "ticker"], ascending=[False, True]).reset_index(drop=True)
        if sl.empty:
            return pd.Series(dtype=float), {}, {}, n_p1_pass

        # 10. Turnover-Buffered Top-N Selection + 5d entry reversal guard (never force-sells held winners)
        top_n = self.algo.cfg["top_n"]
        buf_rank = self.algo.cfg["buffer_rank"]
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
            if self.algo.rev5_cap > 0.0 and r5 is not None and np.isfinite(r5) and float(r5) > self.algo.rev5_cap:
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
        if self.algo.cfg["weighting"] == "sqrt_inv_vol":
            raw_w = 1.0 / np.sqrt(v)
        elif self.algo.cfg["weighting"] == "inv_vol":
            raw_w = 1.0 / v
        else:
            raw_w = pd.Series(1.0, index=sli.index, dtype=float)

        # 12. Iterative Single-Name & Sector Capping at gross=1.0
        base_w = self.algo._cap_weights(raw_w, sli["cap_tier"], sli["sector"], gross=1.0)
        adv_map = sli["adv20"].to_dict()
        tier_map = sli["cap_tier"].to_dict()

        # 13. Liquid Single-Stock Short Sleeve (stored on self to preserve 4-tuple return signature)
        if self.algo.short_sleeve_frac > 0.0:
            sw, s_adv = self.algo._select_short_targets(df, set(base_w.index), self.algo.held_short_symbols)
            self.algo._last_short_result = ({s: float(w) for s, w in sw.items()}, s_adv)
        else:
            self.algo._last_short_result = ({}, {})

        return base_w, adv_map, tier_map, p1_diag

    def select_short_targets(self, df: pd.DataFrame, long_syms: set, held_short_buf: set):
        """Select bottom-ranked liquid mid/large-cap anti-squeeze short basket summing to 1.0."""
        px_ok = (df["raw_px"] >= self.algo.SHORT_PRICE_FLOOR) if "raw_px" in df.columns else pd.Series(True, index=df.index)
        mask = (
            (~df["symbol"].isin(long_syms))
            & (df["mcap"] >= self.algo.SHORT_MCAP_MIN)
            & (df["adv20"] >= self.algo.SHORT_ADV_MIN)
            & px_ok
            & df["vol_126"].notna()
            & (df["vol_126"] <= self.algo.SHORT_MAX_VOL)
            & df["value_z"].notna()
            & df["quality_z"].notna()
        )
        s_df = df[mask].copy()
        if len(s_df) < 15:
            return pd.Series(dtype=float), {}

        vq_z = self.algo._plain_z(s_df["vq_score"])
        mom_z = self.algo._plain_z(s_df["mom_factor"].fillna(0.0))
        lv_z = self.algo._plain_z(s_df["lv_factor"].fillna(0.0))
        p2_s = self.algo.W_VQ * vq_z + self.algo.W_MOM * mom_z + self.algo.W_LOWVOL * lv_z

        dil_pos = self.algo._zscore_winsor(s_df["dilution_yoy"].clip(lower=0.0)).clip(0.0, 3.0).fillna(0.0)
        neg_eq = s_df["neg_equity"].fillna(False).astype(float)
        s_df["short_score"] = -p2_s + 0.20 * dil_pos + 0.15 * neg_eq

        cand_lim = min(len(s_df), self.algo.SHORT_BUF_RANK + 40)
        sl = s_df.sort_values(["short_score", "ticker"], ascending=[False, True]).head(cand_lim).reset_index(drop=True)
        top_n = min(self.algo.SHORT_TOP_N, len(sl))
        buf_rank = self.algo.SHORT_BUF_RANK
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
            if self.algo.rev5_cap > 0.0 and r5 is not None and np.isfinite(r5) and float(r5) < -self.algo.rev5_cap:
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
        name_cap = max(self.algo.SHORT_CAP_NAME, 1.0 / max(len(keep), 1) * 1.15) if len(keep) * self.algo.SHORT_CAP_NAME < 1.0 else self.algo.SHORT_CAP_NAME
        sw = self.algo._cap_weights(
            raw_w, sli["cap_tier"], sli["sector"], gross=1.0,
            cap_lm_override=name_cap, cap_small_override=name_cap, cap_sector_override=self.algo.SHORT_CAP_SECTOR,
        )
        sw_sum = float(sw.sum())
        if sw_sum > 1e-9:
            sw = sw / sw_sum
        s_adv = {s: float(val) for s, val in sli["adv20"].to_dict().items() if s in sw.index}
        return sw, s_adv

    def apply_gemini_veto_sentiment(self, sl: pd.DataFrame) -> pd.DataFrame:
        sl = sl.copy()
        sl["is_trap_veto"] = False
        sl["sentiment_score"] = 0.0
        sl["has_news"] = 0

        for idx, row in sl.iterrows():
            sym = row["symbol"]
            nsym = self.algo.news_symbols.get(sym)
            if nsym is None:
                continue
            try:
                news_hist = self.algo.history(TiingoNews, nsym, 30, Resolution.DAILY)
                if news_hist is None or news_hist.empty or "title" not in news_hist.columns:
                    continue
                titles = [str(t) for t in news_hist["title"].dropna().tail(5)]
                if not titles:
                    continue
                sl.at[idx, "has_news"] = 1
                res = self.algo._call_gemini_flash_lite(str(row["cap_tier"]), str(row["sector"]), titles)
                if res:
                    sl.at[idx, "is_trap_veto"] = bool(res.get("is_trap_veto", False))
                    sl.at[idx, "sentiment_score"] = float(np.clip(res.get("sentiment_score", 0.0), -1.0, 1.0))
            except Exception:
                continue

        sl = sl[~sl["is_trap_veto"]].copy()
        adj = self.algo._plain_z(sl["sentiment_score"].where(sl["has_news"] > 0)).fillna(0.0)
        sl["final_score"] = sl["phase2_score"] + self.algo.LLM_WEIGHT_V3 * adj
        return sl

    def call_gemini_flash_lite(self, cap_tier: str, sector: str, headlines: list) -> dict:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.algo.GEMINI_MODEL}:generateContent?key={self.algo.gemini_api_key}"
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

    def winsorize(self, s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        if x.notna().sum() < 10:
            return x
        lo, hi = x.quantile(self.algo.WINSOR_Q), x.quantile(1.0 - self.algo.WINSOR_Q)
        return x.clip(lo, hi)

    @staticmethod
    def plain_z(s: pd.Series) -> pd.Series:
        x = pd.to_numeric(s, errors="coerce")
        sd = x.std()
        return (x - x.mean()) / sd if (sd is not None and np.isfinite(sd) and sd > 0.0) else x * 0.0

    @staticmethod
    def zscore_clean(x: pd.Series) -> pd.Series:
        if x.notna().sum() < 5:
            return x * np.nan
        sd = x.std()
        return ((x - x.mean()) / sd) if (sd is not None and np.isfinite(sd) and sd > 0.0) else x * np.nan

    def zscore_winsor(self, s: pd.Series) -> pd.Series:
        return self.algo._zscore_clean(self.algo._winsorize(s))

    def blended_z(self, df: pd.DataFrame, col: str) -> pd.Series:
        x = self.algo._winsorize(df[col])
        zu = self.algo._zscore_clean(x)
        zs = x.groupby(df["sector"]).transform(
            lambda v: ((v - v.mean()) / v.std()) if (v.notna().sum() >= 5 and np.isfinite(v.std()) and v.std() > 0) else v * np.nan
        ).fillna(zu)
        return (self.algo.SECTOR_WEIGHT * zs + (1.0 - self.algo.SECTOR_WEIGHT) * zu).clip(-4.0, 4.0)

    def cap_weights(
        self, raw_w: pd.Series, tier: pd.Series, sector: pd.Series, gross: float = 1.0,
        cap_lm_override: float = None, cap_small_override: float = None, cap_sector_override: float = None,
    ) -> pd.Series:
        w = raw_w.clip(lower=0.0).astype(float)
        if w.sum() <= 0.0:
            return w * 0.0
        w = w / w.sum() * gross
        c_sm = self.algo.cap_small if cap_small_override is None else cap_small_override
        c_lm = self.algo.cap_lm if cap_lm_override is None else cap_lm_override
        c_sec = self.algo.cap_sector if cap_sector_override is None else cap_sector_override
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

