# region imports
from AlgorithmImports import *
import math
import numpy as np
from scipy.optimize import minimize
# endregion


class RiskOverlayEngine:
    """Layers 2 & 3: causal shadow book, EWMA vol, rolling beta, alpha trend brake, GARCH, S_dual & SPY/GLD overlay."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def update_garch_spy(self, last_lret: float) -> None:
        """Exact causal expanding-window GJR-GARCH(1,1) matching features/phase2_vol_scaling.py."""
        n = len(self.algo.spy_log_rets)
        if n >= self.algo.GARCH_MIN_TRAIN and (
            self.algo.garch_params is None or (n - self.algo.GARCH_MIN_TRAIN) % self.algo.GARCH_REFIT_EVERY == 0
        ):
            arr = np.array(self.algo.spy_log_rets, dtype=float)
            self.algo.garch_params = self.algo._fit_gjr_garch(arr)

        if self.algo.garch_params is not None:
            w, a, b, g = self.algo.garch_params
            ind = 1.0 if last_lret < 0.0 else 0.0
            self.algo.garch_s2 = max(1e-12, w + (a + g * ind) * (last_lret ** 2) + b * self.algo.garch_s2)
        else:
            self.algo.garch_s2 = max(1e-12, 0.94 * self.algo.garch_s2 + 0.06 * (last_lret ** 2))
        self.algo.vol_garch_spy = float(math.sqrt(252.0 * self.algo.garch_s2))

    @staticmethod
    def fit_gjr_garch(x: np.ndarray):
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

    def update_shadow_unscaled_book(self, slice: Slice) -> float:
        """Compute daily close-to-close return of the unscaled (g=1.0) base long minus short sleeve."""
        port_ret = 0.0
        new_w = {}
        rebal_day = self.algo.shadow_rebalanced_today
        self.algo.shadow_rebalanced_today = False
        if rebal_day:
            return self.algo._shadow_rebalance_day(slice)

        for s, w in self.algo.shadow_w.items():
            if w <= 0.0:
                continue
            r_i = 0.0
            if slice.bars.contains_key(s):
                bar = slice.bars[s]
                c_now = float(bar.close)
                prev_c = self.algo.shadow_prev_px.get(s)
                if prev_c is not None and prev_c > 0.0 and c_now > 0.0:
                    r_i = c_now / prev_c - 1.0
                if c_now > 0.0 and math.isfinite(c_now):
                    self.algo.shadow_prev_px[s] = c_now
            r_i = float(np.clip(r_i, -0.95, 5.0))
            port_ret += w * r_i
            new_w[s] = w * (1.0 + r_i)

        denom = 1.0 + port_ret
        if denom > 1e-6 and new_w:
            self.algo.shadow_w = {s: w / denom for s, w in new_w.items()}

        short_ret = 0.0
        if self.algo.shadow_short_w:
            s_tot = sum(w for w in self.algo.shadow_short_w.values() if w > 0.0)
            if s_tot > 1e-9:
                new_sw = {}
                for s, w in self.algo.shadow_short_w.items():
                    if w <= 0.0:
                        continue
                    r_i = 0.0
                    if slice.bars.contains_key(s):
                        bar = slice.bars[s]
                        c_now = float(bar.close)
                        prev_c = self.algo.shadow_prev_px.get(s)
                        if prev_c is not None and prev_c > 0.0 and c_now > 0.0:
                            r_i = c_now / prev_c - 1.0
                        if c_now > 0.0 and math.isfinite(c_now):
                            self.algo.shadow_prev_px[s] = c_now
                    r_i = float(np.clip(r_i, -0.95, 5.0))
                    short_ret += w * r_i
                    new_sw[s] = w * (1.0 + r_i)
                s_unit_denom = 1.0 + (short_ret / s_tot)
                if s_unit_denom > 1e-6 and new_sw:
                    self.algo.shadow_short_w = {s: w / s_unit_denom for s, w in new_sw.items()}

        return float(port_ret - short_ret)

    def shadow_rebalance_day(self, slice: Slice) -> float:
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
                p = self.algo.shadow_prev_px.get(s)
                r = o / p - 1.0 if (p and o > 0.0) else 0.0
            return float(np.clip(r, -0.95, 5.0))

        overnight_l = {s: w * (1.0 + leg(s, False)) for s, w in self.algo.shadow_prev_w.items()}
        r_on_l = sum(overnight_l.values()) - sum(self.algo.shadow_prev_w.values())
        g_on_l = 1.0 + r_on_l
        drifted_l = {s: v / g_on_l for s, v in overnight_l.items()} if g_on_l > 1e-6 else {}
        cost_l = sum(
            abs(self.algo.shadow_w.get(s, 0.0) - drifted_l.get(s, 0.0)) * self.algo._cost_rt_bps(s) / 2.0 / 1e4
            for s in set(self.algo.shadow_w) | set(drifted_l)
        )

        # Short sleeve overnight & turnover cost
        r_on_s = 0.0
        cost_s = 0.0
        if self.algo.shadow_prev_short_w or self.algo.shadow_short_w:
            overnight_s = {s: w * (1.0 + leg(s, False)) for s, w in self.algo.shadow_prev_short_w.items()}
            r_on_s = sum(overnight_s.values()) - sum(self.algo.shadow_prev_short_w.values())
            prev_s_tot = sum(self.algo.shadow_prev_short_w.values())
            s_on_denom = (1.0 + r_on_s / prev_s_tot) if prev_s_tot > 1e-9 else 1.0
            drifted_s = {s: v / s_on_denom for s, v in overnight_s.items()} if s_on_denom > 1e-6 else {}
            cost_s = sum(
                abs(self.algo.shadow_short_w.get(s, 0.0) - drifted_s.get(s, 0.0)) * self.algo._cost_rt_bps(s) / 2.0 / 1e4
                for s in set(self.algo.shadow_short_w) | set(drifted_s)
            )

        g_on = max(1.0 + r_on_l - r_on_s, 0.0)
        new_w = {s: w * (1.0 + leg(s, True)) for s, w in self.algo.shadow_w.items()}
        r_id_l = sum(new_w.values()) - sum(self.algo.shadow_w.values())
        g_id_l = 1.0 + r_id_l
        if g_id_l > 1e-6:
            self.algo.shadow_w = {s: v / g_id_l for s, v in new_w.items()}

        r_id_s = 0.0
        if self.algo.shadow_short_w:
            new_sw = {s: w * (1.0 + leg(s, True)) for s, w in self.algo.shadow_short_w.items()}
            r_id_s = sum(new_sw.values()) - sum(self.algo.shadow_short_w.values())
            cur_s_tot = sum(self.algo.shadow_short_w.values())
            s_id_denom = (1.0 + r_id_s / cur_s_tot) if cur_s_tot > 1e-9 else 1.0
            if s_id_denom > 1e-6:
                self.algo.shadow_short_w = {s: v / s_id_denom for s, v in new_sw.items()}

        for s in set(self.algo.shadow_w) | set(self.algo.shadow_short_w):
            if slice.bars.contains_key(s) and float(slice.bars[s].close) > 0.0:
                self.algo.shadow_prev_px[s] = float(slice.bars[s].close)
        self.algo.shadow_prev_w = {}
        self.algo.shadow_prev_short_w = {}
        g_id = 1.0 + r_id_l - r_id_s - cost_l - cost_s
        return float(g_on * g_id - 1.0)

    def update_causal_risk_state(self, r_u: float, r_spy: float, r_iwm: float) -> None:
        """Advance all causal Layer 2 (S_port) and Layer 3 (EWMA vols, rolling beta, CPPI) for session t+1."""
        lam = self.algo.EWMA_LAM

        # 1. Shadow unscaled equity & S_port(t+1)
        self.algo.eq_u *= (1.0 + r_u)
        if self.algo.eq_u_ema50 is None:
            self.algo.eq_u_ema50 = self.algo.eq_u
            self.algo.eq_u_ema100 = self.algo.eq_u
        else:
            self.algo.eq_u_ema50 = (2.0 / 51.0) * self.algo.eq_u + (49.0 / 51.0) * self.algo.eq_u_ema50
            self.algo.eq_u_ema100 = (2.0 / 101.0) * self.algo.eq_u + (99.0 / 101.0) * self.algo.eq_u_ema100

        s_port_raw = 0.5 * float(self.algo.eq_u < self.algo.eq_u_ema50) + 0.5 * float(self.algo.eq_u < self.algo.eq_u_ema100)
        a_p = 2.0 / (self.algo.PORT_EMA_SPAN + 1.0)
        self.algo.s_port_ema = s_port_raw if self.algo.s_port_ema is None else (a_p * s_port_raw + (1.0 - a_p) * self.algo.s_port_ema)
        self.algo.s_port = float(self.algo.s_port_ema)

        # 2. Causal EWMA long vol for session t+1
        self.algo.ewma_var_long = lam * self.algo.ewma_var_long + (1.0 - lam) * (r_u ** 2)
        self.algo.sigma_long_ewma = float(math.sqrt(252.0 * self.algo.ewma_var_long))

        # 3. Causal IWM alpha return & EWMA vol (using prior-session beta_iwm!)
        if np.isfinite(r_iwm):
            alpha_iwm = r_u - self.algo.beta_iwm * r_iwm
            self.algo.ewma_var_alpha_iwm = lam * self.algo.ewma_var_alpha_iwm + (1.0 - lam) * (alpha_iwm ** 2)
            self.algo.sigma_alpha_iwm = float(math.sqrt(252.0 * self.algo.ewma_var_alpha_iwm))
            self.algo.eq_alpha_iwm *= max(1.0 + alpha_iwm, 0.05)
            if self.algo.eq_alpha_iwm_ema50 is None:
                self.algo.eq_alpha_iwm_ema50 = self.algo.eq_alpha_iwm
                self.algo.eq_alpha_iwm_ema100 = self.algo.eq_alpha_iwm
            else:
                self.algo.eq_alpha_iwm_ema50 = (2.0 / 51.0) * self.algo.eq_alpha_iwm + (49.0 / 51.0) * self.algo.eq_alpha_iwm_ema50
                self.algo.eq_alpha_iwm_ema100 = (2.0 / 101.0) * self.algo.eq_alpha_iwm + (99.0 / 101.0) * self.algo.eq_alpha_iwm_ema100
            s_a_raw = 0.5 * float(self.algo.eq_alpha_iwm < self.algo.eq_alpha_iwm_ema50) + 0.5 * float(self.algo.eq_alpha_iwm < self.algo.eq_alpha_iwm_ema100)
            self.algo.s_alpha_iwm_ema = s_a_raw if self.algo.s_alpha_iwm_ema is None else (a_p * s_a_raw + (1.0 - a_p) * self.algo.s_alpha_iwm_ema)
            self.algo.s_alpha_iwm = float(self.algo.s_alpha_iwm_ema)

            # Update 63d causal rolling beta vs IWM for next session (t+1)
            self.algo.ru_iwm_pairs.append((r_u, r_iwm))
            if len(self.algo.ru_iwm_pairs) >= self.algo.BETA_MIN_OBS:
                arr = np.array(self.algo.ru_iwm_pairs, dtype=float)
                p_arr, b_arr = arr[:, 0], arr[:, 1]
                vb = float(np.var(b_arr))
                if vb > 1e-14:
                    cov = float(np.mean((p_arr - p_arr.mean()) * (b_arr - b_arr.mean())))
                    self.algo.beta_iwm = float(np.clip(cov / vb, self.algo.beta_clip_lo, self.algo.BETA_CLIP_HI))

        # 4. Causal Cap-Matched alpha return & EWMA vol (using active w_spy_cm, w_iwm_cm!)
        if np.isfinite(r_spy) and np.isfinite(r_iwm):
            prev_sigma_alpha_cm = self.algo.sigma_alpha_cm
            r_cm = self.algo.w_spy_cm * r_spy + self.algo.w_iwm_cm * r_iwm
            alpha_cm = r_u - r_cm
            self.algo.ewma_var_alpha_cm = lam * self.algo.ewma_var_alpha_cm + (1.0 - lam) * (alpha_cm ** 2)
            self.algo.sigma_alpha_cm = float(math.sqrt(252.0 * self.algo.ewma_var_alpha_cm))

            # 5. Shadow V3_3 equity & causal alpha-CPPI multiplier for session t+1 (uses prior sigma_alpha_cm!)
            if self.algo.uses_cppi:
                g_v33_tgt = float(np.clip(0.08 / max(prev_sigma_alpha_cm, 1e-6), 0.25, 1.0))
                if self.algo.shadow_v33_g is None or abs(g_v33_tgt - self.algo.shadow_v33_g) >= self.algo.SCALE_DEADBAND - 1e-12:
                    self.algo.shadow_v33_g = g_v33_tgt
                r_v33 = self.algo.shadow_v33_g * alpha_cm
                self.algo.shadow_v33_eq *= (1.0 + r_v33)
                self.algo.shadow_v33_peak = max(self.algo.shadow_v33_peak, self.algo.shadow_v33_eq)
                dd = self.algo.shadow_v33_eq / self.algo.shadow_v33_peak - 1.0
                x = float(np.clip((dd - self.algo.CPPI_DD_LO) / (self.algo.CPPI_DD_HI - self.algo.CPPI_DD_LO), 0.0, 1.0))
                self.algo.cppi_mult = self.algo.CPPI_FLOOR + (1.0 - self.algo.CPPI_FLOOR) * x

    def refresh_macro_dual_stress(self) -> None:
        """Finalize causal S_macro & S_dual once per session from closes <= t-1."""
        today = self.algo.time.date()
        if self.algo.last_macro_eval_date == today:
            return
        self.algo.last_macro_eval_date = today

        spy_arr = np.array(self.algo.spy_closes, dtype=float)
        iwm_arr = np.array(self.algo.iwm_closes, dtype=float)

        f_spy_200 = float(spy_arr[-1] < spy_arr[-200:].mean()) if len(spy_arr) >= 200 else 0.0
        f_iwm_200 = float(iwm_arr[-1] < iwm_arr[-200:].mean()) if len(iwm_arr) >= 200 else 0.0
        f_spy_50 = float(spy_arr[-1] < spy_arr[-50:].mean()) if len(spy_arr) >= 50 else 0.0
        f_iwm_50 = float(iwm_arr[-1] < iwm_arr[-50:].mean()) if len(iwm_arr) >= 50 else 0.0

        f_vix9d = (
            float((self.algo.vix9d_val / self.algo.vix_val) > 1.02)
            if (np.isfinite(self.algo.vix9d_val) and np.isfinite(self.algo.vix_val) and self.algo.vix_val > 0)
            else 0.0
        )
        f_vix3m = (
            float((self.algo.vix_val / self.algo.vix3m_val) > 1.00)
            if (np.isfinite(self.algo.vix_val) and np.isfinite(self.algo.vix3m_val) and self.algo.vix3m_val > 0)
            else 0.0
        )
        f_breadth = float(self.algo.latest_breadth200 < self.algo.BREADTH_THRESHOLD) if np.isfinite(self.algo.latest_breadth200) else 0.0

        s_macro_raw = (
            0.20 * f_spy_200
            + 0.15 * f_iwm_200
            + 0.10 * f_spy_50
            + 0.10 * f_iwm_50
            + 0.15 * f_vix9d
            + 0.15 * f_vix3m
            + 0.15 * f_breadth
        )
        a_m = 2.0 / (self.algo.MACRO_EMA_SPAN + 1.0)
        self.algo.s_macro_ema = s_macro_raw if self.algo.s_macro_ema is None else (a_m * s_macro_raw + (1.0 - a_m) * self.algo.s_macro_ema)
        self.algo.s_macro = float(self.algo.s_macro_ema)
        self.algo.s_dual = float(np.clip(self.algo.W_MACRO * self.algo.s_macro + self.algo.W_PORT * self.algo.s_port, 0.0, 1.0))

    def compute_target_scale_and_hedges(self, w_spy_cm: float, w_iwm_cm: float):
        """Return (g_target, h_spy_fn, h_iwm_fn, hedge_frac) from strictly causal state."""
        rm = self.algo.cfg["risk_mode"]
        st = self.algo.cfg["sigma_target"]
        lmin, lmax = self.algo.cfg["l_min"], self.algo.cfg["l_max"]
        sig_unh = max(self.algo.sigma_long_ewma, self.algo.GARCH_MULT * self.algo.vol_garch_spy)

        hf = 1.0
        if rm == "unscaled":
            g_target = 1.0
        elif rm == "long_only":
            g_target = float(np.clip((st / max(sig_unh, 1e-6)) * (1.0 - self.algo.REGIME_CUT * self.algo.s_dual), lmin, lmax))
        elif rm == "beta_neutral_iwm":
            g_base = float(np.clip(st / max(self.algo.sigma_alpha_iwm, 1e-6), lmin, lmax))
            if self.algo.alpha_trend_cut > 0.0:
                g_target = float(np.clip(g_base * (1.0 - self.algo.alpha_trend_cut * self.algo.s_alpha_iwm), lmin, lmax))
            else:
                g_target = g_base
        elif rm == "beta_neutral_cm":
            g_target = float(np.clip(st / max(self.algo.sigma_alpha_cm, 1e-6), lmin, lmax))
        elif rm == "dyn_hedged_cm":
            hf = float(np.clip(self.algo.H_FLOOR + (1.0 - self.algo.H_FLOOR) * self.algo.s_dual, 0.0, 1.0))
            eff = math.sqrt(self.algo.sigma_alpha_cm ** 2 + ((1.0 - hf) * sig_unh) ** 2)
            g_target = float(np.clip(st / max(eff, 1e-6), lmin, lmax))
        elif rm == "cppi_cm":
            g_v33 = float(np.clip(st / max(self.algo.sigma_alpha_cm, 1e-6), 0.25, lmax))
            g_target = float(np.clip(g_v33 * self.algo.cppi_mult, lmin, lmax))
        else:
            g_target = 1.0

        hm = self.algo.cfg["hedge_mode"]

        def hedges_for(scale_val: float):
            if hm == "iwm_beta":
                h_s, h_i = 0.0, scale_val * self.algo.beta_iwm
            elif hm == "cap_matched":
                h_s, h_i = scale_val * w_spy_cm, scale_val * w_iwm_cm
            elif hm == "cap_matched_dyn":
                h_s, h_i = scale_val * hf * w_spy_cm, scale_val * hf * w_iwm_cm
            else:
                h_s, h_i = 0.0, 0.0
            return h_s, h_i

        # In strict Reg-T 2x mode, cap g cleanly so L + S + H never exceeds safe buying power
        if self.algo.margin_mode == "reg_t" and hm != "none":
            h_s0, h_i0 = hedges_for(1.0)
            gross_per_g = 1.0 + self.algo.short_sleeve_frac + h_s0 + h_i0
            if gross_per_g > 0.0:
                g_target = min(g_target, self.algo.max_core_gross / gross_per_g)

        return g_target, hedges_for

    @staticmethod
    def compute_dual_trend_overlay_target(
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

    def compute_spy_overlay_target(self) -> float:
        """Strictly causal VolTarget + MA50/MA200 SPY overlay funded by idle cash (uses closes <= t-1)."""
        return self.algo._compute_dual_trend_overlay_target(
            self.algo.spy_closes, self.algo.spy_log_rets, self.algo.SPY_OVERLAY_VOL_WIN,
            self.algo.spy_overlay_vol, self.algo.spy_overlay_max, self.algo.spy_overlay_ma50_mult, self.algo.spy_overlay_bear_mult,
        )

    def compute_gld_overlay_target(self) -> float:
        """Strictly causal VolTarget + MA50/MA200 GLD overlay funded by idle cash (uses closes <= t-1)."""
        if self.algo.gld is None:
            return 0.0
        return self.algo._compute_dual_trend_overlay_target(
            self.algo.gld_closes, self.algo.gld_log_rets, self.algo.GLD_OVERLAY_VOL_WIN,
            self.algo.gld_overlay_vol, self.algo.gld_overlay_max, self.algo.gld_overlay_ma50_mult, self.algo.gld_overlay_bear_mult,
        )

    def compute_overlay_targets(
        self, long_w: float, short_stock_w: float, h_spy: float, h_iwm: float, spy_ov: float, gld_ov: float
    ):
        """Return (net_spy_w, gld_w) proportionally scaled to available positive cash and margin headroom."""
        raw_net_spy = float(spy_ov) - max(0.0, float(h_spy))
        raw_gld = max(0.0, float(gld_ov)) if self.algo.gld is not None else 0.0
        pos_spy = max(0.0, raw_net_spy)
        tot_pos_ov = pos_spy + raw_gld
        if tot_pos_ov <= 0.0:
            return (raw_net_spy, 0.0)
        extra_short_spy = max(0.0, -raw_net_spy)
        avail_cash = max(0.0, (1.0 - self.algo.cash_reserve_frac) - long_w + short_stock_w + max(0.0, float(h_iwm)) + extra_short_spy)
        avail_margin = max(0.0, self.algo.max_total_gross_with_sweep - long_w - short_stock_w - max(0.0, float(h_iwm)) - extra_short_spy)
        ov_cap = min(avail_cash, avail_margin)
        if tot_pos_ov > ov_cap:
            scale = ov_cap / tot_pos_ov
            gld_w = raw_gld * scale
            net_spy_w = (pos_spy * scale) if raw_net_spy >= 0.0 else raw_net_spy
        else:
            net_spy_w, gld_w = raw_net_spy, raw_gld
        return (float(net_spy_w), float(gld_w))

    def compute_net_spy_target(
        self, long_w: float, short_stock_w: float, h_spy: float, h_iwm: float, spy_ov: float
    ) -> float:
        """Backward-compatible wrapper returning capped net SPY target (no GLD overlay)."""
        return self.algo._compute_overlay_targets(long_w, short_stock_w, h_spy, h_iwm, spy_ov, 0.0)[0]

