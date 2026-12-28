# region imports
from AlgorithmImports import *
import numpy as np
# endregion


class ResearchCostSlippage:
    """Half the local research round-trip cost per side (config.COST_BPS_RT "realistic"), applied as slippage."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def get_slippage_approximation(self, asset, order) -> float:
        return float(asset.price) * self.algo._cost_rt_bps(asset.symbol) / 2.0 / 1e4


class ExecutionEngine:
    """Layer 4: 3-phase margin-safe execution, signed overlay/hedge legs, BIL sweep & intra-month short stops."""

    def __init__(self, algo) -> None:
        self.algo = algo

    def check_short_stop_losses(self) -> bool:
        """Cover any single-stock short rallying >= short_stop_loss above entry price intra-month."""
        if self.algo.short_stop_loss <= 0.0 or not self.algo.short_entry_px:
            return False
        stopped_any = False
        for kvp in list(self.algo.portfolio):
            s = kvp.key
            if s in self.algo.reserved_symbols or not kvp.value.invested or kvp.value.quantity >= 0:
                continue
            ep = self.algo.short_entry_px.get(s)
            if not (ep is not None and ep > 0.0):
                continue
            if not self.algo.securities.contains_key(s):
                continue
            cur_px = float(self.algo.securities[s].price or 0.0)
            if cur_px >= ep * (1.0 + self.algo.short_stop_loss):
                self.algo._order_to_weight(s, 0.0)
                self.algo.base_short_targets.pop(s, None)
                self.algo.shadow_short_w.pop(s, None)
                self.algo.short_entry_px.pop(s, None)
                self.algo.stopped_shorts.add(s)
                self.algo.short_stop_count += 1
                stopped_any = True
        return stopped_any

    def build_rescaled_short_targets(self, new_scale: float, eq: float) -> dict:
        """Preserve drifted relative short weights when rescaling; rebuild from base_short_targets if flat."""
        if self.algo.short_sleeve_frac <= 0.0 or new_scale <= 1e-9 or not self.algo.base_short_targets:
            return {}
        base_s_gross = sum(self.algo.base_short_targets.values()) * self.algo.short_sleeve_frac
        if base_s_gross <= 1e-9:
            return {}
        cur_shorts = {
            kvp.key: -float(kvp.value.holdings_value) / eq
            for kvp in self.algo.portfolio
            if kvp.value.invested and kvp.key not in self.algo.reserved_symbols and kvp.value.holdings_value < 0
            and kvp.key not in self.algo.stopped_shorts
        }
        tot_cur = sum(cur_shorts.values())
        target_gross = base_s_gross * new_scale
        if tot_cur > 0.01:
            ratio = target_gross / tot_cur
            return {s: w * ratio for s, w in cur_shorts.items()}
        return {
            s: w * new_scale * self.algo.short_sleeve_frac
            for s, w in self.algo.base_short_targets.items()
            if w * new_scale * self.algo.short_sleeve_frac > 0.0 and s not in self.algo.stopped_shorts
        }

    def build_rescaled_long_targets(self, new_scale: float, eq: float) -> dict:
        """Preserve drifted relative weights when rescaling; rebuild from base_targets if currently flat."""
        base_gross = sum(self.algo.base_targets.values())
        if new_scale <= 1e-9 or base_gross <= 1e-9:
            return {}
        cur_longs = {
            kvp.key: float(kvp.value.holdings_value) / eq
            for kvp in self.algo.portfolio
            if kvp.value.invested and kvp.key not in self.algo.reserved_symbols and kvp.value.holdings_value > 0
        }
        tot_cur = sum(cur_longs.values())
        target_gross = base_gross * new_scale
        if tot_cur > 0.01:
            ratio = target_gross / tot_cur
            return {s: w * ratio for s, w in cur_longs.items()}
        # rescale_from_base=True (V3): re-enter from base_targets when coming out of 100% cash
        return {s: w * new_scale for s, w in self.algo.base_targets.items() if w * new_scale > 0.0}

    def can_trade(self, sym) -> bool:
        if not self.algo.securities.contains_key(sym):
            return False
        sec = self.algo.securities[sym]
        return bool(sec.is_tradable) and not sec.is_delisted and float(sec.price) > 0.0

    def order_to_weight(self, sym, target_w: float) -> None:
        """Market-on-open order for the share difference to target_w x equity (fills at the official open, like the
        local simulator). Merged/halted names are skipped; LEAN settles a delisted holding itself."""
        if not self.algo._can_trade(sym):
            return
        self.algo.transactions.cancel_open_orders(sym)
        held = int(self.algo.portfolio[sym].quantity)
        if target_w == 0.0:
            qty = -held
        else:
            qty = int(target_w * float(self.algo.portfolio.total_portfolio_value) / float(self.algo.securities[sym].price)) - held
        if qty != 0:
            self.algo.market_on_open_order(sym, qty)

    def execute_portfolio(
        self, target_longs: dict, h_spy: float, h_iwm: float, force_hedge: bool, is_rebalance: bool,
        target_shorts: dict = None, spy_overlay_w: float = 0.0, gld_overlay_w: float = 0.0,
    ) -> None:
        eq = max(float(self.algo.portfolio.total_portfolio_value), 1.0)
        target_shorts = target_shorts or {}

        # Keep only tradeable symbols with valid seeded prices
        clean_longs = {}
        for s, w in target_longs.items():
            if self.algo._can_trade(s):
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
            if s not in clean_longs and self.algo._can_trade(s) and float(w) > 0.0:
                clean_shorts[s] = float(w)
        if is_rebalance and clean_shorts and len(clean_shorts) < len(target_shorts):
            desired_sh = sum(target_shorts.values())
            clean_sh = sum(clean_shorts.values())
            if clean_sh > 0.0:
                scale_fix = desired_sh / clean_sh
                clean_shorts = {s: w * scale_fix for s, w in clean_shorts.items()}

        planned_long_w = sum(clean_longs.values())
        planned_short_w = sum(clean_shorts.values())
        net_spy_w, gld_w = self.algo._compute_overlay_targets(
            planned_long_w, planned_short_w, h_spy, h_iwm, spy_overlay_w, gld_overlay_w
        )
        tot_long_w = planned_long_w + max(0.0, net_spy_w) + max(0.0, gld_w)
        tot_short_w = planned_short_w + max(0.0, -net_spy_w) + max(0.0, h_iwm)
        target_bil = self.algo._compute_safe_bil_weight(tot_long_w, tot_short_w)
        spy_db = self.algo.spy_overlay_deadband if self.algo.spy_overlay_vol > 0.0 else self.algo.hedge_deadband

        # --- Phase A: Liquidations & Exposure Reductions FIRST (free cash & margin) ---
        for kvp in self.algo.portfolio:
            s = kvp.key
            if kvp.value.invested and s not in self.algo.reserved_symbols and s not in clean_longs and s not in clean_shorts:
                self.algo._order_to_weight(s, 0.0)

        # Reduce BIL first if we need margin/cash for core portfolio or SPY/GLD overlay
        if self.algo.cash_etf is not None and self.algo.securities.contains_key(self.algo.cash_etf):
            cur_bil = float(self.algo.portfolio[self.algo.cash_etf].holdings_value) / eq
            if cur_bil > target_bil + self.algo.sweep_deadband or (target_bil <= 1e-6 and cur_bil > 0.001):
                if target_bil <= 1e-6:
                    self.algo._order_to_weight(self.algo.cash_etf, 0.0)
                else:
                    self.algo._order_to_weight(self.algo.cash_etf, target_bil)

        # Cover/reduce excess SPY, GLD & IWM legs first
        self.algo._apply_signed_leg(self.algo.spy, net_spy_w, eq, force_hedge, spy_db, reduce_only=True)
        if self.algo.gld is not None:
            self.algo._apply_signed_leg(self.algo.gld, gld_w, eq, force_hedge, self.algo.gld_overlay_deadband, reduce_only=True)
        self.algo._apply_hedge_leg(self.algo.iwm, h_iwm, eq, force_hedge, reduce_only=True)

        # Partial sells on overweight long equities
        buys = []
        for s, target_w in clean_longs.items():
            cur_w = float(self.algo.portfolio[s].holdings_value) / eq if self.algo.portfolio.contains_key(s) else 0.0
            clipped_w = self.algo._adv_clipped_weight(s, cur_w, target_w, eq)
            dw = clipped_w - cur_w
            if dw <= -self.algo.equity_trade_min_dw:
                self.algo._order_to_weight(s, clipped_w)
            elif dw >= self.algo.equity_trade_min_dw:
                buys.append((s, clipped_w))

        # Partial covers on overweight short equities (negative target weights)
        short_opens = []
        for s, target_pos_w in clean_shorts.items():
            cur_w = float(self.algo.portfolio[s].holdings_value) / eq if self.algo.portfolio.contains_key(s) else 0.0
            clipped_neg_w = self.algo._adv_clipped_weight(s, cur_w, -target_pos_w, eq)
            dw = clipped_neg_w - cur_w
            if dw >= self.algo.equity_trade_min_dw:
                # Covering part or all of an overweight short reduces risk -> Phase A
                self.algo._order_to_weight(s, clipped_neg_w)
            elif dw <= -self.algo.equity_trade_min_dw:
                short_opens.append((s, clipped_neg_w))

        # --- Phase B: Core Strategy Buys, Short Entries, SPY Overlay & Short Hedge Increases ---
        for s, clipped_w in buys:
            self.algo._order_to_weight(s, clipped_w)

        for s, clipped_neg_w in short_opens:
            self.algo._order_to_weight(s, clipped_neg_w)

        self.algo._apply_signed_leg(self.algo.spy, net_spy_w, eq, force_hedge, spy_db, reduce_only=False)
        if self.algo.gld is not None:
            self.algo._apply_signed_leg(self.algo.gld, gld_w, eq, force_hedge, self.algo.gld_overlay_deadband, reduce_only=False)
        self.algo._apply_hedge_leg(self.algo.iwm, h_iwm, eq, force_hedge, reduce_only=False)

        # --- Phase C: Idle Cash Sweep into BIL/SHV LAST ---
        if self.algo.cash_etf is not None and self.algo.securities.contains_key(self.algo.cash_etf) and self.algo.securities[self.algo.cash_etf].price > 0.0:
            cur_bil = float(self.algo.portfolio[self.algo.cash_etf].holdings_value) / eq
            if target_bil > cur_bil + self.algo.sweep_deadband:
                self.algo._order_to_weight(self.algo.cash_etf, target_bil)

    def execute_hedge_and_sweep(
        self, h_spy: float, h_iwm: float, force_hedge: bool,
        spy_overlay_w: float = 0.0, force_spy: bool = None, force_iwm: bool = None,
        gld_overlay_w: float = 0.0, force_gld: bool = None,
    ) -> None:
        eq = max(float(self.algo.portfolio.total_portfolio_value), 1.0)
        f_spy = force_hedge if force_spy is None else force_spy
        f_gld = force_hedge if force_gld is None else force_gld
        f_iwm = force_hedge if force_iwm is None else force_iwm
        cur_long_w = sum(
            max(0.0, float(kvp.value.holdings_value)) / eq
            for kvp in self.algo.portfolio
            if kvp.value.invested and kvp.key not in self.algo.reserved_symbols
        )
        cur_sh_stock_w = sum(
            max(0.0, -float(kvp.value.holdings_value)) / eq
            for kvp in self.algo.portfolio
            if kvp.value.invested and kvp.key not in self.algo.reserved_symbols
        )
        net_spy_w, gld_w = self.algo._compute_overlay_targets(
            cur_long_w, cur_sh_stock_w, h_spy, h_iwm, spy_overlay_w, gld_overlay_w
        )
        tot_long_w = cur_long_w + max(0.0, net_spy_w) + max(0.0, gld_w)
        tot_short_w = cur_sh_stock_w + max(0.0, -net_spy_w) + max(0.0, h_iwm)
        target_bil = self.algo._compute_safe_bil_weight(tot_long_w, tot_short_w)
        spy_db = self.algo.spy_overlay_deadband if self.algo.spy_overlay_vol > 0.0 else self.algo.hedge_deadband

        if self.algo.cash_etf is not None and self.algo.securities.contains_key(self.algo.cash_etf):
            cur_bil = float(self.algo.portfolio[self.algo.cash_etf].holdings_value) / eq
            if cur_bil > target_bil + self.algo.sweep_deadband or (target_bil <= 1e-6 and cur_bil > 0.001):
                if target_bil <= 1e-6:
                    self.algo._order_to_weight(self.algo.cash_etf, 0.0)
                else:
                    self.algo._order_to_weight(self.algo.cash_etf, target_bil)

        self.algo._apply_signed_leg(self.algo.spy, net_spy_w, eq, f_spy, spy_db, reduce_only=True)
        if self.algo.gld is not None:
            self.algo._apply_signed_leg(self.algo.gld, gld_w, eq, f_gld, self.algo.gld_overlay_deadband, reduce_only=True)
        self.algo._apply_hedge_leg(self.algo.iwm, h_iwm, eq, f_iwm, reduce_only=True)
        self.algo._apply_signed_leg(self.algo.spy, net_spy_w, eq, f_spy, spy_db, reduce_only=False)
        if self.algo.gld is not None:
            self.algo._apply_signed_leg(self.algo.gld, gld_w, eq, f_gld, self.algo.gld_overlay_deadband, reduce_only=False)
        self.algo._apply_hedge_leg(self.algo.iwm, h_iwm, eq, f_iwm, reduce_only=False)

        if self.algo.cash_etf is not None and self.algo.securities.contains_key(self.algo.cash_etf) and self.algo.securities[self.algo.cash_etf].price > 0.0:
            cur_bil = float(self.algo.portfolio[self.algo.cash_etf].holdings_value) / eq
            if target_bil > cur_bil + self.algo.sweep_deadband:
                self.algo._order_to_weight(self.algo.cash_etf, target_bil)

    def apply_signed_leg(
        self, sym, target_w: float, eq: float, force: bool, deadband: float, reduce_only: bool
    ) -> None:
        if not self.algo.securities.contains_key(sym) or self.algo.securities[sym].price <= 0.0:
            return
        target_w = float(target_w)
        cur_w = float(self.algo.portfolio[sym].holdings_value) / eq if self.algo.portfolio.contains_key(sym) else 0.0
        diff = target_w - cur_w
        if not force and abs(diff) < deadband - 1e-12:
            return
        if abs(target_w) <= 1e-6:
            if reduce_only and abs(cur_w) > 1e-4:
                self.algo._order_to_weight(sym, 0.0)
            return
        is_reduction = abs(target_w) < abs(cur_w) - 0.0025
        if reduce_only:
            if is_reduction:
                self.algo._order_to_weight(sym, target_w)
        elif (not is_reduction) and abs(diff) > 0.0025:
            self.algo._order_to_weight(sym, target_w)

    def apply_hedge_leg(self, sym, target_short_w: float, eq: float, force: bool, reduce_only: bool) -> None:
        if not self.algo.securities.contains_key(sym) or self.algo.securities[sym].price <= 0.0:
            return
        target_short_w = max(0.0, float(target_short_w))
        cur_w = float(self.algo.portfolio[sym].holdings_value) / eq
        cur_short_w = max(0.0, -cur_w)
        diff = target_short_w - cur_short_w
        if not force and abs(diff) < self.algo.hedge_deadband - 1e-12:
            return
        if target_short_w <= 1e-6:
            if reduce_only and abs(cur_w) > 1e-4:
                self.algo._order_to_weight(sym, 0.0)
            return
        if reduce_only and diff < -0.0025:
            self.algo._order_to_weight(sym, -target_short_w)
        elif (not reduce_only) and diff > 0.0025:
            self.algo._order_to_weight(sym, -target_short_w)

    def compute_safe_bil_weight(self, long_w: float, hedge_w: float) -> float:
        """Sweep idle cash/short collateral into BIL/SHV while preserving positive cash & margin cushion."""
        if self.algo.cash_etf is None:
            return 0.0
        cash_cap = max(0.0, (1.0 - self.algo.cash_reserve_frac) - long_w + hedge_w)
        margin_cap = max(0.0, self.algo.max_total_gross_with_sweep - long_w - hedge_w)
        return float(min(cash_cap, margin_cap, self.algo.max_bil_weight))

    def adv_clipped_weight(self, sym, cur_w: float, target_w: float, eq: float) -> float:
        adv = float(self.algo.base_adv20.get(sym, 0.0) or self.algo.base_short_adv20.get(sym, 0.0))
        if adv > 0.0 and eq > 0.0:
            max_dw = (self.algo.ADV_PARTICIPATION_CAP * adv) / eq
            return cur_w + float(np.clip(target_w - cur_w, -max_dw, max_dw))
        return float(target_w)

