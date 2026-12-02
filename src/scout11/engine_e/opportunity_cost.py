"""Stage 5: Acquire-vs-Pass Opportunity Cost & Continuation Reservation Pricing.

Evaluates counterfactual `Acquire(candidate, price)` vs `Pass(candidate)` under shared
Common Random Numbers (CRN) over the strictly unvisited future pool (`lot_sequence[idx+1:]`),
never double-counting the candidate or incumbent squad and zero target/future leakage.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_e.auction_state import AuctionState, FranchiseAuctionState, _candidate_to_roster_row
from scout11.engine_e.continuation_value import (
    SeasonContinuationCache,
    estimate_continuation_value,
    fast_evaluate_squad_subset,
    select_future_shortlist,
)
from scout11.engine_e.willingness_to_pay import floor_to_ipl_bid_increment


@dataclass(frozen=True)
class OpportunityCostDecision:
    """Explicit Acquire-vs-Pass economic decomposition for one candidate lot & franchise state."""

    candidate_key: str
    proposed_cost_lakh: float
    candidate_standalone_delta_rar: float
    v_pass_expected_rar: float
    v_acq_expected_rar: float
    v_pass_cvar20_rar: float
    v_acq_cvar20_rar: float
    net_acquisition_advantage_rar: float
    net_cvar20_advantage_rar: float
    purse_slot_opportunity_cost_rar: float
    continuation_reservation_bid_lakh: float
    shadow_price_per_100l_rar: float
    influential_future_roles: str
    top_future_alternatives: str
    availability_sensitivity_delta_rar: float
    runtime_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hypothetical_acquired_state(
    franchise_state: FranchiseAuctionState,
    lot_row: pd.Series,
    price_lakh: float,
    season: int,
) -> FranchiseAuctionState:
    """Construct lightweight hypothetical post-acquisition state without mutating live room state."""
    cloned = franchise_state.clone()
    new_row = _candidate_to_roster_row(lot_row, cloned.franchise_id, season, price_lakh, rtm_used=False)
    cloned.roster_df = pd.concat([cloned.roster_df, new_row], ignore_index=True)
    cloned.acquired_keys.append(str(lot_row["candidate_key"]))
    cloned.acquired_count += 1
    cloned.remaining_purse_lakh = round(cloned.remaining_purse_lakh - float(price_lakh), 2)
    cloned.auction_spent_lakh = round(cloned.auction_spent_lakh + float(price_lakh), 2)
    cloned.refresh_summary()
    return cloned


class _FastHypotheticalState:
    """Zero-DataFrame-copy proxy of post-acquisition state for fast Stage 5 CRN evaluations."""

    __slots__ = (
        "_roster_keys",
        "remaining_slots",
        "remaining_purse_lakh",
        "remaining_overseas_slots",
        "remaining_min_required",
        "min_base_price_lakh",
        "budget_max_bid_lakh",
        "live_summary",
    )

    def __init__(
        self,
        base_state: FranchiseAuctionState,
        base_keys: list[str],
        cand_key: str,
        is_ovs: bool,
        price_lakh: float,
        updated_gaps: dict[str, float],
    ) -> None:
        self._roster_keys = base_keys + [cand_key]
        self.remaining_slots = max(int(base_state.remaining_slots) - 1, 0)
        self.remaining_purse_lakh = max(0.0, round(float(base_state.remaining_purse_lakh) - float(price_lakh), 2))
        self.remaining_overseas_slots = max(int(base_state.remaining_overseas_slots) - (1 if is_ovs else 0), 0)
        self.remaining_min_required = max(int(base_state.remaining_min_required) - 1, 0)
        self.min_base_price_lakh = float(base_state.min_base_price_lakh)
        reserve_req = max(self.remaining_min_required - 1, 0) * self.min_base_price_lakh
        self.budget_max_bid_lakh = (
            max(0.0, round(self.remaining_purse_lakh - reserve_req, 2))
            if self.remaining_slots > 0
            else 0.0
        )
        self.live_summary = {"role_gaps": updated_gaps}


def evaluate_acquire_vs_pass(
    lot_row: pd.Series,
    franchise_state: FranchiseAuctionState,
    auction_state: AuctionState,
    cache: SeasonContinuationCache,
    clearing_lookup: dict[str, dict[str, Any]],
    competitor_lookup: dict[str, dict[str, Any]],
    proposed_cost_lakh: float,
    wtp_upper_probe_lakh: float | None = None,
    n_future_scenarios: int = 6,
    compute_breakeven: bool = True,
    compute_sensitivity: bool = False,
) -> OpportunityCostDecision:
    """Evaluate Net Acquisition Advantage = V(Acquire at p) - V(Pass) under paired CRN future pools."""
    ck = str(lot_row["candidate_key"])
    bp = float(lot_row["base_price_lakh"])
    bcap = float(franchise_state.budget_max_bid_lakh)
    p_eval = float(np.clip(proposed_cost_lakh, bp, max(bp, bcap)))

    # Strictly future unvisited candidate pool: lot_sequence[current_lot_idx + 1:]
    idx_next = min(auction_state.current_lot_idx + 1, len(auction_state.lot_sequence))
    future_keys = set(auction_state.lot_sequence[idx_next:]) - auction_state.acquired_by_any_keys
    if future_keys and not auction_state.pool_df.empty:
        future_pool = auction_state.pool_df[auction_state.pool_df["candidate_key"].isin(future_keys)]
    else:
        future_pool = pd.DataFrame()

    # Deterministic per-(season, lot_idx, candidate_key) CRN seed shared strictly between Pass & Acquire
    lot_seed = int(auction_state.seed * 131 + auction_state.current_lot_idx * 17 + abs(hash(ck)) % 1000)

    # Pre-filter future shortlist once cleanly for Pass state
    short_pass = select_future_shortlist(future_pool, franchise_state, clearing_lookup, competitor_lookup)
    est_pass = estimate_continuation_value(
        franchise_state=franchise_state,
        remaining_pool_df=future_pool,
        cache=cache,
        clearing_lookup=clearing_lookup,
        competitor_lookup=competitor_lookup,
        n_future_scenarios=n_future_scenarios,
        seed=lot_seed,
        shortlist_df=short_pass,
    )

    # Standalone non-additive incremental gain of adding lot_row to Q directly (without future lots)
    cur_keys = franchise_state.roster_df["candidate_key"].astype(str).tolist()
    cur_pos = [cache.key_to_pos[k] for k in cur_keys if k in cache.key_to_pos]
    cand_pos = cache.key_to_pos.get(ck)
    if cand_pos is not None:
        ev_with_cand, _cv, _pen, _xi = fast_evaluate_squad_subset(cur_pos + [cand_pos], cache)
        standalone_delta = round(ev_with_cand - est_pass.current_squad_static_rar, 3)
    else:
        standalone_delta = 0.0

    # Fast approximate updated role_gaps for post-acquisition shortlist priority
    base_gaps = franchise_state.live_summary["role_gaps"]
    is_ovs_c = bool(lot_row["is_overseas"])
    p_eff = max(float(lot_row.get("prob_appear_mean", 0.25) or 0.25), 0.25)
    role_col_map = {
        "opener": "role_w_opener",
        "top_order": "role_w_top_order",
        "middle_order": "role_w_middle_order",
        "finisher": "role_w_finisher",
        "lower_order": "role_w_lower_order",
        "pp_bowler": "role_w_pp",
        "mid_bowler": "role_w_mid",
        "death_bowler": "role_w_death",
        "wicketkeeper": "is_wicketkeeper",
    }
    updated_gaps = dict(base_gaps)
    for rnm, col_nm in role_col_map.items():
        if rnm in updated_gaps and col_nm in lot_row:
            add_u = (1.0 if bool(lot_row[col_nm]) else 0.0) if col_nm == "is_wicketkeeper" else float(lot_row[col_nm] or 0.0)
            updated_gaps[rnm] = max(0.0, float(updated_gaps[rnm]) - 0.35 * add_u * p_eff)

    # Evaluate Acquire at proposed_cost_lakh under IDENTICAL lot_seed CRNs
    acq_state: Any = _FastHypotheticalState(franchise_state, cur_keys, ck, is_ovs_c, p_eval, updated_gaps)
    short_acq = select_future_shortlist(future_pool, acq_state, clearing_lookup, competitor_lookup)
    est_acq = estimate_continuation_value(
        franchise_state=acq_state,
        remaining_pool_df=future_pool,
        cache=cache,
        clearing_lookup=clearing_lookup,
        competitor_lookup=competitor_lookup,
        n_future_scenarios=n_future_scenarios,
        seed=lot_seed,
        shortlist_df=short_acq,
    )

    net_adv = round(est_acq.expected_total_squad_value_rar - est_pass.expected_total_squad_value_rar, 3)
    net_cvar_adv = round(est_acq.expected_cvar20_squad_value_rar - est_pass.expected_cvar20_squad_value_rar, 3)
    # Explicit opportunity cost of purse + slot: how much standalone gain is offset by crowded-out future picks
    opp_cost = round(standalone_delta - net_adv, 3)

    # Optional future-availability sensitivity diagnostic (+/-25% competitor intensity)
    sens_delta = 0.0
    if compute_sensitivity and not future_pool.empty:
        est_pass_tight = estimate_continuation_value(
            franchise_state, future_pool, cache, clearing_lookup, competitor_lookup,
            n_future_scenarios=n_future_scenarios, seed=lot_seed, shortlist_df=short_pass, competition_intensity_mult=1.25,
        )
        est_acq_tight = estimate_continuation_value(
            acq_state, future_pool, cache, clearing_lookup, competitor_lookup,
            n_future_scenarios=n_future_scenarios, seed=lot_seed, shortlist_df=short_acq, competition_intensity_mult=1.25,
        )
        net_tight = est_acq_tight.expected_total_squad_value_rar - est_pass_tight.expected_total_squad_value_rar
        sens_delta = round(float(net_tight - net_adv), 3)

    # Bounded binary/monotone search for continuation breakeven reservation price p* in [bp, upper]
    hi_probe = float(min(bcap, wtp_upper_probe_lakh if wtp_upper_probe_lakh is not None else bcap))
    best_bid = 0.0
    if compute_breakeven and hi_probe >= bp:
        # Monotonicity shortcut: if V(Acquire at p_eval) >= V(Pass) - 0.25, lower bound already >= p_eval
        if net_adv >= -0.25:
            lo_s = p_eval
            best_bid = floor_to_ipl_bid_increment(p_eval, min_floor_lakh=bp)
            adv_ok = True
        else:
            if p_eval <= bp + 1e-6:
                adv_bp = net_adv
            else:
                st_bp = _FastHypotheticalState(franchise_state, cur_keys, ck, is_ovs_c, bp, updated_gaps)
                est_bp = estimate_continuation_value(
                    st_bp, future_pool, cache, clearing_lookup, competitor_lookup,
                    n_future_scenarios=n_future_scenarios, seed=lot_seed, shortlist_df=short_acq,
                )
                adv_bp = est_bp.expected_total_squad_value_rar - est_pass.expected_total_squad_value_rar
            adv_ok = adv_bp >= -0.25
            lo_s = bp
            if adv_ok:
                best_bid = bp

        if adv_ok and hi_probe > lo_s:
            hi_s = hi_probe
            for _it in range(2):
                mid_s = floor_to_ipl_bid_increment(0.5 * (lo_s + hi_s), min_floor_lakh=bp)
                if mid_s <= lo_s:
                    break
                st_m = _FastHypotheticalState(franchise_state, cur_keys, ck, is_ovs_c, mid_s, updated_gaps)
                est_m = estimate_continuation_value(
                    st_m, future_pool, cache, clearing_lookup, competitor_lookup,
                    n_future_scenarios=n_future_scenarios, seed=lot_seed, shortlist_df=short_acq,
                )
                adv_m = est_m.expected_total_squad_value_rar - est_pass.expected_total_squad_value_rar
                if adv_m >= -0.25:
                    best_bid = mid_s
                    lo_s = mid_s
                else:
                    hi_s = mid_s

    return OpportunityCostDecision(
        candidate_key=ck,
        proposed_cost_lakh=round(p_eval, 2),
        candidate_standalone_delta_rar=standalone_delta,
        v_pass_expected_rar=est_pass.expected_total_squad_value_rar,
        v_acq_expected_rar=est_acq.expected_total_squad_value_rar,
        v_pass_cvar20_rar=est_pass.expected_cvar20_squad_value_rar,
        v_acq_cvar20_rar=est_acq.expected_cvar20_squad_value_rar,
        net_acquisition_advantage_rar=net_adv,
        net_cvar20_advantage_rar=net_cvar_adv,
        purse_slot_opportunity_cost_rar=opp_cost,
        continuation_reservation_bid_lakh=round(best_bid, 2),
        shadow_price_per_100l_rar=est_pass.shadow_price_per_100l_rar,
        influential_future_roles=est_pass.influential_future_roles,
        top_future_alternatives=est_pass.top_future_alternatives,
        availability_sensitivity_delta_rar=sens_delta,
        runtime_ms=round(est_pass.runtime_ms + est_acq.runtime_ms, 2),
    )
