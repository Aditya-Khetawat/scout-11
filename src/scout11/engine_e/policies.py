"""Stage 4: Four Distinct Franchise Auction Decision Policies & Two Baselines.

All four strategic policies operate on live FranchiseAuctionState (recomputing marginal
RAR, XI hurdles, role gaps, overseas crowding, and reserve budgets at every lot) and
implement the shared PolicyDecision interface without bypassing Stage 3 constraints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_e.auction_state import AuctionState, FranchiseAuctionState
from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E
from scout11.engine_e.continuation_value import SeasonContinuationCache
from scout11.engine_e.opportunity_cost import evaluate_acquire_vs_pass
from scout11.engine_e.willingness_to_pay import (
    floor_to_ipl_bid_increment,
    score_single_candidate_dynamic,
)

STRATEGIC_POLICIES: tuple[str, ...] = (
    "expected_value_maximiser",
    "risk_adjusted_strategist",
    "balanced_squad_builder",
    "cost_efficient_value_hunter",
)
BASELINE_POLICIES: tuple[str, ...] = (
    "baseline_static_wtp",
    "baseline_projected_value",
)
ALL_STAGE4_POLICIES: tuple[str, ...] = STRATEGIC_POLICIES + BASELINE_POLICIES
STAGE5_OPPORTUNITY_POLICIES: tuple[str, ...] = (
    "expected_value_maximiser_oc",
    "risk_adjusted_strategist_oc",
    "balanced_squad_builder_oc",
    "cost_efficient_value_hunter_oc",
)
ALL_ENGINE_E_POLICIES: tuple[str, ...] = ALL_STAGE4_POLICIES + STAGE5_OPPORTUNITY_POLICIES


@dataclass(frozen=True)
class PolicyDecision:
    """Structured lot-level recommendation emitted by every Engine E auction policy."""

    policy_name: str
    participate: bool
    recommended_action: str
    maximum_bid_lakh: float
    target_bid_lakh: float
    decision_score: float
    decision_reason: str
    risk_adjustment: float
    expected_marginal_rar: float
    expected_cost_lakh: float
    estimated_surplus: float
    uncertainty_flag: str
    constraint_flag: str
    best_gap_role: str = ""
    role_gap_score: float = 0.0
    wtp_reference_lakh: float = 0.0
    is_cold_start: bool = False
    v_pass_expected_rar: float = 0.0
    v_acq_expected_rar: float = 0.0
    net_acquisition_advantage_rar: float = 0.0
    purse_slot_opportunity_cost_rar: float = 0.0
    continuation_reservation_bid_lakh: float = 0.0
    shadow_price_per_100l_rar: float = 0.0
    influential_future_roles: str = ""
    top_future_alternatives: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyEvaluationContext:
    """Strictly pre-auction lookups shared across paired policy simulations."""

    calibrator: dict[str, Any]
    clearing_lookup: dict[str, dict[str, Any]]
    competitor_lookup: dict[str, dict[str, Any]]
    static_wtp_lookup: dict[tuple[str, str], dict[str, Any]]
    continuation_cache: SeasonContinuationCache | None = None
    n_future_scenarios: int = 6


def _classify_uncertainty_flag(lot_row: pd.Series, mrar_mean: float, mrar_sd: float, clr_sd_log: float) -> str:
    if not bool(lot_row.get("is_rankable_cricketing", True)):
        return "cold_start_explicit_fallback"
    p_lo = float(lot_row.get("prob_appear_p10", 0.05) or 0.05)
    p_hi = float(lot_row.get("prob_appear_p90", 0.90) or 0.90)
    avail_width = max(p_hi - p_lo, 0.0)
    rel_cv = mrar_sd / max(abs(mrar_mean), 4.0)
    if rel_cv >= 1.10 or avail_width >= 0.55 or clr_sd_log >= 0.90:
        return "projected_high_uncertainty"
    if rel_cv >= 0.65 or avail_width >= 0.35:
        return "projected_moderate_uncertainty"
    return "projected_low_uncertainty"


def evaluate_auction_policy(
    policy_name: str,
    lot_row: pd.Series,
    franchise_state: FranchiseAuctionState,
    auction_state: AuctionState,
    ctx: PolicyEvaluationContext,
    rng: np.random.Generator | None = None,
) -> PolicyDecision:
    """Evaluate one lot dynamically for `policy_name` respecting all Stage 3 hard limits."""
    ck = str(lot_row["candidate_key"])
    fid = franchise_state.franchise_id
    bp = float(lot_row["base_price_lakh"])
    is_ovs = bool(lot_row["is_overseas"])
    is_cold = not bool(lot_row.get("is_rankable_cricketing", True))

    clr = ctx.clearing_lookup.get(ck, {})
    comp = ctx.competitor_lookup.get(ck, {})
    p_sold = float(clr.get("p_sold", 0.35))
    pred_if_sold = float(clr.get("pred_clear_price_if_sold_nominal_lakh", bp))
    clr_p80 = float(clr.get("clear_price_p80_nominal_lakh", pred_if_sold * 1.4))
    clr_sd_log = float(clr.get("clearing_price_sd_log", 0.70))
    exp_cost = round(max(bp, pred_if_sold * (0.45 + 0.55 * p_sold)), 2)

    # Hard Stage 3 feasibility checks first (cannot ever be bypassed)
    ok_base, reason_base = franchise_state.can_bid(bp, is_overseas=is_ovs)
    if not ok_base:
        cflag_map = {
            "squad_full_max_size_reached": "squad_full",
            "overseas_squad_cap_reached": "overseas_cap",
            "exceeds_reserve_protected_purse": "purse_reserve_limit",
            "exceeds_remaining_purse": "purse_reserve_limit",
        }
        return PolicyDecision(
            policy_name=policy_name,
            participate=False,
            recommended_action="PASS_CONSTRAINT",
            maximum_bid_lakh=0.0,
            target_bid_lakh=0.0,
            decision_score=-999.0,
            decision_reason=f"hard_constraint:{reason_base}",
            risk_adjustment=0.0,
            expected_marginal_rar=0.0,
            expected_cost_lakh=exp_cost,
            estimated_surplus=-exp_cost,
            uncertainty_flag="cold_start_explicit_fallback" if is_cold else "projected",
            constraint_flag=cflag_map.get(reason_base, "constraint_blocked"),
            is_cold_start=is_cold,
        )

    bcap = float(franchise_state.budget_max_bid_lakh)
    ls = franchise_state.live_summary
    rem_min = int(franchise_state.remaining_min_required)
    rem_slots = int(franchise_state.remaining_slots)
    rem_lots = max(auction_state.remaining_lots_count(), 1)
    min_bp = float(franchise_state.min_base_price_lakh)
    # Urgent slot completion window when remaining lots tighten relative to open min-squad spots
    urgent_slot_need = rem_min > 0 and (
        rem_lots <= max(18 * len(auction_state.franchises), rem_min * len(auction_state.franchises) * 2)
        or (bp <= min_bp * 1.5 and bcap <= min_bp * max(rem_min, 2) * 1.6)
    )

    # Compute baseline vs live dynamic marginal state
    if policy_name == "baseline_static_wtp":
        st_r = ctx.static_wtp_lookup.get((ck, fid))
        if st_r is not None:
            mrar = float(st_r["marginal_rar_mean"])
            msd = float(st_r["marginal_rar_sd"])
            wtp_central = float(st_r["wtp_calibrated_central_nominal_lakh"])
            wtp_cons = float(st_r["wtp_conservative_nominal_lakh"])
            wtp_model_e = float(st_r["wtp_anchor_model_e_nominal_lakh"])
            best_role = str(st_r["best_gap_role"])
            gap_score = float(st_r["role_gap_score"])
        else:
            dyn = score_single_candidate_dynamic(lot_row, ls, ctx.calibrator)
            mrar, msd = float(dyn["marginal_rar_mean"]), float(dyn["marginal_rar_sd"])
            wtp_central = float(dyn["wtp_calibrated_central_nominal_lakh"])
            wtp_cons = float(dyn["wtp_conservative_nominal_lakh"])
            wtp_model_e = float(dyn["wtp_anchor_model_e_nominal_lakh"])
            best_role, gap_score = str(dyn["best_gap_role"]), float(dyn["role_gap_score"])
    else:
        # All dynamic policies & standalone value baseline compute live state
        dyn = score_single_candidate_dynamic(lot_row, ls, ctx.calibrator)
        mrar = float(dyn["marginal_rar_mean"])
        msd = float(dyn["marginal_rar_sd"])
        wtp_central = float(dyn["wtp_calibrated_central_nominal_lakh"])
        wtp_cons = float(dyn["wtp_conservative_nominal_lakh"])
        wtp_model_e = float(dyn["wtp_anchor_model_e_nominal_lakh"])
        best_role = str(dyn["best_gap_role"])
        gap_score = float(dyn["role_gap_score"])

    uflag = _classify_uncertainty_flag(lot_row, mrar, msd, clr_sd_log)

    # ---------------- Baseline 1: Static Pre-Auction WTP ----------------
    if policy_name == "baseline_static_wtp":
        raw_ceil = max(bp, wtp_central) if urgent_slot_need and is_ovs is False else wtp_central
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost * 0.90), max_bid), min_floor_lakh=bp) if participate else 0.0
        surplus = round(wtp_central - exp_cost, 2)
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=round(surplus, 3),
            decision_reason="static_pre_auction_wtp_ceiling" if participate else "static_wtp_below_base_price",
            risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=surplus,
            uncertainty_flag=uflag,
            constraint_flag="ok",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_central, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Baseline 2: Franchise-Agnostic Projected Value ----------------
    if policy_name == "baseline_projected_value":
        uncond_rar = float(lot_row.get("uncond_total_rar_mean", -3.0) or -3.0)
        rpw = max(float(lot_row.get("runs_per_win", 75.0) or 75.0), 1.0)
        lpw_e = float(lot_row.get("lpw_2024_model_e", 500.0) or 500.0)
        cpi_f = max(float(lot_row.get("cpi_inflation_factor_2024", 1.0) or 1.0), 0.1)
        standalone_nom = (bp + max(uncond_rar, 0.0) / rpw * (lpw_e * 1.35) / cpi_f) if uncond_rar > 0.5 else (bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(standalone_nom, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp and (uncond_rar > 0.5 or urgent_slot_need)
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost), max_bid), min_floor_lakh=bp) if participate else 0.0
        surplus = round(standalone_nom - exp_cost, 2)
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=round(uncond_rar, 3),
            decision_reason="standalone_projected_value" if participate else "low_standalone_projection",
            risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=surplus,
            uncertainty_flag=uflag,
            constraint_flag="ok",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(standalone_nom, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Policy A: Expected Value Maximiser ----------------
    if policy_name == "expected_value_maximiser":
        surplus = round(wtp_central - exp_cost, 2)
        score = round(surplus + 4.0 * mrar, 3)
        if is_cold and not urgent_slot_need and bp > min_bp * 2.0:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="PASS",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="cold_start_expensive_above_fallback_prior",
                risk_adjustment=0.0,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="ok",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(wtp_central, 2),
                is_cold_start=is_cold,
            )

        worth_it = (mrar >= 1.5 and wtp_central >= bp and surplus >= -0.25 * max(wtp_central, 50.0)) or urgent_slot_need
        if not worth_it:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="PASS",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="negative_ev_surplus_or_insufficient_mrar",
                risk_adjustment=0.0,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="ok",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(wtp_central, 2),
                is_cold_start=is_cold,
            )
        raw_ceil = max(wtp_central, bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=score,
            decision_reason="positive_dynamic_ev_surplus" if participate else "budget_cap_below_base",
            risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=surplus,
            uncertainty_flag=uflag,
            constraint_flag="ok",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_central, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Policy B: Risk-Adjusted Strategist ----------------
    if policy_name == "risk_adjusted_strategist":
        p_lo = float(lot_row.get("prob_appear_p10", 0.05) or 0.05)
        p_hi = float(lot_row.get("prob_appear_p90", 0.90) or 0.90)
        avail_spread = max(p_hi - p_lo, 0.0)
        # Soft uncertainty adjustment (avoids double-vetoing normal starters already priced at wtp_cons)
        mrar_risk = mrar - 0.30 * msd - 2.5 * avail_spread
        risk_wtp_base = wtp_cons * float(np.clip(1.0 - 0.12 * max(clr_sd_log - 0.60, 0.0) - 0.15 * avail_spread, 0.65, 1.0))
        risk_adj_lakh = round(max(0.0, wtp_central - risk_wtp_base), 2)
        surplus = round(risk_wtp_base - exp_cost, 2)
        score = round(surplus + 4.5 * mrar_risk, 3)

        # Explicitly avoid expensive speculative cold-start picks unless budget fill near min base
        if is_cold and not urgent_slot_need and bp > min_bp * 1.5:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="PASS",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="risk_guard_unranked_cold_start_high_variance",
                risk_adjustment=risk_adj_lakh,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="ok",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(risk_wtp_base, 2),
                is_cold_start=is_cold,
            )

        high_var_trap = (msd > max(15.0, mrar * 1.10) or avail_spread >= 0.65) and (exp_cost > risk_wtp_base)
        worth_it = (mrar_risk > 0.5 and risk_wtp_base >= bp and not high_var_trap) or (urgent_slot_need and bp <= min_bp * 1.5)
        if not worth_it:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="PASS",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="excess_downside_variance_vs_risk_adjusted_wtp",
                risk_adjustment=risk_adj_lakh,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="ok",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(risk_wtp_base, 2),
                is_cold_start=is_cold,
            )

        raw_ceil = max(risk_wtp_base, bp if (urgent_slot_need and bp <= min_bp * 1.5) else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost * 0.85), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=score,
            decision_reason="robust_risk_adjusted_surplus" if participate else "risk_adjusted_below_base",
            risk_adjustment=risk_adj_lakh,
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=surplus,
            uncertainty_flag=uflag,
            constraint_flag="ok",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(risk_wtp_base, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Policy C: Balanced Squad Builder ----------------
    if policy_name == "balanced_squad_builder":
        role_gaps: dict[str, float] = ls["role_gaps"]
        other_critical_sum = sum(g for r, g in role_gaps.items() if r != best_role and g >= 0.35)
        max_other_gap = max((g for r, g in role_gaps.items() if r != best_role), default=0.0)
        # Reserve purse explicitly for unfilled critical/moderate structural gaps
        per_gap_reserve = 110.0 if auction_state.rules.auction_type == "mega" else 75.0
        gap_reserve = min(bcap * 0.65, per_gap_reserve * other_critical_sum)
        eff_balance_cap = max(0.0, bcap - gap_reserve) if rem_lots > 20 * len(auction_state.franchises) else bcap

        is_bowl_needed = float(lot_row.get("cond_overs_mean", 0.0) or 0.0) >= 10.0 and int(ls["viable_bowlers_count"]) < 6
        gap_boost = 1.0 + 0.30 * float(np.clip(gap_score, 0.0, 1.2)) + (0.15 if is_bowl_needed else 0.0)
        bal_wtp = wtp_central * gap_boost
        surplus = round(bal_wtp - exp_cost, 2)
        score = round(surplus + 12.0 * gap_score + (3.0 * mrar), 3)

        # Wait/Pass on already-saturated roles while critical gaps remain unfilled (unless elite star/cheap fill)
        role_saturated = gap_score < 0.15 and not is_bowl_needed
        exceptional = mrar >= 20.0 and exp_cost <= eff_balance_cap
        if role_saturated and max_other_gap >= 0.50 and not urgent_slot_need and not exceptional and bp > min_bp * 1.5:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="WAIT",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="role_saturated_preserve_purse_for_critical_gaps",
                risk_adjustment=0.0,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="critical_gap_purse_reserve",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(bal_wtp, 2),
                is_cold_start=is_cold,
            )

        if eff_balance_cap < bp and not urgent_slot_need:
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="WAIT",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=score,
                decision_reason="purse_reserved_for_unresolved_gaps",
                risk_adjustment=0.0,
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=surplus,
                uncertainty_flag=uflag,
                constraint_flag="critical_gap_purse_reserve",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(bal_wtp, 2),
                is_cold_start=is_cold,
            )

        allowed_cap = bcap if (gap_score >= 0.45 or is_bowl_needed or urgent_slot_need) else eff_balance_cap
        raw_ceil = max(bal_wtp, bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, allowed_cap, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp and (gap_score >= 0.20 or mrar >= 4.0 or urgent_slot_need)
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=score,
            decision_reason="addresses_unfilled_squad_role_gap" if participate else "low_structural_gap_fit",
            risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=surplus,
            uncertainty_flag=uflag,
            constraint_flag="ok",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(bal_wtp, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Policy D: Cost-Efficient Value Hunter ----------------
    if policy_name == "cost_efficient_value_hunter":
        # Anchor strictly on B3.1 Model E marginal auction slope + strict value-per-crore discipline
        rar_per_100l = mrar / max(exp_cost / 100.0, 0.20)
        eff_hurdle = 3.2 if rem_lots > 25 * len(auction_state.franchises) else 1.8
        # Prevent blowing remaining purse per slot early unless elite ROI
        purse_per_open = float(franchise_state.remaining_purse_lakh) / max(rem_slots * 0.65, 1.0)
        pace_cap = min(bcap, max(min_bp * 2.0, purse_per_open * 1.45)) if rem_min >= 4 else bcap

        # Reject cheap flyers with non-positive value AND reject expensive lots above Model E value ceiling
        too_expensive_vs_e = exp_cost > wtp_model_e * 1.15 and rar_per_100l < 5.5
        cheap_no_value = mrar < 1.5 and not urgent_slot_need
        if (too_expensive_vs_e or cheap_no_value or (rar_per_100l < eff_hurdle and not urgent_slot_need)):
            reason = (
                "reject_cheap_negative_or_low_mrar"
                if cheap_no_value
                else "overpriced_relative_to_model_e_clearing"
            )
            return PolicyDecision(
                policy_name=policy_name,
                participate=False,
                recommended_action="PASS",
                maximum_bid_lakh=0.0,
                target_bid_lakh=0.0,
                decision_score=round(rar_per_100l, 3),
                decision_reason=reason,
                risk_adjustment=round(max(0.0, wtp_central - wtp_model_e), 2),
                expected_marginal_rar=round(mrar, 3),
                expected_cost_lakh=exp_cost,
                estimated_surplus=round(wtp_model_e - exp_cost, 2),
                uncertainty_flag=uflag,
                constraint_flag="ok",
                best_gap_role=best_role,
                role_gap_score=gap_score,
                wtp_reference_lakh=round(wtp_model_e, 2),
                is_cold_start=is_cold,
            )

        raw_ceil = max(wtp_model_e * (1.12 if rar_per_100l >= 6.5 else 0.98), bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, pace_cap, bcap), min_floor_lakh=bp)
        participate = max_bid >= bp
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost * 0.85), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name,
            participate=participate,
            recommended_action="BID" if participate else "PASS",
            maximum_bid_lakh=max_bid,
            target_bid_lakh=target_bid,
            decision_score=round(rar_per_100l, 3),
            decision_reason="high_rar_per_crore_model_e_value" if participate else "pace_or_budget_cap_below_base",
            risk_adjustment=round(max(0.0, wtp_central - wtp_model_e), 2),
            expected_marginal_rar=round(mrar, 3),
            expected_cost_lakh=exp_cost,
            estimated_surplus=round(wtp_model_e - exp_cost, 2),
            uncertainty_flag=uflag,
            constraint_flag="ok" if bcap <= pace_cap else "purse_pace_discipline",
            best_gap_role=best_role,
            role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_model_e, 2),
            is_cold_start=is_cold,
        )

    # ---------------- Stage 5 Opportunity-Cost Policies ----------------
    if policy_name in STAGE5_OPPORTUNITY_POLICIES:
        return _evaluate_stage5_opportunity_policy(
            policy_name=policy_name,
            lot_row=lot_row,
            franchise_state=franchise_state,
            auction_state=auction_state,
            ctx=ctx,
            mrar=mrar,
            msd=msd,
            wtp_central=wtp_central,
            wtp_cons=wtp_cons,
            wtp_model_e=wtp_model_e,
            best_role=best_role,
            gap_score=gap_score,
            exp_cost=exp_cost,
            clr_sd_log=clr_sd_log,
            uflag=uflag,
            urgent_slot_need=urgent_slot_need,
        )

    raise ValueError(f"Unknown Engine E policy: {policy_name}")


def _evaluate_stage5_opportunity_policy(
    policy_name: str,
    lot_row: pd.Series,
    franchise_state: FranchiseAuctionState,
    auction_state: AuctionState,
    ctx: PolicyEvaluationContext,
    mrar: float,
    msd: float,
    wtp_central: float,
    wtp_cons: float,
    wtp_model_e: float,
    best_role: str,
    gap_score: float,
    exp_cost: float,
    clr_sd_log: float,
    uflag: str,
    urgent_slot_need: bool,
) -> PolicyDecision:
    """Evaluate one Stage 5 dynamic opportunity-cost policy via paired CRN Acquire-vs-Pass lookahead."""
    if ctx.continuation_cache is None:
        raise ValueError("PolicyEvaluationContext.continuation_cache is required for Stage 5 _oc policies.")

    bp = float(lot_row["base_price_lakh"])
    bcap = float(franchise_state.budget_max_bid_lakh)
    min_bp = float(franchise_state.min_base_price_lakh)
    is_cold = not bool(lot_row.get("is_rankable_cricketing", True))
    ls = franchise_state.live_summary

    # Fast pre-screening strictly on cold-start/negative-value flyers before launching CRN lookahead
    if policy_name == "expected_value_maximiser_oc" and is_cold and not urgent_slot_need and bp > min_bp * 2.0:
        return PolicyDecision(
            policy_name=policy_name, participate=False, recommended_action="PASS",
            maximum_bid_lakh=0.0, target_bid_lakh=0.0, decision_score=round(wtp_central - exp_cost, 3),
            decision_reason="cold_start_expensive_above_fallback_prior", risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(wtp_central - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_central, 2), is_cold_start=is_cold,
        )
    if policy_name == "risk_adjusted_strategist_oc" and is_cold and not urgent_slot_need and bp > min_bp * 1.5:
        return PolicyDecision(
            policy_name=policy_name, participate=False, recommended_action="PASS",
            maximum_bid_lakh=0.0, target_bid_lakh=0.0, decision_score=round(wtp_cons - exp_cost, 3),
            decision_reason="risk_guard_unranked_cold_start_high_variance",
            risk_adjustment=round(max(0.0, wtp_central - wtp_cons), 2),
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(wtp_cons - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_cons, 2), is_cold_start=is_cold,
        )
    if policy_name == "cost_efficient_value_hunter_oc" and mrar < 1.0 and not urgent_slot_need:
        return PolicyDecision(
            policy_name=policy_name, participate=False, recommended_action="PASS",
            maximum_bid_lakh=0.0, target_bid_lakh=0.0, decision_score=round(mrar, 3),
            decision_reason="reject_cheap_negative_or_low_mrar",
            risk_adjustment=round(max(0.0, wtp_central - wtp_model_e), 2),
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(wtp_model_e - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_model_e, 2), is_cold_start=is_cold,
        )
    if mrar <= 0.0 and not urgent_slot_need and gap_score < 0.20:
        return PolicyDecision(
            policy_name=policy_name, participate=False, recommended_action="PASS",
            maximum_bid_lakh=0.0, target_bid_lakh=0.0, decision_score=round(mrar, 3),
            decision_reason="nonpositive_marginal_value_no_critical_gap", risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(wtp_central - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(wtp_central, 2), is_cold_start=is_cold,
        )

    probe_map = {
        "expected_value_maximiser_oc": min(bcap, max(wtp_central * 1.45, exp_cost * 1.30, bp)),
        "risk_adjusted_strategist_oc": min(bcap, max(wtp_cons * 1.25, exp_cost, bp)),
        "balanced_squad_builder_oc": min(bcap, max(wtp_central * (1.20 + 0.30 * min(gap_score, 1.2)), bp)),
        "cost_efficient_value_hunter_oc": min(bcap, max(wtp_model_e * 1.35, wtp_central * 1.15, bp)),
    }
    oc = evaluate_acquire_vs_pass(
        lot_row=lot_row,
        franchise_state=franchise_state,
        auction_state=auction_state,
        cache=ctx.continuation_cache,
        clearing_lookup=ctx.clearing_lookup,
        competitor_lookup=ctx.competitor_lookup,
        proposed_cost_lakh=min(max(bp, exp_cost), max(bp, bcap)),
        wtp_upper_probe_lakh=probe_map[policy_name],
        n_future_scenarios=ctx.n_future_scenarios,
        compute_breakeven=True,
        compute_sensitivity=False,
    )

    p_lo = float(lot_row.get("prob_appear_p10", 0.05) or 0.05)
    p_hi = float(lot_row.get("prob_appear_p90", 0.90) or 0.90)
    avail_spread = max(p_hi - p_lo, 0.0)
    res_bid = float(oc.continuation_reservation_bid_lakh)
    oc_meta = {
        "v_pass_expected_rar": oc.v_pass_expected_rar,
        "v_acq_expected_rar": oc.v_acq_expected_rar,
        "net_acquisition_advantage_rar": oc.net_acquisition_advantage_rar,
        "purse_slot_opportunity_cost_rar": oc.purse_slot_opportunity_cost_rar,
        "continuation_reservation_bid_lakh": oc.continuation_reservation_bid_lakh,
        "shadow_price_per_100l_rar": oc.shadow_price_per_100l_rar,
        "influential_future_roles": oc.influential_future_roles,
        "top_future_alternatives": oc.top_future_alternatives,
    }

    if policy_name == "expected_value_maximiser_oc":
        raw_ceil = max(res_bid, bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = (max_bid >= bp) and (res_bid >= bp or urgent_slot_need)
        action = "BID" if participate else ("WAIT" if oc.purse_slot_opportunity_cost_rar > 1.0 else "PASS")
        reason = "positive_continuation_net_advantage" if participate else "negative_continuation_net_advantage_wait_future"
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name, participate=participate, recommended_action=action,
            maximum_bid_lakh=max_bid, target_bid_lakh=target_bid,
            decision_score=round(oc.net_acquisition_advantage_rar, 3), decision_reason=reason,
            risk_adjustment=0.0, expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(res_bid - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(res_bid, 2), is_cold_start=is_cold, **oc_meta,
        )

    if policy_name == "risk_adjusted_strategist_oc":
        risk_net = 0.60 * oc.net_acquisition_advantage_rar + 0.40 * oc.net_cvar20_advantage_rar - 0.15 * msd - 1.25 * avail_spread
        risk_disc = float(np.clip(1.0 - 0.10 * max(clr_sd_log - 0.60, 0.0) - 0.14 * avail_spread, 0.65, 1.0))
        adj_res_bid = res_bid * risk_disc
        raw_ceil = max(adj_res_bid, bp if (urgent_slot_need and bp <= min_bp * 1.5) else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = (max_bid >= bp) and ((risk_net > -0.25 and adj_res_bid >= bp) or (urgent_slot_need and bp <= min_bp * 1.5))
        action = "BID" if participate else ("WAIT" if oc.net_cvar20_advantage_rar < 0 else "PASS")
        reason = "positive_cvar20_continuation_advantage" if participate else "downside_cvar20_opportunity_cost_exceeds_gain"
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost * 0.85), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name, participate=participate, recommended_action=action,
            maximum_bid_lakh=max_bid, target_bid_lakh=target_bid,
            decision_score=round(risk_net, 3), decision_reason=reason,
            risk_adjustment=round(max(0.0, res_bid - adj_res_bid), 2),
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(adj_res_bid - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(adj_res_bid, 2), is_cold_start=is_cold, **oc_meta,
        )

    if policy_name == "balanced_squad_builder_oc":
        role_gaps: dict[str, float] = ls["role_gaps"]
        max_other_gap = max((g for r, g in role_gaps.items() if r != best_role), default=0.0)
        is_bowl_needed = float(lot_row.get("cond_overs_mean", 0.0) or 0.0) >= 10.0 and int(ls["viable_bowlers_count"]) < 6
        role_saturated = gap_score < 0.15 and not is_bowl_needed
        bal_score = round(oc.net_acquisition_advantage_rar + 2.5 * gap_score, 3)

        # Wait when role saturated, other critical gaps exist, and continuation confirms positive opportunity cost
        wait_for_future_role = (
            role_saturated
            and max_other_gap >= 0.50
            and not urgent_slot_need
            and bp > min_bp * 1.5
            and (oc.purse_slot_opportunity_cost_rar > 0.5 or oc.net_acquisition_advantage_rar < 1.5)
        )
        if wait_for_future_role:
            return PolicyDecision(
                policy_name=policy_name, participate=False, recommended_action="WAIT",
                maximum_bid_lakh=0.0, target_bid_lakh=0.0, decision_score=bal_score,
                decision_reason="role_saturated_continuation_preserves_purse_for_scarce_roles",
                risk_adjustment=0.0, expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
                estimated_surplus=round(res_bid - exp_cost, 2), uncertainty_flag=uflag,
                constraint_flag="critical_gap_purse_reserve", best_gap_role=best_role, role_gap_score=gap_score,
                wtp_reference_lakh=round(res_bid, 2), is_cold_start=is_cold, **oc_meta,
            )

        gap_scale = 1.0 + 0.12 * float(np.clip(gap_score, 0.0, 1.0)) + (0.06 if is_bowl_needed else 0.0)
        raw_ceil = max(res_bid * gap_scale, bp if urgent_slot_need else 0.0)
        max_bid = floor_to_ipl_bid_increment(min(raw_ceil, bcap), min_floor_lakh=bp)
        participate = (max_bid >= bp) and ((res_bid >= bp and (oc.net_acquisition_advantage_rar >= -0.4 or gap_score >= 0.25)) or urgent_slot_need)
        reason = "continuation_role_scarcity_fit" if participate else "wait_for_stronger_future_role_alternatives"
        target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost), max_bid), min_floor_lakh=bp) if participate else 0.0
        return PolicyDecision(
            policy_name=policy_name, participate=participate,
            recommended_action="BID" if participate else "WAIT",
            maximum_bid_lakh=max_bid, target_bid_lakh=target_bid,
            decision_score=bal_score, decision_reason=reason, risk_adjustment=0.0,
            expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
            estimated_surplus=round(res_bid - exp_cost, 2), uncertainty_flag=uflag,
            constraint_flag="ok", best_gap_role=best_role, role_gap_score=gap_score,
            wtp_reference_lakh=round(res_bid, 2), is_cold_start=is_cold, **oc_meta,
        )

    # cost_efficient_value_hunter_oc: endogenous shadow price + Model E clearing discipline
    net_per_100l = oc.net_acquisition_advantage_rar / max(exp_cost / 100.0, 0.25)
    eff_ceil = min(res_bid, max(wtp_model_e * 1.25, res_bid * 0.90))
    if urgent_slot_need:
        eff_ceil = max(eff_ceil, bp)
    too_costly_vs_shadow = (oc.net_acquisition_advantage_rar < 0.0 or res_bid < exp_cost * 0.92) and not urgent_slot_need
    max_bid = 0.0 if too_costly_vs_shadow else floor_to_ipl_bid_increment(min(eff_ceil, bcap), min_floor_lakh=bp)
    participate = max_bid >= bp
    reason = "positive_net_continuation_per_crore_vs_model_e" if participate else "future_shadow_price_exceeds_lot_surplus"
    target_bid = floor_to_ipl_bid_increment(min(max(bp, exp_cost * 0.85), max_bid), min_floor_lakh=bp) if participate else 0.0
    return PolicyDecision(
        policy_name=policy_name, participate=participate,
        recommended_action="BID" if participate else "WAIT",
        maximum_bid_lakh=max_bid, target_bid_lakh=target_bid,
        decision_score=round(net_per_100l, 3), decision_reason=reason,
        risk_adjustment=round(max(0.0, res_bid - eff_ceil), 2),
        expected_marginal_rar=round(mrar, 3), expected_cost_lakh=exp_cost,
        estimated_surplus=round(eff_ceil - exp_cost, 2), uncertainty_flag=uflag,
        constraint_flag="ok" if not too_costly_vs_shadow else "shadow_price_discipline",
        best_gap_role=best_role, role_gap_score=gap_score,
        wtp_reference_lakh=round(eff_ceil, 2), is_cold_start=is_cold, **oc_meta,
    )


@dataclass
class PolicyAuctionAgent:
    """Adapter bridging any Stage 4 policy cleanly into Stage 3 BiddingAgent & audit logs."""

    policy_name: str
    ctx: PolicyEvaluationContext
    decision_records: list[dict[str, Any]] = field(default_factory=list)
    rtm_multiplier: float = 1.05

    def get_lot_ceiling(
        self,
        lot_row: pd.Series,
        franchise_state: FranchiseAuctionState,
        auction_state: AuctionState,
        rng: np.random.Generator,
    ) -> tuple[bool, float, float]:
        dec = evaluate_auction_policy(
            self.policy_name,
            lot_row,
            franchise_state,
            auction_state,
            self.ctx,
            rng=rng,
        )
        rec = dec.to_dict()
        rec["run_id"] = auction_state.run_id
        rec["playing_season"] = auction_state.playing_season
        rec["seed"] = auction_state.seed
        rec["target_franchise_id"] = franchise_state.franchise_id
        rec["lot_idx"] = auction_state.current_lot_idx
        rec["candidate_key"] = str(lot_row["candidate_key"])
        rec["player_name"] = str(lot_row.get("player_name") or lot_row["candidate_key"])
        rec["pool_cohort"] = str(lot_row.get("pool_cohort") or "projected_b2_pool")
        rec["base_price_lakh"] = float(lot_row["base_price_lakh"])
        rec["remaining_purse_before_lakh"] = franchise_state.remaining_purse_lakh
        rec["remaining_slots_before"] = franchise_state.remaining_slots
        rec["model_version"] = MODEL_VERSION_ENGINE_E
        self.decision_records.append(rec)

        if not dec.participate:
            return False, 0.0, 0.0
        rtm_cap = floor_to_ipl_bid_increment(
            min(dec.maximum_bid_lakh * self.rtm_multiplier, franchise_state.budget_max_bid_lakh),
            min_floor_lakh=float(lot_row["base_price_lakh"]),
        )
        return True, dec.maximum_bid_lakh, rtm_cap
