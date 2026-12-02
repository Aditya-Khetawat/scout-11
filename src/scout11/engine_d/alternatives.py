"""Generate and explain distinct feasible squad alternatives (EV, Risk-Adjusted, Balanced, Cost-Efficient)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_d.scenarios import FranchiseDecisionContext, ScenarioPack
from scout11.engine_d.squad_optimizer import SquadStrategySpec, optimize_auction_squad


def build_default_strategies(rule_cfg: Any) -> list[SquadStrategySpec]:
    """Build 4 structurally differentiated strategy specifications calibrated to franchise room."""
    rem_slots = int(getattr(rule_cfg, "remaining_squad_slots_pre_auction", 10))
    pre_n = int(getattr(rule_cfg, "pre_auction_retained_count", 15))
    balanced_min_sq = min(int(rule_cfg.max_squad_size), max(int(rule_cfg.min_squad_size), min(22, pre_n + max(rem_slots - 2, 2))))
    cost_eff_min_sq = max(int(rule_cfg.min_squad_size), pre_n)

    return [
        SquadStrategySpec(
            strategy_name="expected_value",
            risk_cvar_weight=0.0,
            balance_weight=1.40,
            cost_penalty_per_100l=0.0,
            purse_fraction_limit=1.0,
            cost_column="decision_cost_nominal_lakh",
            min_squad_target=int(rule_cfg.min_squad_size),
            max_squad_target=int(rule_cfg.max_squad_size),
            min_wk_squad=int(rule_cfg.min_wicketkeepers_squad),
            min_viable_bowlers_squad=6,
            reserve_depth_multiplier=0.16,
        ),
        SquadStrategySpec(
            strategy_name="risk_adjusted",
            risk_cvar_weight=0.90,
            balance_weight=1.50,
            cost_penalty_per_100l=0.0,
            purse_fraction_limit=1.0,
            cost_column="decision_cost_nominal_lakh",
            min_squad_target=balanced_min_sq if rem_slots >= 6 else int(rule_cfg.min_squad_size),
            max_squad_target=int(rule_cfg.max_squad_size),
            min_wk_squad=min(2, int(rule_cfg.max_squad_size) - int(rule_cfg.min_xi_viable_bowlers)),
            min_viable_bowlers_squad=7 if rem_slots >= 5 else 6,
            reserve_depth_multiplier=0.20,
        ),
        SquadStrategySpec(
            strategy_name="balanced_depth",
            risk_cvar_weight=0.25,
            balance_weight=2.40,
            cost_penalty_per_100l=0.15,
            purse_fraction_limit=1.0,
            cost_column="decision_cost_nominal_lakh",
            min_squad_target=balanced_min_sq,
            max_squad_target=int(rule_cfg.max_squad_size),
            min_wk_squad=2,
            min_viable_bowlers_squad=8 if rem_slots >= 6 else 6,
            reserve_depth_multiplier=0.17,
        ),
        SquadStrategySpec(
            strategy_name="cost_efficient",
            risk_cvar_weight=0.15,
            balance_weight=1.0,
            cost_penalty_per_100l=2.50,
            purse_fraction_limit=0.70,
            cost_column="decision_cost_nominal_lakh",
            min_squad_target=cost_eff_min_sq,
            max_squad_target=int(rule_cfg.max_squad_size),
            min_wk_squad=int(rule_cfg.min_wicketkeepers_squad),
            min_viable_bowlers_squad=6,
            reserve_depth_multiplier=0.12,
        ),
    ]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def _explain_excluded_top_candidates(
    ctx: FranchiseDecisionContext,
    squad_df: pd.DataFrame,
    rem_purse_lakh: float,
    ovs_used: int,
) -> str:
    """Summarize top-value non-selected candidates and concrete reason each was excluded."""
    if squad_df.empty:
        return "infeasible_squad"
    sel_keys = set(squad_df["player_key"].astype(str))
    cands = ctx.players_df[
        (~ctx.players_df["is_fixed_incumbent"].astype(bool))
        & (~ctx.players_df["player_key"].astype(str).isin(sel_keys))
    ].sort_values("uncond_rar_mean", ascending=False)
    if cands.empty:
        return "no_remaining_candidates"

    ovs_rem = ctx.rule_config.max_overseas_squad - ovs_used
    sq_rem = ctx.rule_config.max_squad_size - len(squad_df)
    notes: list[str] = []
    for r in cands.head(4).itertuples():
        cost_v = float(r.decision_cost_nominal_lakh)
        if bool(r.is_overseas) and ovs_rem <= 0:
            why = "overseas_squad_cap_8_reached"
        elif sq_rem <= 0:
            why = "squad_cap_25_reached_lower_net_upgrade"
        elif cost_v > rem_purse_lakh:
            why = f"exceeds_rem_purse(₹{cost_v:.0f}L>₹{rem_purse_lakh:.0f}L)"
        elif float(r.prob_appear_p10) < 0.15 and float(r.cond_total_rar_sd) > 12.0:
            why = "high_availability_or_downside_variance"
        else:
            why = f"lower_value_per_slot_or_role_redundancy(₹{cost_v:.0f}L)"
        notes.append(f"{r.player_name} ({r.uncond_rar_mean:+.1f} RAR, ₹{cost_v:.0f}L): {why}")
    return "; ".join(notes)


def generate_squad_alternatives(
    ctx: FranchiseDecisionContext,
    scenarios: ScenarioPack,
    enforce_distinctness: bool = True,
) -> dict[str, Any]:
    """Construct EV, Risk-Adjusted, Balanced, and Cost-Efficient feasible squads plus trade-off report."""
    rule_cfg = ctx.rule_config
    strategies = build_default_strategies(rule_cfg)
    results: dict[str, dict[str, Any]] = {}
    prior_buys_union: set[str] = set()

    for spec in strategies:
        res = optimize_auction_squad(ctx, scenarios, spec)
        if res["is_feasible"] and not res["squad_df"].empty:
            sq = res["squad_df"]
            buys = set(sq.loc[~sq["is_fixed_incumbent"].astype(bool), "player_key"].astype(str))
            if enforce_distinctness and spec.strategy_name != "expected_value" and len(buys) >= 3:
                ev_buys = set(
                    results["expected_value"]["squad_df"]
                    .loc[~results["expected_value"]["squad_df"]["is_fixed_incumbent"].astype(bool), "player_key"]
                    .astype(str)
                ) if "expected_value" in results and not results["expected_value"]["squad_df"].empty else set()
                if ev_buys and _jaccard(buys, ev_buys) > 0.78:
                    # Require meaningful differentiation when team has enough open slots/candidates
                    req_diff = min(3, max(1, len(buys) // 3))
                    alt_res = optimize_auction_squad(
                        ctx,
                        scenarios,
                        spec,
                        diversity_avoid_keys=ev_buys,
                        min_new_signings_different=req_diff,
                    )
                    if alt_res["is_feasible"] and not alt_res["squad_df"].empty:
                        res = alt_res
                        sq = res["squad_df"]
                        buys = set(sq.loc[~sq["is_fixed_incumbent"].astype(bool), "player_key"].astype(str))
            prior_buys_union |= buys
        results[spec.strategy_name] = res

    # Recompute trade-off comparisons relative to expected_value reference
    ev_res = results.get("expected_value", {})
    ev_ev = ev_res.get("evaluation", {})
    ev_val = ev_res.get("validation", {})
    ev_rar = float(ev_ev.get("expected_team_rar", 0.0))
    ev_cvar = float(ev_ev.get("cvar_20_rar", 0.0))
    ev_spend = float(ev_val.get("auction_spend_lakh", 0.0))
    ev_buys = (
        set(
            ev_res["squad_df"].loc[~ev_res["squad_df"]["is_fixed_incumbent"].astype(bool), "player_key"].astype(str)
        )
        if not ev_res.get("squad_df", pd.DataFrame()).empty
        else set()
    )

    comp_rows: list[dict[str, Any]] = []
    for spec in strategies:
        nm = spec.strategy_name
        res = results[nm]
        sq = res.get("squad_df", pd.DataFrame())
        ev_d = res.get("evaluation", {})
        val_d = res.get("validation", {})
        xi_d = res.get("xi_result", {})

        buys_df = sq[~sq["is_fixed_incumbent"].astype(bool)] if not sq.empty else pd.DataFrame()
        buy_keys = set(buys_df["player_key"].astype(str)) if not buys_df.empty else set()
        spend = float(val_d.get("auction_spend_lakh", 0.0) or 0.0)
        rem_p = float(val_d.get("remaining_purse_lakh", rule_cfg.opening_auction_purse_lakh) or 0.0)
        exp_rar = float(ev_d.get("expected_team_rar", 0.0))
        cvar_rar = float(ev_d.get("cvar_20_rar", 0.0))
        roles_cov = int(ev_d.get("roles_covered_count", 0))
        ovs_cnt = int(val_d.get("overseas_count", 0))

        # True expected spend using expected nominal cost (even if risk_adjusted budgeted under P80!)
        exp_spend_nom = float(buys_df["decision_cost_nominal_lakh"].sum()) if not buys_df.empty else 0.0
        p80_spend_nom = float(buys_df["cost_p80_nominal_lakh"].sum()) if not buys_df.empty else 0.0
        p80_fits = p80_spend_nom <= rule_cfg.opening_auction_purse_lakh + 1e-6

        new_names = ", ".join(buys_df.sort_values("uncond_rar_mean", ascending=False)["player_name"].head(6).astype(str).tolist()) if not buys_df.empty else "none"
        excl_summary = _explain_excluded_top_candidates(ctx, sq, rule_cfg.opening_auction_purse_lakh - exp_spend_nom, ovs_cnt)

        # Sensitivity flag on thin-margin signings (players near P10 downside or cost edge)
        if not buys_df.empty:
            fragile = buys_df[(buys_df["prob_appear_mean"] < 0.25) | (buys_df["cond_total_rar_sd"] > 14.0)]
            sens_note = f"{len(fragile)} volatile signings (high SD/low P(appear)): " + ", ".join(fragile["player_name"].head(3).astype(str).tolist()) if not fragile.empty else "stable_core_signings"
        else:
            sens_note = "no_new_signings"

        tradeoff_summary = (
            f"ΔEV={exp_rar - ev_rar:+.1f} RAR, ΔCVaR20={cvar_rar - ev_cvar:+.1f} RAR, "
            f"Spend=₹{exp_spend_nom:.0f}L (vs EV {exp_spend_nom - ev_spend:+.0f}L), "
            f"P80-buffer_fits={p80_fits}, Roles={roles_cov}/8, Overlap_w_EV={_jaccard(buy_keys, ev_buys):.2f}."
        )

        comp_rows.append(
            {
                "franchise_id": rule_cfg.franchise_id,
                "playing_season": rule_cfg.playing_season,
                "strategy_name": nm,
                "is_feasible": bool(res.get("is_feasible", False)),
                "solver_status": str(res.get("solver_status", "")),
                "squad_size": int(val_d.get("squad_size", 0)),
                "incumbents_count": int(sq["is_fixed_incumbent"].astype(bool).sum()) if not sq.empty else 0,
                "new_signings_count": int(len(buys_df)),
                "overseas_count": ovs_cnt,
                "wicketkeeper_count": int(val_d.get("wicketkeeper_count", 0)),
                "viable_bowlers_count": int(ev_d.get("viable_bowlers_count", 0)),
                "roles_covered_count": roles_cov,
                "role_balance_penalty": float(ev_d.get("role_balance_penalty", 0.0)),
                "expected_auction_spend_lakh": round(exp_spend_nom, 2),
                "p80_auction_spend_lakh": round(p80_spend_nom, 2),
                "p80_purse_safe": bool(p80_fits),
                "remaining_purse_lakh": round(rule_cfg.opening_auction_purse_lakh - exp_spend_nom, 2),
                "expected_team_rar": round(exp_rar, 2),
                "expected_xi_rar": float(xi_d.get("xi_expected_rar", ev_d.get("expected_xi_rar", 0.0))),
                "expected_depth_insurance_rar": float(ev_d.get("expected_depth_insurance_rar", 0.0)),
                "expected_team_war": float(ev_d.get("expected_team_war", 0.0)),
                "rar_sd": float(ev_d.get("rar_sd", 0.0)),
                "rar_p10": float(ev_d.get("rar_p10", 0.0)),
                "rar_p90": float(ev_d.get("rar_p90", 0.0)),
                "cvar_20_rar": round(cvar_rar, 2),
                "rar_per_100l_spent": round(exp_rar / max(exp_spend_nom / 100.0, 0.5), 2),
                "delta_ev_rar_vs_ev_strategy": round(exp_rar - ev_rar, 2),
                "delta_cvar20_vs_ev_strategy": round(cvar_rar - ev_cvar, 2),
                "delta_spend_vs_ev_strategy_lakh": round(exp_spend_nom - ev_spend, 2),
                "jaccard_buys_vs_ev": round(_jaccard(buy_keys, ev_buys), 3),
                "top_new_signings": new_names,
                "squad_weaknesses": "; ".join(ev_d.get("weaknesses", [])) or "none",
                "excluded_candidates_notes": excl_summary,
                "assumption_sensitivity_notes": sens_note,
                "tradeoff_summary": tradeoff_summary,
            }
        )

    return {
        "results_by_strategy": results,
        "comparison_df": pd.DataFrame(comp_rows),
    }
