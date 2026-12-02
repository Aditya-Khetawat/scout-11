"""Stage 5 Paired Multi-Seed Continuation & Opportunity-Cost Evaluation Harness.

Pairs the four original Stage 4 policies, four Stage 5 dynamic opportunity-cost
(`*_oc`) counterparts, and two baselines across identical starting rosters, purses,
approximate IPL tier sequences, and pre-drawn competitor CRN shocks, scoring all
finalized squads uniformly with Engine D's non-additive 250-scenario team evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_e.auction_state import (
    build_auction_lot_sequence,
    initialize_auction_state_from_bundle,
)
from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle
from scout11.engine_e.clearing_price import ClearingPriceBundle
from scout11.engine_e.competitor_demand import CompetitorDemandBundle
from scout11.engine_e.continuation_value import (
    benchmark_continuation_vs_exact_milp,
    build_season_continuation_cache,
)
from scout11.engine_e.opportunity_cost import evaluate_acquire_vs_pass
from scout11.engine_e.policies import (
    ALL_ENGINE_E_POLICIES,
    BASELINE_POLICIES,
    STAGE5_OPPORTUNITY_POLICIES,
    STRATEGIC_POLICIES,
)
from scout11.engine_e.policy_evaluation import (
    _build_policy_context_for_season,
    _build_season_engine_d_universe,
    run_paired_policy_evaluation,
)
from scout11.engine_e.willingness_to_pay import WTPBundle

POLICY_PAIR_MAP: tuple[tuple[str, str], ...] = (
    ("expected_value_maximiser", "expected_value_maximiser_oc"),
    ("risk_adjusted_strategist", "risk_adjusted_strategist_oc"),
    ("balanced_squad_builder", "balanced_squad_builder_oc"),
    ("cost_efficient_value_hunter", "cost_efficient_value_hunter_oc"),
)


@dataclass
class Stage5EvaluationBundle:
    """Complete Stage 5 paired policy outcomes, Stage4-vs-Stage5 deltas, flips & diagnostics."""

    results_df: pd.DataFrame
    comparison_df: pd.DataFrame
    decisions_df: pd.DataFrame
    season_policy_summary_df: pd.DataFrame
    paired_deltas_df: pd.DataFrame
    decision_flip_summary_df: pd.DataFrame
    illustrative_flips_df: pd.DataFrame
    continuation_diagnostics_df: pd.DataFrame


def _compute_paired_stage5_vs_stage4_deltas(
    results_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize paired Stage 5 (_oc) minus Stage 4 improvements/tradeoffs on matched seeds."""
    rows: list[dict[str, Any]] = []
    seasons = sorted(results_df["playing_season"].unique().tolist())

    for yr in seasons:
        r_yr = results_df[results_df["playing_season"] == yr]
        c_yr = comparison_df[comparison_df["playing_season"] == yr]
        for s4_name, s5_name in POLICY_PAIR_MAP:
            sub_4 = r_yr[r_yr["policy_name"] == s4_name].set_index(["seed", "target_franchise_id"])
            sub_5 = r_yr[r_yr["policy_name"] == s5_name].set_index(["seed", "target_franchise_id"])
            common = sub_4.index.intersection(sub_5.index)
            if len(common) == 0:
                continue
            a4 = sub_4.loc[common]
            a5 = sub_5.loc[common]

            j_sub = c_yr[
                ((c_yr["policy_a"] == s4_name) & (c_yr["policy_b"] == s5_name))
                | ((c_yr["policy_a"] == s5_name) & (c_yr["policy_b"] == s4_name))
            ]
            mean_jac = float(j_sub["jaccard_acquisitions"].mean()) if not j_sub.empty else np.nan

            agg_inc_4 = float(a4["incremental_acquisition_rar"].sum() / max(a4["total_spend_lakh"].sum() / 100.0, 0.25))
            agg_inc_5 = float(a5["incremental_acquisition_rar"].sum() / max(a5["total_spend_lakh"].sum() / 100.0, 0.25))

            ev_diff = a5["expected_team_rar"] - a4["expected_team_rar"]
            cv_diff = a5["cvar_20_rar"] - a4["cvar_20_rar"]

            rows.append(
                {
                    "playing_season": int(yr),
                    "auction_type": str(a4["auction_type"].iloc[0]),
                    "policy_family": s4_name,
                    "stage4_policy": s4_name,
                    "stage5_policy": s5_name,
                    "n_paired_runs": int(len(common)),
                    "mean_ev_rar_s4": round(float(a4["expected_team_rar"].mean()), 2),
                    "mean_ev_rar_oc": round(float(a5["expected_team_rar"].mean()), 2),
                    "delta_ev_rar": round(float(ev_diff.mean()), 2),
                    "mean_inc_rar_s4": round(float(a4["incremental_acquisition_rar"].mean()), 2),
                    "mean_inc_rar_oc": round(float(a5["incremental_acquisition_rar"].mean()), 2),
                    "delta_inc_rar": round(float((a5["incremental_acquisition_rar"] - a4["incremental_acquisition_rar"]).mean()), 2),
                    "mean_cvar20_s4": round(float(a4["cvar_20_rar"].mean()), 2),
                    "mean_cvar20_oc": round(float(a5["cvar_20_rar"].mean()), 2),
                    "delta_cvar20": round(float(cv_diff.mean()), 2),
                    "mean_spend_lakh_s4": round(float(a4["total_spend_lakh"].mean()), 1),
                    "mean_spend_lakh_oc": round(float(a5["total_spend_lakh"].mean()), 1),
                    "delta_spend_lakh": round(float((a5["total_spend_lakh"] - a4["total_spend_lakh"]).mean()), 1),
                    "mean_roles_s4": round(float(a4["roles_covered_count"].mean()), 2),
                    "mean_roles_oc": round(float(a5["roles_covered_count"].mean()), 2),
                    "delta_roles": round(float((a5["roles_covered_count"] - a4["roles_covered_count"]).mean()), 2),
                    "mean_crit_gaps_s4": round(float(a4["unresolved_critical_gaps"].mean()), 2),
                    "mean_crit_gaps_oc": round(float(a5["unresolved_critical_gaps"].mean()), 2),
                    "delta_crit_gaps": round(float((a5["unresolved_critical_gaps"] - a4["unresolved_critical_gaps"]).mean()), 2),
                    "agg_inc_rar_per_cr_s4": round(agg_inc_4, 2),
                    "agg_inc_rar_per_cr_oc": round(agg_inc_5, 2),
                    "delta_agg_inc_rar_per_cr": round(agg_inc_5 - agg_inc_4, 2),
                    "ev_win_rate_oc_pct": round(100.0 * float((ev_diff > 0.05).mean()), 1),
                    "cvar_win_rate_oc_pct": round(100.0 * float((cv_diff > 0.05).mean()), 1),
                    "mean_jaccard_acquisitions": round(mean_jac, 4) if pd.notna(mean_jac) else np.nan,
                    "mean_wall_ms_s4": round(float(a4["run_wall_ms"].mean()), 1),
                    "mean_wall_ms_oc": round(float(a5["run_wall_ms"].mean()), 1),
                    "model_version": MODEL_VERSION_ENGINE_E,
                }
            )
    return pd.DataFrame(rows)


def _compute_decision_flip_diagnostics(
    decisions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare lot-level Stage 4 vs Stage 5 (_oc) recommendations and isolate concrete flips."""
    if decisions_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    summary_rows: list[dict[str, Any]] = []
    flip_frames: list[pd.DataFrame] = []
    seasons = sorted(decisions_df["playing_season"].unique().tolist())

    for yr in seasons:
        d_yr = decisions_df[decisions_df["playing_season"] == yr]
        for s4_name, s5_name in POLICY_PAIR_MAP:
            d4 = d_yr[d_yr["policy_name"] == s4_name][
                [
                    "target_franchise_id", "lot_idx", "candidate_key", "player_name", "base_price_lakh",
                    "participate", "recommended_action", "maximum_bid_lakh", "decision_reason",
                    "expected_marginal_rar", "expected_cost_lakh", "acquired_by_target",
                ]
            ].rename(
                columns={
                    "participate": "s4_participate",
                    "recommended_action": "s4_action",
                    "maximum_bid_lakh": "s4_max_bid_lakh",
                    "decision_reason": "s4_reason",
                    "acquired_by_target": "s4_acquired",
                }
            )
            d5 = d_yr[d_yr["policy_name"] == s5_name][
                [
                    "target_franchise_id", "lot_idx", "candidate_key", "participate", "recommended_action",
                    "maximum_bid_lakh", "decision_reason", "v_pass_expected_rar", "v_acq_expected_rar",
                    "net_acquisition_advantage_rar", "purse_slot_opportunity_cost_rar",
                    "continuation_reservation_bid_lakh", "shadow_price_per_100l_rar",
                    "influential_future_roles", "top_future_alternatives", "acquired_by_target",
                ]
            ].rename(
                columns={
                    "participate": "s5_participate",
                    "recommended_action": "s5_action",
                    "maximum_bid_lakh": "s5_max_bid_lakh",
                    "decision_reason": "s5_reason",
                    "acquired_by_target": "s5_acquired",
                }
            )
            merged = d4.merge(d5, on=["target_franchise_id", "lot_idx", "candidate_key"], how="inner")
            if merged.empty:
                continue

            merged["playing_season"] = int(yr)
            merged["policy_family"] = s4_name
            merged["flipped_participation"] = merged["s4_participate"].astype(bool) != merged["s5_participate"].astype(bool)
            merged["bid_to_wait_pass"] = merged["s4_participate"].astype(bool) & (~merged["s5_participate"].astype(bool))
            merged["pass_to_bid"] = (~merged["s4_participate"].astype(bool)) & merged["s5_participate"].astype(bool)
            merged["abs_ceil_shift_lakh"] = np.abs(merged["s5_max_bid_lakh"] - merged["s4_max_bid_lakh"])

            ev_nz = merged[merged["v_pass_expected_rar"] > 0]
            summary_rows.append(
                {
                    "playing_season": int(yr),
                    "policy_family": s4_name,
                    "n_matched_lot_decisions": int(len(merged)),
                    "n_participation_flips": int(merged["flipped_participation"].sum()),
                    "flip_rate_pct": round(100.0 * float(merged["flipped_participation"].mean()), 2),
                    "bid_to_wait_or_pass_count": int(merged["bid_to_wait_pass"].sum()),
                    "pass_to_bid_count": int(merged["pass_to_bid"].sum()),
                    "mean_abs_ceil_shift_lakh": round(float(merged["abs_ceil_shift_lakh"].mean()), 2),
                    "mean_opp_cost_evaluated_rar": round(float(ev_nz["purse_slot_opportunity_cost_rar"].mean()), 3)
                    if not ev_nz.empty
                    else 0.0,
                    "mean_net_adv_evaluated_rar": round(float(ev_nz["net_acquisition_advantage_rar"].mean()), 3)
                    if not ev_nz.empty
                    else 0.0,
                }
            )

            # Extract top informative concrete flips (both Pass->Bid upgrades and Bid->Wait discipline)
            flips = merged[merged["flipped_participation"] & (merged["v_pass_expected_rar"] > 0)].copy()
            if not flips.empty:
                flips["impact_rank"] = (
                    np.abs(flips["purse_slot_opportunity_cost_rar"])
                    + 0.4 * np.abs(flips["net_acquisition_advantage_rar"])
                    + 0.015 * flips["abs_ceil_shift_lakh"]
                )
                b2w = flips[flips["bid_to_wait_pass"]].sort_values("impact_rank", ascending=False).head(3)
                p2b = flips[flips["pass_to_bid"]].sort_values("impact_rank", ascending=False).head(3)
                flip_frames.append(pd.concat([b2w, p2b], ignore_index=True))

    illustrative = pd.concat(flip_frames, ignore_index=True) if flip_frames else pd.DataFrame()
    return pd.DataFrame(summary_rows), illustrative


def _run_continuation_benchmarks_and_sensitivity(
    bundle: EngineEPreAuctionBundle,
    wtp_bundle: WTPBundle,
    comp_bundle: CompetitorDemandBundle,
    clearing_bundle: ClearingPriceBundle,
    contexts_by_season: dict[int, Any],
    seasons: list[int],
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark fast M-scenario continuation vs exact HiGHS MILP + sequence/availability sensitivity."""
    rule_cfg_map = {
        (str(cfg.franchise_id), int(cfg.playing_season)): cfg
        for cfg in bundle.rule_configs
        if cfg.eligible_for_optimisation
    }
    rows: list[dict[str, Any]] = []

    for yr in seasons:
        ctx = contexts_by_season[yr]
        cache = ctx.continuation_cache
        st_tier = initialize_auction_state_from_bundle(bundle, season=yr, sequence_mode="approximate_ipl_tier_order", seed=seed)

        # Representative franchises: pick one open-purse rebuild/heavy-spend and one tight-retained roster
        yr_fids = sorted(st_tier.franchises.keys())
        sorted_by_purse = sorted(yr_fids, key=lambda f: st_tier.franchises[f].remaining_purse_lakh, reverse=True)
        rep_fids = list(dict.fromkeys([sorted_by_purse[0], sorted_by_purse[len(sorted_by_purse) // 2], sorted_by_purse[-1]]))

        for fid in rep_fids:
            fs = st_tier.franchises[fid]
            cfg = rule_cfg_map[(fid, yr)]
            bm = benchmark_continuation_vs_exact_milp(
                franchise_state=fs,
                remaining_pool_df=st_tier.pool_df,
                cache=cache,
                rule_cfg=cfg,
                clearing_lookup=ctx.clearing_lookup,
                competitor_lookup=ctx.competitor_lookup,
                seed=seed,
            )

            # Sequence & +25% competition intensity sensitivity on first affordable marquee/tier-1 lot
            lot0_key = st_tier.lot_sequence[0]
            lot0_row = st_tier.pool_df[st_tier.pool_df["candidate_key"] == lot0_key].iloc[0]
            oc_tier = evaluate_acquire_vs_pass(
                lot_row=lot0_row,
                franchise_state=fs,
                auction_state=st_tier,
                cache=cache,
                clearing_lookup=ctx.clearing_lookup,
                competitor_lookup=ctx.competitor_lookup,
                proposed_cost_lakh=float(lot0_row["base_price_lakh"]),
                wtp_upper_probe_lakh=fs.budget_max_bid_lakh,
                n_future_scenarios=ctx.n_future_scenarios,
                compute_breakeven=False,
                compute_sensitivity=True,
            )

            # Construct shuffled lot sequence retaining lot0 at idx=0 so future_pool composition matches
            # wait-pool reorderings cleanly (or full random permutation to check sequence effect)
            st_shuf = st_tier.clone()
            shuf_seq, _shuf_label = build_auction_lot_sequence(
                st_shuf.pool_df, sequence_mode="perturbed_lot_order", seed=seed + 99
            )
            if lot0_key in shuf_seq:
                shuf_seq.remove(lot0_key)
                shuf_seq.insert(0, lot0_key)
            st_shuf.lot_sequence = shuf_seq
            st_shuf.current_lot_idx = 0
            oc_shuf = evaluate_acquire_vs_pass(
                lot_row=lot0_row,
                franchise_state=fs,
                auction_state=st_shuf,
                cache=cache,
                clearing_lookup=ctx.clearing_lookup,
                competitor_lookup=ctx.competitor_lookup,
                proposed_cost_lakh=float(lot0_row["base_price_lakh"]),
                wtp_upper_probe_lakh=fs.budget_max_bid_lakh,
                n_future_scenarios=ctx.n_future_scenarios,
                compute_breakeven=False,
                compute_sensitivity=False,
            )

            rows.append(
                {
                    "playing_season": int(yr),
                    "franchise_id": fid,
                    "opening_purse_lakh": fs.remaining_purse_lakh,
                    "remaining_slots": fs.remaining_slots,
                    "probe_candidate": str(lot0_row.get("player_name", lot0_key)),
                    "stochastic_fast_expected_rar": bm["stochastic_fast_expected_rar"],
                    "deterministic_fast_expected_rar": bm["deterministic_fast_expected_rar"],
                    "milp_expected_rar": bm["milp_expected_rar"],
                    "signed_diff_det_fast_minus_milp": bm["signed_diff_det_fast_minus_milp"],
                    "abs_diff_det_rar": bm["abs_diff_det_rar"],
                    "competition_uncertainty_discount_rar": bm["competition_uncertainty_discount_rar"],
                    "fast_ms": bm["fast_ms"],
                    "det_fast_ms": bm["det_fast_ms"],
                    "milp_ms": bm["milp_ms"],
                    "speedup_factor": bm["speedup_factor"],
                    "v_pass_tier_order_rar": oc_tier.v_pass_expected_rar,
                    "v_pass_shuffled_order_rar": oc_shuf.v_pass_expected_rar,
                    "net_adv_tier_order_rar": oc_tier.net_acquisition_advantage_rar,
                    "availability_sensitivity_plus25pct_comp_rar": oc_tier.availability_sensitivity_delta_rar,
                    "model_version": MODEL_VERSION_ENGINE_E,
                }
            )
    return pd.DataFrame(rows)


def run_stage5_evaluation(
    bundle: EngineEPreAuctionBundle,
    wtp_bundle: WTPBundle,
    comp_bundle: CompetitorDemandBundle,
    clearing_bundle: ClearingPriceBundle,
    seasons: list[int] | None = None,
    seeds: list[int] | None = None,
    franchises_filter: list[str] | None = None,
    n_continuation_scenarios: int = 24,
    n_future_scenarios: int = 4,
    n_team_scenarios: int = 250,
    sequence_mode: str = "approximate_ipl_tier_order",
) -> Stage5EvaluationBundle:
    """Execute complete paired Stage 5 evaluation comparing Stage 4 vs Stage 5 (_oc) policies."""
    target_seasons = sorted(seasons or [2025, 2026])
    target_seeds = list(seeds or [42, 101, 202])

    contexts_by_season: dict[int, Any] = {}
    for yr in target_seasons:
        uni_df, key_to_pos, _ = _build_season_engine_d_universe(
            bundle, yr, n_scenarios=n_continuation_scenarios, seed=42
        )
        cont_cache = build_season_continuation_cache(
            uni_df, key_to_pos, season=yr, n_scenarios=n_continuation_scenarios, seed=42
        )
        ctx = _build_policy_context_for_season(yr, wtp_bundle, comp_bundle, clearing_bundle)
        ctx.continuation_cache = cont_cache
        ctx.n_future_scenarios = int(n_future_scenarios)
        contexts_by_season[yr] = ctx

    eval_policies = STRATEGIC_POLICIES + STAGE5_OPPORTUNITY_POLICIES + BASELINE_POLICIES
    s4_s5_res = run_paired_policy_evaluation(
        bundle=bundle,
        wtp_bundle=wtp_bundle,
        comp_bundle=comp_bundle,
        clearing_bundle=clearing_bundle,
        seasons=target_seasons,
        seeds=target_seeds,
        policies=eval_policies,
        franchises_filter=franchises_filter,
        record_decisions_seed=target_seeds[0],
        n_team_scenarios=n_team_scenarios,
        contexts_by_season=contexts_by_season,
        record_wall_ms=True,
        sequence_mode=sequence_mode,
    )

    paired_deltas = _compute_paired_stage5_vs_stage4_deltas(
        s4_s5_res.results_df, s4_s5_res.comparison_df
    )
    flip_summary, illustrative_flips = _compute_decision_flip_diagnostics(s4_s5_res.decisions_df)
    cont_diag = _run_continuation_benchmarks_and_sensitivity(
        bundle=bundle,
        wtp_bundle=wtp_bundle,
        comp_bundle=comp_bundle,
        clearing_bundle=clearing_bundle,
        contexts_by_season=contexts_by_season,
        seasons=target_seasons,
        seed=target_seeds[0],
    )

    return Stage5EvaluationBundle(
        results_df=s4_s5_res.results_df,
        comparison_df=s4_s5_res.comparison_df,
        decisions_df=s4_s5_res.decisions_df,
        season_policy_summary_df=s4_s5_res.season_policy_summary_df,
        paired_deltas_df=paired_deltas,
        decision_flip_summary_df=flip_summary,
        illustrative_flips_df=illustrative_flips,
        continuation_diagnostics_df=cont_diag,
    )
