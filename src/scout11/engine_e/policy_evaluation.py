"""Stage 4 CRN Paired Multi-Seed Policy Evaluation & Diagnostics Harness.

Evaluates the four strategic policies + two baselines paired across identical starting
rosters, purses, approximate IPL tier sequences, and pre-drawn competitor CRN shocks,
scoring finalized squads with Engine D's non-additive team scenario evaluator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_d.objective import evaluate_squad_scenarios
from scout11.engine_d.scenarios import ScenarioPack, generate_crn_scenarios
from scout11.engine_e.auction_simulator import (
    StructuralProxyCompetitorBidder,
    run_sequential_auction,
)
from scout11.engine_e.auction_state import initialize_auction_state_from_bundle
from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle
from scout11.engine_e.clearing_price import ClearingPriceBundle
from scout11.engine_e.competitor_demand import CompetitorDemandBundle
from scout11.engine_e.policies import (
    ALL_STAGE4_POLICIES,
    STAGE5_OPPORTUNITY_POLICIES,
    STRATEGIC_POLICIES,
    PolicyAuctionAgent,
    PolicyEvaluationContext,
)
from scout11.engine_e.reconciliation import audit_simulation_event_invariants
from scout11.engine_e.willingness_to_pay import WTPBundle


@dataclass
class Stage4EvaluationBundle:
    """Persisted Stage 4 policy decisions, multi-seed simulation results, and pairwise comparisons."""

    results_df: pd.DataFrame
    comparison_df: pd.DataFrame
    decisions_df: pd.DataFrame
    season_policy_summary_df: pd.DataFrame


def _build_season_engine_d_universe(
    bundle: EngineEPreAuctionBundle,
    season: int,
    n_scenarios: int = 250,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int], ScenarioPack]:
    """Build a unified Engine D ScenarioPack across pre-auction incumbents + season candidates."""
    c_yr = bundle.candidates_df[bundle.candidates_df["playing_season"] == int(season)].copy()
    sq_yr = bundle.pre_auction_squads_df[bundle.pre_auction_squads_df["playing_season"] == int(season)].copy()

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for r in c_yr.itertuples():
        ck = str(r.candidate_key)
        if ck in seen_keys:
            continue
        seen_keys.add(ck)
        rows.append(
            {
                "candidate_key": ck,
                "player_id": r.player_id,
                "player_name": str(r.player_name),
                "is_overseas": bool(r.is_overseas),
                "is_wicketkeeper": bool(r.is_wicketkeeper),
                "prob_appear_mean": float(r.prob_appear_mean),
                "prob_appear_p10": float(r.prob_appear_p10),
                "prob_appear_p90": float(r.prob_appear_p90),
                "cond_overs_mean": float(r.cond_overs_mean),
                "cond_bat_rar_mean": float(r.cond_bat_rar_mean),
                "cond_bat_rar_sd": float(r.cond_bat_rar_sd),
                "cond_bowl_rar_mean": float(r.cond_bowl_rar_mean),
                "cond_bowl_rar_sd": float(r.cond_bowl_rar_sd),
                "cond_total_rar_mean": float(r.cond_total_rar_mean),
                "cond_total_rar_sd": float(r.cond_total_rar_sd),
                "role_w_opener": float(r.role_w_opener),
                "role_w_top_order": float(r.role_w_top_order),
                "role_w_middle_order": float(r.role_w_middle_order),
                "role_w_finisher": float(r.role_w_finisher),
                "role_w_lower_order": float(r.role_w_lower_order),
                "role_w_pp": float(r.role_w_pp),
                "role_w_mid": float(r.role_w_mid),
                "role_w_death": float(r.role_w_death),
            }
        )

    for r in sq_yr.itertuples():
        pid = str(r.player_id) if pd.notna(r.player_id) else None
        ck = pid if pid else ("ret_" + str(r.player_name))
        if ck in seen_keys:
            continue
        seen_keys.add(ck)
        p_app = float(r.prob_appear_mean) if pd.notna(r.prob_appear_mean) else 0.25
        tot_m = float(r.cond_total_rar_mean) if pd.notna(r.cond_total_rar_mean) else -2.0
        tot_sd = float(r.cond_total_rar_sd) if pd.notna(r.cond_total_rar_sd) else 14.0
        bat_m = float(r.cond_bat_rar_mean) if pd.notna(getattr(r, "cond_bat_rar_mean", np.nan)) else tot_m * 0.5
        bowl_m = float(r.cond_bowl_rar_mean) if pd.notna(getattr(r, "cond_bowl_rar_mean", np.nan)) else tot_m * 0.5
        rows.append(
            {
                "candidate_key": ck,
                "player_id": r.player_id,
                "player_name": str(r.player_name),
                "is_overseas": bool(r.is_overseas),
                "is_wicketkeeper": bool(r.is_wicketkeeper),
                "prob_appear_mean": p_app,
                "prob_appear_p10": max(0.02, p_app * 0.60),
                "prob_appear_p90": min(0.99, p_app * 1.25),
                "cond_overs_mean": float(r.cond_overs_mean),
                "cond_bat_rar_mean": bat_m,
                "cond_bat_rar_sd": max(4.0, tot_sd * 0.7),
                "cond_bowl_rar_mean": bowl_m,
                "cond_bowl_rar_sd": max(4.0, tot_sd * 0.7),
                "cond_total_rar_mean": tot_m,
                "cond_total_rar_sd": tot_sd,
                "role_w_opener": float(r.role_w_opener),
                "role_w_top_order": float(r.role_w_top_order),
                "role_w_middle_order": float(r.role_w_middle_order),
                "role_w_finisher": float(r.role_w_finisher),
                "role_w_lower_order": float(r.role_w_lower_order),
                "role_w_pp": float(r.role_w_pp),
                "role_w_mid": float(r.role_w_mid),
                "role_w_death": float(r.role_w_death),
            }
        )

    uni_df = pd.DataFrame(rows).reset_index(drop=True)
    key_to_pos = {str(k): idx for idx, k in enumerate(uni_df["candidate_key"].tolist())}
    pack = generate_crn_scenarios(uni_df, n_scenarios=n_scenarios, seed=seed)
    return uni_df, key_to_pos, pack


def _build_policy_context_for_season(
    season: int,
    wtp_bundle: WTPBundle,
    comp_bundle: CompetitorDemandBundle,
    clearing_bundle: ClearingPriceBundle,
) -> PolicyEvaluationContext:
    yr = int(season)
    clr_yr = clearing_bundle.clearing_df[clearing_bundle.clearing_df["playing_season"] == yr]
    clr_lookup = {
        str(r.candidate_key): {
            "p_sold": float(r.p_sold),
            "pred_clear_price_if_sold_nominal_lakh": float(r.pred_clear_price_if_sold_nominal_lakh),
            "clear_price_p80_nominal_lakh": float(r.clear_price_p80_nominal_lakh),
            "clearing_price_sd_log": float(r.clearing_price_sd_log),
        }
        for r in clr_yr.itertuples()
    }
    mkt_yr = comp_bundle.market_demand_summary_df[comp_bundle.market_demand_summary_df["playing_season"] == yr]
    comp_lookup = {
        str(r.candidate_key): {
            "expected_competing_bidders": float(r.expected_competing_bidders),
            "p_two_plus_competitors": float(r.p_two_plus_competitors),
            "highest_franchise_wtp_nominal_lakh": float(r.highest_franchise_wtp_nominal_lakh),
        }
        for r in mkt_yr.itertuples()
    }
    wtp_yr = wtp_bundle.wtp_df[wtp_bundle.wtp_df["playing_season"] == yr]
    static_lookup = {
        (str(r.candidate_key), str(r.franchise_id)): {
            "marginal_rar_mean": float(r.marginal_rar_mean),
            "marginal_rar_sd": float(r.marginal_rar_sd),
            "wtp_calibrated_central_nominal_lakh": float(r.wtp_calibrated_central_nominal_lakh),
            "wtp_conservative_nominal_lakh": float(r.wtp_conservative_nominal_lakh),
            "wtp_anchor_model_e_nominal_lakh": float(r.wtp_anchor_model_e_nominal_lakh),
            "best_gap_role": str(r.best_gap_role),
            "role_gap_score": float(r.role_gap_score),
        }
        for r in wtp_yr.itertuples()
    }
    return PolicyEvaluationContext(
        calibrator=wtp_bundle.season_calibrators[yr],
        clearing_lookup=clr_lookup,
        competitor_lookup=comp_lookup,
        static_wtp_lookup=static_lookup,
    )


def run_paired_policy_evaluation(
    bundle: EngineEPreAuctionBundle,
    wtp_bundle: WTPBundle,
    comp_bundle: CompetitorDemandBundle,
    clearing_bundle: ClearingPriceBundle,
    seasons: list[int] | None = None,
    seeds: list[int] | None = None,
    policies: tuple[str, ...] = ALL_STAGE4_POLICIES,
    franchises_filter: list[str] | None = None,
    record_decisions_seed: int | None = None,
    n_team_scenarios: int = 250,
    contexts_by_season: dict[int, PolicyEvaluationContext] | None = None,
    record_wall_ms: bool = False,
    sequence_mode: str = "approximate_ipl_tier_order",
) -> Stage4EvaluationBundle:
    """Run strictly paired CRN multi-seed simulations across policies, franchises, and seasons."""
    target_seasons = sorted(seasons or [2025, 2026])
    target_seeds = list(seeds or [42, 101, 202])
    rec_seed = target_seeds[0] if record_decisions_seed is None else int(record_decisions_seed)

    rule_cfg_map = {
        (str(cfg.franchise_id), int(cfg.playing_season)): cfg
        for cfg in bundle.rule_configs
        if cfg.eligible_for_optimisation
    }

    # Strictly held-out target realized metrics for descriptive post-hoc comparison ONLY
    held_realized = bundle.heldout_outcomes_df[
        ["playing_season", "candidate_key", "actual_total_rar", "actual_xi_matches"]
    ].copy()
    real_map = {
        (int(r.playing_season), str(r.candidate_key)): (
            float(r.actual_total_rar) if pd.notna(r.actual_total_rar) else np.nan,
            float(r.actual_xi_matches) if pd.notna(r.actual_xi_matches) else np.nan,
        )
        for r in held_realized.itertuples()
    }

    purse_lookup = {
        (str(r.canonical_team), int(r.auction_year)): {
            "retention_slab_deduction_lakh": float(r.total_retention_purse_deduction_lakh)
            if pd.notna(r.total_retention_purse_deduction_lakh)
            else 0.0,
            "retained_actual_remuneration_lakh": float(r.retained_actual_remuneration_lakh)
            if pd.notna(r.retained_actual_remuneration_lakh)
            else 0.0,
        }
        for r in bundle.purse_df.itertuples()
    }

    result_rows: list[dict[str, Any]] = []
    decision_frames: list[pd.DataFrame] = []
    roster_sets_by_key: dict[tuple[int, int, str, str], dict[str, Any]] = {}

    for yr in target_seasons:
        ctx = (
            contexts_by_season[yr]
            if contexts_by_season is not None and yr in contexts_by_season
            else _build_policy_context_for_season(yr, wtp_bundle, comp_bundle, clearing_bundle)
        )
        uni_df, key_to_pos, scen_pack = _build_season_engine_d_universe(
            bundle, yr, n_scenarios=n_team_scenarios, seed=42
        )
        rpw_yr = float(
            bundle.candidates_df.loc[bundle.candidates_df["playing_season"] == yr, "runs_per_win"].median()
        )
        p_comp_yr = {
            (str(r.candidate_key), str(r.franchise_id)): float(r.p_compete_proxy)
            for r in comp_bundle.competitor_demand_df[comp_bundle.competitor_demand_df["playing_season"] == yr].itertuples()
        }

        # Pre-auction baseline team RAR computed via the IDENTICAL ScenarioPack per franchise
        sq_yr = bundle.pre_auction_squads_df[bundle.pre_auction_squads_df["playing_season"] == yr]
        pre_rar_by_fid: dict[str, float] = {}
        for fid_p in sorted(sq_yr["franchise_id"].unique()):
            sub_p = sq_yr[sq_yr["franchise_id"] == fid_p]
            keys_p = [
                str(rp.player_id) if pd.notna(rp.player_id) else f"ret_{rp.player_name}"
                for rp in sub_p.itertuples()
            ]
            pos_p = [key_to_pos[k] for k in keys_p if k in key_to_pos]
            if (fid_p, yr) in rule_cfg_map:
                ev_p = evaluate_squad_scenarios(pos_p, uni_df, scen_pack, rule_cfg_map[(fid_p, yr)], runs_per_win=rpw_yr)
                pre_rar_by_fid[fid_p] = float(ev_p["expected_team_rar"])

        for seed in target_seeds:
            base_state = initialize_auction_state_from_bundle(
                bundle, season=yr, sequence_mode=sequence_mode, seed=seed
            )
            # Pre-draw fixed CRN shocks per (candidate_key, franchise_id) so competitors face
            # identical stochastic bidder draws across all policies on identical lots.
            crn_rng = np.random.default_rng(int(seed) * 1009 + int(yr))
            crn_draws: dict[tuple[str, str], tuple[float, float]] = {}
            all_fids = sorted(base_state.franchises.keys())
            for ck in base_state.lot_sequence:
                for fid in all_fids:
                    crn_draws[(str(ck), fid)] = (float(crn_rng.random()), float(crn_rng.normal(0.0, 1.0)))

            eval_fids = sorted([f for f in all_fids if (not franchises_filter or f in franchises_filter)])

            for target_fid in eval_fids:
                rule_cfg = rule_cfg_map[(target_fid, yr)]
                for policy_name in policies:
                    run_id = f"e4_{yr}_{target_fid}_{policy_name}_s{seed}"
                    st_run = base_state.clone()
                    st_run.run_id = run_id

                    t_pol0 = time.perf_counter()
                    policy_agent = PolicyAuctionAgent(policy_name=policy_name, ctx=ctx)
                    agents: dict[str, Any] = {}
                    for fid in all_fids:
                        if fid == target_fid:
                            agents[fid] = policy_agent
                        else:
                            agents[fid] = StructuralProxyCompetitorBidder(
                                ctx.calibrator,
                                p_comp_yr,
                                wtp_anchor_mode="calibrated_central_wtp",
                                noise_scale=0.28,
                                crn_draws=crn_draws,
                            )

                    sim_res = run_sequential_auction(st_run, agents, seed=seed)
                    run_wall_ms = round((time.perf_counter() - t_pol0) * 1000.0, 2)
                    inv = audit_simulation_event_invariants(sim_res)
                    fs = sim_res.final_state.franchises[target_fid]
                    ls = fs.live_summary
                    ev = sim_res.events_df

                    # Engine D non-additive team-level evaluation of finalized roster
                    final_keys = fs.roster_df["candidate_key"].astype(str).tolist()
                    pos_idx = [key_to_pos[k] for k in final_keys if k in key_to_pos]
                    ed_eval = evaluate_squad_scenarios(pos_idx, uni_df, scen_pack, rule_cfg, runs_per_win=rpw_yr)

                    # Decision & pass-reason diagnostics
                    dec_df = pd.DataFrame(policy_agent.decision_records)
                    if not dec_df.empty and not ev.empty:
                        ev_map = ev.set_index("candidate_key")[["event_outcome", "winning_franchise_id", "winning_price_lakh"]].to_dict(orient="index")
                        dec_df["lot_outcome"] = [ev_map.get(k, {}).get("event_outcome") for k in dec_df["candidate_key"]]
                        dec_df["lot_winning_franchise"] = [ev_map.get(k, {}).get("winning_franchise_id") for k in dec_df["candidate_key"]]
                        dec_df["lot_winning_price_lakh"] = [ev_map.get(k, {}).get("winning_price_lakh", 0.0) for k in dec_df["candidate_key"]]
                        dec_df["acquired_by_target"] = dec_df["lot_winning_franchise"] == target_fid
                        if seed == rec_seed:
                            decision_frames.append(dec_df)

                    n_eval_lots = int(len(dec_df))
                    n_bids = int(dec_df["participate"].sum()) if n_eval_lots > 0 else 0
                    part_rate = round(n_bids / max(n_eval_lots, 1), 4)
                    c_purse = int((dec_df["constraint_flag"] == "purse_reserve_limit").sum()) if n_eval_lots > 0 else 0
                    c_ovs = int((dec_df["constraint_flag"] == "overseas_cap").sum()) if n_eval_lots > 0 else 0
                    c_full = int((dec_df["constraint_flag"] == "squad_full").sum()) if n_eval_lots > 0 else 0
                    c_gap_res = int((dec_df["constraint_flag"] == "critical_gap_purse_reserve").sum()) if n_eval_lots > 0 else 0
                    pass_df = dec_df[~dec_df["participate"]] if n_eval_lots > 0 else pd.DataFrame()
                    top_pass = str(pass_df["decision_reason"].mode().iloc[0]) if not pass_df.empty else "none"

                    # Acquisition breakdown
                    acq_ev = ev[ev["winning_franchise_id"] == target_fid] if not ev.empty else pd.DataFrame()
                    cold_wins = int((~acq_ev["is_rankable_cricketing"].astype(bool)).sum()) if not acq_ev.empty else 0
                    rtm_wins = int(acq_ev["rtm_exercised"].astype(bool).sum()) if not acq_ev.empty else 0
                    total_spend = round(fs.auction_spent_lakh + fs.rtm_spent_lakh, 2)
                    mean_cost = round(total_spend / max(fs.acquired_count, 1), 2) if fs.acquired_count > 0 else 0.0
                    unres_crit = sum(1 for g in ls["role_gaps"].values() if g >= 0.45)

                    # Descriptive matched realized outcomes (strictly separated post-hoc descriptive check)
                    played_cnt, realized_rar_sum = 0, 0.0
                    for ck_w in fs.acquired_keys:
                        arar, axi = real_map.get((yr, ck_w), (np.nan, np.nan))
                        if pd.notna(axi) and axi > 0 and pd.notna(arar):
                            played_cnt += 1
                            realized_rar_sum += float(arar)

                    exp_rar = float(ed_eval["expected_team_rar"])
                    pre_rar = float(pre_rar_by_fid.get(target_fid, 0.0))
                    inc_rar = round(exp_rar - pre_rar, 2)
                    p_info = purse_lookup.get((target_fid, yr), {})
                    ret_ded = float(p_info.get("retention_slab_deduction_lakh", 0.0))
                    ret_act = float(p_info.get("retained_actual_remuneration_lakh", 0.0))
                    total_comm = round(ret_ded + total_spend, 2)
                    val_per_cr = round(exp_rar / max(total_spend / 100.0, 0.25), 2)
                    tot_per_comm_cr = round(exp_rar / max(total_comm / 100.0, 0.25), 2)
                    inc_per_auc_cr = round(inc_rar / (total_spend / 100.0), 2) if total_spend >= 25.0 else np.nan

                    row_res = {
                        "run_id": run_id,
                        "playing_season": yr,
                        "auction_type": st_run.rules.auction_type,
                        "sequence_mode": st_run.sequence_mode,
                        "seed": int(seed),
                        "target_franchise_id": target_fid,
                        "policy_name": policy_name,
                        "policy_category": (
                            "stage5_opportunity_policy"
                            if policy_name in STAGE5_OPPORTUNITY_POLICIES
                            else ("strategic_policy" if policy_name in STRATEGIC_POLICIES else "baseline")
                        ),
                        **({"run_wall_ms": run_wall_ms} if record_wall_ms else {}),
                        "invariants_all_passed": bool(inv["all_passed"]),
                        "n_lots_evaluated": n_eval_lots,
                        "n_bid_attempts": n_bids,
                        "participation_rate": part_rate,
                        "successful_acquisitions": int(fs.acquired_count),
                        "rtm_acquisitions": rtm_wins,
                        "cold_start_acquisitions": cold_wins,
                        "opening_purse_lakh": fs.opening_auction_purse_lakh,
                        "retention_slab_deduction_lakh": ret_ded,
                        "retained_actual_remuneration_lakh": ret_act,
                        "total_spend_lakh": total_spend,
                        "total_committed_purse_lakh": total_comm,
                        "mean_acquisition_cost_lakh": mean_cost,
                        "remaining_purse_lakh": fs.remaining_purse_lakh,
                        "pct_purse_spent": round(100.0 * total_spend / max(fs.opening_auction_purse_lakh, 1.0), 1),
                        "final_squad_size": fs.squad_size,
                        "final_overseas_count": fs.overseas_count,
                        "viable_bowlers_count": int(ed_eval["viable_bowlers_count"]),
                        "roles_covered_count": int(ed_eval["roles_covered_count"]),
                        "role_balance_penalty": float(ed_eval["role_balance_penalty"]),
                        "unresolved_critical_gaps": int(unres_crit),
                        "pre_auction_team_rar": round(pre_rar, 2),
                        "expected_team_rar": exp_rar,
                        "incremental_acquisition_rar": inc_rar,
                        "expected_xi_rar": float(ed_eval["expected_xi_rar"]),
                        "expected_depth_insurance_rar": float(ed_eval["expected_depth_insurance_rar"]),
                        "rar_sd": float(ed_eval["rar_sd"]),
                        "cvar_20_rar": float(ed_eval["cvar_20_rar"]),
                        "injury_downside_rar": float(ed_eval["injury_downside_rar"]),
                        "expected_rar_per_crore_spent": val_per_cr,
                        "total_rar_per_auction_crore": val_per_cr,
                        "total_rar_per_committed_crore": tot_per_comm_cr,
                        "incremental_rar_per_auction_crore": inc_per_auc_cr,
                        "n_constrained_purse": c_purse,
                        "n_constrained_overseas": c_ovs,
                        "n_constrained_squad_full": c_full,
                        "n_wait_gap_reserve": c_gap_res,
                        "top_pass_reason": top_pass,
                        "descriptive_realized_matched_buys": played_cnt,
                        "descriptive_realized_rar_sum": round(realized_rar_sum, 2),
                        "model_version": MODEL_VERSION_ENGINE_E,
                    }
                    result_rows.append(row_res)
                    roster_sets_by_key[(yr, int(seed), target_fid, policy_name)] = {
                        "acq": set(fs.acquired_keys),
                        "full": set(final_keys),
                        "row": row_res,
                    }

    results_df = pd.DataFrame(result_rows)
    decisions_df = pd.concat(decision_frames, ignore_index=True) if decision_frames else pd.DataFrame()

    # Build pairwise policy-to-policy comparisons (Jaccard similarity & trade-off deltas)
    comp_rows: list[dict[str, Any]] = []
    pol_list = list(policies)
    for yr in target_seasons:
        for seed in target_seeds:
            eval_fids = sorted({k[2] for k in roster_sets_by_key if k[0] == yr and k[1] == seed})
            for fid in eval_fids:
                for idx_a in range(len(pol_list)):
                    for idx_b in range(idx_a + 1, len(pol_list)):
                        pa, pb = pol_list[idx_a], pol_list[idx_b]
                        da = roster_sets_by_key.get((yr, seed, fid, pa))
                        db = roster_sets_by_key.get((yr, seed, fid, pb))
                        if da is None or db is None:
                            continue
                        ua = da["acq"] | db["acq"]
                        ja = len(da["acq"] & db["acq"]) / max(len(ua), 1)
                        uf = da["full"] | db["full"]
                        jf = len(da["full"] & db["full"]) / max(len(uf), 1)
                        ra, rb = da["row"], db["row"]
                        comp_rows.append(
                            {
                                "playing_season": yr,
                                "seed": seed,
                                "franchise_id": fid,
                                "policy_a": pa,
                                "policy_b": pb,
                                "shared_acquisitions": int(len(da["acq"] & db["acq"])),
                                "jaccard_acquisitions": round(float(ja), 4),
                                "jaccard_final_squad": round(float(jf), 4),
                                "delta_ev_rar_a_minus_b": round(ra["expected_team_rar"] - rb["expected_team_rar"], 2),
                                "delta_cvar20_a_minus_b": round(ra["cvar_20_rar"] - rb["cvar_20_rar"], 2),
                                "delta_spend_lakh_a_minus_b": round(ra["total_spend_lakh"] - rb["total_spend_lakh"], 2),
                                "delta_roles_a_minus_b": int(ra["roles_covered_count"] - rb["roles_covered_count"]),
                                "model_version": MODEL_VERSION_ENGINE_E,
                            }
                        )
    comparison_df = pd.DataFrame(comp_rows)

    summary_df = (
        results_df.groupby(["playing_season", "auction_type", "policy_name", "policy_category"], as_index=False)
        .agg(
            n_runs=("run_id", "count"),
            all_invariants_pct=("invariants_all_passed", lambda s: round(100.0 * float(s.mean()), 1)),
            mean_participation_rate=("participation_rate", lambda s: round(float(s.mean()), 4)),
            mean_bid_attempts=("n_bid_attempts", lambda s: round(float(s.mean()), 1)),
            mean_acquisitions=("successful_acquisitions", lambda s: round(float(s.mean()), 2)),
            mean_cold_start_wins=("cold_start_acquisitions", lambda s: round(float(s.mean()), 2)),
            mean_acq_cost_lakh=("mean_acquisition_cost_lakh", lambda s: round(float(s.mean()), 1)),
            mean_total_spend_lakh=("total_spend_lakh", lambda s: round(float(s.mean()), 1)),
            mean_remaining_purse_lakh=("remaining_purse_lakh", lambda s: round(float(s.mean()), 1)),
            mean_squad_size=("final_squad_size", lambda s: round(float(s.mean()), 2)),
            mean_overseas=("final_overseas_count", lambda s: round(float(s.mean()), 2)),
            mean_roles_covered=("roles_covered_count", lambda s: round(float(s.mean()), 2)),
            mean_unresolved_crit_gaps=("unresolved_critical_gaps", lambda s: round(float(s.mean()), 2)),
            mean_pre_auction_team_rar=("pre_auction_team_rar", lambda s: round(float(s.mean()), 2)),
            mean_expected_team_rar=("expected_team_rar", lambda s: round(float(s.mean()), 2)),
            mean_incremental_acquisition_rar=("incremental_acquisition_rar", lambda s: round(float(s.mean()), 2)),
            mean_expected_xi_rar=("expected_xi_rar", lambda s: round(float(s.mean()), 2)),
            mean_depth_insurance_rar=("expected_depth_insurance_rar", lambda s: round(float(s.mean()), 2)),
            mean_cvar_20_rar=("cvar_20_rar", lambda s: round(float(s.mean()), 2)),
            mean_rar_per_crore=("expected_rar_per_crore_spent", lambda s: round(float(s.mean()), 2)),
            mean_total_rar_per_committed_cr=("total_rar_per_committed_crore", lambda s: round(float(s.mean()), 2)),
            mean_incremental_rar_per_auction_cr=("incremental_rar_per_auction_crore", lambda s: round(float(s.mean()), 2)),
        )
        .merge(
            results_df.groupby(["playing_season", "policy_name"], as_index=False).apply(
                lambda g: pd.Series(
                    {
                        "agg_total_rar_per_committed_cr": round(
                            float(g["expected_team_rar"].sum() / max(g["total_committed_purse_lakh"].sum() / 100.0, 0.25)),
                            2,
                        ),
                        "agg_incremental_rar_per_auction_cr": round(
                            float(g["incremental_acquisition_rar"].sum() / max(g["total_spend_lakh"].sum() / 100.0, 0.25)),
                            2,
                        ),
                    }
                ),
                include_groups=False,
            ),
            on=["playing_season", "policy_name"],
            how="left",
        )
        .sort_values(["playing_season", "mean_expected_team_rar"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return Stage4EvaluationBundle(
        results_df=results_df,
        comparison_df=comparison_df,
        decisions_df=decisions_df,
        season_policy_summary_df=summary_df,
    )
