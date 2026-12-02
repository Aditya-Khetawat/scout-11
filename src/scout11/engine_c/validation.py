"""Phase 6: Chronological Historical Validation & Engine C Orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scout11.config import PROCESSED_DIR, RAW_DIR
from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_c.intelligence import (
    FUNCTIONAL_ROLES,
    compute_franchise_intelligence,
)
from scout11.engine_c.reconstruction import MODEL_VERSION_ENGINE_C, reconstruct_franchise_squads
from scout11.engine_c.valuation import compute_franchise_marginal_valuations_and_rankings


def run_franchise_intelligence_validation(
    squad_members_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    gaps_df: pd.DataFrame,
    strength_df: pd.DataFrame,
    mv_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate Engine C chronologically on squad-gap demand, counterfactuals, and selection-aware outcomes."""
    rows: list[dict[str, Any]] = []
    if gaps_df.empty or mv_df.empty:
        return pd.DataFrame()

    elig_seasons = sorted(gaps_df["playing_season"].astype(int).unique().tolist())

    # 1. Post-auction acquisitions joined with pre-cutoff role weights (zero future performance leakage)
    post_buys = squad_members_df[
        (squad_members_df["snapshot_type"] == "post_auction")
        & squad_members_df["acquisition_method"].isin(["AUCTION_BOUGHT", "RTM_ACQUIRED"])
        & squad_members_df["playing_season"].isin(elig_seasons)
    ].copy()
    buys_prof = post_buys.merge(
        profiles_df[
            [
                "player_id",
                "playing_season",
                "known_nationality",
                "prob_appear_mean",
                "cond_xi_matches_mean",
                "uncond_total_rar_mean",
                "actual_xi_matches",
                "actual_total_rar",
            ]
            + [f"role_w_{r}" for r in FUNCTIONAL_ROLES]
        ],
        on=["player_id", "playing_season"],
        how="left",
    )

    # Aggregate actual post-auction acquisition weight & spend by (season, franchise, role)
    gap_demand_frames: list[dict[str, Any]] = []
    open_purse_map = (
        strength_df.set_index(["playing_season", "franchise_id"])["opening_auction_purse_lakh"].to_dict()
    )
    for g_r in gaps_df[gaps_df["role_name"] != "lower_order"].itertuples():
        yr = int(g_r.playing_season)
        tm = str(g_r.franchise_id)
        rn = str(g_r.role_name)
        w_col = f"role_w_{rn}"
        sub_b = buys_prof[(buys_prof["playing_season"] == yr) & (buys_prof["franchise_id"] == tm)]
        if sub_b.empty:
            acq_units = 0.0
            acq_spend_w = 0.0
        else:
            w_vals = pd.to_numeric(sub_b[w_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            p_vals = pd.to_numeric(sub_b["contract_price_lakh"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            acq_units = float(np.sum(w_vals))
            acq_spend_w = float(np.sum(w_vals * p_vals))
        op_p = float(open_purse_map.get((yr, tm), np.nan))
        spend_sh = acq_spend_w / max(op_p, 100.0) if pd.notna(op_p) and op_p > 0 else np.nan
        gap_demand_frames.append(
            {
                "playing_season": yr,
                "franchise_id": tm,
                "role_name": rn,
                "auction_type": "mega" if yr in (2022, 2025) else "mini",
                "shortage_score": float(g_r.composite_shortage_score),
                "gap_severity": str(g_r.gap_severity),
                "structural_count_gap": float(g_r.structural_count_gap),
                "acquired_role_units": round(acq_units, 3),
                "acquired_role_spend_lakh": round(acq_spend_w, 2),
                "acquired_spend_share_of_purse": round(spend_sh, 4) if pd.notna(spend_sh) else np.nan,
            }
        )
    gd_df = pd.DataFrame(gap_demand_frames)
    if not gd_df.empty:
        # Center acquired role demand by (playing_season, role_name) mean so multi-role & mega/mini comparisons
        # strictly test within-season peer-relative demand without role-weight or mega-volume Simpson's Paradox.
        gd_df["excess_acquired_units"] = gd_df["acquired_role_units"] - gd_df.groupby(
            ["playing_season", "role_name"]
        )["acquired_role_units"].transform("mean")
        gd_df["excess_spend_share"] = gd_df["acquired_spend_share_of_purse"] - gd_df.groupby(
            ["playing_season", "role_name"]
        )["acquired_spend_share_of_purse"].transform("mean")

    def _emit_gap_metrics(sub: pd.DataFrame, slice_type: str, slice_value: str) -> None:
        if len(sub) < 10:
            return
        rho_u = float(spearmanr(sub["shortage_score"], sub["excess_acquired_units"]).statistic) if np.std(sub["shortage_score"]) > 0 and np.std(sub["excess_acquired_units"]) > 0 else np.nan
        s_valid = sub[sub["excess_spend_share"].notna()]
        rho_sp = float(spearmanr(s_valid["shortage_score"], s_valid["excess_spend_share"]).statistic) if len(s_valid) >= 10 and np.std(s_valid["excess_spend_share"]) > 0 else np.nan
        hi = sub[sub["gap_severity"].isin(["critical_shortage", "moderate_gap"])]
        lo = sub[sub["gap_severity"] == "adequate_or_surplus"]
        hi_u = float(hi["excess_acquired_units"].mean()) if not hi.empty else np.nan
        lo_u = float(lo["excess_acquired_units"].mean()) if not lo.empty else np.nan
        hi_sp = float(hi["excess_spend_share"].mean()) if not hi.empty else np.nan
        lo_sp = float(lo["excess_spend_share"].mean()) if not lo.empty else np.nan
        rows.append(
            {
                "validation_layer": "squad_gap_role_demand",
                "slice_type": slice_type,
                "slice_value": slice_value,
                "n_obs": int(len(sub)),
                "primary_metric_name": "spearman_shortage_vs_excess_acquired_units",
                "primary_metric_value": round(rho_u, 4) if np.isfinite(rho_u) else np.nan,
                "secondary_metric_name": "spearman_shortage_vs_excess_purse_share",
                "secondary_metric_value": round(rho_sp, 4) if np.isfinite(rho_sp) else np.nan,
                "group_a_label": "shortage_critical_or_moderate_excess_units",
                "group_a_value": round(hi_u, 3) if np.isfinite(hi_u) else np.nan,
                "group_b_label": "surplus_or_adequate_excess_units",
                "group_b_value": round(lo_u, 3) if np.isfinite(lo_u) else np.nan,
                "group_a_extra": round(hi_sp, 4) if np.isfinite(hi_sp) else np.nan,
                "group_b_extra": round(lo_sp, 4) if np.isfinite(lo_sp) else np.nan,
                "model_version": MODEL_VERSION_ENGINE_C,
            }
        )

    _emit_gap_metrics(gd_df, "overall", "all_2021_2026")
    for s_col, st_nm in [("auction_type", "auction_type"), ("playing_season", "season"), ("role_name", "role"), ("franchise_id", "franchise")]:
        for sv, g_sub in gd_df.groupby(s_col):
            _emit_gap_metrics(g_sub, st_nm, str(sv))

    # 2. Counterfactual Cross-Franchise Valuation Validation
    # A) Overall active auction-pool spread across teams for identical players
    act_mv = mv_df[mv_df["feasible_for_franchise"] & mv_df["in_season_auction_pool"]].copy()
    if not act_mv.empty:
        p_spread = act_mv.groupby(["playing_season", "player_id"]).agg(
            spread=("cross_franchise_rar_spread", "first"),
            hi_rar=("marginal_rar_mean", "max"),
            lo_rar=("marginal_rar_mean", "min"),
        )
        rows.append(
            {
                "validation_layer": "counterfactual_pool_spread",
                "slice_type": "overall",
                "slice_value": "auction_pool_2021_2026",
                "n_obs": int(len(p_spread)),
                "primary_metric_name": "mean_cross_franchise_rar_spread",
                "primary_metric_value": round(float(p_spread["spread"].mean()), 2),
                "secondary_metric_name": "p90_cross_franchise_rar_spread",
                "secondary_metric_value": round(float(p_spread["spread"].quantile(0.90)), 2),
                "group_a_label": "mean_highest_fit_team_rar",
                "group_a_value": round(float(p_spread["hi_rar"].mean()), 2),
                "group_b_label": "mean_lowest_fit_team_rar",
                "group_b_value": round(float(p_spread["lo_rar"].mean()), 2),
                "group_a_extra": round(float(p_spread["spread"].median()), 2),
                "group_b_extra": np.nan,
                "model_version": MODEL_VERSION_ENGINE_C,
            }
        )

    # B) Realized Auction Acquisitions: Buying Franchise Marginal Value vs Counterfactual Other Franchises
    bought_keys = post_buys[post_buys["player_id"].notna()][
        ["playing_season", "franchise_id", "player_id", "contract_price_lakh"]
    ].drop_duplicates(subset=["playing_season", "player_id", "franchise_id"]).assign(is_buyer=1)

    eval_buys = mv_df.merge(bought_keys, on=["playing_season", "player_id", "franchise_id"], how="left")
    eval_buys["is_buyer"] = eval_buys["is_buyer"].fillna(0).astype(int)
    # Only consider players actually bought by some franchise in season yr
    bought_pid_yrs = set(zip(bought_keys["playing_season"], bought_keys["player_id"]))
    ev_pool = eval_buys[
        eval_buys.apply(lambda r: (int(r["playing_season"]), str(r["player_id"])) in bought_pid_yrs, axis=1)
    ].copy()

    cf_records: list[dict[str, Any]] = []
    for (yr_k, pid_k), grp_k in ev_pool.groupby(["playing_season", "player_id"]):
        b_rows = grp_k[grp_k["is_buyer"] == 1]
        o_rows = grp_k[(grp_k["is_buyer"] == 0) & grp_k["feasible_for_franchise"]]
        if b_rows.empty or o_rows.empty:
            continue
        br = b_rows.iloc[0]
        cf_mean_rar = float(o_rows["marginal_rar_mean"].mean())
        cf_mean_gap = float(o_rows["role_gap_score"].mean())
        act_xi = float(br.actual_xi_matches) if pd.notna(br.actual_xi_matches) else 0.0
        exp_xi_b2 = float(br.expected_xi_opportunity_for_franchise * 10.0)  # fallback reference if cond_xi absent
        cf_records.append(
            {
                "playing_season": int(yr_k),
                "auction_type": "mega" if int(yr_k) in (2022, 2025) else "mini",
                "franchise_id": str(br.franchise_id),
                "player_id": str(pid_k),
                "best_role": str(br.best_role_for_franchise),
                "nationality": str(br.known_nationality),
                "buyer_marginal_rar": float(br.marginal_rar_mean),
                "counterfactual_other_rar": cf_mean_rar,
                "buyer_minus_cf_rar": float(br.marginal_rar_mean - cf_mean_rar),
                "buyer_gap_score": float(br.role_gap_score),
                "cf_gap_score": cf_mean_gap,
                "standalone_rar": float(br.standalone_b3_uncond_rar),
                "actual_total_rar": float(br.actual_total_rar) if pd.notna(br.actual_total_rar) else 0.0,
                "actual_xi_matches": act_xi,
                "rar_residual_vs_b3": (float(br.actual_total_rar) if pd.notna(br.actual_total_rar) else 0.0) - float(br.standalone_b3_uncond_rar),
                "spread": float(br.cross_franchise_rar_spread) if pd.notna(br.cross_franchise_rar_spread) else 0.0,
            }
        )

    cf_df = pd.DataFrame(cf_records)
    if not cf_df.empty:
        # Attach selection-bias-aware B2 baseline expected XI for residual check
        p_xi_ref = profiles_df[["player_id", "playing_season", "prob_appear_mean", "cond_xi_matches_mean"]].copy()
        p_xi_ref["b2_uncond_xi"] = _safe_col(p_xi_ref, "prob_appear_mean", 0.0) * _safe_col(p_xi_ref, "cond_xi_matches_mean", 0.0)
        cf_df = cf_df.merge(p_xi_ref[["player_id", "playing_season", "b2_uncond_xi"]], on=["player_id", "playing_season"], how="left")
        cf_df["xi_residual_vs_b2"] = cf_df["actual_xi_matches"] - cf_df["b2_uncond_xi"].fillna(0.0)

        def _emit_cf_metrics(sub: pd.DataFrame, slice_type: str, slice_value: str) -> None:
            if len(sub) < 5:
                return
            pct_gt = float((sub["buyer_minus_cf_rar"] > 0).mean())
            rows.append(
                {
                    "validation_layer": "counterfactual_buyer_vs_others",
                    "slice_type": slice_type,
                    "slice_value": slice_value,
                    "n_obs": int(len(sub)),
                    "primary_metric_name": "mean_buyer_minus_cf_rar",
                    "primary_metric_value": round(float(sub["buyer_minus_cf_rar"].mean()), 2),
                    "secondary_metric_name": "pct_buyer_exceeds_cf_mean",
                    "secondary_metric_value": round(pct_gt, 4),
                    "group_a_label": "buyer_mean_marginal_rar",
                    "group_a_value": round(float(sub["buyer_marginal_rar"].mean()), 2),
                    "group_b_label": "counterfactual_mean_marginal_rar",
                    "group_b_value": round(float(sub["counterfactual_other_rar"].mean()), 2),
                    "group_a_extra": round(float(sub["buyer_gap_score"].mean()), 4),
                    "group_b_extra": round(float(sub["cf_gap_score"].mean()), 4),
                    "model_version": MODEL_VERSION_ENGINE_C,
                }
            )

        _emit_cf_metrics(cf_df, "overall", "all_2021_2026_buys")
        for s_col, st_nm in [("auction_type", "auction_type"), ("playing_season", "season"), ("best_role", "role"), ("nationality", "nationality"), ("franchise_id", "franchise")]:
            for sv, g_sub in cf_df.groupby(s_col):
                _emit_cf_metrics(g_sub, st_nm, str(sv))

        # 3. Selection-Bias-Aware Realized Opportunity & Marginal-Value Alignment
        def _emit_realized_fit(sub: pd.DataFrame, slice_type: str, slice_value: str) -> None:
            if len(sub) < 8:
                return
            hi_fit = sub[sub["buyer_gap_score"] >= 0.30]
            lo_fit = sub[sub["buyer_gap_score"] < 0.30]
            rho_c = float(spearmanr(sub["buyer_marginal_rar"], sub["actual_total_rar"]).statistic) if np.std(sub["buyer_marginal_rar"]) > 0 and np.std(sub["actual_total_rar"]) > 0 else np.nan
            rho_b3 = float(spearmanr(sub["standalone_rar"], sub["actual_total_rar"]).statistic) if np.std(sub["standalone_rar"]) > 0 and np.std(sub["actual_total_rar"]) > 0 else np.nan
            rows.append(
                {
                    "validation_layer": "realized_selection_aware_fit",
                    "slice_type": slice_type,
                    "slice_value": slice_value,
                    "n_obs": int(len(sub)),
                    "primary_metric_name": "spearman_engine_c_marg_vs_actual_rar",
                    "primary_metric_value": round(rho_c, 4) if np.isfinite(rho_c) else np.nan,
                    "secondary_metric_name": "spearman_standalone_b3_vs_actual_rar",
                    "secondary_metric_value": round(rho_b3, 4) if np.isfinite(rho_b3) else np.nan,
                    "group_a_label": "high_gap_fit_xi_residual_vs_b2",
                    "group_a_value": round(float(hi_fit["xi_residual_vs_b2"].mean()), 2) if not hi_fit.empty else np.nan,
                    "group_b_label": "low_gap_crowded_xi_residual_vs_b2",
                    "group_b_value": round(float(lo_fit["xi_residual_vs_b2"].mean()), 2) if not lo_fit.empty else np.nan,
                    "group_a_extra": round(float(hi_fit["rar_residual_vs_b3"].mean()), 2) if not hi_fit.empty else np.nan,
                    "group_b_extra": round(float(lo_fit["rar_residual_vs_b3"].mean()), 2) if not lo_fit.empty else np.nan,
                    "model_version": MODEL_VERSION_ENGINE_C,
                }
            )

        _emit_realized_fit(cf_df, "overall", "all_acquired_buys")
        _emit_realized_fit(cf_df[cf_df["actual_xi_matches"] > 0], "overall", "appeared_only_selection_conditioned")
        for sv, g_sub in cf_df.groupby("auction_type"):
            _emit_realized_fit(g_sub, "auction_type", str(sv))
        for sv, g_sub in cf_df.groupby("nationality"):
            _emit_realized_fit(g_sub, "nationality", str(sv))

    return pd.DataFrame(rows)


def run_engine_c(
    seasons: list[int] | None = None,
    raw_dir: Path | None = None,
    db_path: Path | None = None,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run complete Engine C: Squad Reconstruction -> Composition/Gaps/Replacement -> Marginal Valuation -> Validation."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    r_dir = raw_dir or RAW_DIR

    # Phase 1: Reconstruct 2019-2026 historical snapshots & completeness flags
    p1 = reconstruct_franchise_squads(seasons=seasons, raw_dir=r_dir, db_path=target_db)

    # Phases 2 & 3: Franchise composition, strength, gaps & replacement intelligence (strictly complete official seasons)
    p23 = compute_franchise_intelligence(
        squad_members_df=p1["franchise_squad_members"],
        completeness_df=p1["franchise_data_completeness"],
        db_path=target_db,
        eligible_only=True,
    )

    # Phases 4 & 5: Monte Carlo franchise-specific marginal valuation & explainable rankings
    p45 = compute_franchise_marginal_valuations_and_rankings(
        profiles_df=p23["player_pre_cutoff_profiles"],
        squad_members_df=p1["franchise_squad_members"],
        completeness_df=p1["franchise_data_completeness"],
        strength_df=p23["franchise_squad_strength"],
        gaps_df=p23["franchise_squad_gaps"],
        repl_df=p23["franchise_replacement_levels"],
        db_path=target_db,
        n_draws=n_draws,
        seed=seed,
    )

    # Phase 6: Chronological historical validation
    val_df = run_franchise_intelligence_validation(
        squad_members_df=p1["franchise_squad_members"],
        profiles_df=p23["player_pre_cutoff_profiles"],
        gaps_df=p23["franchise_squad_gaps"],
        strength_df=p23["franchise_squad_strength"],
        mv_df=p45["franchise_player_marginal_value"],
    )

    return {
        "franchise_registry": p1["franchise_registry"],
        "franchise_season_snapshots": p1["franchise_season_snapshots"],
        "franchise_squad_members": p1["franchise_squad_members"],
        "franchise_player_transactions": p1["franchise_player_transactions"],
        "franchise_data_completeness": p1["franchise_data_completeness"],
        "franchise_role_composition": p23["franchise_role_composition"],
        "franchise_squad_strength": p23["franchise_squad_strength"],
        "franchise_squad_gaps": p23["franchise_squad_gaps"],
        "franchise_replacement_levels": p23["franchise_replacement_levels"],
        "franchise_player_marginal_value": p45["franchise_player_marginal_value"],
        "franchise_player_rankings": p45["franchise_player_rankings"],
        "franchise_intelligence_validation": val_df,
    }
