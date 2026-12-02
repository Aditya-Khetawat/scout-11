"""Phases 4 & 5: Franchise-Specific Marginal Player Valuation & Explainable Rankings.

Computes Monte Carlo distributions of:
    Franchise Marginal Value = E[Squad Contribution After Addition] - E[Squad Contribution Before Addition]
accounting for role overlap, XI starter displacement, overseas 4-in-XI / 8-in-squad caps,
injury/rotation insurance, role scarcity, and B3.1 monetary regime scalars without price circularity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_c.intelligence import FUNCTIONAL_ROLES
from scout11.engine_c.reconstruction import MODEL_VERSION_ENGINE_C

CORE_SUBSTITUTION_ROLES: tuple[str, ...] = (
    "opener",
    "top_order",
    "middle_order",
    "finisher",
    "lower_order",
    "wicketkeeper",
    "powerplay_bowling",
    "middle_overs_bowling",
    "death_bowling",
)


def compute_franchise_marginal_valuations_and_rankings(
    profiles_df: pd.DataFrame,
    squad_members_df: pd.DataFrame,
    completeness_df: pd.DataFrame,
    strength_df: pd.DataFrame,
    gaps_df: pd.DataFrame,
    repl_df: pd.DataFrame,
    db_path: Path | None = None,
    n_draws: int = 1000,
    seed: int = 42,
    min_candidate_prob: float = 0.05,
) -> dict[str, pd.DataFrame]:
    """Evaluate every external eligible player x franchise pair per officially reconstructed season."""
    if profiles_df.empty or strength_df.empty:
        return {
            "franchise_player_marginal_value": pd.DataFrame(),
            "franchise_player_rankings": pd.DataFrame(),
        }

    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        auc_obs_df = (
            con.execute(
                """
                SELECT DISTINCT player_id, auction_year AS playing_season, record_category
                FROM auction_price_training_data
                WHERE player_id IS NOT NULL AND record_category IN ('SOLD', 'UNSOLD')
                """
            ).df()
            if "auction_price_training_data" in db_tables
            else pd.DataFrame()
        )
        price_preds_df = (
            con.execute(
                """
                SELECT player_id, CAST(target_season AS INT) AS playing_season,
                       model_name, predicted_price_2024_lakh,
                       pred_price_ci_lower_80, pred_price_ci_upper_80
                FROM auction_price_predictions
                WHERE model_name IN ('model_price_gbr', 'model_price_regime_baseprice_gbr')
                """
            ).df()
            if "auction_price_predictions" in db_tables
            else pd.DataFrame()
        )
    finally:
        con.close()

    # Prefer baseline model_price_gbr for canonical surplus compatibility, retaining regime prediction cleanly
    if not price_preds_df.empty:
        p_base = price_preds_df[price_preds_df["model_name"] == "model_price_gbr"].drop_duplicates(
            subset=["player_id", "playing_season"]
        ).rename(
            columns={
                "predicted_price_2024_lakh": "predicted_league_price_2024_lakh",
                "pred_price_ci_lower_80": "pred_price_ci_lower_80",
                "pred_price_ci_upper_80": "pred_price_ci_upper_80",
            }
        )[["player_id", "playing_season", "predicted_league_price_2024_lakh", "pred_price_ci_lower_80", "pred_price_ci_upper_80"]]

        p_reg = price_preds_df[price_preds_df["model_name"] == "model_price_regime_baseprice_gbr"].drop_duplicates(
            subset=["player_id", "playing_season"]
        ).rename(columns={"predicted_price_2024_lakh": "predicted_regime_price_2024_lakh"})[
            ["player_id", "playing_season", "predicted_regime_price_2024_lakh"]
        ]
        p_merged = p_base.merge(p_reg, on=["player_id", "playing_season"], how="outer")
    else:
        p_merged = pd.DataFrame(
            columns=[
                "player_id",
                "playing_season",
                "predicted_league_price_2024_lakh",
                "pred_price_ci_lower_80",
                "pred_price_ci_upper_80",
                "predicted_regime_price_2024_lakh",
            ]
        )

    auc_pool_keys = (
        {(str(r.player_id), int(r.playing_season)) for r in auc_obs_df.itertuples()}
        if not auc_obs_df.empty
        else set()
    )

    elig_seasons = sorted(strength_df["playing_season"].astype(int).unique().tolist())
    rng = np.random.default_rng(seed)
    val_frames: list[pd.DataFrame] = []

    pre_all = squad_members_df[squad_members_df["snapshot_type"] == "pre_auction"].copy()

    for yr in elig_seasons:
        prof_yr = profiles_df[profiles_df["playing_season"] == yr].copy()
        pre_yr = pre_all[pre_all["playing_season"] == yr].copy()
        ret_pids_all = set(pre_yr["player_id"].dropna().astype(str))

        # External auction-eligible candidate pool: NOT pre-retained/traded by any team in season yr,
        # AND either observed in official auction lot (SOLD/UNSOLD) OR active/viable prospect (prob_appear >= threshold).
        in_auc_flag = [
            (str(pid), yr) in auc_pool_keys for pid in prof_yr["player_id"]
        ]
        prof_yr["in_season_auction_pool"] = in_auc_flag
        cands = prof_yr[
            (~prof_yr["player_id"].astype(str).isin(ret_pids_all))
            & (
                prof_yr["in_season_auction_pool"]
                | (prof_yr["eligibility_cohort"] == "active_ipl_pool")
                | (_safe_col(prof_yr, "prob_appear_mean", 0.0) >= min_candidate_prob)
            )
        ].copy()
        if cands.empty:
            continue

        cands = cands.merge(p_merged, on=["player_id", "playing_season"], how="left")
        cands["predicted_league_price_2024_lakh"] = pd.to_numeric(
            cands.get("predicted_league_price_2024_lakh"), errors="coerce"
        ).fillna(40.0)
        cands["predicted_regime_price_2024_lakh"] = pd.to_numeric(
            cands.get("predicted_regime_price_2024_lakh"), errors="coerce"
        ).fillna(cands["predicted_league_price_2024_lakh"])

        # Build candidate functional mixture weights W_cand of shape (M, R) across CORE_SUBSTITUTION_ROLES
        M = len(cands)
        R = len(CORE_SUBSTITUTION_ROLES)
        w_mat = np.column_stack(
            [_safe_col(cands, f"role_w_{r_nm}", 0.0) for r_nm in CORE_SUBSTITUTION_ROLES]
        )
        # Boost WK affinity softly when player is a keeper so keeper gap matches cleanly without zeroing batting
        w_sum = np.maximum(np.sum(w_mat, axis=1, keepdims=True), 1e-6)
        w_mix = w_mat / w_sum

        cand_cond_mu = _safe_col(cands, "cond_total_rar_mean", 0.0)
        cand_cond_sd = np.maximum(_safe_col(cands, "cond_total_rar_sd", 12.0), 4.0)
        cand_prob_base = np.clip(_safe_col(cands, "prob_appear_mean", 0.15), 0.05, 0.92)
        cand_uncond_mu = _safe_col(cands, "uncond_total_rar_mean", 0.0)
        cand_is_ovs = (cands["known_nationality"].astype(str) == "Overseas").to_numpy(dtype=bool)
        cand_rpw = np.maximum(_safe_col(cands, "runs_per_win", 83.0), 50.0)
        cand_lpw_a = _safe_col(cands, "lpw_2024_model_a", 1200.0)
        cand_lpw_d_raw = pd.to_numeric(cands["lpw_2024_model_d"], errors="coerce") if "lpw_2024_model_d" in cands.columns else pd.Series(np.nan, index=cands.index)
        cand_lpw_d = cand_lpw_d_raw.fillna(pd.Series(cand_lpw_a, index=cands.index)).to_numpy(dtype=float)

        # Shared candidate Monte Carlo performance draws shape (M, n_draws) for paired low-variance comparisons across teams
        z_cand = rng.normal(0.0, 1.0, size=(M, n_draws))
        cand_cond_draws = cand_cond_mu[:, None] + cand_cond_sd[:, None] * z_cand  # conditional RAR if given XI role

        # Precompute team-level structures in yr
        st_yr = strength_df[strength_df["playing_season"] == yr]
        gap_yr = gaps_df[gaps_df["playing_season"] == yr]
        rep_yr = repl_df[repl_df["playing_season"] == yr]

        # Pre-retained overseas player profiles per team for exact 4-overseas XI hurdle
        pre_yr_prof = pre_yr.merge(
            profiles_df[profiles_df["playing_season"] == yr][["player_id", "cond_total_rar_mean", "uncond_total_rar_mean", "prob_appear_mean"]],
            on="player_id",
            how="left",
        )

        for st_row in st_yr.itertuples():
            tm = str(st_row.franchise_id)
            ovs_rem = int(st_row.overseas_slots_remaining)
            rem_slots = int(st_row.remaining_squad_slots)
            open_purse = float(st_row.opening_auction_purse_lakh) if pd.notna(st_row.opening_auction_purse_lakh) else 2500.0

            g_tm = gap_yr[gap_yr["franchise_id"] == tm].set_index("role_name").to_dict(orient="index")
            r_tm = rep_yr[rep_yr["franchise_id"] == tm].set_index("role_name").to_dict(orient="index")

            # Franchise overseas XI hurdle: 4th-best retained overseas starter's conditional/unconditional RAR if >= 4 retained
            tm_pre = pre_yr_prof[pre_yr_prof["franchise_id"] == tm]
            tm_ovs = tm_pre[tm_pre["is_overseas"].astype("boolean").fillna(False).to_numpy(dtype=bool)].copy()
            tm_ovs["eff_r"] = pd.to_numeric(tm_ovs["uncond_total_rar_mean"], errors="coerce").fillna(5.0)
            tm_ovs = tm_ovs.sort_values("eff_r", ascending=False)
            if len(tm_ovs) >= 4:
                ovs4_hurdle = float(max(tm_ovs.iloc[3]["eff_r"], 0.0))
                ovs4_crowd_pen = 0.25 + 0.10 * min(len(tm_ovs) - 3, 4)
            elif len(tm_ovs) == 3:
                ovs4_hurdle = 0.0
                ovs4_crowd_pen = 0.12
            else:
                ovs4_hurdle = 0.0
                ovs4_crowd_pen = 0.0

            # Franchise role vectors length R
            bar_r = np.array([float(r_tm.get(rn, {}).get("internal_incumbent_bar_rar", -1.0)) for rn in CORE_SUBSTITUTION_ROLES])
            fringe_r = np.array([float(r_tm.get(rn, {}).get("b3_league_role_repl_rar", 0.0)) for rn in CORE_SUBSTITUTION_ROLES])
            gap_r = np.array([float(g_tm.get(rn, {}).get("composite_shortage_score", 0.0)) for rn in CORE_SUBSTITUTION_ROLES])
            cnt_gap_r = np.array([float(g_tm.get(rn, {}).get("structural_count_gap", 0.0)) for rn in CORE_SUBSTITUTION_ROLES])
            avail_r = np.array([float(g_tm.get(rn, {}).get("availability_weighted_units", 0.0)) for rn in CORE_SUBSTITUTION_ROLES])
            tgt_r = np.array([float(g_tm.get(rn, {}).get("target_units", 2.0)) for rn in CORE_SUBSTITUTION_ROLES])
            ext_n_r = np.array([float(r_tm.get(rn, {}).get("external_candidate_count", 25.0)) for rn in CORE_SUBSTITUTION_ROLES])

            # Candidate's effective role displacement bar (shape M) and role gap addressed (shape M)
            disp_bar_i = w_mix @ bar_r
            fringe_bar_i = w_mix @ fringe_r
            role_gap_i = w_mix @ gap_r
            redundancy_i = w_mix @ (avail_r / np.maximum(tgt_r, 0.5))
            scarcity_mult_i = w_mix @ np.clip(18.0 / np.maximum(ext_n_r, 6.0), 0.25, 1.50)

            # Best matching functional role for explanation (prefer specialist bat/keep/bowl roles over lower_order tail batting)
            role_fit_scores = w_mix * (1.0 + 0.65 * gap_r[None, :])
            low_col_idx = CORE_SUBSTITUTION_ROLES.index("lower_order")
            has_spec = np.sum(np.delete(w_mix, low_col_idx, axis=1), axis=1) > 0.15
            role_fit_explain = role_fit_scores.copy()
            role_fit_explain[has_spec, low_col_idx] = -1.0
            best_role_idx = np.argmax(role_fit_explain, axis=1)
            best_role_names = [CORE_SUBSTITUTION_ROLES[idx] for idx in best_role_idx]
            best_role_gap_vals = [float(gap_r[idx]) for idx in best_role_idx]
            best_role_bar_vals = [float(bar_r[idx]) for idx in best_role_idx]
            best_inc_names = [str(g_tm.get(CORE_SUBSTITUTION_ROLES[idx], {}).get("top_incumbent_names", "none")) for idx in best_role_idx]

            # 1. Franchise-specific playing opportunity probability
            # Higher when candidate addresses a genuine vacancy; tighter when team is deep or 4 overseas slots crowded
            opp_lift = 0.24 * np.clip(role_gap_i, 0.0, 1.2)
            crowd_drag = 0.16 * np.clip(redundancy_i - 1.0, 0.0, 1.2)
            ovs_drag = np.where(cand_is_ovs, ovs4_crowd_pen * np.clip(0.5 + 0.5 * (redundancy_i - 0.5), 0.3, 1.0), 0.0)
            p_xi_fit = np.clip(cand_prob_base + opp_lift - crowd_drag - ovs_drag, 0.05, 0.95)

            # Feasibility mask (blocked if overseas slot limit exhausted pre-auction or squad already full at 25)
            feasible = (rem_slots >= 1) & ((~cand_is_ovs) | (ovs_rem >= 1))

            # 2. Vectorized Monte Carlo Marginal Contribution Draws (shape M x n_draws):
            # Noise in incumbent performance bar (~8 RAR SD) + team tactical fit variation
            disp_draws = disp_bar_i[:, None] + 8.0 * rng.normal(0.0, 1.0, size=(M, n_draws))
            ovs_hurdle_vec = np.where(cand_is_ovs, ovs4_hurdle, -50.0)[:, None]
            effective_hurdle = np.maximum(np.maximum(disp_draws, fringe_bar_i[:, None] - 1.5), ovs_hurdle_vec)

            # Component A: Direct XI Starter Upgrade when candidate outplays incumbent bar & overseas hurdle
            xi_upgrade_draws = p_xi_fit[:, None] * np.maximum(0.0, cand_cond_draws - effective_hurdle)
            # If team has structural vacancy and candidate falls modestly short of bar yet beats fringe, retain partial fill contribution
            vacancy_fill = (
                p_xi_fit[:, None]
                * np.clip((w_mix @ cnt_gap_r), 0.0, 1.0)[:, None]
                * np.clip(cand_cond_draws - fringe_bar_i[:, None], -6.0, 15.0)
                * 0.35
            )
            xi_component = xi_upgrade_draws + vacancy_fill

            # Component B: Injury & Rotation Depth Insurance (~18% incumbent miss rate across 14+ matches)
            # Even overlapping players carry legitimate injury-cover value when incumbent misses games
            p_miss_incumbent = np.where(redundancy_i >= 0.8, 0.22, 0.14)[:, None]
            # Secondary versatility insurance for multi-role players (entropy / secondary role > 0.20)
            second_w = np.sort(w_mix, axis=1)[:, -2]
            versatility_bonus = (0.12 * second_w * np.maximum(0.0, cand_cond_mu))[:, None]
            depth_insurance_draws = (
                p_miss_incumbent * cand_prob_base[:, None] * np.maximum(0.0, cand_cond_draws - (fringe_bar_i[:, None] - 2.0))
                + versatility_bonus
            )

            # Component C: Role Scarcity & Functional Deficit Mitigation (bounded strictly to quality contributors)
            pos_qual_share = np.clip((cand_cond_mu - fringe_bar_i + 4.0) / 18.0, 0.0, 1.2)
            scarcity_bonus = (role_gap_i * (4.0 + 3.5 * scarcity_mult_i) * pos_qual_share * p_xi_fit)[:, None]

            # Subtract minor penalty ONLY for clearly negative-value depth crowding / sub-replacement signings
            sub_repl_drag = np.where(
                cand_uncond_mu < 0,
                0.45 * cand_uncond_mu * np.maximum(0.5, 1.0 - role_gap_i),
                0.0,
            )[:, None]

            total_marg_draws = np.where(
                feasible[:, None],
                xi_component + depth_insurance_draws + scarcity_bonus + sub_repl_drag,
                0.0,
            )

            # Summarize Monte Carlo distributions deterministically
            marg_mean = np.mean(total_marg_draws, axis=1)
            marg_sd = np.std(total_marg_draws, axis=1)
            marg_p10 = np.quantile(total_marg_draws, 0.10, axis=1)
            marg_p50 = np.quantile(total_marg_draws, 0.50, axis=1)
            marg_p90 = np.quantile(total_marg_draws, 0.90, axis=1)

            xi_up_mean = np.where(feasible, np.mean(xi_component, axis=1), 0.0)
            ins_mean = np.where(feasible, np.mean(depth_insurance_draws, axis=1), 0.0)
            scar_mean = np.where(feasible, scarcity_bonus[:, 0], 0.0)
            ovs_crowd_drag_rar = np.where(cand_is_ovs, np.maximum(0.0, ovs4_hurdle * 0.30 + ovs_drag * 12.0), 0.0)

            war_mean = marg_mean / cand_rpw
            war_p10 = marg_p10 / cand_rpw
            war_p50 = marg_p50 / cand_rpw
            war_p90 = marg_p90 / cand_rpw

            val_d_mean = war_mean * cand_lpw_d
            val_d_p10 = war_p10 * cand_lpw_d
            val_d_p90 = war_p90 * cand_lpw_d
            val_a_mean = war_mean * cand_lpw_a

            pred_p = cands["predicted_league_price_2024_lakh"].to_numpy(dtype=float)
            surplus_d = val_d_mean - pred_p
            surplus_a = val_a_mean - pred_p

            ovs_notes = [
                (
                    "BLOCKED: 0 overseas squad slots remaining pre-auction"
                    if (is_o and not f_ok)
                    else (
                        f"Overseas XI hurdle={ovs4_hurdle:.1f} RAR ({len(tm_ovs)} ovs retained, {ovs_rem} squad slots free)"
                        if is_o
                        else "Domestic Indian (exempt from overseas XI cap)"
                    )
                )
                for is_o, f_ok in zip(cand_is_ovs, feasible)
            ]
            gap_sev_lbls = [
                str(g_tm.get(rn, {}).get("gap_severity", "adequate_or_surplus")) for rn in best_role_names
            ]

            val_frames.append(
                pd.DataFrame(
                    {
                        "franchise_id": tm,
                        "playing_season": yr,
                        "player_id": cands["player_id"].values,
                        "player_name": cands["player_name"].values,
                        "known_nationality": cands["known_nationality"].values,
                        "is_overseas": cand_is_ovs,
                        "in_season_auction_pool": cands["in_season_auction_pool"].values,
                        "feasible_for_franchise": feasible,
                        "best_role_for_franchise": best_role_names,
                        "weakness_addressed": gap_sev_lbls,
                        "role_gap_score": np.round(best_role_gap_vals, 4),
                        "incumbent_names_in_role": best_inc_names,
                        "incumbent_role_bar_rar": np.round(best_role_bar_vals, 2),
                        "expected_xi_opportunity_for_franchise": np.round(np.where(feasible, p_xi_fit, 0.0), 4),
                        "overseas_implication": ovs_notes,
                        "standalone_b3_uncond_rar": np.round(cand_uncond_mu, 2),
                        "xi_upgrade_rar_mean": np.round(xi_up_mean, 2),
                        "depth_insurance_rar_mean": np.round(ins_mean, 2),
                        "scarcity_mitigation_rar_mean": np.round(scar_mean, 2),
                        "overseas_crowding_drag_rar": np.round(ovs_crowd_drag_rar, 2),
                        "marginal_rar_mean": np.round(marg_mean, 2),
                        "marginal_rar_sd": np.round(marg_sd, 2),
                        "marginal_rar_p10": np.round(marg_p10, 2),
                        "marginal_rar_p50": np.round(marg_p50, 2),
                        "marginal_rar_p90": np.round(marg_p90, 2),
                        "vs_standalone_diff_rar": np.round(marg_mean - cand_uncond_mu, 2),
                        "marginal_war_mean": np.round(war_mean, 4),
                        "marginal_war_p10": np.round(war_p10, 4),
                        "marginal_war_p50": np.round(war_p50, 4),
                        "marginal_war_p90": np.round(war_p90, 4),
                        "franchise_value_2024_lakh_model_d": np.round(val_d_mean, 2),
                        "franchise_value_p10_2024_lakh_model_d": np.round(val_d_p10, 2),
                        "franchise_value_p90_2024_lakh_model_d": np.round(val_d_p90, 2),
                        "franchise_value_2024_lakh_model_a": np.round(val_a_mean, 2),
                        "predicted_league_price_2024_lakh": np.round(pred_p, 2),
                        "predicted_regime_price_2024_lakh": np.round(cands["predicted_regime_price_2024_lakh"].to_numpy(dtype=float), 2),
                        "pred_price_ci_lower_80": np.round(pd.to_numeric(cands["pred_price_ci_lower_80"], errors="coerce").fillna(20.0).to_numpy(), 2),
                        "pred_price_ci_upper_80": np.round(pd.to_numeric(cands["pred_price_ci_upper_80"], errors="coerce").fillna(150.0).to_numpy(), 2),
                        "expected_value_surplus_model_d_lakh": np.round(surplus_d, 2),
                        "expected_value_surplus_model_a_lakh": np.round(surplus_a, 2),
                        "contribution_reliability": cands["contribution_reliability"].values,
                        "actual_xi_matches": cands["actual_xi_matches"].values,
                        "actual_total_rar": cands["actual_total_rar"].values,
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )
            )

    mv_df = pd.concat(val_frames, ignore_index=True) if val_frames else pd.DataFrame()
    if mv_df.empty:
        return {
            "franchise_player_marginal_value": pd.DataFrame(),
            "franchise_player_rankings": pd.DataFrame(),
        }

    # Attach cross-franchise spread metrics for every (playing_season, player_id) to quantify context sensitivity
    feas_only = mv_df[mv_df["feasible_for_franchise"]]
    spread_stats = (
        feas_only.groupby(["playing_season", "player_id"], as_index=False)
        .agg(
            max_franchise_marginal_rar=("marginal_rar_mean", "max"),
            min_franchise_marginal_rar=("marginal_rar_mean", "min"),
            cross_franchise_rar_sd=("marginal_rar_mean", "std"),
        )
    )
    spread_stats["cross_franchise_rar_spread"] = np.round(
        spread_stats["max_franchise_marginal_rar"] - spread_stats["min_franchise_marginal_rar"], 2
    )
    spread_stats["cross_franchise_rar_sd"] = np.round(spread_stats["cross_franchise_rar_sd"].fillna(0.0), 2)
    mv_df = mv_df.merge(spread_stats, on=["playing_season", "player_id"], how="left")

    # Phase 5: Explainable Franchise-Specific Rankings (feasible targets per franchise x season)
    rk_df = mv_df[mv_df["feasible_for_franchise"]].copy()
    rk_df["rank_marginal_rar"] = (
        rk_df.groupby(["playing_season", "franchise_id"])["marginal_rar_mean"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    rk_df["rank_surplus_model_d"] = (
        rk_df.groupby(["playing_season", "franchise_id"])["expected_value_surplus_model_d_lakh"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    rk_df["rank_surplus_model_a"] = (
        rk_df.groupby(["playing_season", "franchise_id"])["expected_value_surplus_model_a_lakh"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    rk_df["rank_auction_pool_surplus_d"] = pd.array([pd.NA] * len(rk_df), dtype="Int64")
    auc_mask = rk_df["in_season_auction_pool"].astype(bool)
    if auc_mask.any():
        rk_df.loc[auc_mask, "rank_auction_pool_surplus_d"] = (
            rk_df[auc_mask]
            .groupby(["playing_season", "franchise_id"])["expected_value_surplus_model_d_lakh"]
            .rank(method="first", ascending=False)
            .astype("Int64")
        )

    explanations: list[str] = []
    for r in rk_df.itertuples():
        explanations.append(
            f"Fills {r.best_role_for_franchise} ({r.weakness_addressed}, gap={r.role_gap_score:.2f}); "
            f"marginal={r.marginal_rar_mean:+.1f} RAR [{r.marginal_rar_p10:+.1f}, {r.marginal_rar_p90:+.1f}] "
            f"(standalone {r.standalone_b3_uncond_rar:+.1f}; XI upgrade {r.xi_upgrade_rar_mean:+.1f}, "
            f"insurance {r.depth_insurance_rar_mean:+.1f}) vs incumbents [{r.incumbent_names_in_role}] "
            f"(bar={r.incumbent_role_bar_rar:+.1f}); P(XI)={r.expected_xi_opportunity_for_franchise:.2f}; "
            f"Model D val=₹{r.franchise_value_2024_lakh_model_d:.0f}L vs pred ₹{r.predicted_league_price_2024_lakh:.0f}L "
            f"(surplus ₹{r.expected_value_surplus_model_d_lakh:+.0f}L)."
        )
    rk_df["ranking_explanation"] = explanations
    rk_df = rk_df.sort_values(["playing_season", "franchise_id", "rank_surplus_model_d"]).reset_index(drop=True)

    return {
        "franchise_player_marginal_value": mv_df,
        "franchise_player_rankings": rk_df,
    }
