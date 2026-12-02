"""Phases 2 & 3: Franchise Squad Intelligence, Role Composition, Gaps & Franchise Replacement Levels.

Operates strictly on verified `pre_auction` snapshots (2021-2026) and strictly pre-cutoff (< cutoff_date)
Engine A roles, Engine B2 opportunity/skill forecasts, and Engine B3/B3.1 contribution benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_a.features import extract_player_features
from scout11.engine_a.roles import classify_roles
from scout11.engine_b1.snapshots import get_ipl_pre_season_cutoffs
from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_c.reconstruction import MODEL_VERSION_ENGINE_C

# Functional roles evaluated across every reconstructed pre-auction franchise squad
FUNCTIONAL_ROLES: tuple[str, ...] = (
    "opener",
    "top_order",
    "middle_order",
    "finisher",
    "lower_order",
    "wicketkeeper",
    "batting_all_rounder",
    "bowling_all_rounder",
    "all_rounder",
    "powerplay_bowling",
    "middle_overs_bowling",
    "death_bowling",
)

# Functional squad targets (effective squad depth units accounting for backup & rotation across 14+ IPL matches)
# Note: Pace vs Spin split is explicitly omitted from fabricated targets because `bowling_style` is unavailable in source.
ROLE_BENCHMARKS: dict[str, dict[str, float]] = {
    "opener": {"target_units": 2.2, "xi_slots": 2.0, "starter_rar_bar": 18.0, "backup_rar_bar": 2.0, "weight": 1.0},
    "top_order": {"target_units": 2.0, "xi_slots": 1.5, "starter_rar_bar": 16.0, "backup_rar_bar": 2.0, "weight": 0.9},
    "middle_order": {"target_units": 2.2, "xi_slots": 2.0, "starter_rar_bar": 14.0, "backup_rar_bar": 1.5, "weight": 0.95},
    "finisher": {"target_units": 2.0, "xi_slots": 1.5, "starter_rar_bar": 14.0, "backup_rar_bar": 1.0, "weight": 1.0},
    "lower_order": {"target_units": 2.5, "xi_slots": 2.0, "starter_rar_bar": 0.0, "backup_rar_bar": -4.0, "weight": 0.25},
    "wicketkeeper": {"target_units": 1.8, "xi_slots": 1.0, "starter_rar_bar": 12.0, "backup_rar_bar": 0.0, "weight": 1.15},
    "batting_all_rounder": {"target_units": 1.0, "xi_slots": 1.0, "starter_rar_bar": 14.0, "backup_rar_bar": 1.0, "weight": 0.75},
    "bowling_all_rounder": {"target_units": 1.0, "xi_slots": 1.0, "starter_rar_bar": 14.0, "backup_rar_bar": 1.0, "weight": 0.75},
    "all_rounder": {"target_units": 2.0, "xi_slots": 1.5, "starter_rar_bar": 16.0, "backup_rar_bar": 2.0, "weight": 0.9},
    "powerplay_bowling": {"target_units": 1.6, "xi_slots": 1.4, "starter_rar_bar": 14.0, "backup_rar_bar": 2.0, "weight": 1.0},
    "middle_overs_bowling": {"target_units": 2.2, "xi_slots": 1.8, "starter_rar_bar": 14.0, "backup_rar_bar": 2.0, "weight": 0.95},
    "death_bowling": {"target_units": 1.4, "xi_slots": 1.1, "starter_rar_bar": 15.0, "backup_rar_bar": 2.0, "weight": 1.15},
}

DEFAULT_BAT_SOFT_PRIOR: dict[str, tuple[float, float, float, float, float]] = {
    "opener": (0.70, 0.20, 0.08, 0.02, 0.00),
    "top_order": (0.20, 0.60, 0.16, 0.04, 0.00),
    "middle_order": (0.04, 0.16, 0.60, 0.18, 0.02),
    "finisher": (0.01, 0.04, 0.22, 0.63, 0.10),
    "lower_order": (0.00, 0.01, 0.04, 0.20, 0.75),
}


def build_pre_cutoff_player_profiles(
    seasons: list[int],
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Assemble strictly pre-cutoff (< cutoff_date) multi-role probabilities, WK flags & ex-ante B3 stats."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    season_strs = [str(y) for y in sorted(seasons)]
    cutoffs = dict(get_ipl_pre_season_cutoffs(seasons=season_strs, db_path=target_db))

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        ff_df = con.execute(
            f"""
            SELECT player_id, target_season, cutoff_date, eligibility_cohort,
                   ipl_xi_matches, sma_xi_24m, t20i_xi_24m,
                   pre_cutoff_discipline, pre_cutoff_bat_role, pre_cutoff_bowl_role,
                   ipl_primary_batting_role, ipl_primary_bowling_role,
                   ipl_pp_bowl_share, ipl_mid_bowl_share, ipl_death_bowl_share,
                   sma_primary_batting_role, sma_primary_bowling_role,
                   sma_pp_bowl_share, sma_mid_bowl_share, sma_death_bowl_share,
                   t20i_primary_batting_role, t20i_primary_bowling_role,
                   t20i_pp_bowl_share, t20i_mid_bowl_share, t20i_death_bowl_share
            FROM player_season_forecast_features
            WHERE target_season IN ({",".join(f"'{s}'" for s in season_strs)})
            """
        ).df()
        val_df = con.execute(
            f"""
            SELECT player_id, player_name, target_season,
                   cond_xi_matches_mean, cond_xi_matches_sd,
                   cond_balls_faced_mean, cond_overs_bowled_mean,
                   cond_bat_rar_mean, cond_bowl_rar_mean,
                   cond_total_rar_mean, cond_total_rar_sd,
                   uncond_bat_rar_mean, uncond_bowl_rar_mean,
                   uncond_total_rar_mean AS b3_intrinsic_rar_mean, uncond_total_rar_sd,
                   uncond_war_mean, uncond_war_sd,
                   runs_per_win, implied_2024_lakh_per_war,
                   intrinsic_value_2024_lakh_mean, actual_xi_matches, actual_total_rar,
                   contribution_reliability
            FROM player_intrinsic_valuations
            WHERE target_season IN ({",".join(f"'{s}'" for s in season_strs)})
            """
        ).df()
        proj_df = (
            con.execute(
                f"""
                SELECT player_id, target_season,
                       prob_appear_mean, cond_xi_mean AS proj_cond_xi_mean
                FROM player_season_projections
                WHERE target_season IN ({",".join(f"'{s}'" for s in season_strs)})
                """
            ).df()
            if "player_season_projections" in db_tables
            else pd.DataFrame()
        )
        mon_df = (
            con.execute(
                f"""
                SELECT player_id, target_season, lpw_2024_model_a, lpw_2024_model_d, lpw_2024_model_e
                FROM monetary_regime_valuations
                WHERE target_season IN ({",".join(f"'{s}'" for s in season_strs)})
                """
            ).df()
            if "monetary_regime_valuations" in db_tables
            else pd.DataFrame()
        )
        auc_roles_hist = con.execute(
            """
            SELECT player_id, auction_year, auction_role, nationality, record_category
            FROM auction_price_training_data
            WHERE player_id IS NOT NULL
            """
        ).df()
    finally:
        con.close()

    # Extract genuine Engine A continuous softmax role probabilities strictly <= cutoff_date(t)
    ea_prob_frames: list[pd.DataFrame] = []
    for s_str in season_strs:
        c_dt = cutoffs.get(s_str)
        if not c_dt:
            continue
        feats = extract_player_features(competition="ipl", cutoff_date=c_dt, db_path=target_db)
        roles_t = classify_roles(feats, competition="ipl")
        if roles_t.empty:
            continue
        roles_t = roles_t[
            [
                "player_id",
                "prob_opener",
                "prob_top_order",
                "prob_middle_order",
                "prob_finisher",
                "prob_lower_order",
                "is_new_ball_bowler",
                "balls_bowled_per_xi",
                "balls_batted_per_xi",
                "pct_matches_bowled",
                "pct_matches_batted",
                "bowling_style",
            ]
        ].copy()
        roles_t["target_season"] = s_str
        ea_prob_frames.append(roles_t)
    ea_probs_df = pd.concat(ea_prob_frames, ignore_index=True) if ea_prob_frames else pd.DataFrame()

    # Merge strictly by (player_id, target_season)
    prof = val_df.merge(ff_df, on=["player_id", "target_season"], how="left")
    if not proj_df.empty:
        prof = prof.merge(proj_df, on=["player_id", "target_season"], how="left")
    else:
        prof["prob_appear_mean"] = np.where(prof["eligibility_cohort"] == "active_ipl_pool", 0.55, 0.03)
    prof["prob_appear_mean"] = pd.to_numeric(prof["prob_appear_mean"], errors="coerce").fillna(0.05)
    # True ex-ante unconditional expectation = P(appear) * E[RAR | appear] (preserving B3 intrinsic RAR separately)
    prof["uncond_total_rar_mean"] = prof["prob_appear_mean"] * pd.to_numeric(
        prof["cond_total_rar_mean"], errors="coerce"
    ).fillna(0.0)
    if not mon_df.empty:
        prof = prof.merge(mon_df, on=["player_id", "target_season"], how="left")
    if not ea_probs_df.empty:
        prof = prof.merge(ea_probs_df, on=["player_id", "target_season"], how="left")
    prof["playing_season"] = prof["target_season"].astype(int)

    # Historical pre/at-auction nationality & declared Wicket-Keeper tag strictly <= playing_season (never > t)
    auc_roles_hist = auc_roles_hist.sort_values(["player_id", "auction_year"])
    wk_by_pid_yr: dict[tuple[str, int], bool] = {}
    nat_by_pid_yr: dict[tuple[str, int], str] = {}
    arole_by_pid_yr: dict[tuple[str, int], str] = {}
    # Pre-index per player sorted history: (year, role, nationality, record_category)
    hist_by_pid: dict[str, list[tuple[int, str, str, str]]] = {}
    for r in auc_roles_hist.itertuples():
        hist_by_pid.setdefault(str(r.player_id), []).append(
            (
                int(r.auction_year),
                str(r.auction_role or "Unknown"),
                str(r.nationality or "Unknown"),
                str(getattr(r, "record_category", "") or ""),
            )
        )

    is_wk_list, arole_list, nat_list = [], [], []
    for r in prof.itertuples():
        pid_s = str(r.player_id)
        yr_i = int(r.playing_season)
        entries = [e for e in hist_by_pid.get(pid_s, []) if e[0] <= yr_i]
        wk_flag = any("wicket" in e[1].lower() for e in entries)
        valid_roles = [e[1] for e in entries if e[1] != "Unknown"]
        nat_scores = {"Indian": 0.0, "Overseas": 0.0}
        for _y, _rl, nat_v, rec_cat in entries:
            if nat_v in nat_scores:
                wt = 3.0 if rec_cat in ("SOLD", "RETAINED_EXPLICIT", "TRADED_IN") else 1.0
                nat_scores[nat_v] += wt
        if nat_scores["Indian"] > 0 or nat_scores["Overseas"] > 0:
            best_nat = "Overseas" if nat_scores["Overseas"] >= nat_scores["Indian"] else "Indian"
        else:
            best_nat = "Unknown"
        is_wk_list.append(wk_flag)
        arole_list.append(valid_roles[-1] if valid_roles else "Unknown")
        nat_list.append(best_nat)

    prof["is_wicketkeeper"] = is_wk_list
    prof["known_auction_role"] = arole_list
    prof["known_nationality"] = nat_list

    # Resolve soft batting probabilities + continuous bowling phase shares without single-role forcing
    p_op, p_top, p_mid, p_fin, p_low = [], [], [], [], []
    sh_pp, sh_mid, sh_death = [], [], []
    w_bat_ar, w_bowl_ar, w_ar = [], [], []

    for r in prof.itertuples():
        # 1. Batting probabilities: prefer direct Engine A IPL softmax if available; else pre-cutoff role fallback
        if pd.notna(getattr(r, "prob_opener", np.nan)):
            vo, vt, vm, vf, vl = (
                float(r.prob_opener),
                float(r.prob_top_order),
                float(r.prob_middle_order),
                float(r.prob_finisher),
                float(r.prob_lower_order),
            )
        else:
            b_role = str(getattr(r, "pre_cutoff_bat_role", "") or "")
            if b_role in DEFAULT_BAT_SOFT_PRIOR:
                vo, vt, vm, vf, vl = DEFAULT_BAT_SOFT_PRIOR[b_role]
            else:
                ar_l = str(r.known_auction_role).lower()
                if "bowler" in ar_l:
                    vo, vt, vm, vf, vl = (0.00, 0.02, 0.06, 0.22, 0.70)
                elif "all-rounder" in ar_l:
                    vo, vt, vm, vf, vl = (0.05, 0.15, 0.35, 0.35, 0.10)
                elif "wicket" in ar_l:
                    vo, vt, vm, vf, vl = (0.28, 0.28, 0.28, 0.16, 0.00)
                else:
                    vo, vt, vm, vf, vl = (0.20, 0.30, 0.32, 0.15, 0.03)
        p_op.append(vo)
        p_top.append(vt)
        p_mid.append(vm)
        p_fin.append(vf)
        p_low.append(vl)

        # 2. Bowling phase weights scaled by bowling involvement (so pure batters carry ~0 bowling weight)
        disc_s = str(getattr(r, "pre_cutoff_discipline", "") or "unknown")
        ex_ovs = float(getattr(r, "cond_overs_bowled_mean", 0.0) or 0.0)
        bowl_role_s = str(getattr(r, "pre_cutoff_bowl_role", "") or "")
        is_bowler_type = disc_s in ("bowler", "bowling_all_rounder", "all_rounder", "batting_all_rounder") or (
            bowl_role_s not in ("", "non_bowler", "insufficient_sample")
        ) or ("bowler" in str(r.known_auction_role).lower() or "all-rounder" in str(r.known_auction_role).lower())

        bowl_intensity = float(np.clip(ex_ovs / 24.0, 0.0, 1.0)) if is_bowler_type else 0.0
        if is_bowler_type and bowl_intensity < 0.20 and disc_s in ("bowler", "bowling_all_rounder", "all_rounder"):
            bowl_intensity = 0.45 if disc_s == "all_rounder" else 0.75
        elif is_bowler_type and bowl_intensity < 0.15 and "bowler" in str(r.known_auction_role).lower():
            bowl_intensity = 0.65

        raw_pp = next(
            (float(getattr(r, c)) for c in ("ipl_pp_bowl_share", "sma_pp_bowl_share", "t20i_pp_bowl_share") if pd.notna(getattr(r, c, np.nan))),
            None,
        )
        raw_mid = next(
            (float(getattr(r, c)) for c in ("ipl_mid_bowl_share", "sma_mid_bowl_share", "t20i_mid_bowl_share") if pd.notna(getattr(r, c, np.nan))),
            None,
        )
        raw_dth = next(
            (float(getattr(r, c)) for c in ("ipl_death_bowl_share", "sma_death_bowl_share", "t20i_death_bowl_share") if pd.notna(getattr(r, c, np.nan))),
            None,
        )
        if raw_pp is not None and raw_mid is not None and raw_dth is not None:
            tot_s = max(raw_pp + raw_mid + raw_dth, 1e-6)
            spp, smid, sdth = raw_pp / tot_s, raw_mid / tot_s, raw_dth / tot_s
        else:
            spp, smid, sdth = 0.30, 0.45, 0.25

        # Allocate each bowler's phase units proportionally (summing to bowl_intensity <= 1.0)
        sh_pp.append(round(bowl_intensity * spp, 4))
        sh_mid.append(round(bowl_intensity * smid, 4))
        sh_death.append(round(bowl_intensity * sdth, 4))

        # 3. All-rounder affinities (so multi-skilled all-rounders cover batting & bowling AR depth proportionally)
        ar_tag = "all-rounder" in str(r.known_auction_role).lower()
        w_bat_ar.append(
            1.0 if disc_s == "batting_all_rounder"
            else (0.55 if disc_s == "all_rounder" else (0.15 if disc_s == "bowling_all_rounder" else (0.40 if ar_tag else 0.0)))
        )
        w_bowl_ar.append(
            1.0 if disc_s == "bowling_all_rounder"
            else (0.55 if disc_s == "all_rounder" else (0.15 if disc_s == "batting_all_rounder" else (0.40 if ar_tag else 0.0)))
        )
        w_ar.append(
            1.0 if disc_s == "all_rounder"
            else (0.55 if disc_s in ("batting_all_rounder", "bowling_all_rounder") else (0.50 if ar_tag else 0.0))
        )

    prof["role_w_opener"] = np.round(p_op, 4)
    prof["role_w_top_order"] = np.round(p_top, 4)
    prof["role_w_middle_order"] = np.round(p_mid, 4)
    prof["role_w_finisher"] = np.round(p_fin, 4)
    prof["role_w_lower_order"] = np.round(p_low, 4)
    prof["role_w_wicketkeeper"] = prof["is_wicketkeeper"].astype(float)
    prof["role_w_batting_all_rounder"] = w_bat_ar
    prof["role_w_bowling_all_rounder"] = w_bowl_ar
    prof["role_w_all_rounder"] = w_ar
    prof["role_w_powerplay_bowling"] = sh_pp
    prof["role_w_middle_overs_bowling"] = sh_mid
    prof["role_w_death_bowling"] = sh_death
    prof["bowling_style"] = "unavailable_in_source"

    return prof


def compute_franchise_intelligence(
    squad_members_df: pd.DataFrame,
    completeness_df: pd.DataFrame,
    db_path: Path | None = None,
    eligible_only: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build Phases 2 & 3: role composition, squad strength, squad gaps, and franchise replacement levels."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")

    # Restrict strictly to officially reconstructed seasons unless explicitly overridden
    elig_pairs = completeness_df[
        completeness_df["eligible_for_pre_auction_intelligence"]
        if eligible_only
        else completeness_df["completeness_status"].notna()
    ][["franchise_id", "playing_season"]].drop_duplicates()

    target_seasons = sorted(elig_pairs["playing_season"].astype(int).unique().tolist())
    if not target_seasons:
        return {
            "player_pre_cutoff_profiles": pd.DataFrame(),
            "franchise_role_composition": pd.DataFrame(),
            "franchise_squad_strength": pd.DataFrame(),
            "franchise_squad_gaps": pd.DataFrame(),
            "franchise_replacement_levels": pd.DataFrame(),
        }

    profiles_df = build_pre_cutoff_player_profiles(seasons=target_seasons, db_path=target_db)

    # Pull B3 league role replacement levels + pre-auction franchise purses
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        repl_df = con.execute(
            """
            SELECT target_season, discipline, role_group, metric_name, replacement_value
            FROM replacement_level_estimates
            WHERE replacement_method = 'fringe_weighted_mean'
            """
        ).df()
        purse_df = con.execute("SELECT * FROM franchise_purse_accounting").df()
    finally:
        con.close()

    # Keep strictly pre_auction squad members merged with pre-cutoff B2/B3 profiles
    pre_sq = squad_members_df[
        (squad_members_df["snapshot_type"] == "pre_auction")
        & squad_members_df["playing_season"].isin(target_seasons)
    ].copy()
    pre_sq = pre_sq.merge(
        elig_pairs.assign(is_elig=1),
        on=["franchise_id", "playing_season"],
        how="inner",
    )

    pre_prof = pre_sq.merge(
        profiles_df.drop(columns=["player_name"], errors="ignore"),
        on=["player_id", "playing_season"],
        how="left",
    )

    # Fill neutral cold-start prior ONLY for linked/unlinked retained domestic uncapped players absent from B2 universe
    pre_prof["prob_appear_mean"] = pd.to_numeric(pre_prof["prob_appear_mean"], errors="coerce").fillna(0.25)
    pre_prof["uncond_total_rar_mean"] = pd.to_numeric(pre_prof["uncond_total_rar_mean"], errors="coerce").fillna(-2.0)
    pre_prof["cond_total_rar_mean"] = pd.to_numeric(pre_prof["cond_total_rar_mean"], errors="coerce").fillna(-3.0)
    pre_prof["uncond_bat_rar_mean"] = pd.to_numeric(pre_prof["uncond_bat_rar_mean"], errors="coerce").fillna(-1.0)
    pre_prof["uncond_bowl_rar_mean"] = pd.to_numeric(pre_prof["uncond_bowl_rar_mean"], errors="coerce").fillna(-1.0)
    pre_prof["cond_overs_bowled_mean"] = pd.to_numeric(pre_prof["cond_overs_bowled_mean"], errors="coerce").fillna(0.0)
    pre_prof["cond_balls_faced_mean"] = pd.to_numeric(pre_prof["cond_balls_faced_mean"], errors="coerce").fillna(0.0)
    pre_prof["ipl_xi_matches"] = pd.to_numeric(pre_prof["ipl_xi_matches"], errors="coerce").fillna(0.0)

    # Ensure role weights exist cleanly even if player lacked B2 profile (using official retained auction_role)
    for r in pre_prof[pre_prof["role_w_opener"].isna()].itertuples():
        ar_l = str(getattr(r, "auction_role", "Unknown")).lower()
        idx_r = r.Index
        if "wicket" in ar_l:
            pre_prof.loc[idx_r, ["role_w_opener", "role_w_top_order", "role_w_middle_order", "role_w_finisher", "role_w_lower_order"]] = [0.25, 0.25, 0.30, 0.20, 0.0]
            pre_prof.loc[idx_r, "role_w_wicketkeeper"] = 1.0
        elif "bowler" in ar_l:
            pre_prof.loc[idx_r, ["role_w_opener", "role_w_top_order", "role_w_middle_order", "role_w_finisher", "role_w_lower_order"]] = [0.0, 0.0, 0.05, 0.20, 0.75]
            pre_prof.loc[idx_r, ["role_w_powerplay_bowling", "role_w_middle_overs_bowling", "role_w_death_bowling"]] = [0.25, 0.30, 0.20]
        elif "all-rounder" in ar_l:
            pre_prof.loc[idx_r, ["role_w_opener", "role_w_top_order", "role_w_middle_order", "role_w_finisher", "role_w_lower_order"]] = [0.05, 0.15, 0.35, 0.35, 0.10]
            pre_prof.loc[idx_r, ["role_w_powerplay_bowling", "role_w_middle_overs_bowling", "role_w_death_bowling"]] = [0.15, 0.25, 0.15]
            pre_prof.loc[idx_r, "role_w_all_rounder"] = 0.50
        else:
            pre_prof.loc[idx_r, ["role_w_opener", "role_w_top_order", "role_w_middle_order", "role_w_finisher", "role_w_lower_order"]] = [0.20, 0.30, 0.32, 0.15, 0.03]

    for c_rw in [f"role_w_{r}" for r in FUNCTIONAL_ROLES]:
        pre_prof[c_rw] = pd.to_numeric(pre_prof[c_rw], errors="coerce").fillna(0.0)
    wk_inferred = pre_prof["auction_role"].astype(str).str.lower().str.contains("wicket")
    pre_prof["is_wicketkeeper"] = (
        pre_prof["is_wicketkeeper"].astype("boolean").fillna(wk_inferred.astype("boolean")).astype(bool)
    )
    pre_prof["role_w_wicketkeeper"] = np.maximum(pre_prof["role_w_wicketkeeper"], pre_prof["is_wicketkeeper"].astype(float))

    # Map B3 league role replacement quality per season in expected RAR units (~0.0 baseline vs active fringe;
    # for franchise benchmarking compute seasonal P50 & P25 of external active candidates in each role strictly pre-auction).
    role_comp_rows: list[dict[str, Any]] = []
    strength_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    repl_rows: list[dict[str, Any]] = []

    purse_lookup = purse_df.set_index(["auction_year", "canonical_team"]).to_dict(orient="index") if not purse_df.empty else {}

    for yr in target_seasons:
        yr_str = str(yr)
        prof_yr = profiles_df[profiles_df["playing_season"] == yr].copy()
        active_yr = prof_yr[prof_yr["eligibility_cohort"] == "active_ipl_pool"].copy()
        pre_yr = pre_prof[pre_prof["playing_season"] == yr].copy()

        # Precompute external pool replacement quantiles (strictly pre-auction candidates NOT retained by any team or free-agent pool)
        retained_pids_all = set(pre_yr["player_id"].dropna().astype(str))
        ext_pool_yr = prof_yr[~prof_yr["player_id"].astype(str).isin(retained_pids_all)].copy()
        ext_active_yr = ext_pool_yr[ext_pool_yr["prob_appear_mean"] >= 0.10].copy()

        # Compute seasonal league starter benchmark (75th pct active RAR in role) cleanly without future leakage
        role_ext_stats: dict[str, dict[str, float]] = {}
        for r_nm in FUNCTIONAL_ROLES:
            w_col = f"role_w_{r_nm}"
            role_act = active_yr[active_yr[w_col] >= 0.30]
            starter_bar = float(role_act["uncond_total_rar_mean"].quantile(0.65)) if len(role_act) >= 5 else ROLE_BENCHMARKS[r_nm]["starter_rar_bar"]
            starter_bar = float(np.clip(starter_bar, ROLE_BENCHMARKS[r_nm]["starter_rar_bar"] * 0.6, 35.0))
            backup_bar = float(role_act["uncond_total_rar_mean"].quantile(0.35)) if len(role_act) >= 5 else ROLE_BENCHMARKS[r_nm]["backup_rar_bar"]

            ext_r = ext_active_yr[ext_active_yr[w_col] >= 0.30]
            ext_dom = ext_r[ext_r["known_nationality"] != "Overseas"]
            ext_ovs = ext_r[ext_r["known_nationality"] == "Overseas"]
            # B3 fringe replacement in RAR space (~0 by construction, slightly negative for sub-replacement fringe)
            b3_fringe_rar = float(ext_r["uncond_total_rar_mean"].quantile(0.25)) if len(ext_r) >= 4 else 0.0
            role_ext_stats[r_nm] = {
                "starter_bar_rar": round(starter_bar, 2),
                "backup_bar_rar": round(backup_bar, 2),
                "b3_fringe_rar": round(min(b3_fringe_rar, 1.5), 2),
                "ext_dom_p50_rar": round(float(ext_dom["uncond_total_rar_mean"].median()), 2) if not ext_dom.empty else -1.0,
                "ext_dom_p75_rar": round(float(ext_dom["uncond_total_rar_mean"].quantile(0.75)), 2) if not ext_dom.empty else 3.0,
                "ext_ovs_p50_rar": round(float(ext_ovs["uncond_total_rar_mean"].median()), 2) if not ext_ovs.empty else 0.0,
                "ext_ovs_p75_rar": round(float(ext_ovs["uncond_total_rar_mean"].quantile(0.75)), 2) if not ext_ovs.empty else 6.0,
                "ext_pool_n": int(len(ext_r)),
            }

        teams_yr = sorted(pre_yr["franchise_id"].unique().tolist())
        for tm in teams_yr:
            sq = pre_yr[pre_yr["franchise_id"] == tm].copy()
            p_info = purse_lookup.get((yr, tm), {})
            open_purse = float(p_info.get("opening_auction_purse_lakh", np.nan))
            open_purse_24 = float(p_info.get("opening_auction_purse_2024_lakh", np.nan))
            rem_slots = int(p_info.get("remaining_squad_slots_pre_auction", max(25 - len(sq), 0)))
            ovs_occ = int(sq["is_overseas"].astype("boolean").fillna(False).sum())
            ovs_rem = int(p_info.get("remaining_overseas_slots_pre_auction", max(8 - ovs_occ, 0)))

            # --- Phase 2A: Role Composition & Phase 3 Replacement / Gap per role ---
            team_role_gaps: dict[str, float] = {}
            for r_nm in FUNCTIONAL_ROLES:
                w_col = f"role_w_{r_nm}"
                spec = ROLE_BENCHMARKS[r_nm]
                ext_s = role_ext_stats[r_nm]

                w_vec = sq[w_col].to_numpy(dtype=float)
                p_app = sq["prob_appear_mean"].to_numpy(dtype=float)
                rar_vec = sq["uncond_total_rar_mean"].to_numpy(dtype=float)

                nom_prim = int(np.sum(w_vec >= 0.45))
                soft_cnt = float(np.sum(w_vec))
                # Retained/traded incumbents receive minimum 0.30 effective squad availability weight even in bench roles
                avail_wt = float(np.sum(w_vec * np.maximum(p_app, 0.30)))
                exp_role_rar = float(np.sum(w_vec * rar_vec))

                # Rank incumbents in this role by role-relevance-adjusted RAR
                role_cands = sq[w_vec >= 0.25].copy()
                if not role_cands.empty:
                    role_cands["eff_role_rar"] = role_cands["uncond_total_rar_mean"] * np.minimum(1.0, role_cands[w_col] + 0.25)
                    role_cands = role_cands.sort_values("eff_role_rar", ascending=False)
                    top1_rar = float(role_cands.iloc[0]["uncond_total_rar_mean"])
                    top2_rar = float(role_cands.iloc[1]["uncond_total_rar_mean"]) if len(role_cands) >= 2 else ext_s["b3_fringe_rar"]
                    top_names = ", ".join(role_cands["player_name"].head(3).astype(str).tolist())
                    mean_r_rar = float(role_cands["uncond_total_rar_mean"].mean())
                    ovs_sh = float(role_cands["is_overseas"].astype("boolean").fillna(False).mean())
                    exp_m = float(role_cands["ipl_xi_matches"].mean())
                    ages = role_cands["approx_age_at_season"].dropna()
                    mean_age = round(float(ages.mean()), 1) if not ages.empty else np.nan
                    age_cov = round(100.0 * len(ages) / len(role_cands), 1)
                else:
                    top1_rar = ext_s["b3_fringe_rar"]
                    top2_rar = ext_s["b3_fringe_rar"]
                    top_names = "none_in_pre_auction_squad"
                    mean_r_rar = ext_s["b3_fringe_rar"]
                    ovs_sh = 0.0
                    exp_m = 0.0
                    ages = pd.Series(dtype=float)
                    mean_age = np.nan
                    age_cov = 0.0

                redundancy = soft_cnt / max(spec["target_units"], 0.5)
                dropoff = max(top1_rar - top2_rar, 0.0) if not role_cands.empty else 0.0

                role_comp_rows.append(
                    {
                        "franchise_id": tm,
                        "playing_season": yr,
                        "role_name": r_nm,
                        "nominal_primary_count": nom_prim,
                        "soft_role_headcount": round(soft_cnt, 3),
                        "availability_weighted_units": round(avail_wt, 3),
                        "target_functional_units": spec["target_units"],
                        "expected_role_rar": round(exp_role_rar, 2),
                        "mean_member_rar": round(mean_r_rar, 2),
                        "top1_incumbent_rar": round(top1_rar, 2),
                        "top2_incumbent_rar": round(top2_rar, 2),
                        "top_incumbent_names": top_names,
                        "redundancy_ratio": round(redundancy, 3),
                        "backup_dropoff_rar": round(dropoff, 2),
                        "overseas_share": round(ovs_sh, 3),
                        "mean_ipl_xi_experience": round(exp_m, 1),
                        "mean_approx_age": mean_age,
                        "age_coverage_pct": age_cov,
                        "bowling_style_note": "pace_spin_unavailable_in_source",
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )

                # --- Phase 2C: Squad Weakness Identification (Joint Count + Quality Gap) ---
                count_gap = max(0.0, spec["target_units"] - avail_wt)
                qual_gap_1 = max(0.0, ext_s["starter_bar_rar"] - top1_rar)
                qual_gap_2 = max(0.0, ext_s["backup_bar_rar"] - top2_rar)
                # Composite shortage score (scaled cleanly: ~0 when covered with starter+backup quality; >1.0 acute shortage)
                norm_cnt_gap = count_gap / max(spec["target_units"], 1.0)
                norm_q_gap = (qual_gap_1 + 0.5 * qual_gap_2) / 25.0
                shortage_score = round(spec["weight"] * (0.60 * norm_cnt_gap + 0.40 * norm_q_gap), 4)
                if shortage_score >= 0.65:
                    gap_sev = "critical_shortage"
                elif shortage_score >= 0.30:
                    gap_sev = "moderate_gap"
                else:
                    gap_sev = "adequate_or_surplus"

                team_role_gaps[r_nm] = shortage_score
                gap_rows.append(
                    {
                        "franchise_id": tm,
                        "playing_season": yr,
                        "role_name": r_nm,
                        "target_units": spec["target_units"],
                        "availability_weighted_units": round(avail_wt, 3),
                        "structural_count_gap": round(count_gap, 3),
                        "top1_incumbent_rar": round(top1_rar, 2),
                        "league_starter_bar_rar": ext_s["starter_bar_rar"],
                        "quality_deficit_rar": round(qual_gap_1 + 0.5 * qual_gap_2, 2),
                        "composite_shortage_score": shortage_score,
                        "gap_severity": gap_sev,
                        "top_incumbent_names": top_names,
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )

                # --- Phase 3: Franchise-Specific Replacement Intelligence ---
                # Internal marginal bar: when the squad has surplus >= target XI slots, adding another player
                # must displace the K-th incumbent starter (high internal bar); when below XI slots, internal bar drops toward B3 fringe.
                k_slot = max(int(round(spec["xi_slots"])), 1)
                if len(role_cands) >= k_slot:
                    internal_bar = float(role_cands.iloc[k_slot - 1]["uncond_total_rar_mean"])
                elif not role_cands.empty:
                    internal_bar = float(min(ext_s["b3_fringe_rar"], role_cands["uncond_total_rar_mean"].min() - 2.0))
                else:
                    internal_bar = ext_s["b3_fringe_rar"] - 3.0

                # Feasible external pool respects overseas slot room & remaining purse
                can_sign_ovs = ovs_rem > 0 and (pd.isna(open_purse) or open_purse >= 150.0)
                feas_ext_rar = (
                    max(ext_s["ext_dom_p75_rar"], ext_s["ext_ovs_p75_rar"])
                    if can_sign_ovs
                    else ext_s["ext_dom_p75_rar"]
                )
                # Effective franchise replacement level: below B3 baseline if deficient, above if stacked
                fr_eff_repl = 0.55 * internal_bar + 0.45 * ext_s["b3_fringe_rar"]
                repl_rows.append(
                    {
                        "franchise_id": tm,
                        "playing_season": yr,
                        "role_name": r_nm,
                        "internal_incumbent_bar_rar": round(internal_bar, 2),
                        "b3_league_role_repl_rar": ext_s["b3_fringe_rar"],
                        "franchise_effective_replacement_rar": round(fr_eff_repl, 2),
                        "external_domestic_p50_rar": ext_s["ext_dom_p50_rar"],
                        "external_overseas_p50_rar": ext_s["ext_ovs_p50_rar"],
                        "feasible_external_p75_rar": round(feas_ext_rar, 2),
                        "external_candidate_count": ext_s["ext_pool_n"],
                        "overseas_signing_feasible": bool(can_sign_ovs),
                        "squad_deficiency_rar": round(max(0.0, ext_s["starter_bar_rar"] - internal_bar), 2),
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )

            # --- Phase 2B: Constrained Best Pre-Auction XI & Squad Balance Summary ---
            # Rank incumbents by cond_total_rar_mean subject to max 4 overseas to estimate pre-auction XI strength
            sq_sort = sq.sort_values("uncond_total_rar_mean", ascending=False).copy()
            xi_sel: list[pd.Series] = []
            xi_ovs = 0
            for _, row_s in sq_sort.iterrows():
                if len(xi_sel) >= 11:
                    break
                if bool(row_s["is_overseas"]) and xi_ovs >= 4:
                    continue
                xi_sel.append(row_s)
                if bool(row_s["is_overseas"]):
                    xi_ovs += 1
            xi_df_t = pd.DataFrame(xi_sel) if xi_sel else pd.DataFrame()
            xi_rar = float(xi_df_t["uncond_total_rar_mean"].sum()) if not xi_df_t.empty else 0.0

            # Bowling overs coverage expected from retained squad (overs per match * availability * phase share)
            bowl_w_sum = (
                sq["role_w_powerplay_bowling"]
                + sq["role_w_middle_overs_bowling"]
                + sq["role_w_death_bowling"]
            )
            eff_ovs_match = (sq["cond_overs_bowled_mean"] / 14.0) * np.maximum(sq["prob_appear_mean"], 0.30)
            pp_sh = np.where(bowl_w_sum > 0, sq["role_w_powerplay_bowling"] / np.maximum(bowl_w_sum, 1e-6), 0.0)
            mid_sh = np.where(bowl_w_sum > 0, sq["role_w_middle_overs_bowling"] / np.maximum(bowl_w_sum, 1e-6), 0.0)
            dth_sh = np.where(bowl_w_sum > 0, sq["role_w_death_bowling"] / np.maximum(bowl_w_sum, 1e-6), 0.0)
            pp_ov_match = float(np.sum(eff_ovs_match * pp_sh))
            mid_ov_match = float(np.sum(eff_ovs_match * mid_sh))
            dth_ov_match = float(np.sum(eff_ovs_match * dth_sh))

            # Top 3 largest critical/moderate gaps for concise human-readable squad summary
            top_gaps = sorted(
                [(k, v) for k, v in team_role_gaps.items() if k != "lower_order"],
                key=lambda kv: kv[1],
                reverse=True,
            )[:3]
            top_gap_str = ", ".join(f"{k}({v:.2f})" for k, v in top_gaps)

            ages_all = sq["approx_age_at_season"].dropna()
            strength_rows.append(
                {
                    "franchise_id": tm,
                    "playing_season": yr,
                    "pre_auction_squad_size": int(len(sq)),
                    "overseas_slots_occupied": ovs_occ,
                    "overseas_slots_remaining": ovs_rem,
                    "remaining_squad_slots": rem_slots,
                    "opening_auction_purse_lakh": open_purse,
                    "opening_auction_purse_2024_lakh": open_purse_24,
                    "expected_bat_depth_units": round(
                        float(np.sum(sq[["role_w_opener", "role_w_top_order", "role_w_middle_order", "role_w_finisher"]].to_numpy().sum(axis=1) * np.maximum(sq["prob_appear_mean"], 0.30))),
                        2,
                    ),
                    "expected_viable_bowlers": round(float(np.sum((sq["cond_overs_bowled_mean"] >= 12.0).astype(float) * np.maximum(sq["prob_appear_mean"], 0.30))), 2),
                    "expected_pp_overs_coverage": round(pp_ov_match, 2),
                    "expected_mid_overs_coverage": round(mid_ov_match, 2),
                    "expected_death_overs_coverage": round(dth_ov_match, 2),
                    "wk_availability_weight": round(float(np.sum(sq["role_w_wicketkeeper"] * np.maximum(sq["prob_appear_mean"], 0.30))), 2),
                    "pace_spin_split_status": "unavailable_in_source",
                    "retained_core_uncond_rar": round(float(sq["uncond_total_rar_mean"].sum()), 2),
                    "retained_core_cond_rar": round(float(sq["cond_total_rar_mean"].sum()), 2),
                    "projected_pre_auction_xi_rar": round(xi_rar, 2),
                    "bench_depth_rar": round(float(sq["uncond_total_rar_mean"].sum() - xi_rar), 2),
                    "mean_xi_experience": round(float(sq["ipl_xi_matches"].mean()), 1),
                    "mean_approx_age": round(float(ages_all.mean()), 1) if not ages_all.empty else np.nan,
                    "top_3_shortages": top_gap_str,
                    "model_version": MODEL_VERSION_ENGINE_C,
                }
            )

    return {
        "player_pre_cutoff_profiles": profiles_df,
        "franchise_role_composition": pd.DataFrame(role_comp_rows),
        "franchise_squad_strength": pd.DataFrame(strength_rows),
        "franchise_squad_gaps": pd.DataFrame(gap_rows),
        "franchise_replacement_levels": pd.DataFrame(repl_rows),
    }
