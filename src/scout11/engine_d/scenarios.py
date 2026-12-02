"""Data contract loader and Common Random Numbers (CRN) scenario generator for Engine D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_a.features import extract_player_features
from scout11.engine_a.roles import classify_roles
from scout11.engine_b1.snapshots import get_ipl_pre_season_cutoffs
from scout11.engine_d.constraints import SeasonFranchiseRuleConfig


@dataclass
class FranchiseDecisionContext:
    """Strictly pre-cutoff optimization inputs + provenance audit metadata for one franchise x season."""

    rule_config: SeasonFranchiseRuleConfig
    cutoff_date: str
    players_df: pd.DataFrame  # Combined fixed incumbents + eligible auction pool (strictly non-overlapping)
    eval_outcomes_df: pd.DataFrame  # Strictly held-out post-hoc outcomes (NEVER read by optimizers)
    excluded_unresolved_identity_count: int
    excluded_missing_projection_count: int
    pool_mode: str
    cpi_inflation_factor_2024: float
    runs_per_win: float


@dataclass
class ScenarioPack:
    """Common Random Numbers (CRN) Monte Carlo scenario arrays aligned to players_df row order."""

    n_scenarios: int
    seed: int
    avail_draws: np.ndarray  # shape (N, S) in [0, 1] effective season match-availability weight
    cond_bat_draws: np.ndarray  # shape (N, S) conditional batting RAR
    cond_bowl_draws: np.ndarray  # shape (N, S) conditional bowling RAR
    cond_total_draws: np.ndarray  # shape (N, S) total conditional RAR = bat + bowl
    overs_draws: np.ndarray  # shape (N, S) conditional bowling workload (overs across season)


def _season_cutoff_map(seasons: list[int], db_path: Path) -> dict[int, str]:
    s_strs = [str(int(y)) for y in sorted(seasons)]
    raw_c = dict(get_ipl_pre_season_cutoffs(seasons=s_strs, db_path=db_path))
    out: dict[int, str] = {}
    for k, v in raw_c.items():
        if v:
            out[int(k)] = str(v)
    return out


def preload_season_warehouse_bundle(
    seasons: list[int],
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Load all season-indexed B2/B3/B3.1/Engine C/Engine A tables once to eliminate redundant DuckDB scans."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    target_seasons = sorted(set(int(y) for y in seasons))
    yr_ints_csv = ",".join(str(y) for y in target_seasons)
    yr_strs_csv = ",".join(f"'{y}'" for y in target_seasons)

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}

        sq_pre = con.execute(
            f"""
            SELECT * FROM franchise_squad_members
            WHERE snapshot_type = 'pre_auction' AND playing_season IN ({yr_ints_csv})
            """
        ).df()
        sq_post = con.execute(
            f"""
            SELECT * FROM franchise_squad_members
            WHERE snapshot_type = 'post_auction' AND playing_season IN ({yr_ints_csv})
            """
        ).df()
        proj_df = con.execute(
            f"""
            SELECT player_id, player_name, CAST(target_season AS INT) AS playing_season, cutoff_date,
                   eligibility_cohort, pre_cutoff_discipline, pre_cutoff_bat_role, pre_cutoff_bowl_role,
                   prob_appear_mean, prob_appear_p10, prob_appear_p90,
                   cond_xi_mean, cond_xi_p10, cond_xi_p90,
                   cond_balls_mean, cond_overs_mean, cond_overs_p10, cond_overs_p90
            FROM player_season_projections
            WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()
        ff_df = con.execute(
            f"""
            SELECT player_id, CAST(target_season AS INT) AS playing_season,
                   ipl_xi_matches, sma_xi_24m, t20i_xi_24m,
                   ipl_pp_bowl_share, ipl_mid_bowl_share, ipl_death_bowl_share,
                   sma_pp_bowl_share, sma_mid_bowl_share, sma_death_bowl_share,
                   t20i_pp_bowl_share, t20i_mid_bowl_share, t20i_death_bowl_share
            FROM player_season_forecast_features
            WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()
        val_df = con.execute(
            f"""
            SELECT player_id, player_name, CAST(target_season AS INT) AS playing_season,
                   cond_xi_matches_mean, cond_xi_matches_sd,
                   cond_bat_rar_mean, cond_bat_rar_sd,
                   cond_bowl_rar_mean, cond_bowl_rar_sd,
                   cond_total_rar_mean, cond_total_rar_sd,
                   cond_total_rar_p10, cond_total_rar_p90,
                   runs_per_win, contribution_reliability,
                   actual_xi_matches, actual_total_rar
            FROM player_intrinsic_valuations
            WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()
        auc_all = con.execute(
            f"""
            SELECT player_id, oe_player_id, iplt20_player_id, player_name,
                   auction_year, canonical_team, record_category, acquisition_type,
                   auction_role, nationality, capped_status, base_price_lakh,
                   nominal_price_lakh, cpi, inflation_factor_2024, real_price_2024_lakh,
                   ambiguous_identity_flag, identity_link_tier
            FROM auction_price_training_data
            WHERE auction_year IN ({yr_ints_csv}) OR auction_year < {min(target_seasons)}
            """
        ).df()
        preds_df = (
            con.execute(
                f"""
                SELECT player_id, CAST(target_season AS INT) AS playing_season, model_name,
                       predicted_price_2024_lakh, pred_price_ci_lower_80, pred_price_ci_upper_80
                FROM auction_price_predictions
                WHERE model_name IN ('model_price_regime_baseprice_gbr', 'model_price_gbr')
                  AND CAST(target_season AS INT) IN ({yr_ints_csv})
                """
            ).df()
            if "auction_price_predictions" in db_tables
            else pd.DataFrame()
        )
        reg_df = con.execute(
            f"""
            SELECT auction_year, cpi_inflation_factor_2024
            FROM auction_financial_regimes
            WHERE auction_year IN ({yr_ints_csv})
            """
        ).df()
        mon_df = (
            con.execute(
                f"""
                SELECT player_id, CAST(target_season AS INT) AS playing_season,
                       lpw_2024_model_a, lpw_2024_model_d
                FROM monetary_regime_valuations
                WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
                """
            ).df()
            if "monetary_regime_valuations" in db_tables
            else pd.DataFrame()
        )
        ec_mv = (
            con.execute(
                f"""
                SELECT franchise_id, playing_season, player_id,
                       marginal_rar_mean, best_role_for_franchise, role_gap_score,
                       expected_xi_opportunity_for_franchise, franchise_value_2024_lakh_model_d
                FROM franchise_player_marginal_value
                WHERE playing_season IN ({yr_ints_csv})
                """
            ).df()
            if "franchise_player_marginal_value" in db_tables
            else pd.DataFrame()
        )
    finally:
        con.close()

    # Pre-cutoff Engine A softmax batting probabilities per season
    cutoffs = _season_cutoff_map(target_seasons, target_db)
    ea_frames: list[pd.DataFrame] = []
    for yr in target_seasons:
        c_dt = cutoffs.get(yr)
        if not c_dt:
            continue
        feats = extract_player_features(competition="ipl", cutoff_date=c_dt, db_path=target_db)
        roles_t = classify_roles(feats, competition="ipl")
        if roles_t.empty:
            continue
        sub_r = roles_t[
            [
                "player_id",
                "prob_opener",
                "prob_top_order",
                "prob_middle_order",
                "prob_finisher",
                "prob_lower_order",
            ]
        ].copy()
        sub_r["playing_season"] = yr
        ea_frames.append(sub_r)
    ea_df = pd.concat(ea_frames, ignore_index=True) if ea_frames else pd.DataFrame()

    return {
        "target_db": str(target_db),
        "cutoffs": cutoffs,
        "sq_pre": sq_pre,
        "sq_post": sq_post,
        "proj_df": proj_df,
        "ff_df": ff_df,
        "val_df": val_df,
        "auc_all": auc_all,
        "preds_df": preds_df,
        "reg_df": reg_df,
        "mon_df": mon_df,
        "ec_mv": ec_mv,
        "ea_df": ea_df,
    }


def _resolve_role_weights(row: Any, ea_row: dict[str, float] | None, a_role_str: str) -> dict[str, float]:
    """Compute strictly pre-cutoff soft batting weights & phase bowling shares."""
    ar_l = str(a_role_str or "").lower()
    if ea_row and pd.notna(ea_row.get("prob_opener")):
        vo = float(ea_row["prob_opener"])
        vt = float(ea_row["prob_top_order"])
        vm = float(ea_row["prob_middle_order"])
        vf = float(ea_row["prob_finisher"])
        vl = float(ea_row["prob_lower_order"])
    else:
        br = str(getattr(row, "pre_cutoff_bat_role", "") or "")
        priors = {
            "opener": (0.70, 0.20, 0.08, 0.02, 0.00),
            "top_order": (0.20, 0.60, 0.16, 0.04, 0.00),
            "middle_order": (0.04, 0.16, 0.60, 0.18, 0.02),
            "finisher": (0.01, 0.04, 0.22, 0.63, 0.10),
            "lower_order": (0.00, 0.01, 0.04, 0.20, 0.75),
        }
        if br in priors:
            vo, vt, vm, vf, vl = priors[br]
        elif "bowler" in ar_l:
            vo, vt, vm, vf, vl = (0.00, 0.02, 0.06, 0.22, 0.70)
        elif "all-rounder" in ar_l or "allrounder" in ar_l:
            vo, vt, vm, vf, vl = (0.05, 0.15, 0.35, 0.35, 0.10)
        elif "wicket" in ar_l:
            vo, vt, vm, vf, vl = (0.28, 0.28, 0.28, 0.16, 0.00)
        else:
            vo, vt, vm, vf, vl = (0.20, 0.30, 0.32, 0.15, 0.03)

    disc_s = str(getattr(row, "pre_cutoff_discipline", "") or "unknown")
    ex_ovs = float(getattr(row, "cond_overs_mean", 0.0) or 0.0)
    is_bowl = (
        disc_s in ("bowler", "bowling_all_rounder", "all_rounder", "batting_all_rounder")
        or ex_ovs >= 6.0
        or ("bowler" in ar_l or "all-rounder" in ar_l)
    )
    bowl_int = float(np.clip(ex_ovs / 24.0, 0.0, 1.0)) if is_bowl else 0.0
    if is_bowl and bowl_int < 0.15 and ("bowler" in ar_l or disc_s in ("bowler", "bowling_all_rounder")):
        bowl_int = 0.60

    spp = next(
        (float(getattr(row, c)) for c in ("ipl_pp_bowl_share", "sma_pp_bowl_share", "t20i_pp_bowl_share") if pd.notna(getattr(row, c, np.nan))),
        0.30,
    )
    smid = next(
        (float(getattr(row, c)) for c in ("ipl_mid_bowl_share", "sma_mid_bowl_share", "t20i_mid_bowl_share") if pd.notna(getattr(row, c, np.nan))),
        0.45,
    )
    sdth = next(
        (float(getattr(row, c)) for c in ("ipl_death_bowl_share", "sma_death_bowl_share", "t20i_death_bowl_share") if pd.notna(getattr(row, c, np.nan))),
        0.25,
    )
    s_tot = max(spp + smid + sdth, 1e-6)
    return {
        "role_w_opener": round(vo, 4),
        "role_w_top_order": round(vt, 4),
        "role_w_middle_order": round(vm, 4),
        "role_w_finisher": round(vf, 4),
        "role_w_lower_order": round(vl, 4),
        "role_w_pp": round(bowl_int * spp / s_tot, 4),
        "role_w_mid": round(bowl_int * smid / s_tot, 4),
        "role_w_death": round(bowl_int * sdth / s_tot, 4),
    }


def build_franchise_decision_context(
    rule_cfg: SeasonFranchiseRuleConfig,
    bundle: dict[str, Any],
    allow_active_pool_when_unsold_missing: bool = True,
) -> FranchiseDecisionContext:
    """Assemble strict zero-leakage incumbents + auction candidates for one (franchise_id, season)."""
    yr = int(rule_cfg.playing_season)
    tm = str(rule_cfg.franchise_id)

    cpi_rows = bundle["reg_df"][bundle["reg_df"]["auction_year"] == yr]
    cpi_factor = float(cpi_rows.iloc[0]["cpi_inflation_factor_2024"]) if not cpi_rows.empty else 1.0
    cutoff_dt = str(bundle["cutoffs"].get(yr) or f"{yr}-02-01")

    # Pre-index projections, features, valuations, price predictions, Engine A roles strictly for season yr
    proj_yr = bundle["proj_df"][bundle["proj_df"]["playing_season"] == yr].drop_duplicates("player_id")
    ff_yr = bundle["ff_df"][bundle["ff_df"]["playing_season"] == yr].drop_duplicates("player_id")
    val_yr = bundle["val_df"][bundle["val_df"]["playing_season"] == yr].drop_duplicates("player_id")
    mon_yr = (
        bundle["mon_df"][bundle["mon_df"]["playing_season"] == yr].drop_duplicates("player_id")
        if not bundle["mon_df"].empty
        else pd.DataFrame()
    )
    ea_yr = (
        bundle["ea_df"][bundle["ea_df"]["playing_season"] == yr].drop_duplicates("player_id").set_index("player_id").to_dict(orient="index")
        if not bundle["ea_df"].empty
        else {}
    )
    ec_yr = (
        bundle["ec_mv"][(bundle["ec_mv"]["playing_season"] == yr) & (bundle["ec_mv"]["franchise_id"] == tm)]
        .drop_duplicates("player_id")
        .set_index("player_id")
        .to_dict(orient="index")
        if not bundle["ec_mv"].empty
        else {}
    )

    # Merge B2 + B3 strictly pre-cutoff profiles
    m_df = proj_yr.merge(
        ff_yr.drop(columns=["playing_season"], errors="ignore"),
        on="player_id",
        how="left",
    ).merge(
        val_yr.drop(columns=["player_name", "playing_season"], errors="ignore"),
        on="player_id",
        how="inner",
    )
    if not mon_yr.empty:
        m_df = m_df.merge(mon_yr.drop(columns=["playing_season"], errors="ignore"), on="player_id", how="left")
    prof_by_pid = {str(r.player_id): r for r in m_df.itertuples()}

    rpw = float(m_df["runs_per_win"].dropna().median()) if not m_df.empty and m_df["runs_per_win"].notna().any() else 83.0

    # Price predictions lookup strictly for season yr (zero target price leakage)
    preds_yr = bundle["preds_df"][bundle["preds_df"]["playing_season"] == yr] if not bundle["preds_df"].empty else pd.DataFrame()
    p_reg_map: dict[str, tuple[float, float, float, str]] = {}
    if not preds_yr.empty:
        for mdl_name in ("model_price_gbr", "model_price_regime_baseprice_gbr"):
            sub_p = preds_yr[preds_yr["model_name"] == mdl_name]
            for r in sub_p.itertuples():
                pid_s = str(r.player_id)
                if pd.notna(r.predicted_price_2024_lakh):
                    p24 = float(r.predicted_price_2024_lakh)
                    plo = float(r.pred_price_ci_lower_80) if pd.notna(r.pred_price_ci_lower_80) else p24 * 0.70
                    phi = float(r.pred_price_ci_upper_80) if pd.notna(r.pred_price_ci_upper_80) else p24 * 1.45
                    p_reg_map[pid_s] = (p24, plo, phi, mdl_name)

    # Pre-auction historical <= yr nationality & WK tags (3x weight on SOLD/RETAINED to prevent UNSOLD collision)
    auc_le_yr = bundle["auc_all"][bundle["auc_all"]["auction_year"] <= yr]
    hist_by_pid: dict[str, list[tuple[int, str, str, str]]] = {}
    for r in auc_le_yr[auc_le_yr["player_id"].notna()].itertuples():
        hist_by_pid.setdefault(str(r.player_id), []).append(
            (int(r.auction_year), str(r.auction_role or "Unknown"), str(r.nationality or "Unknown"), str(r.record_category or ""))
        )

    def _hist_meta(pid_s: str, fallback_wk: bool = False, fallback_ovs: bool = False, fallback_role: str = "Unknown") -> tuple[bool, bool, str]:
        entries = hist_by_pid.get(pid_s, [])
        wk = fallback_wk or any("wicket" in e[1].lower() for e in entries)
        nat_s = {"Indian": 0.0, "Overseas": 0.0}
        roles_v = [e[1] for e in entries if e[1] != "Unknown"]
        for _y, _rl, nt, rc in entries:
            if nt in nat_s:
                wt = 3.0 if rc in ("SOLD", "RETAINED_EXPLICIT", "TRADED") else 1.0
                nat_s[nt] += wt
        if nat_s["Overseas"] > 0 or nat_s["Indian"] > 0:
            is_ovs = nat_s["Overseas"] >= nat_s["Indian"]
        else:
            is_ovs = fallback_ovs
        arole = roles_v[-1] if roles_v else fallback_role
        return wk, is_ovs, arole

    # 1. Fixed Incumbents for (tm, yr) + global retained exclusion set across all franchises
    sq_pre_yr = bundle["sq_pre"][bundle["sq_pre"]["playing_season"] == yr].copy()
    retained_pids_all = set(sq_pre_yr["player_id"].dropna().astype(str))

    rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []

    tm_inc = sq_pre_yr[sq_pre_yr["franchise_id"] == tm].copy()
    seen_inc_keys: set[str] = set()
    for r in tm_inc.itertuples():
        pid = str(r.player_id) if pd.notna(r.player_id) else None
        pkey = f"pid:{pid}" if pid else f"inc:{str(r.iplt20_player_id or r.player_name).strip()}"
        if pkey in seen_inc_keys:
            continue
        seen_inc_keys.add(pkey)

        prof_r = prof_by_pid.get(pid) if pid else None
        arole = str(getattr(r, "auction_role", "Unknown") or "Unknown")
        raw_ovs = getattr(r, "is_overseas", False)
        is_ovs = bool(pd.notna(raw_ovs) and bool(raw_ovs))
        is_wk = "wicket" in arole.lower()
        if pid:
            h_wk, h_ovs, h_ar = _hist_meta(pid, fallback_wk=is_wk, fallback_ovs=is_ovs, fallback_role=arole)
            is_wk = h_wk
            if str(getattr(r, "nationality", "Unknown")) not in ("Indian", "Overseas"):
                is_ovs = h_ovs
            if arole == "Unknown":
                arole = h_ar

        if prof_r is not None:
            rw = _resolve_role_weights(prof_r, ea_yr.get(pid), arole)
            p_app = float(prof_r.prob_appear_mean)
            p_app_lo = float(prof_r.prob_appear_p10) if pd.notna(prof_r.prob_appear_p10) else max(0.05, p_app * 0.70)
            p_app_hi = float(prof_r.prob_appear_p90) if pd.notna(prof_r.prob_appear_p90) else min(0.99, p_app * 1.15)
            c_bat_m = float(prof_r.cond_bat_rar_mean)
            c_bat_sd = max(float(prof_r.cond_bat_rar_sd), 3.0)
            c_bowl_m = float(prof_r.cond_bowl_rar_mean)
            c_bowl_sd = max(float(prof_r.cond_bowl_rar_sd), 3.0)
            c_tot_m = float(prof_r.cond_total_rar_mean)
            c_tot_sd = max(float(prof_r.cond_total_rar_sd), 4.0)
            c_ovs_m = float(prof_r.cond_overs_mean) if pd.notna(prof_r.cond_overs_mean) else 0.0
            c_xi_m = float(prof_r.cond_xi_mean) if pd.notna(prof_r.cond_xi_mean) else 8.0
            proj_status = "complete_b2_b3"
            act_xi = float(prof_r.actual_xi_matches) if pd.notna(prof_r.actual_xi_matches) else np.nan
            act_rar = float(prof_r.actual_total_rar) if pd.notna(prof_r.actual_total_rar) else np.nan
        else:
            # Fixed incumbent without B2 row: explicitly flagged as retained conservative prior (never erased)
            rw = _resolve_role_weights(None, None, arole)
            p_app, p_app_lo, p_app_hi = 0.25, 0.08, 0.55
            c_bat_m, c_bat_sd = (-1.0 if "bowler" in arole.lower() else 0.0), 6.0
            c_bowl_m, c_bowl_sd = (-1.0 if "bowler" in arole.lower() or "all-rounder" in arole.lower() else 0.0), 6.0
            c_tot_m, c_tot_sd = -2.0, 8.0
            c_ovs_m = 20.0 if ("bowler" in arole.lower() or "all-rounder" in arole.lower()) else 0.0
            c_xi_m = 5.0
            proj_status = "incumbent_cold_start_prior"
            act_xi, act_rar = np.nan, np.nan

        rows.append(
            {
                "player_key": pkey,
                "player_id": pid,
                "player_name": str(r.player_name),
                "is_fixed_incumbent": True,
                "is_eligible_candidate": True,
                "acquisition_source": str(getattr(r, "acquisition_method", "RETAINED")),
                "projection_status": proj_status,
                "is_overseas": bool(is_ovs),
                "is_wicketkeeper": bool(is_wk),
                "auction_role": arole,
                "decision_cost_nominal_lakh": 0.0,
                "cost_p80_nominal_lakh": 0.0,
                "base_price_nominal_lakh": 0.0,
                "cost_source": "incumbent_already_accounted_in_opening_purse",
                "prob_appear_mean": p_app,
                "prob_appear_p10": p_app_lo,
                "prob_appear_p90": p_app_hi,
                "cond_xi_mean": c_xi_m,
                "cond_overs_mean": c_ovs_m,
                "cond_bat_rar_mean": c_bat_m,
                "cond_bat_rar_sd": c_bat_sd,
                "cond_bowl_rar_mean": c_bowl_m,
                "cond_bowl_rar_sd": c_bowl_sd,
                "cond_total_rar_mean": c_tot_m,
                "cond_total_rar_sd": c_tot_sd,
                "uncond_rar_mean": p_app * c_tot_m,
                "ec_marginal_rar": np.nan,
                "ec_best_role": "incumbent",
                "ec_role_gap_score": 0.0,
                "eligibility_cohort": str(getattr(prof_r, "eligibility_cohort", "retained_incumbent")) if prof_r else "retained_incumbent",
                **rw,
            }
        )
        raw_pxi = getattr(r, "played_xi_in_season", False)
        outcome_rows.append(
            {
                "player_key": pkey,
                "player_id": pid,
                "player_name": str(r.player_name),
                "is_fixed_incumbent": True,
                "actual_buyer_team": tm,
                "actual_nominal_price_lakh": float(r.contract_price_lakh) if pd.notna(r.contract_price_lakh) else np.nan,
                "actual_xi_matches": act_xi,
                "actual_total_rar": act_rar,
                "actual_played_in_xi": bool(pd.notna(raw_pxi) and bool(raw_pxi)),
            }
        )

    # 2. Historical Pre-Auction Candidate Pool
    auc_yr = bundle["auc_all"][
        (bundle["auc_all"]["auction_year"] == yr)
        & bundle["auc_all"]["record_category"].isin(["SOLD", "UNSOLD"])
    ].copy()
    has_unsold_list = bool((auc_yr["record_category"] == "UNSOLD").any())

    excluded_unresolved = 0
    excluded_missing_proj = 0
    cand_map: dict[str, dict[str, Any]] = {}
    cand_outcomes: dict[str, dict[str, Any]] = {}

    # A) Official/recovered auction entrants strictly filtered for unresolved identities & missing projections
    for r in auc_yr.itertuples():
        pid_raw = getattr(r, "player_id", None)
        ambig = bool(getattr(r, "ambiguous_identity_flag", False)) if pd.notna(getattr(r, "ambiguous_identity_flag", np.nan)) else False
        if pid_raw is None or pd.isna(pid_raw) or ambig:
            excluded_unresolved += 1
            continue
        pid = str(pid_raw)
        if pid in retained_pids_all:
            continue  # Cannot sign a player retained/traded by any franchise pre-auction
        prof_r = prof_by_pid.get(pid)
        if prof_r is None:
            excluded_missing_proj += 1
            continue
        if pid in cand_map:
            continue

        arole = str(getattr(r, "auction_role", "Unknown") or "Unknown")
        is_ovs = str(getattr(r, "nationality", "")).lower() == "overseas"
        h_wk, h_ovs, h_ar = _hist_meta(pid, fallback_wk=("wicket" in arole.lower()), fallback_ovs=is_ovs, fallback_role=arole)
        is_wk = h_wk
        is_ovs = h_ovs if (str(getattr(r, "record_category", "")) == "UNSOLD" or str(getattr(r, "nationality", "")) not in ("Indian", "Overseas")) else is_ovs
        if arole == "Unknown":
            arole = h_ar

        base_p = float(r.base_price_lakh) if pd.notna(r.base_price_lakh) else rule_cfg.min_base_price_lakh
        base_p = max(base_p, rule_cfg.min_base_price_lakh)
        if pid in p_reg_map:
            p24, _plo, phi, p_src = p_reg_map[pid]
            exp_cost = max(base_p, float(p24) / max(cpi_factor, 1e-6))
            p80_cost = max(exp_cost * 1.15, float(phi) / max(cpi_factor, 1e-6))
            cost_src = f"ex_ante_{p_src}"
        else:
            exp_cost = base_p
            p80_cost = max(base_p * 1.50, base_p + 20.0)
            cost_src = "official_base_price_fallback"

        rw = _resolve_role_weights(prof_r, ea_yr.get(pid), arole)
        p_app = float(prof_r.prob_appear_mean)
        p_app_lo = float(prof_r.prob_appear_p10) if pd.notna(prof_r.prob_appear_p10) else max(0.03, p_app * 0.65)
        p_app_hi = float(prof_r.prob_appear_p90) if pd.notna(prof_r.prob_appear_p90) else min(0.98, p_app * 1.20)
        c_bat_m = float(prof_r.cond_bat_rar_mean)
        c_bat_sd = max(float(prof_r.cond_bat_rar_sd), 3.0)
        c_bowl_m = float(prof_r.cond_bowl_rar_mean)
        c_bowl_sd = max(float(prof_r.cond_bowl_rar_sd), 3.0)
        c_tot_m = float(prof_r.cond_total_rar_mean)
        c_tot_sd = max(float(prof_r.cond_total_rar_sd), 4.0)
        ec_info = ec_yr.get(pid, {})

        pkey = f"pid:{pid}"
        cand_map[pid] = {
            "player_key": pkey,
            "player_id": pid,
            "player_name": str(prof_r.player_name or r.player_name),
            "is_fixed_incumbent": False,
            "is_eligible_candidate": True,
            "acquisition_source": "AUCTION_POOL_ENTRANT",
            "projection_status": "complete_b2_b3",
            "is_overseas": bool(is_ovs),
            "is_wicketkeeper": bool(is_wk),
            "auction_role": arole,
            "decision_cost_nominal_lakh": round(exp_cost, 2),
            "cost_p80_nominal_lakh": round(p80_cost, 2),
            "base_price_nominal_lakh": round(base_p, 2),
            "cost_source": cost_src,
            "prob_appear_mean": p_app,
            "prob_appear_p10": p_app_lo,
            "prob_appear_p90": p_app_hi,
            "cond_xi_mean": float(prof_r.cond_xi_mean) if pd.notna(prof_r.cond_xi_mean) else 6.0,
            "cond_overs_mean": float(prof_r.cond_overs_mean) if pd.notna(prof_r.cond_overs_mean) else 0.0,
            "cond_bat_rar_mean": c_bat_m,
            "cond_bat_rar_sd": c_bat_sd,
            "cond_bowl_rar_mean": c_bowl_m,
            "cond_bowl_rar_sd": c_bowl_sd,
            "cond_total_rar_mean": c_tot_m,
            "cond_total_rar_sd": c_tot_sd,
            "uncond_rar_mean": p_app * c_tot_m,
            "ec_marginal_rar": float(ec_info.get("marginal_rar_mean", np.nan)),
            "ec_best_role": str(ec_info.get("best_role_for_franchise", "unknown")),
            "ec_role_gap_score": float(ec_info.get("role_gap_score", 0.0)),
            "eligibility_cohort": str(prof_r.eligibility_cohort),
            **rw,
        }
        cand_outcomes[pid] = {
            "player_key": pkey,
            "player_id": pid,
            "player_name": str(prof_r.player_name or r.player_name),
            "is_fixed_incumbent": False,
            "actual_buyer_team": str(r.canonical_team) if str(r.record_category) == "SOLD" and pd.notna(r.canonical_team) else None,
            "actual_nominal_price_lakh": float(r.nominal_price_lakh) if str(r.record_category) == "SOLD" and pd.notna(r.nominal_price_lakh) else np.nan,
            "actual_xi_matches": float(prof_r.actual_xi_matches) if pd.notna(prof_r.actual_xi_matches) else np.nan,
            "actual_total_rar": float(prof_r.actual_total_rar) if pd.notna(prof_r.actual_total_rar) else np.nan,
            "actual_played_in_xi": bool(pd.notna(prof_r.actual_xi_matches) and float(prof_r.actual_xi_matches) > 0),
        }

    # B) If official UNSOLD archive is missing for season (2022 & 2023), augment with active non-retained B2 pool
    # strictly WITHOUT leaking who gets drafted (zero price circularity via OOS auction_price_predictions).
    pool_mode = "official_auction_entrants_with_unsold" if has_unsold_list else "active_ipl_augmented_pool_no_unsold_archive"
    if (not has_unsold_list) and allow_active_pool_when_unsold_missing:
        aug_cands = m_df[
            (~m_df["player_id"].astype(str).isin(retained_pids_all))
            & (~m_df["player_id"].astype(str).isin(set(cand_map.keys())))
            & (
                (m_df["eligibility_cohort"] == "active_ipl_pool")
                | (pd.to_numeric(m_df["prob_appear_mean"], errors="coerce").fillna(0.0) >= 0.08)
            )
        ]
        for prof_r in aug_cands.itertuples():
            pid = str(prof_r.player_id)
            h_wk, h_ovs, h_ar = _hist_meta(pid, fallback_wk=False, fallback_ovs=False, fallback_role="Unknown")
            base_p = rule_cfg.min_base_price_lakh
            if pid in p_reg_map:
                p24, _plo, phi, p_src = p_reg_map[pid]
                exp_cost = max(base_p, float(p24) / max(cpi_factor, 1e-6))
                p80_cost = max(exp_cost * 1.15, float(phi) / max(cpi_factor, 1e-6))
                cost_src = f"ex_ante_{p_src}"
            else:
                exp_cost = max(base_p, 40.0 if prof_r.eligibility_cohort == "active_ipl_pool" else base_p)
                p80_cost = exp_cost * 1.40
                cost_src = "regime_active_floor"

            rw = _resolve_role_weights(prof_r, ea_yr.get(pid), h_ar)
            p_app = float(prof_r.prob_appear_mean)
            p_app_lo = float(prof_r.prob_appear_p10) if pd.notna(prof_r.prob_appear_p10) else max(0.03, p_app * 0.65)
            p_app_hi = float(prof_r.prob_appear_p90) if pd.notna(prof_r.prob_appear_p90) else min(0.98, p_app * 1.20)
            c_bat_m = float(prof_r.cond_bat_rar_mean)
            c_bat_sd = max(float(prof_r.cond_bat_rar_sd), 3.0)
            c_bowl_m = float(prof_r.cond_bowl_rar_mean)
            c_bowl_sd = max(float(prof_r.cond_bowl_rar_sd), 3.0)
            c_tot_m = float(prof_r.cond_total_rar_mean)
            c_tot_sd = max(float(prof_r.cond_total_rar_sd), 4.0)
            ec_info = ec_yr.get(pid, {})
            pkey = f"pid:{pid}"
            cand_map[pid] = {
                "player_key": pkey,
                "player_id": pid,
                "player_name": str(prof_r.player_name),
                "is_fixed_incumbent": False,
                "is_eligible_candidate": True,
                "acquisition_source": "ACTIVE_POOL_AUGMENTED",
                "projection_status": "complete_b2_b3",
                "is_overseas": bool(h_ovs),
                "is_wicketkeeper": bool(h_wk),
                "auction_role": h_ar,
                "decision_cost_nominal_lakh": round(exp_cost, 2),
                "cost_p80_nominal_lakh": round(p80_cost, 2),
                "base_price_nominal_lakh": round(base_p, 2),
                "cost_source": cost_src,
                "prob_appear_mean": p_app,
                "prob_appear_p10": p_app_lo,
                "prob_appear_p90": p_app_hi,
                "cond_xi_mean": float(prof_r.cond_xi_mean) if pd.notna(prof_r.cond_xi_mean) else 6.0,
                "cond_overs_mean": float(prof_r.cond_overs_mean) if pd.notna(prof_r.cond_overs_mean) else 0.0,
                "cond_bat_rar_mean": c_bat_m,
                "cond_bat_rar_sd": c_bat_sd,
                "cond_bowl_rar_mean": c_bowl_m,
                "cond_bowl_rar_sd": c_bowl_sd,
                "cond_total_rar_mean": c_tot_m,
                "cond_total_rar_sd": c_tot_sd,
                "uncond_rar_mean": p_app * c_tot_m,
                "ec_marginal_rar": float(ec_info.get("marginal_rar_mean", np.nan)),
                "ec_best_role": str(ec_info.get("best_role_for_franchise", "unknown")),
                "ec_role_gap_score": float(ec_info.get("role_gap_score", 0.0)),
                "eligibility_cohort": str(prof_r.eligibility_cohort),
                **rw,
            }
            cand_outcomes[pid] = {
                "player_key": pkey,
                "player_id": pid,
                "player_name": str(prof_r.player_name),
                "is_fixed_incumbent": False,
                "actual_buyer_team": None,
                "actual_nominal_price_lakh": np.nan,
                "actual_xi_matches": float(prof_r.actual_xi_matches) if pd.notna(prof_r.actual_xi_matches) else np.nan,
                "actual_total_rar": float(prof_r.actual_total_rar) if pd.notna(prof_r.actual_total_rar) else np.nan,
                "actual_played_in_xi": bool(pd.notna(prof_r.actual_xi_matches) and float(prof_r.actual_xi_matches) > 0),
            }

    all_rows = rows + list(cand_map.values())
    all_outcomes = outcome_rows + list(cand_outcomes.values())
    players_df = pd.DataFrame(all_rows).reset_index(drop=True)
    eval_df = pd.DataFrame(all_outcomes).reset_index(drop=True)

    return FranchiseDecisionContext(
        rule_config=rule_cfg,
        cutoff_date=cutoff_dt,
        players_df=players_df,
        eval_outcomes_df=eval_df,
        excluded_unresolved_identity_count=excluded_unresolved,
        excluded_missing_projection_count=excluded_missing_proj,
        pool_mode=pool_mode,
        cpi_inflation_factor_2024=cpi_factor,
        runs_per_win=rpw,
    )


def generate_crn_scenarios(
    players_df: pd.DataFrame,
    n_scenarios: int = 400,
    seed: int = 42,
) -> ScenarioPack:
    """Generate deterministic Common Random Numbers draws capturing availability & bat/bowl RAR uncertainty."""
    N = len(players_df)
    S = int(n_scenarios)
    if N == 0:
        return ScenarioPack(
            n_scenarios=S,
            seed=seed,
            avail_draws=np.zeros((0, S)),
            cond_bat_draws=np.zeros((0, S)),
            cond_bowl_draws=np.zeros((0, S)),
            cond_total_draws=np.zeros((0, S)),
            overs_draws=np.zeros((0, S)),
        )

    rng = np.random.default_rng(seed)

    p_mean = np.clip(pd.to_numeric(players_df["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float), 0.02, 0.98)
    p_lo_raw = pd.to_numeric(players_df["prob_appear_p10"], errors="coerce").to_numpy(dtype=float)
    p_hi_raw = pd.to_numeric(players_df["prob_appear_p90"], errors="coerce").to_numpy(dtype=float)
    p_lo = np.clip(np.where(np.isfinite(p_lo_raw), p_lo_raw, p_mean * 0.7), 0.01, p_mean)
    p_hi = np.clip(np.where(np.isfinite(p_hi_raw), p_hi_raw, np.minimum(0.99, p_mean * 1.2)), p_mean, 0.995)
    # Empirical SD approx from 80% interval (z=1.2816) + baseline injury-miss noise (~0.10) across 14 games
    p_sd = np.maximum(0.06, (p_hi - p_lo) / 2.563)

    bat_mu = pd.to_numeric(players_df["cond_bat_rar_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    bat_sd = np.maximum(2.0, pd.to_numeric(players_df["cond_bat_rar_sd"], errors="coerce").fillna(6.0).to_numpy(dtype=float))
    bowl_mu = pd.to_numeric(players_df["cond_bowl_rar_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    bowl_sd = np.maximum(2.0, pd.to_numeric(players_df["cond_bowl_rar_sd"], errors="coerce").fillna(6.0).to_numpy(dtype=float))
    ovs_mu = np.maximum(0.0, pd.to_numeric(players_df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float))

    # Scaled Student-t (df=6) shocks normalized to unit variance (scale = sqrt((6-2)/6) = sqrt(2/3))
    t_scale = np.sqrt(4.0 / 6.0)
    z_avail = rng.normal(0.0, 1.0, size=(N, S))
    # Combine scenario-level form/availability uncertainty with match-injury shock (10% miss / rotation noise)
    injury_shock = rng.binomial(1, 0.94, size=(N, S)) * rng.uniform(0.75, 1.05, size=(N, S))
    avail_draws = np.clip((p_mean[:, None] + p_sd[:, None] * z_avail) * injury_shock, 0.0, 1.0)

    z_bat = rng.standard_t(df=6, size=(N, S)) * t_scale
    z_bowl = rng.standard_t(df=6, size=(N, S)) * t_scale
    cond_bat_draws = bat_mu[:, None] + bat_sd[:, None] * z_bat
    cond_bowl_draws = bowl_mu[:, None] + bowl_sd[:, None] * z_bowl
    cond_total_draws = cond_bat_draws + cond_bowl_draws

    z_ovs = rng.normal(1.0, 0.14, size=(N, S))
    overs_draws = np.where(ovs_mu[:, None] > 0.5, np.clip(ovs_mu[:, None] * z_ovs, 0.0, 56.0), 0.0)

    return ScenarioPack(
        n_scenarios=S,
        seed=seed,
        avail_draws=avail_draws,
        cond_bat_draws=cond_bat_draws,
        cond_bowl_draws=cond_bowl_draws,
        cond_total_draws=cond_total_draws,
        overs_draws=overs_draws,
    )
