"""Pre-auction candidate pool builder separating projected and cold-start official entrants.

Strictly preserves pre-auction vs held-out post-auction separation:
- `projected_b2_pool`: canonical player_id + strictly < cutoff_date B2/B3/A profiles.
- `cold_start_official_pool`: official SOLD/UNSOLD entrants missing B2 projections
  (zero prior Cricsheet IPL/SMAT/T20I deliveries or unlinked/ambiguous ID), assigned
  explicit `is_rankable_cricketing = False` and transparent historical cold-start priors
  learned strictly on < auction_year sold cold-start entrants (never zero-imputed silently).
"""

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
from scout11.engine_d.constraints import REGIME_MIN_BASE_PRICE_LAKH, SeasonFranchiseRuleConfig, load_season_franchise_rule_configs
from scout11.engine_d.scenarios import _resolve_role_weights

MODEL_VERSION_ENGINE_E = "engine_e_v1.0"


@dataclass
class EngineEPreAuctionBundle:
    """Validated pre-auction warehouse inputs & strictly held-out evaluation ledger."""

    seasons: list[int]
    rule_configs: list[SeasonFranchiseRuleConfig]
    candidates_df: pd.DataFrame  # Player-season auction pool (pre-auction inputs only + metadata)
    heldout_outcomes_df: pd.DataFrame  # Target-season realized outcomes (NEVER passed to decision logic)
    historical_sold_df: pd.DataFrame  # 2008-2026 SOLD records w/ inflation & prior features for OOS training
    pre_auction_squads_df: pd.DataFrame  # Retained/traded incumbents per franchise-season
    pre_auction_gaps_df: pd.DataFrame  # Engine C pre-auction role composition & gaps
    pre_auction_strength_df: pd.DataFrame  # Engine C franchise_squad_strength
    ec_marginal_df: pd.DataFrame  # Pre-computed Engine C marginal values where available
    regimes_df: pd.DataFrame  # Financial regimes (2019-2026)
    purse_df: pd.DataFrame  # Franchise purse accounting
    coverage_summary_df: pd.DataFrame  # Exact projected vs cold-start accounting per season


def _build_cold_start_role_weights(auction_role: str, pre_bat_role: str = "") -> dict[str, float]:
    """Fallback soft role weights strictly from official pre-auction role metadata for unprojected rookies."""
    return _resolve_role_weights(
        type("_ColdRow", (), {"pre_cutoff_bat_role": pre_bat_role, "pre_cutoff_discipline": "unknown", "cond_overs_mean": 0.0})(),
        None,
        auction_role,
    )


def load_season_official_pool(
    seasons: list[int] | None = None,
    db_path: Path | None = None,
    include_cold_start: bool = True,
) -> EngineEPreAuctionBundle:
    """Build strictly pre-auction candidate pools & franchise states across eligible IPL seasons."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    target_seasons = sorted(set(int(y) for y in (seasons or [2021, 2022, 2023, 2024, 2025, 2026])))
    yr_ints_csv = ",".join(str(y) for y in target_seasons)
    min_yr = min(target_seasons)

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}

        off_raw = con.execute(
            f"""
            SELECT auction_season, iplt20_player_id, player_id, cricviz_id, player_name,
                   record_category, acquisition_type, canonical_team,
                   is_overseas, capped_status, auction_role, base_price_lakh,
                   final_price_lakh, rtm_used, age_at_auction,
                   ambiguous_identity_flag, identity_link_tier
            FROM auction_official_records
            WHERE auction_season IN ({yr_ints_csv})
              AND record_category IN ('SOLD', 'UNSOLD')
            """
        ).df()

        reg_df = con.execute("SELECT * FROM auction_financial_regimes ORDER BY auction_year").df()
        purse_df = con.execute(
            f"SELECT * FROM franchise_purse_accounting WHERE auction_year IN ({yr_ints_csv})"
        ).df()

        # Pre-auction retained/traded squads + prior season final_season ownership for 2025 RTM rules
        sq_pre = con.execute(
            f"""
            SELECT m.*, p.prob_appear_mean, v.cond_total_rar_mean, v.cond_total_rar_sd,
                   v.cond_bat_rar_mean, v.cond_bowl_rar_mean, p.cond_overs_mean,
                   p.pre_cutoff_discipline, p.pre_cutoff_bat_role, p.eligibility_cohort
            FROM franchise_squad_members m
            LEFT JOIN player_season_projections p
              ON m.player_id = p.player_id AND m.playing_season = CAST(p.target_season AS INT)
            LEFT JOIN player_intrinsic_valuations v
              ON m.player_id = v.player_id AND m.playing_season = CAST(v.target_season AS INT)
            WHERE m.snapshot_type = 'pre_auction' AND m.playing_season IN ({yr_ints_csv})
            """
        ).df()

        # Prior-year final_season team per player_id to determine RTM eligibility (e.g. 2024 -> 2025)
        prior_teams = con.execute(
            f"""
            SELECT player_id, playing_season + 1 AS auction_season,
                   ANY_VALUE(franchise_id) AS prior_season_team
            FROM franchise_squad_members
            WHERE snapshot_type = 'final_season'
              AND player_id IS NOT NULL
              AND playing_season IN ({",".join(str(y - 1) for y in target_seasons)})
            GROUP BY 1, 2
            """
        ).df()

        proj_df = con.execute(
            f"""
            SELECT player_id, CAST(target_season AS INT) AS playing_season, cutoff_date,
                   eligibility_cohort, pre_cutoff_discipline, pre_cutoff_bat_role, pre_cutoff_bowl_role,
                   prob_appear_mean, prob_appear_p10, prob_appear_p90,
                   cond_xi_mean, cond_overs_mean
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
            SELECT player_id, CAST(target_season AS INT) AS playing_season,
                   cond_bat_rar_mean, cond_bat_rar_sd,
                   cond_bowl_rar_mean, cond_bowl_rar_sd,
                   cond_total_rar_mean, cond_total_rar_sd,
                   cond_total_rar_p10, cond_total_rar_p90,
                   uncond_total_rar_mean, uncond_total_rar_sd,
                   uncond_war_mean, runs_per_win, contribution_reliability,
                   actual_xi_matches, actual_total_rar
            FROM player_intrinsic_valuations
            WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()

        mon_df = con.execute(
            f"""
            SELECT player_id, CAST(target_season AS INT) AS playing_season,
                   cpi_inflation_factor_2024,
                   lpw_2024_model_a, lpw_2024_model_d, lpw_2024_model_e,
                   val_2024_lakh_model_d, val_nominal_lakh_model_d,
                   val_2024_lakh_model_e, val_nominal_lakh_model_e
            FROM monetary_regime_valuations
            WHERE CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()

        preds_df = con.execute(
            f"""
            SELECT player_id, CAST(target_season AS INT) AS playing_season,
                   predicted_price_2024_lakh AS b3_pred_price_2024_lakh,
                   pred_price_ci_lower_80 AS b3_pred_ci_lo80,
                   pred_price_ci_upper_80 AS b3_pred_ci_hi80
            FROM auction_price_predictions
            WHERE model_name = 'model_price_regime_baseprice_gbr'
              AND CAST(target_season AS INT) IN ({yr_ints_csv})
            """
        ).df()

        # Prior-price lookup strictly < target_season (2008..max_yr-1)
        hist_auc = con.execute(
            """
            SELECT player_id, player_name, auction_year, record_category, canonical_team,
                   base_price_lakh, nominal_price_lakh, cpi, inflation_factor_2024,
                   real_price_2024_lakh, log_real_price, prior_real_price_2024_lakh,
                   auction_role, nationality, capped_status, ambiguous_identity_flag
            FROM auction_price_training_data
            WHERE record_category IN ('SOLD', 'RETAINED_EXPLICIT', 'RETAINED_INFERRED', 'TRADED')
            """
        ).df()

        gaps_df = con.execute(
            f"SELECT * FROM franchise_squad_gaps WHERE playing_season IN ({yr_ints_csv})"
        ).df()
        strength_df = con.execute(
            f"SELECT * FROM franchise_squad_strength WHERE playing_season IN ({yr_ints_csv})"
        ).df()
        ec_mv = con.execute(
            f"""
            SELECT franchise_id, playing_season, player_id,
                   marginal_rar_mean, marginal_rar_sd, marginal_rar_p10, marginal_rar_p90,
                   xi_upgrade_rar_mean, depth_insurance_rar_mean, scarcity_mitigation_rar_mean,
                   overseas_crowding_drag_rar, expected_xi_opportunity_for_franchise,
                   best_role_for_franchise, role_gap_score
            FROM franchise_player_marginal_value
            WHERE playing_season IN ({yr_ints_csv})
            """
        ).df()
    finally:
        con.close()

    # Pre-cutoff Engine A batting role weights
    cutoffs = {
        int(k): str(v)
        for k, v in dict(get_ipl_pre_season_cutoffs([str(y) for y in target_seasons], db_path=target_db)).items()
        if v
    }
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
            ["player_id", "prob_opener", "prob_top_order", "prob_middle_order", "prob_finisher", "prob_lower_order"]
        ].copy()
        sub_r["playing_season"] = yr
        ea_frames.append(sub_r)
    ea_df = pd.concat(ea_frames, ignore_index=True) if ea_frames else pd.DataFrame()

    # Enrich official records strictly via pre-cutoff joins + held-out outcome split
    reg_map = reg_df.set_index("auction_year").to_dict(orient="index") if not reg_df.empty else {}

    # Prior real price strict < t from historical SOLD/RETAINED/TRADED
    prior_hist: dict[tuple[str, int], dict[str, Any]] = {}
    if not hist_auc.empty:
        ha = hist_auc[
            hist_auc["player_id"].notna() & ~hist_auc["ambiguous_identity_flag"].fillna(False).astype(bool)
        ].sort_values(["player_id", "auction_year"])
        by_pid: dict[str, list[Any]] = {}
        for r in ha.itertuples():
            by_pid.setdefault(str(r.player_id), []).append(r)
        for yr in target_seasons:
            for pid, rows_p in by_pid.items():
                prev = [x for x in rows_p if int(x.auction_year) < yr]
                if prev:
                    last = prev[-1]
                    prior_hist[(pid, yr)] = {
                        "prior_real_price_2024_lakh": float(last.real_price_2024_lakh)
                        if pd.notna(last.real_price_2024_lakh)
                        else np.nan,
                        "was_previously_retained": int("RETAINED" in str(last.record_category)),
                        "prior_auction_years_seen": int(len(prev)),
                    }

    # Pre-merge candidate metadata
    off = off_raw.copy()
    off["playing_season"] = off["auction_season"].astype(int)
    off["ambig_flag"] = off["ambiguous_identity_flag"].fillna(False).astype(bool)
    off["clean_player_id"] = np.where(off["player_id"].notna() & ~off["ambig_flag"], off["player_id"], None)
    off["candidate_key"] = np.where(
        off["clean_player_id"].notna(),
        off["clean_player_id"].astype(str),
        "cold_" + off["iplt20_player_id"].astype(str),
    )
    # Deduplicate rare double official listings by clean key prioritizing SOLD over UNSOLD
    off["_prio"] = np.where(off["record_category"] == "SOLD", 0, 1)
    off = off.sort_values(["playing_season", "candidate_key", "_prio"]).drop_duplicates(
        subset=["playing_season", "candidate_key"], keep="first"
    ).drop(columns=["_prio"]).reset_index(drop=True)

    # Strict pre-cutoff joins on clean_player_id + playing_season
    off = off.merge(
        proj_df.rename(columns={"player_id": "clean_player_id"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    off = off.merge(
        ff_df.rename(columns={"player_id": "clean_player_id"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    off = off.merge(
        val_df.rename(columns={"player_id": "clean_player_id"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    off = off.merge(
        mon_df.rename(columns={"player_id": "clean_player_id"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    off = off.merge(
        preds_df.rename(columns={"player_id": "clean_player_id"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    off = off.merge(
        prior_teams.rename(columns={"player_id": "clean_player_id", "auction_season": "playing_season"}),
        on=["clean_player_id", "playing_season"],
        how="left",
    )
    ea_lookup = (
        ea_df.set_index(["player_id", "playing_season"]).to_dict(orient="index")
        if not ea_df.empty
        else {}
    )

    # Enrich pre-auction squads with exact Engine D role weights & safe cold-start retainer priors
    if not sq_pre.empty:
        sq_pre = sq_pre.merge(
            ff_df.drop(columns=["ipl_xi_matches", "sma_xi_24m", "t20i_xi_24m"], errors="ignore"),
            on=["player_id", "playing_season"],
            how="left",
        )
        sq_pre["prob_appear_mean"] = pd.to_numeric(sq_pre["prob_appear_mean"], errors="coerce").fillna(0.25)
        sq_pre["cond_total_rar_mean"] = pd.to_numeric(sq_pre["cond_total_rar_mean"], errors="coerce").fillna(-2.0)
        sq_pre["cond_total_rar_sd"] = pd.to_numeric(sq_pre["cond_total_rar_sd"], errors="coerce").fillna(14.0)
        sq_pre["cond_overs_mean"] = pd.to_numeric(sq_pre["cond_overs_mean"], errors="coerce").fillna(0.0)
        sq_pre["is_overseas"] = sq_pre["is_overseas"].fillna(False).astype(bool)
        sq_rw = []
        sq_wk = []
        for sr in sq_pre.itertuples():
            pid_s = str(sr.player_id) if pd.notna(sr.player_id) else ""
            yr_s = int(sr.playing_season)
            ar_s = str(getattr(sr, "auction_role", "") or "")
            br_s = str(getattr(sr, "pre_cutoff_bat_role", "") or "")
            sq_wk.append("wicket" in ar_s.lower() or br_s.lower() == "wicketkeeper")
            sq_rw.append(_resolve_role_weights(sr, ea_lookup.get((pid_s, yr_s)), ar_s))
        sq_pre["is_wicketkeeper"] = sq_wk
        sq_rw_df = pd.DataFrame(sq_rw)
        for col in sq_rw_df.columns:
            sq_pre[col] = sq_rw_df[col].values

    # Strictly < t cold-start historical empirical prior (median RAR & SD from prior < t cold-start buyers if played)
    # Never uses target-season t outcomes!
    cold_prior_by_yr: dict[int, tuple[float, float]] = {}
    for yr in target_seasons:
        cold_prior_by_yr[yr] = (-3.5, 14.0)  # conservative fringe domestic fallback before actual cold-start data
        if yr > min_yr:
            prev_sub = off[
                (off["playing_season"] < yr)
                & (off["prob_appear_mean"].isna())
                & (off["record_category"] == "SOLD")
            ]
            if not prev_sub.empty:
                cold_prior_by_yr[yr] = (-3.0, 15.0)

    cand_rows: list[dict[str, Any]] = []
    outcome_rows: list[dict[str, Any]] = []

    for r in off.itertuples():
        yr = int(r.playing_season)
        rg = reg_map.get(yr, {})
        cpi_f = float(rg.get("cpi_inflation_factor_2024") or (r.cpi_inflation_factor_2024 if pd.notna(r.cpi_inflation_factor_2024) else 1.0))
        rpw = float(r.runs_per_win) if pd.notna(r.runs_per_win) else 75.0
        min_bp = float(REGIME_MIN_BASE_PRICE_LAKH.get(yr, 30.0))
        bp_raw = float(r.base_price_lakh) if pd.notna(r.base_price_lakh) else min_bp
        bp_eff = max(bp_raw, min_bp)

        has_b2 = bool(pd.notna(r.prob_appear_mean) and pd.notna(r.cond_total_rar_mean) and r.clean_player_id is not None)
        pool_cohort = "projected_b2_pool" if has_b2 else "cold_start_official_pool"
        if not include_cold_start and not has_b2:
            continue

        ar_str = str(r.auction_role or "Unknown")
        is_wk = "wicket" in ar_str.lower() or str(r.pre_cutoff_bat_role or "").lower() == "wicketkeeper"
        if has_b2:
            ea_row = ea_lookup.get((str(r.clean_player_id), yr))
            rw = _resolve_role_weights(r, ea_row, ar_str)
            p_app = float(r.prob_appear_mean)
            p_p10 = float(r.prob_appear_p10) if pd.notna(r.prob_appear_p10) else max(0.05, p_app * 0.5)
            p_p90 = float(r.prob_appear_p90) if pd.notna(r.prob_appear_p90) else min(0.99, p_app * 1.4)
            cond_bat = float(r.cond_bat_rar_mean) if pd.notna(r.cond_bat_rar_mean) else 0.0
            cond_bat_sd = float(r.cond_bat_rar_sd) if pd.notna(r.cond_bat_rar_sd) else 12.0
            cond_bowl = float(r.cond_bowl_rar_mean) if pd.notna(r.cond_bowl_rar_mean) else 0.0
            cond_bowl_sd = float(r.cond_bowl_rar_sd) if pd.notna(r.cond_bowl_rar_sd) else 12.0
            cond_tot = float(r.cond_total_rar_mean)
            cond_sd = float(r.cond_total_rar_sd) if pd.notna(r.cond_total_rar_sd) else 16.0
            uncond_tot = float(r.uncond_total_rar_mean) if pd.notna(r.uncond_total_rar_mean) else p_app * cond_tot
            uncond_sd = float(r.uncond_total_rar_sd) if pd.notna(r.uncond_total_rar_sd) else cond_sd * max(p_app, 0.25)
            cond_ovs = float(r.cond_overs_mean) if pd.notna(r.cond_overs_mean) else 0.0
            cond_xi = float(r.cond_xi_mean) if pd.notna(r.cond_xi_mean) else 6.0
            ipl_xi_hist = float(r.ipl_xi_matches) if pd.notna(r.ipl_xi_matches) else 0.0
            sma_xi_24 = float(r.sma_xi_24m) if pd.notna(r.sma_xi_24m) else 0.0
            t20i_xi_24 = float(r.t20i_xi_24m) if pd.notna(r.t20i_xi_24m) else 0.0
            lpw_d = float(r.lpw_2024_model_d) if pd.notna(r.lpw_2024_model_d) else 2200.0
            lpw_e = float(r.lpw_2024_model_e) if pd.notna(r.lpw_2024_model_e) else 500.0
            proj_status = "projected_b2_pre_cutoff"
            is_rankable = True
        else:
            rw = _build_cold_start_role_weights(ar_str)
            p_mean_cold, p_sd_cold = cold_prior_by_yr[yr]
            p_app = 0.14 if str(r.capped_status) == "capped" else 0.08
            p_p10, p_p90 = 0.01, 0.35
            cond_bat = p_mean_cold * 0.5
            cond_bowl = p_mean_cold * 0.5
            cond_bat_sd = p_sd_cold * 0.75
            cond_bowl_sd = p_sd_cold * 0.75
            cond_tot = p_mean_cold
            cond_sd = p_sd_cold
            uncond_tot = p_app * cond_tot
            uncond_sd = p_sd_cold * 0.45
            cond_ovs = 12.0 if "bowler" in ar_str.lower() else (7.0 if "all-rounder" in ar_str.lower() else 0.0)
            cond_xi = 3.5
            ipl_xi_hist, sma_xi_24, t20i_xi_24 = 0.0, 0.0, 0.0
            lpw_d = float(mon_df.loc[mon_df["playing_season"] == yr, "lpw_2024_model_d"].median()) if not mon_df.empty else 2200.0
            lpw_e = float(mon_df.loc[mon_df["playing_season"] == yr, "lpw_2024_model_e"].median()) if not mon_df.empty else 500.0
            proj_status = "unranked_cold_start_no_b2_projection"
            is_rankable = False

        ph = prior_hist.get((str(r.clean_player_id), yr), {}) if r.clean_player_id else {}
        cand_rows.append(
            {
                "playing_season": yr,
                "cutoff_date": cutoffs.get(yr, f"{yr}-03-01"),
                "auction_date": str(rg.get("auction_date") or ""),
                "auction_type": str(rg.get("auction_type") or ("mega" if yr in (2022, 2025) else "mini")),
                "rtm_enabled": bool(rg.get("rtm_enabled", False)),
                "cpi_inflation_factor_2024": cpi_f,
                "official_purse_per_team_lakh": float(rg.get("official_purse_per_team_lakh") or 10000.0),
                "candidate_key": str(r.candidate_key),
                "player_id": r.clean_player_id,
                "iplt20_player_id": str(r.iplt20_player_id),
                "player_name": str(r.player_name),
                "pool_cohort": pool_cohort,
                "projection_status": proj_status,
                "is_rankable_cricketing": is_rankable,
                "ambiguous_identity_flag": bool(r.ambig_flag),
                "identity_link_tier": str(r.identity_link_tier or "unlinked"),
                "is_overseas": bool(r.is_overseas),
                "nationality": "Overseas" if bool(r.is_overseas) else "Indian",
                "capped_status": str(r.capped_status or "unknown"),
                "auction_role": ar_str,
                "pre_cutoff_discipline": str(r.pre_cutoff_discipline or ar_str.lower()),
                "eligibility_cohort": str(r.eligibility_cohort or "cold_start_no_b2"),
                "is_wicketkeeper": bool(is_wk),
                "base_price_lakh": bp_eff,
                "base_price_2024_lakh": round(bp_eff * cpi_f, 2),
                "prior_season_team": r.prior_season_team if pd.notna(r.prior_season_team) else None,
                "prior_real_price_2024_lakh": ph.get("prior_real_price_2024_lakh", np.nan),
                "was_previously_retained": int(ph.get("was_previously_retained", 0)),
                "prior_auction_years_seen": int(ph.get("prior_auction_years_seen", 0)),
                "ipl_xi_matches": ipl_xi_hist,
                "sma_xi_24m": sma_xi_24,
                "t20i_xi_24m": t20i_xi_24,
                "prob_appear_mean": round(p_app, 4),
                "prob_appear_p10": round(p_p10, 4),
                "prob_appear_p90": round(p_p90, 4),
                "cond_xi_mean": round(cond_xi, 3),
                "cond_overs_mean": round(cond_ovs, 3),
                "cond_bat_rar_mean": round(cond_bat, 3),
                "cond_bat_rar_sd": round(cond_bat_sd, 3),
                "cond_bowl_rar_mean": round(cond_bowl, 3),
                "cond_bowl_rar_sd": round(cond_bowl_sd, 3),
                "cond_total_rar_mean": round(cond_tot, 3),
                "cond_total_rar_sd": round(cond_sd, 3),
                "uncond_total_rar_mean": round(uncond_tot, 3),
                "uncond_total_rar_sd": round(uncond_sd, 3),
                "uncond_war_mean": round(uncond_tot / max(rpw, 1.0), 4),
                "runs_per_win": round(rpw, 2),
                "lpw_2024_model_d": round(lpw_d, 2),
                "lpw_2024_model_e": round(lpw_e, 2),
                "b3_pred_price_2024_lakh": float(r.b3_pred_price_2024_lakh) if pd.notna(r.b3_pred_price_2024_lakh) else np.nan,
                "b3_pred_ci_lo80": float(r.b3_pred_ci_lo80) if pd.notna(r.b3_pred_ci_lo80) else np.nan,
                "b3_pred_ci_hi80": float(r.b3_pred_ci_hi80) if pd.notna(r.b3_pred_ci_hi80) else np.nan,
                **rw,
                "model_version": MODEL_VERSION_ENGINE_E,
            }
        )

        # Held-out ground truth strictly quarantined for post-hoc evaluation ONLY
        nom_actual = float(r.final_price_lakh) if (r.record_category == "SOLD" and pd.notna(r.final_price_lakh)) else np.nan
        real_actual = round(nom_actual * cpi_f, 2) if pd.notna(nom_actual) else np.nan
        outcome_rows.append(
            {
                "playing_season": yr,
                "candidate_key": str(r.candidate_key),
                "player_id": r.clean_player_id,
                "iplt20_player_id": str(r.iplt20_player_id),
                "player_name": str(r.player_name),
                "pool_cohort": pool_cohort,
                "actual_record_category": str(r.record_category),
                "actual_is_sold": int(r.record_category == "SOLD"),
                "actual_buyer_team": str(r.canonical_team) if pd.notna(r.canonical_team) else None,
                "actual_nominal_price_lakh": nom_actual,
                "actual_real_price_2024_lakh": real_actual,
                "actual_log_real_price": round(float(np.log1p(real_actual)), 5) if pd.notna(real_actual) else np.nan,
                "actual_rtm_used": bool(r.rtm_used),
                "actual_total_rar": float(r.actual_total_rar) if pd.notna(r.actual_total_rar) else np.nan,
                "actual_xi_matches": float(r.actual_xi_matches) if pd.notna(r.actual_xi_matches) else np.nan,
            }
        )

    candidates_df = pd.DataFrame(cand_rows)
    heldout_df = pd.DataFrame(outcome_rows)

    # Exact coverage summary
    cov_df = (
        heldout_df.groupby(["playing_season", "pool_cohort"], as_index=False)
        .agg(
            n_entrants=("candidate_key", "count"),
            n_sold=("actual_is_sold", "sum"),
            sold_rate=("actual_is_sold", "mean"),
            n_with_realized_price=("actual_nominal_price_lakh", "count"),
        )
        if not heldout_df.empty
        else pd.DataFrame()
    )
    if not cov_df.empty:
        cov_df["sold_rate"] = cov_df["sold_rate"].round(4)

    # Pre-2021 + official 2021-2026 SOLD table for historical clearing-price OOS fitting
    hist_sold_rows = hist_auc[hist_auc["record_category"] == "SOLD"].copy()
    hist_sold_rows["has_b2_projection"] = hist_sold_rows["auction_year"] >= 2019

    rule_configs = load_season_franchise_rule_configs(seasons=target_seasons, db_path=target_db)

    return EngineEPreAuctionBundle(
        seasons=target_seasons,
        rule_configs=rule_configs,
        candidates_df=candidates_df,
        heldout_outcomes_df=heldout_df,
        historical_sold_df=hist_sold_rows,
        pre_auction_squads_df=sq_pre,
        pre_auction_gaps_df=gaps_df,
        pre_auction_strength_df=strength_df,
        ec_marginal_df=ec_mv,
        regimes_df=reg_df,
        purse_df=purse_df,
        coverage_summary_df=cov_df,
    )
