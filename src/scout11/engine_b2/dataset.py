"""Chronological player-season forecast features and actuals for Engine B2."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_a.features import extract_player_features
from scout11.engine_b1.snapshots import (
    build_temporal_snapshots,
    get_ipl_pre_season_cutoffs,
)

MODEL_VERSION_ENGINE_B2 = "engine_b2_v1.0"


def _extract_recent_pre_cutoff_stats(
    con: duckdb.DuckDBPyConnection,
    target_season: str,
    cutoff_date: str,
    prev_season: str | None,
) -> pd.DataFrame:
    """Query strictly pre-cutoff recent IPL & cross-league activity (<= cutoff_date)."""
    prev_s_expr = f"'{prev_season}'" if prev_season is not None else "'__NONE__'"
    query = f"""
    WITH app_hist AS (
        SELECT
            a.player_id,
            a.competition,
            a.season,
            a.match_date,
            a.match_id,
            a.batted,
            a.bowled
        FROM player_match_appearances a
        WHERE a.match_date <= ?
    ),
    ipl_recent AS (
        SELECT
            player_id,
            MAX(match_date) AS last_ipl_date,
            SUM(CASE WHEN TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) THEN 1 ELSE 0 END) AS ipl_xi_24m,
            SUM(CASE WHEN TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 365) THEN 1 ELSE 0 END) AS ipl_xi_12m,
            SUM(CASE WHEN season = {prev_s_expr} THEN 1 ELSE 0 END) AS last_season_ipl_xi,
            SUM(CASE WHEN season = {prev_s_expr} AND batted THEN 1 ELSE 0 END) AS last_season_ipl_bat_inns,
            SUM(CASE WHEN season = {prev_s_expr} AND bowled THEN 1 ELSE 0 END) AS last_season_ipl_bowl_inns
        FROM app_hist
        WHERE competition = 'ipl'
        GROUP BY player_id
    ),
    non_ipl_recent AS (
        SELECT
            player_id,
            MAX(match_date) AS last_non_ipl_date,
            SUM(CASE WHEN competition = 'sma' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) THEN 1 ELSE 0 END) AS sma_xi_24m,
            SUM(CASE WHEN competition = 't20s_male' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) THEN 1 ELSE 0 END) AS t20i_xi_24m
        FROM app_hist
        WHERE competition IN ('sma', 't20s_male')
        GROUP BY player_id
    ),
    deliv_recent AS (
        SELECT
            batter_id AS player_id,
            SUM(CASE WHEN competition = 'ipl' AND season = {prev_s_expr} AND is_batter_ball THEN 1 ELSE 0 END) AS last_season_ipl_bat_balls,
            SUM(CASE WHEN competition = 'ipl' AND season = {prev_s_expr} AND is_batter_ball THEN runs_batter ELSE 0 END) AS last_season_ipl_runs,
            SUM(CASE WHEN competition = 'ipl' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_batter_ball THEN 1 ELSE 0 END) AS ipl_bat_balls_24m,
            SUM(CASE WHEN competition = 'sma' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_batter_ball THEN 1 ELSE 0 END) AS sma_bat_balls_24m,
            SUM(CASE WHEN competition = 't20s_male' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_batter_ball THEN 1 ELSE 0 END) AS t20i_bat_balls_24m
        FROM deliveries
        WHERE NOT is_super_over AND match_date <= ? AND batter_id IS NOT NULL
        GROUP BY batter_id
    ),
    bowl_recent AS (
        SELECT
            bowler_id AS player_id,
            SUM(CASE WHEN competition = 'ipl' AND season = {prev_s_expr} AND is_bowler_ball THEN 1 ELSE 0 END) AS last_season_ipl_bowl_balls,
            SUM(CASE WHEN competition = 'ipl' AND season = {prev_s_expr} THEN bowler_runs_conceded ELSE 0 END) AS last_season_ipl_runs_conceded,
            SUM(CASE WHEN competition = 'ipl' AND season = {prev_s_expr} AND is_bowler_wicket AND COALESCE(wicket_kind,'') NOT IN ('retired hurt','retired not out') THEN 1 ELSE 0 END) AS last_season_ipl_wickets,
            SUM(CASE WHEN competition = 'ipl' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_bowler_ball THEN 1 ELSE 0 END) AS ipl_bowl_balls_24m,
            SUM(CASE WHEN competition = 'sma' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_bowler_ball THEN 1 ELSE 0 END) AS sma_bowl_balls_24m,
            SUM(CASE WHEN competition = 't20s_male' AND TRY_CAST(match_date AS DATE) > (TRY_CAST(? AS DATE) - 730) AND is_bowler_ball THEN 1 ELSE 0 END) AS t20i_bowl_balls_24m
        FROM deliveries
        WHERE NOT is_super_over AND match_date <= ? AND bowler_id IS NOT NULL
        GROUP BY bowler_id
    ),
    all_p AS (
        SELECT DISTINCT player_id FROM app_hist
    )
    SELECT
        ap.player_id,
        ? AS target_season,
        ? AS cutoff_date,
        ir.last_ipl_date,
        DATE_DIFF('day', TRY_CAST(ir.last_ipl_date AS DATE), TRY_CAST(? AS DATE)) AS days_since_last_ipl,
        COALESCE(ir.ipl_xi_24m, 0) AS ipl_xi_24m,
        COALESCE(ir.ipl_xi_12m, 0) AS ipl_xi_12m,
        COALESCE(ir.last_season_ipl_xi, 0) AS last_season_ipl_xi,
        COALESCE(ir.last_season_ipl_bat_inns, 0) AS last_season_ipl_bat_inns,
        COALESCE(ir.last_season_ipl_bowl_inns, 0) AS last_season_ipl_bowl_inns,
        nr.last_non_ipl_date,
        DATE_DIFF('day', TRY_CAST(nr.last_non_ipl_date AS DATE), TRY_CAST(? AS DATE)) AS days_since_last_non_ipl,
        COALESCE(nr.sma_xi_24m, 0) AS sma_xi_24m,
        COALESCE(nr.t20i_xi_24m, 0) AS t20i_xi_24m,
        COALESCE(dr.last_season_ipl_bat_balls, 0) AS last_season_ipl_bat_balls,
        COALESCE(dr.last_season_ipl_runs, 0) AS last_season_ipl_runs,
        COALESCE(dr.ipl_bat_balls_24m, 0) AS ipl_bat_balls_24m,
        COALESCE(dr.sma_bat_balls_24m, 0) AS sma_bat_balls_24m,
        COALESCE(dr.t20i_bat_balls_24m, 0) AS t20i_bat_balls_24m,
        COALESCE(br.last_season_ipl_bowl_balls, 0) AS last_season_ipl_bowl_balls,
        COALESCE(br.last_season_ipl_runs_conceded, 0) AS last_season_ipl_runs_conceded,
        COALESCE(br.last_season_ipl_wickets, 0) AS last_season_ipl_wickets,
        COALESCE(br.ipl_bowl_balls_24m, 0) AS ipl_bowl_balls_24m,
        COALESCE(br.sma_bowl_balls_24m, 0) AS sma_bowl_balls_24m,
        COALESCE(br.t20i_bowl_balls_24m, 0) AS t20i_bowl_balls_24m
    FROM all_p ap
    LEFT JOIN ipl_recent ir ON ap.player_id = ir.player_id
    LEFT JOIN non_ipl_recent nr ON ap.player_id = nr.player_id
    LEFT JOIN deliv_recent dr ON ap.player_id = dr.player_id
    LEFT JOIN bowl_recent br ON ap.player_id = br.player_id
    ORDER BY ap.player_id;
    """
    params = [
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        cutoff_date,
        target_season,
        cutoff_date,
        cutoff_date,
        cutoff_date,
    ]
    return con.execute(query, params).fetchdf()


def build_forecast_features(
    target_seasons: list[str] | None = None,
    snapshots_df: pd.DataFrame | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Assemble player-season forecast features strictly using pre-season information (<= cutoff_date)."""
    if target_seasons is None:
        target_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]

    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    snaps = snapshots_df
    if snaps is None:
        pq = PROCESSED_DIR / "player_competition_snapshots.parquet"
        if pq.exists() and db_path is None:
            snaps = pd.read_parquet(pq)
        else:
            snaps = build_temporal_snapshots(target_seasons=target_seasons, db_path=target_db)

    snaps = snaps[snaps["target_season"].isin(target_seasons)].copy()
    cutoffs = get_ipl_pre_season_cutoffs(seasons=target_seasons, db_path=target_db)
    all_ipl_seasons = [s for s, _ in get_ipl_pre_season_cutoffs(seasons=None, db_path=target_db)]

    con = duckdb.connect(str(target_db), read_only=True)
    recent_frames: list[pd.DataFrame] = []
    try:
        for t_season, c_date in cutoffs:
            idx = all_ipl_seasons.index(t_season) if t_season in all_ipl_seasons else -1
            prev_s = all_ipl_seasons[idx - 1] if idx > 0 else None
            recent_frames.append(_extract_recent_pre_cutoff_stats(con, t_season, c_date, prev_s))
    finally:
        con.close()

    if not recent_frames:
        return pd.DataFrame()
    recent_df = pd.concat(recent_frames, ignore_index=True)

    # Filter to eligible universe: active in IPL or SMAT/T20I within prior 24 months
    recent_df["eligibility_cohort"] = np.where(
        recent_df["ipl_xi_24m"] > 0,
        "active_ipl_pool",
        np.where(
            (recent_df["sma_xi_24m"] > 0) | (recent_df["t20i_xi_24m"] > 0),
            "cross_league_prospect_pool",
            "historical_inactive",
        ),
    )
    eligible = recent_df[recent_df["eligibility_cohort"] != "historical_inactive"].copy()

    # Pivot key career-to-date Engine A & behavioral snapshot features per competition
    def _extract_comp_snap(comp: str, prefix: str) -> pd.DataFrame:
        sub = snaps[snaps["competition"] == comp].copy()
        if sub.empty:
            return pd.DataFrame(columns=["player_id", "target_season"])
        wanted = [
            "player_id",
            "target_season",
            "player_name",
            "xi_matches",
            "seasons_played",
            "discipline_profile",
            "primary_batting_role",
            "secondary_batting_role",
            "batting_role_confidence",
            "innings_batted",
            "balls_faced",
            "avg_entry_pos",
            "primary_bowling_role",
            "secondary_bowling_role",
            "bowling_role_confidence",
            "innings_bowled",
            "legal_balls_bowled",
            "pp_bowl_share",
            "mid_bowl_share",
            "death_bowl_share",
            "raw_bat_sr",
            "raw_bat_boundary_rate",
            "raw_bat_dot_rate",
            "raw_bowl_econ",
            "raw_bowl_wicket_rate",
            "raw_bowl_dot_rate",
            "runs_above_context_avg",
            "runs_saved_above_context_avg",
            "career_tenure_years",
            "ea_bat_sr_diff",
            "ea_bat_sr_diff_sd",
            "ea_bat_sr_diff_w",
            "ea_bat_pp_sr_diff",
            "ea_bat_mid_sr_diff",
            "ea_bat_death_sr_diff",
            "ea_bat_boundary_rate",
            "ea_bat_dot_rate",
            "ea_bat_dismissal_rate",
            "ea_bat_net_value_per_100b",
            "ea_bowl_econ_saved_per_over",
            "ea_bowl_econ_saved_per_over_sd",
            "ea_bowl_econ_saved_per_over_w",
            "ea_bowl_pp_econ_saved",
            "ea_bowl_mid_econ_saved",
            "ea_bowl_death_econ_saved",
            "ea_bowl_wicket_rate",
            "ea_bowl_dot_rate",
            "ea_bowl_boundary_conceded_rate",
            "ea_bowl_net_value_per_4ov",
        ]
        avail = [c for c in wanted if c in sub.columns]
        out = sub[avail].copy()
        ren = {c: f"{prefix}_{c}" for c in avail if c not in ("player_id", "target_season")}
        return out.rename(columns=ren)

    ipl_s = _extract_comp_snap("ipl", "ipl")
    sma_s = _extract_comp_snap("sma", "sma")
    t20i_s = _extract_comp_snap("t20s_male", "t20i")

    panel = eligible.merge(ipl_s, on=["player_id", "target_season"], how="left")
    panel = panel.merge(sma_s, on=["player_id", "target_season"], how="left")
    panel = panel.merge(t20i_s, on=["player_id", "target_season"], how="left")

    # Canonical player_name & tenure
    panel["player_name"] = (
        panel.get("ipl_player_name", pd.Series(dtype=object))
        .fillna(panel.get("sma_player_name", pd.Series(dtype=object)))
        .fillna(panel.get("t20i_player_name", pd.Series(dtype=object)))
        .fillna(panel["player_id"])
    )
    panel["career_tenure_years"] = (
        panel.get("ipl_career_tenure_years", pd.Series(dtype=float))
        .fillna(panel.get("sma_career_tenure_years", pd.Series(dtype=float)))
        .fillna(panel.get("t20i_career_tenure_years", pd.Series(dtype=float)))
    )
    panel["age_at_cutoff"] = "unavailable_in_source"

    for col in ("ipl_xi_matches", "ipl_seasons_played", "ipl_balls_faced", "ipl_legal_balls_bowled", "sma_balls_faced", "sma_legal_balls_bowled", "t20i_balls_faced", "t20i_legal_balls_bowled"):
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(0.0)
        else:
            panel[col] = 0.0

    # Prior per-XI rates and experience tiers (strictly pre-cutoff)
    panel["ipl_xi_per_season"] = np.where(panel["ipl_seasons_played"] > 0, panel["ipl_xi_matches"] / panel["ipl_seasons_played"], 0.0)
    panel["ipl_bat_balls_per_xi"] = np.where(panel["ipl_xi_matches"] > 0, panel["ipl_balls_faced"] / panel["ipl_xi_matches"], 0.0)
    panel["ipl_bowl_balls_per_xi"] = np.where(panel["ipl_xi_matches"] > 0, panel["ipl_legal_balls_bowled"] / panel["ipl_xi_matches"], 0.0)
    panel["last_season_ipl_bat_sr"] = np.where(
        panel["last_season_ipl_bat_balls"] > 0,
        panel["last_season_ipl_runs"] * 100.0 / panel["last_season_ipl_bat_balls"],
        np.nan,
    )
    panel["last_season_ipl_bowl_econ"] = np.where(
        panel["last_season_ipl_bowl_balls"] > 0,
        panel["last_season_ipl_runs_conceded"] * 6.0 / panel["last_season_ipl_bowl_balls"],
        np.nan,
    )

    # Experience groups (batting & bowling separately)
    panel["bat_experience_group"] = np.where(
        panel["ipl_balls_faced"] == 0,
        np.where((panel["sma_balls_faced"] >= 40) | (panel["t20i_balls_faced"] >= 40), "no_ipl_with_other_t20", "no_ipl_no_t20"),
        np.where(panel["ipl_balls_faced"] < 120, "low_ipl_prior", "established_ipl"),
    )
    panel["bowl_experience_group"] = np.where(
        panel["ipl_legal_balls_bowled"] == 0,
        np.where((panel["sma_legal_balls_bowled"] >= 48) | (panel["t20i_legal_balls_bowled"] >= 48), "no_ipl_with_other_t20", "no_ipl_no_t20"),
        np.where(panel["ipl_legal_balls_bowled"] < 120, "low_ipl_prior", "established_ipl"),
    )

    # Pre-cutoff best-available role attribution
    def _pick_first(row: pd.Series, cols: tuple[str, ...], invalid: tuple[str, ...], default: str) -> str:
        for c in cols:
            v = row.get(c)
            if pd.notna(v) and str(v) not in invalid:
                return str(v)
        return default

    invalid_roles = ("insufficient_sample", "non_batter", "non_bowler", "occasional_bowler")
    panel["pre_cutoff_bat_role"] = panel.apply(
        lambda r: _pick_first(r, ("ipl_primary_batting_role", "sma_primary_batting_role", "t20i_primary_batting_role"), invalid_roles, "unknown"),
        axis=1,
    )
    panel["pre_cutoff_bowl_role"] = panel.apply(
        lambda r: _pick_first(r, ("ipl_primary_bowling_role", "sma_primary_bowling_role", "t20i_primary_bowling_role"), invalid_roles, "unknown"),
        axis=1,
    )
    panel["pre_cutoff_discipline"] = panel.apply(
        lambda r: _pick_first(r, ("ipl_discipline_profile", "sma_discipline_profile", "t20i_discipline_profile"), ("insufficient_sample",), "unknown"),
        axis=1,
    )
    panel["model_version"] = MODEL_VERSION_ENGINE_B2
    return panel.sort_values(["target_season", "player_id"]).reset_index(drop=True)


def extract_season_target_actuals(
    target_seasons: list[str] | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Extract observed season-t opportunity and conditional skill actuals (for evaluation/training only)."""
    if target_seasons is None:
        target_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]

    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        avail_seasons = [
            str(r[0])
            for r in con.execute("SELECT DISTINCT season FROM matches WHERE competition='ipl' ORDER BY season").fetchall()
        ]
        seasons = [s for s in target_seasons if s in avail_seasons]

        app_df = con.execute(
            """
            SELECT
                player_id,
                season AS target_season,
                COUNT(DISTINCT match_id) AS actual_xi_matches,
                SUM(CASE WHEN batted THEN 1 ELSE 0 END) AS actual_innings_batted,
                SUM(CASE WHEN bowled THEN 1 ELSE 0 END) AS actual_innings_bowled
            FROM player_match_appearances
            WHERE competition = 'ipl' AND season = ANY(?)
            GROUP BY player_id, season;
            """,
            [seasons],
        ).fetchdf()
    finally:
        con.close()

    skill_frames: list[pd.DataFrame] = []
    for s in seasons:
        feats = extract_player_features(competition="ipl", season_from=s, season_to=s, db_path=target_db)
        bat = feats.batting
        bowl = feats.bowling

        b_df = pd.DataFrame()
        if not bat.empty:
            b_df = pd.DataFrame(
                {
                    "player_id": bat["player_id"],
                    "target_season": s,
                    "actual_balls_faced": bat["balls_faced"],
                    "actual_runs": bat["runs"],
                    "actual_official_outs": bat["official_outs"],
                    "actual_avg_entry_pos": bat["avg_entry_pos"],
                    "actual_bat_raw_sr": np.where(bat["balls_faced"] > 0, bat["runs"] * 100.0 / bat["balls_faced"], np.nan),
                    "actual_bat_sr_diff": np.where(bat["balls_faced"] > 0, bat["runs_above_context_avg"] * 100.0 / bat["balls_faced"], np.nan),
                    "actual_bat_boundary_rate": np.where(bat["balls_faced"] > 0, (bat["fours"] + bat["sixes"]) / bat["balls_faced"], np.nan),
                    "actual_bat_dot_rate": np.where(bat["balls_faced"] > 0, bat["batter_dots"] / bat["balls_faced"], np.nan),
                    "actual_bat_dismissal_rate": np.where(bat["balls_faced"] > 0, bat["official_outs"] / bat["balls_faced"], np.nan),
                    "actual_bat_pp_balls": bat["pp_balls"],
                    "actual_bat_pp_sr_diff": np.where(bat["eff_pp_balls"] > 0, bat["w_pp_excess_runs"] * 100.0 / bat["eff_pp_balls"], np.nan),
                    "actual_bat_mid_balls": bat["mid_balls"],
                    "actual_bat_mid_sr_diff": np.where(bat["eff_mid_balls"] > 0, bat["w_mid_excess_runs"] * 100.0 / bat["eff_mid_balls"], np.nan),
                    "actual_bat_death_balls": bat["death_balls"],
                    "actual_bat_death_sr_diff": np.where(bat["eff_death_balls"] > 0, bat["w_death_excess_runs"] * 100.0 / bat["eff_death_balls"], np.nan),
                }
            )

        w_df = pd.DataFrame()
        if not bowl.empty:
            w_df = pd.DataFrame(
                {
                    "player_id": bowl["player_id"],
                    "target_season": s,
                    "actual_legal_balls_bowled": bowl["legal_balls"],
                    "actual_overs_bowled": bowl["legal_balls"] / 6.0,
                    "actual_bowler_wickets": bowl["bowler_wickets"],
                    "actual_bowl_raw_econ": np.where(bowl["legal_balls"] > 0, bowl["runs_conceded"] * 6.0 / bowl["legal_balls"], np.nan),
                    "actual_bowl_econ_saved": np.where(bowl["legal_balls"] > 0, bowl["runs_saved_above_context_avg"] * 6.0 / bowl["legal_balls"], np.nan),
                    "actual_bowl_wicket_rate": np.where(bowl["legal_balls"] > 0, bowl["bowler_wickets"] / bowl["legal_balls"], np.nan),
                    "actual_bowl_dot_rate": np.where(bowl["legal_balls"] > 0, bowl["bowler_dots"] / bowl["legal_balls"], np.nan),
                    "actual_bowl_boundary_conceded_rate": np.where(bowl["legal_balls"] > 0, bowl["boundaries_conceded"] / bowl["legal_balls"], np.nan),
                    "actual_bowl_pp_balls": bowl["pp_balls"],
                    "actual_bowl_pp_econ_saved": np.where(bowl["eff_pp_balls"] > 0, bowl["w_pp_runs_saved"] * 6.0 / bowl["eff_pp_balls"], np.nan),
                    "actual_bowl_mid_balls": bowl["mid_balls"],
                    "actual_bowl_mid_econ_saved": np.where(bowl["eff_mid_balls"] > 0, bowl["w_mid_runs_saved"] * 6.0 / bowl["eff_mid_balls"], np.nan),
                    "actual_bowl_death_balls": bowl["death_balls"],
                    "actual_bowl_death_econ_saved": np.where(bowl["eff_death_balls"] > 0, bowl["w_death_runs_saved"] * 6.0 / bowl["eff_death_balls"], np.nan),
                }
            )

        if not b_df.empty and not w_df.empty:
            m = b_df.merge(w_df, on=["player_id", "target_season"], how="outer")
        elif not b_df.empty:
            m = b_df
        else:
            m = w_df
        if not m.empty:
            skill_frames.append(m)

    skill_all = pd.concat(skill_frames, ignore_index=True) if skill_frames else pd.DataFrame()
    if app_df.empty:
        return skill_all
    merged = app_df.merge(skill_all, on=["player_id", "target_season"], how="outer")
    for c in ("actual_xi_matches", "actual_innings_batted", "actual_innings_bowled", "actual_balls_faced", "actual_legal_balls_bowled", "actual_overs_bowled", "actual_runs", "actual_bowler_wickets"):
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0.0)
    merged["appeared_in_ipl"] = (merged["actual_xi_matches"] > 0).astype(int)
    merged["used_as_bowler"] = (merged["actual_legal_balls_bowled"] > 0).astype(int)
    return merged
