"""Canonical cross-league player overlap audit across IPL, SMAT, and Men's T20Is."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from scout11.config import PROCESSED_DIR

MODEL_VERSION_ENGINE_B1 = "engine_b1_v1.0"

ICC_FULL_MEMBERS: tuple[str, ...] = (
    "India",
    "Australia",
    "England",
    "South Africa",
    "New Zealand",
    "Pakistan",
    "West Indies",
    "Sri Lanka",
    "Bangladesh",
    "Afghanistan",
    "Zimbabwe",
    "Ireland",
)


def build_player_competition_overlap(
    cutoff_date: str | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Build canonical player_competition_overlap table using Cricsheet player_id.

    Never joins on raw names. Supports an optional cutoff_date for leakage-free historical audits.
    """
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        date_filter_a = "WHERE a.match_date <= ?" if cutoff_date else ""
        date_filter_d = "AND d.match_date <= ?" if cutoff_date else ""
        params_a = [cutoff_date] if cutoff_date else []
        params_d = [cutoff_date] if cutoff_date else []
        fm_list_sql = ", ".join(f"'{t}'" for t in ICC_FULL_MEMBERS)

        query = f"""
        WITH app_comp AS (
            SELECT
                a.player_id,
                a.competition,
                MIN(a.match_date) AS first_date,
                MAX(a.match_date) AS last_date,
                COUNT(DISTINCT a.match_id) AS matches_xi,
                COUNT(DISTINCT a.season) AS seasons
            FROM player_match_appearances a
            {date_filter_a}
            GROUP BY a.player_id, a.competition
        ),
        bat_comp AS (
            SELECT
                d.batter_id AS player_id,
                d.competition,
                SUM(CASE WHEN d.is_batter_ball THEN 1 ELSE 0 END) AS balls_batted,
                SUM(d.runs_batter) AS runs_scored,
                MIN(d.match_date) AS first_bat_date
            FROM deliveries d
            WHERE NOT d.is_super_over AND d.batter_id IS NOT NULL {date_filter_d}
            GROUP BY d.batter_id, d.competition
        ),
        bowl_comp AS (
            SELECT
                d.bowler_id AS player_id,
                d.competition,
                SUM(CASE WHEN d.is_bowler_ball THEN 1 ELSE 0 END) AS balls_bowled,
                SUM(d.bowler_runs_conceded) AS runs_conceded,
                SUM(CASE WHEN d.is_bowler_wicket AND COALESCE(d.wicket_kind, '') NOT IN ('retired hurt', 'retired not out') THEN 1 ELSE 0 END) AS wickets,
                MIN(d.match_date) AS first_bowl_date
            FROM deliveries d
            WHERE NOT d.is_super_over AND d.bowler_id IS NOT NULL {date_filter_d}
            GROUP BY d.bowler_id, d.competition
        ),
        t20i_fm AS (
            SELECT
                a.player_id,
                MAX(CASE WHEN a.team IN ({fm_list_sql}) THEN 1 ELSE 0 END) AS is_t20i_full_member
            FROM player_match_appearances a
            WHERE a.competition = 't20s_male' {('AND a.match_date <= ?' if cutoff_date else '')}
            GROUP BY a.player_id
        ),
        all_pids AS (
            SELECT DISTINCT player_id FROM app_comp
            UNION
            SELECT DISTINCT player_id FROM bat_comp
            UNION
            SELECT DISTINCT player_id FROM bowl_comp
        ),
        pivoted AS (
            SELECT
                ap.player_id,
                COALESCE(p.unique_name, p.register_name, ap.player_id) AS player_name,
                MAX(CASE WHEN ac.competition = 'ipl' THEN 1 ELSE 0 END) = 1 AS has_ipl,
                MAX(CASE WHEN ac.competition = 'sma' THEN 1 ELSE 0 END) = 1 AS has_sma,
                MAX(CASE WHEN ac.competition = 't20s_male' THEN 1 ELSE 0 END) = 1 AS has_t20i,
                STRING_AGG(DISTINCT ac.competition, ',' ORDER BY ac.competition) AS competitions_played,

                -- IPL summary
                MIN(CASE WHEN ac.competition = 'ipl' THEN ac.first_date END) AS ipl_first_date,
                MAX(CASE WHEN ac.competition = 'ipl' THEN ac.last_date END) AS ipl_last_date,
                COALESCE(MAX(CASE WHEN ac.competition = 'ipl' THEN ac.matches_xi END), 0) AS ipl_matches,
                COALESCE(MAX(CASE WHEN ac.competition = 'ipl' THEN ac.seasons END), 0) AS ipl_seasons,
                COALESCE(MAX(CASE WHEN bc.competition = 'ipl' THEN bc.balls_batted END), 0) AS ipl_balls_batted,
                COALESCE(MAX(CASE WHEN bc.competition = 'ipl' THEN bc.runs_scored END), 0) AS ipl_runs,
                COALESCE(MAX(CASE WHEN wc.competition = 'ipl' THEN wc.balls_bowled END), 0) AS ipl_balls_bowled,
                COALESCE(MAX(CASE WHEN wc.competition = 'ipl' THEN wc.wickets END), 0) AS ipl_wickets,

                -- SMAT summary
                MIN(CASE WHEN ac.competition = 'sma' THEN ac.first_date END) AS sma_first_date,
                MAX(CASE WHEN ac.competition = 'sma' THEN ac.last_date END) AS sma_last_date,
                COALESCE(MAX(CASE WHEN ac.competition = 'sma' THEN ac.matches_xi END), 0) AS sma_matches,
                COALESCE(MAX(CASE WHEN ac.competition = 'sma' THEN ac.seasons END), 0) AS sma_seasons,
                COALESCE(MAX(CASE WHEN bc.competition = 'sma' THEN bc.balls_batted END), 0) AS sma_balls_batted,
                COALESCE(MAX(CASE WHEN bc.competition = 'sma' THEN bc.runs_scored END), 0) AS sma_runs,
                COALESCE(MAX(CASE WHEN wc.competition = 'sma' THEN wc.balls_bowled END), 0) AS sma_balls_bowled,
                COALESCE(MAX(CASE WHEN wc.competition = 'sma' THEN wc.wickets END), 0) AS sma_wickets,

                -- T20I summary
                MIN(CASE WHEN ac.competition = 't20s_male' THEN ac.first_date END) AS t20i_first_date,
                MAX(CASE WHEN ac.competition = 't20s_male' THEN ac.last_date END) AS t20i_last_date,
                COALESCE(MAX(CASE WHEN ac.competition = 't20s_male' THEN ac.matches_xi END), 0) AS t20i_matches,
                COALESCE(MAX(CASE WHEN ac.competition = 't20s_male' THEN ac.seasons END), 0) AS t20i_seasons,
                COALESCE(MAX(CASE WHEN bc.competition = 't20s_male' THEN bc.balls_batted END), 0) AS t20i_balls_batted,
                COALESCE(MAX(CASE WHEN bc.competition = 't20s_male' THEN bc.runs_scored END), 0) AS t20i_runs,
                COALESCE(MAX(CASE WHEN wc.competition = 't20s_male' THEN wc.balls_bowled END), 0) AS t20i_balls_bowled,
                COALESCE(MAX(CASE WHEN wc.competition = 't20s_male' THEN wc.wickets END), 0) AS t20i_wickets
            FROM all_pids ap
            LEFT JOIN players p ON ap.player_id = p.player_id
            LEFT JOIN app_comp ac ON ap.player_id = ac.player_id
            LEFT JOIN bat_comp bc ON ap.player_id = bc.player_id AND ac.competition = bc.competition
            LEFT JOIN bowl_comp wc ON ap.player_id = wc.player_id AND ac.competition = wc.competition
            GROUP BY ap.player_id, player_name
        ),
        pre_ipl_balls AS (
            SELECT
                pv.player_id,
                SUM(CASE WHEN d.competition = 'sma' AND d.match_date < pv.ipl_first_date AND d.batter_id = pv.player_id AND d.is_batter_ball THEN 1 ELSE 0 END) AS pre_ipl_sma_bat_balls,
                SUM(CASE WHEN d.competition = 'sma' AND d.match_date < pv.ipl_first_date AND d.bowler_id = pv.player_id AND d.is_bowler_ball THEN 1 ELSE 0 END) AS pre_ipl_sma_bowl_balls,
                SUM(CASE WHEN d.competition = 't20s_male' AND d.match_date < pv.ipl_first_date AND d.batter_id = pv.player_id AND d.is_batter_ball THEN 1 ELSE 0 END) AS pre_ipl_t20i_bat_balls,
                SUM(CASE WHEN d.competition = 't20s_male' AND d.match_date < pv.ipl_first_date AND d.bowler_id = pv.player_id AND d.is_bowler_ball THEN 1 ELSE 0 END) AS pre_ipl_t20i_bowl_balls
            FROM pivoted pv
            JOIN deliveries d
              ON (d.batter_id = pv.player_id OR d.bowler_id = pv.player_id)
             AND d.competition IN ('sma', 't20s_male')
             AND NOT d.is_super_over
             {date_filter_d}
            WHERE pv.has_ipl
            GROUP BY pv.player_id
        )
        SELECT
            pv.*,
            COALESCE(fm.is_t20i_full_member, 0) = 1 AS t20i_full_member_flag,
            (pv.has_ipl AND pv.has_sma AND pv.sma_first_date < pv.ipl_first_date) AS sma_before_ipl,
            (pv.has_ipl AND pv.has_t20i AND pv.t20i_first_date < pv.ipl_first_date) AS t20i_before_ipl,
            (pv.has_ipl AND pv.has_sma AND pv.has_t20i) AS in_all_three,
            COALESCE(pre.pre_ipl_sma_bat_balls, 0) AS pre_ipl_sma_bat_balls,
            COALESCE(pre.pre_ipl_sma_bowl_balls, 0) AS pre_ipl_sma_bowl_balls,
            COALESCE(pre.pre_ipl_t20i_bat_balls, 0) AS pre_ipl_t20i_bat_balls,
            COALESCE(pre.pre_ipl_t20i_bowl_balls, 0) AS pre_ipl_t20i_bowl_balls,
            (pv.ipl_balls_batted >= 40 AND pv.sma_balls_batted >= 40) AS sufficient_bat_ipl_sma,
            (pv.ipl_balls_bowled >= 48 AND pv.sma_balls_bowled >= 48) AS sufficient_bowl_ipl_sma,
            (pv.ipl_balls_batted >= 40 AND pv.t20i_balls_batted >= 40) AS sufficient_bat_ipl_t20i,
            (pv.ipl_balls_bowled >= 48 AND pv.t20i_balls_bowled >= 48) AS sufficient_bowl_ipl_t20i,
            ? AS cutoff_date,
            ? AS model_version
        FROM pivoted pv
        LEFT JOIN t20i_fm fm ON pv.player_id = fm.player_id
        LEFT JOIN pre_ipl_balls pre ON pv.player_id = pre.player_id
        ORDER BY pv.player_id;
        """
        all_params = [*params_a, *params_d, *params_d, *params_a, *params_d, cutoff_date, MODEL_VERSION_ENGINE_B1]
        return con.execute(query, all_params).fetchdf()
    finally:
        con.close()


def summarize_overlap(overlap_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary counts from player_competition_overlap."""
    return {
        "total_canonical_players": int(len(overlap_df)),
        "ipl_players": int(overlap_df["has_ipl"].sum()),
        "sma_players": int(overlap_df["has_sma"].sum()),
        "t20i_players": int(overlap_df["has_t20i"].sum()),
        "both_ipl_and_sma": int((overlap_df["has_ipl"] & overlap_df["has_sma"]).sum()),
        "both_ipl_and_t20i": int((overlap_df["has_ipl"] & overlap_df["has_t20i"]).sum()),
        "both_sma_and_t20i": int((overlap_df["has_sma"] & overlap_df["has_t20i"]).sum()),
        "all_three_competitions": int(overlap_df["in_all_three"].sum()),
        "sma_subsequently_in_ipl": int(overlap_df["sma_before_ipl"].sum()),
        "t20i_subsequently_in_ipl": int(overlap_df["t20i_before_ipl"].sum()),
        "sufficient_bat_ipl_sma_40b": int(overlap_df["sufficient_bat_ipl_sma"].sum()),
        "sufficient_bowl_ipl_sma_48b": int(overlap_df["sufficient_bowl_ipl_sma"].sum()),
        "sufficient_bat_ipl_t20i_40b": int(overlap_df["sufficient_bat_ipl_t20i"].sum()),
        "sufficient_bowl_ipl_t20i_48b": int(overlap_df["sufficient_bowl_ipl_t20i"].sum()),
        "sma_prior_bat_40b_each": int(((overlap_df["pre_ipl_sma_bat_balls"] >= 40) & (overlap_df["ipl_balls_batted"] >= 40)).sum()),
        "sma_prior_bowl_48b_each": int(((overlap_df["pre_ipl_sma_bowl_balls"] >= 48) & (overlap_df["ipl_balls_bowled"] >= 48)).sum()),
        "t20i_prior_bat_40b_each": int(((overlap_df["pre_ipl_t20i_bat_balls"] >= 40) & (overlap_df["ipl_balls_batted"] >= 40)).sum()),
        "t20i_prior_bowl_48b_each": int(((overlap_df["pre_ipl_t20i_bowl_balls"] >= 48) & (overlap_df["ipl_balls_bowled"] >= 48)).sum()),
    }
