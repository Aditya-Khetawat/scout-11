"""Leakage-safe behavioral, context-adjusted, and consistency feature extraction for Engine A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR

MODEL_VERSION_ENGINE_A = "engine_a_v1.0"


@dataclass
class ExtractedPlayerFeatures:
    """Container for extracted Engine A behavioral features and competition context constants."""

    batting: pd.DataFrame
    bowling: pd.DataFrame
    appearances: pd.DataFrame
    marginal_wicket_runs: float
    effective_cutoff_date: str | None


def _build_scope_filter(
    alias: str,
    competition: str,
    season_from: str | None,
    season_to: str | None,
    cutoff_date: str | None,
    window_days: int | None,
    resolved_cutoff: str | None,
) -> tuple[str, list[object]]:
    filters = [f"NOT {alias}.is_super_over"]
    params: list[object] = []

    if competition == "all":
        pass
    elif competition == "domestic_t20":
        filters.append(f"{alias}.competition IN ('sma')")
    elif competition == "franchise_t20":
        filters.append(f"{alias}.competition IN ('ipl', 'bbl', 'psl', 'cpl', 'sat', 'ilt', 'mlc', 'bpl', 'lpl')")
    else:
        filters.append(f"{alias}.competition = ?")
        params.append(competition)

    if season_from is not None:
        filters.append(f"{alias}.season >= ?")
        params.append(season_from)
    if season_to is not None:
        filters.append(f"{alias}.season <= ?")
        params.append(season_to)
    if cutoff_date is not None:
        filters.append(f"{alias}.match_date <= ?")
        params.append(cutoff_date)
    if window_days is not None and resolved_cutoff is not None:
        filters.append(
            f"TRY_CAST({alias}.match_date AS DATE) > (TRY_CAST(? AS DATE) - CAST(? AS INTEGER))"
        )
        params.extend([resolved_cutoff, int(window_days)])

    return " AND ".join(filters), params


def _resolve_cutoff_date(
    con: duckdb.DuckDBPyConnection,
    competition: str,
    season_from: str | None,
    season_to: str | None,
    cutoff_date: str | None,
) -> str | None:
    if cutoff_date is not None:
        return cutoff_date
    where_sql, params = _build_scope_filter(
        alias="d",
        competition=competition,
        season_from=season_from,
        season_to=season_to,
        cutoff_date=None,
        window_days=None,
        resolved_cutoff=None,
    )
    row = con.execute(
        f"SELECT MAX(d.match_date) FROM deliveries d WHERE {where_sql}",
        params,
    ).fetchone()
    return str(row[0]) if row and row[0] is not None else None


def _estimate_marginal_wicket_runs(
    con: duckdb.DuckDBPyConnection,
    where_sql: str,
    params: list[object],
) -> float:
    """Estimate empirical 1st-innings marginal run cost of a wicket in the scoped window."""
    query = f"""
    WITH scoped AS (
        SELECT d.*
        FROM deliveries d
        WHERE {where_sql} AND d.innings = 1
    ),
    completed_inn1 AS (
        SELECT match_id, MAX(innings_runs_after) AS final_runs
        FROM scoped
        GROUP BY match_id
        HAVING MAX(over_idx) >= 18
    ),
    states AS (
        SELECT
            s.over_idx,
            s.innings_wickets_before AS w,
            (c.final_runs - s.innings_runs_before) AS rem_runs
        FROM scoped s
        JOIN completed_inn1 c ON s.match_id = c.match_id
        WHERE s.is_legal_ball AND s.innings_wickets_before <= 7
    ),
    by_ow AS (
        SELECT over_idx, w, AVG(rem_runs) AS exp_rem, COUNT(*) AS n
        FROM states
        GROUP BY over_idx, w
        HAVING COUNT(*) >= 15
    )
    SELECT
        SUM((a.exp_rem - b.exp_rem) * LEAST(a.n, b.n)) * 1.0 / NULLIF(SUM(LEAST(a.n, b.n)), 0)
    FROM by_ow a
    JOIN by_ow b ON a.over_idx = b.over_idx AND b.w = a.w + 1;
    """
    row = con.execute(query, params).fetchone()
    if row and row[0] is not None and np.isfinite(row[0]) and 2.0 <= float(row[0]) <= 12.0:
        return round(float(row[0]), 3)
    return 5.5


def extract_player_features(
    competition: str = "ipl",
    season_from: str | None = None,
    season_to: str | None = None,
    cutoff_date: str | None = None,
    window_days: int | None = None,
    half_life_days: float | None = None,
    db_path: Path | None = None,
) -> ExtractedPlayerFeatures:
    """Extract behavioral, context-adjusted, and sample-size features up to cutoff_date."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        resolved_cutoff = _resolve_cutoff_date(con, competition, season_from, season_to, cutoff_date)
        where_sql, params = _build_scope_filter(
            alias="d",
            competition=competition,
            season_from=season_from,
            season_to=season_to,
            cutoff_date=cutoff_date,
            window_days=window_days,
            resolved_cutoff=resolved_cutoff,
        )

        # Context baseline covers full history up to cutoff_date (without short window truncation)
        ctx_where_sql, ctx_params = _build_scope_filter(
            alias="d",
            competition=competition,
            season_from=season_from,
            season_to=season_to,
            cutoff_date=cutoff_date,
            window_days=None,
            resolved_cutoff=resolved_cutoff,
        )

        marginal_wicket_runs = _estimate_marginal_wicket_runs(con, ctx_where_sql, ctx_params)

        ref_date_sql = f"TRY_CAST('{resolved_cutoff}' AS DATE)" if resolved_cutoff else "CURRENT_DATE"
        if half_life_days is not None and half_life_days > 0:
            decay_expr = (
                f"POWER(0.5, GREATEST(0, DATE_DIFF('day', TRY_CAST(d.match_date AS DATE), {ref_date_sql})) / {float(half_life_days)})"
            )
        else:
            decay_expr = "1.0"

        # 1. Context-adjusted delivery table materialized temporarily in-memory via CTEs
        # Batting features query
        bat_query = f"""
        WITH ctx_deliveries AS (
            SELECT
                d.*,
                m.venue,
                CASE
                    WHEN d.innings_wickets_before <= 1 THEN '0_1'
                    WHEN d.innings_wickets_before <= 3 THEN '2_3'
                    WHEN d.innings_wickets_before <= 5 THEN '4_5'
                    ELSE '6_plus'
                END AS wickets_band,
                LEAST(d.innings, 2) AS innings_band
            FROM deliveries d
            LEFT JOIN matches m ON d.match_id = m.match_id
            WHERE {ctx_where_sql}
        ),
        phase_base AS (
            SELECT
                competition,
                season,
                phase,
                SUM(CASE WHEN is_batter_ball THEN runs_batter ELSE 0 END) * 1.0
                    / NULLIF(SUM(CASE WHEN is_batter_ball THEN 1 ELSE 0 END), 0) AS phase_rpb
            FROM ctx_deliveries
            GROUP BY competition, season, phase
        ),
        state_base AS (
            SELECT
                c.competition,
                c.season,
                c.phase,
                c.innings_band,
                c.wickets_band,
                SUM(CASE WHEN c.is_batter_ball THEN 1 ELSE 0 END) AS cell_n,
                SUM(CASE WHEN c.is_batter_ball THEN c.runs_batter ELSE 0 END) AS cell_runs,
                ANY_VALUE(pb.phase_rpb) AS phase_rpb,
                (SUM(CASE WHEN c.is_batter_ball THEN c.runs_batter ELSE 0 END) + 100.0 * ANY_VALUE(pb.phase_rpb))
                    / NULLIF(SUM(CASE WHEN c.is_batter_ball THEN 1 ELSE 0 END) + 100.0, 0) AS exp_rpb_state
            FROM ctx_deliveries c
            JOIN phase_base pb
              ON c.competition = pb.competition AND c.season = pb.season AND c.phase = pb.phase
            GROUP BY c.competition, c.season, c.phase, c.innings_band, c.wickets_band
        ),
        venue_adj AS (
            SELECT
                c.venue,
                SUM(CASE WHEN c.is_batter_ball THEN c.runs_batter - sb.exp_rpb_state ELSE 0 END)
                    / NULLIF(SUM(CASE WHEN c.is_batter_ball THEN 1 ELSE 0 END) + 1200.0, 0) AS venue_rpb_offset
            FROM ctx_deliveries c
            JOIN state_base sb
              ON c.competition = sb.competition
             AND c.season = sb.season
             AND c.phase = sb.phase
             AND c.innings_band = sb.innings_band
             AND c.wickets_band = sb.wickets_band
            WHERE c.venue IS NOT NULL
            GROUP BY c.venue
        ),
        scoped_bat_balls AS (
            SELECT
                d.*,
                m.venue,
                COALESCE(p.unique_name, p.register_name, d.batter) AS player_name,
                {decay_expr} AS recency_w,
                GREATEST(0.25, sb.exp_rpb_state + COALESCE(va.venue_rpb_offset, 0.0)) AS exp_rpb
            FROM deliveries d
            LEFT JOIN matches m ON d.match_id = m.match_id
            LEFT JOIN players p ON d.batter_id = p.player_id
            JOIN state_base sb
              ON d.competition = sb.competition
             AND d.season = sb.season
             AND d.phase = sb.phase
             AND LEAST(d.innings, 2) = sb.innings_band
             AND (
                CASE
                    WHEN d.innings_wickets_before <= 1 THEN '0_1'
                    WHEN d.innings_wickets_before <= 3 THEN '2_3'
                    WHEN d.innings_wickets_before <= 5 THEN '4_5'
                    ELSE '6_plus'
                END
             ) = sb.wickets_band
            LEFT JOIN venue_adj va ON m.venue = va.venue
            WHERE {where_sql}
        ),
        -- Exact batting entry position via first appearance as striker OR non-striker
        raw_appearances AS (
            SELECT match_id, innings, batter_id AS player_id, over_idx, ball_in_over, phase, match_date, season
            FROM scoped_bat_balls WHERE batter_id IS NOT NULL
            UNION ALL
            SELECT match_id, innings, non_striker_id AS player_id, over_idx, ball_in_over, phase, match_date, season
            FROM scoped_bat_balls WHERE non_striker_id IS NOT NULL
        ),
        first_seen AS (
            SELECT
                match_id,
                innings,
                player_id,
                MIN(over_idx * 100 + ball_in_over) AS first_seq,
                ARG_MIN(phase, over_idx * 100 + ball_in_over) AS entry_phase
            FROM raw_appearances
            GROUP BY match_id, innings, player_id
        ),
        entry_positions AS (
            SELECT
                f.match_id,
                f.innings,
                f.player_id,
                f.entry_phase,
                CASE
                    WHEN f.first_seq = MIN(f.first_seq) OVER (PARTITION BY f.match_id, f.innings) THEN 1.5
                    ELSE 1.0 + DENSE_RANK() OVER (PARTITION BY f.match_id, f.innings ORDER BY f.first_seq)
                END AS entry_pos,
                CASE
                    WHEN f.first_seq = MIN(f.first_seq) OVER (PARTITION BY f.match_id, f.innings) THEN 1
                    ELSE 0
                END AS is_opener_inn
            FROM first_seen f
        ),
        entry_agg AS (
            SELECT
                player_id,
                COUNT(*) AS innings_entered,
                AVG(entry_pos) AS avg_entry_pos,
                COALESCE(STDDEV_SAMP(entry_pos), 0.0) AS std_entry_pos,
                AVG(is_opener_inn * 1.0) AS pct_open,
                AVG(CASE WHEN entry_phase = 'powerplay' THEN 1.0 ELSE 0.0 END) AS pct_enter_pp,
                AVG(CASE WHEN entry_phase = 'middle' THEN 1.0 ELSE 0.0 END) AS pct_enter_mid,
                AVG(CASE WHEN entry_phase = 'death' THEN 1.0 ELSE 0.0 END) AS pct_enter_death
            FROM entry_positions
            GROUP BY player_id
        ),
        official_outs AS (
            SELECT
                d.player_out_id AS player_id,
                COUNT(*) AS official_outs,
                SUM({decay_expr}) AS w_official_outs
            FROM deliveries d
            WHERE {where_sql}
              AND d.is_wicket
              AND d.player_out_id IS NOT NULL
              AND COALESCE(d.wicket_kind, '') NOT IN ('retired hurt', 'retired not out')
            GROUP BY d.player_out_id
        ),
        innings_resids AS (
            SELECT
                batter_id AS player_id,
                match_id,
                innings,
                SUM(CASE WHEN is_batter_ball THEN 1 ELSE 0 END) AS inn_balls,
                SUM(CASE WHEN is_batter_ball THEN (runs_batter - exp_rpb) ELSE 0.0 END) * 100.0
                    / NULLIF(SUM(CASE WHEN is_batter_ball THEN 1 ELSE 0 END), 0) AS inn_sr_diff
            FROM scoped_bat_balls
            GROUP BY batter_id, match_id, innings
            HAVING SUM(CASE WHEN is_batter_ball THEN 1 ELSE 0 END) >= 5
        ),
        consistency_agg AS (
            SELECT
                player_id,
                COUNT(*) AS consistency_innings_n,
                STDDEV_SAMP(inn_sr_diff) AS innings_sr_resid_std
            FROM innings_resids
            GROUP BY player_id
        ),
        bat_agg AS (
            SELECT
                s.batter_id AS player_id,
                ANY_VALUE(s.player_name) AS player_name,
                COUNT(DISTINCT s.match_id) AS matches_batted,
                COUNT(DISTINCT s.season) AS seasons_batted,
                MIN(s.match_date) AS first_bat_date,
                MAX(s.match_date) AS last_bat_date,
                SUM(CASE WHEN s.is_batter_ball THEN 1 ELSE 0 END) AS balls_faced,
                SUM(CASE WHEN s.is_batter_ball THEN s.recency_w ELSE 0.0 END) AS eff_balls_faced,
                SUM(s.runs_batter) AS runs,
                SUM(s.runs_batter * s.recency_w) AS w_runs,
                SUM(CASE WHEN s.is_four THEN 1 ELSE 0 END) AS fours,
                SUM(CASE WHEN s.is_six THEN 1 ELSE 0 END) AS sixes,
                SUM(CASE WHEN (s.is_four OR s.is_six) THEN s.recency_w ELSE 0.0 END) AS w_boundaries,
                SUM(CASE WHEN s.is_batter_ball AND s.runs_batter = 0 THEN 1 ELSE 0 END) AS batter_dots,
                SUM(CASE WHEN s.is_batter_ball AND s.runs_batter = 0 THEN s.recency_w ELSE 0.0 END) AS w_batter_dots,
                SUM(CASE WHEN s.is_batter_ball THEN (s.runs_batter - s.exp_rpb) ELSE 0.0 END) AS runs_above_context_avg,
                SUM(CASE WHEN s.is_batter_ball THEN (s.runs_batter - s.exp_rpb) * s.recency_w ELSE 0.0 END) AS w_runs_above_context,
                -- Phase splits
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_batter_ball THEN 1 ELSE 0 END) AS pp_balls,
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_batter_ball THEN s.recency_w ELSE 0.0 END) AS eff_pp_balls,
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_batter_ball THEN (s.runs_batter - s.exp_rpb) * s.recency_w ELSE 0.0 END) AS w_pp_excess_runs,
                SUM(CASE WHEN s.phase = 'powerplay' THEN s.runs_batter ELSE 0 END) AS pp_runs,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_batter_ball THEN 1 ELSE 0 END) AS mid_balls,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_batter_ball THEN s.recency_w ELSE 0.0 END) AS eff_mid_balls,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_batter_ball THEN (s.runs_batter - s.exp_rpb) * s.recency_w ELSE 0.0 END) AS w_mid_excess_runs,
                SUM(CASE WHEN s.phase = 'middle' THEN s.runs_batter ELSE 0 END) AS mid_runs,
                SUM(CASE WHEN s.phase = 'death' AND s.is_batter_ball THEN 1 ELSE 0 END) AS death_balls,
                SUM(CASE WHEN s.phase = 'death' AND s.is_batter_ball THEN s.recency_w ELSE 0.0 END) AS eff_death_balls,
                SUM(CASE WHEN s.phase = 'death' AND s.is_batter_ball THEN (s.runs_batter - s.exp_rpb) * s.recency_w ELSE 0.0 END) AS w_death_excess_runs,
                SUM(CASE WHEN s.phase = 'death' THEN s.runs_batter ELSE 0 END) AS death_runs
            FROM scoped_bat_balls s
            WHERE s.batter_id IS NOT NULL
            GROUP BY s.batter_id
        ),
        ball_var AS (
            SELECT
                VAR_SAMP(CASE WHEN is_batter_ball THEN runs_batter - exp_rpb END) AS resid_ball_var,
                VAR_SAMP(CASE WHEN is_batter_ball AND phase='powerplay' THEN runs_batter - exp_rpb END) AS pp_ball_var,
                VAR_SAMP(CASE WHEN is_batter_ball AND phase='middle' THEN runs_batter - exp_rpb END) AS mid_ball_var,
                VAR_SAMP(CASE WHEN is_batter_ball AND phase='death' THEN runs_batter - exp_rpb END) AS death_ball_var
            FROM scoped_bat_balls
        )
        SELECT
            b.*,
            GREATEST(COALESCE(ea.innings_entered, b.matches_batted), b.matches_batted) AS innings_batted,
            ea.avg_entry_pos,
            ea.std_entry_pos,
            ea.pct_open,
            ea.pct_enter_pp,
            ea.pct_enter_mid,
            ea.pct_enter_death,
            COALESCE(oo.official_outs, 0) AS official_outs,
            COALESCE(oo.w_official_outs, 0.0) AS w_official_outs,
            GREATEST(GREATEST(COALESCE(ea.innings_entered, b.matches_batted), b.matches_batted) - COALESCE(oo.official_outs, 0), 0) AS not_outs,
            COALESCE(ca.consistency_innings_n, 0) AS consistency_innings_n,
            ca.innings_sr_resid_std,
            bv.resid_ball_var,
            bv.pp_ball_var,
            bv.mid_ball_var,
            bv.death_ball_var
        FROM bat_agg b
        LEFT JOIN entry_agg ea ON b.player_id = ea.player_id
        LEFT JOIN official_outs oo ON b.player_id = oo.player_id
        LEFT JOIN consistency_agg ca ON b.player_id = ca.player_id
        CROSS JOIN ball_var bv
        ORDER BY b.player_id;
        """
        bat_df = con.execute(bat_query, [*ctx_params, *params, *params]).fetchdf()

        # Bowling features query
        bowl_query = f"""
        WITH ctx_deliveries AS (
            SELECT
                d.*,
                m.venue,
                CASE
                    WHEN d.innings_wickets_before <= 1 THEN '0_1'
                    WHEN d.innings_wickets_before <= 3 THEN '2_3'
                    WHEN d.innings_wickets_before <= 5 THEN '4_5'
                    ELSE '6_plus'
                END AS wickets_band,
                LEAST(d.innings, 2) AS innings_band
            FROM deliveries d
            LEFT JOIN matches m ON d.match_id = m.match_id
            WHERE {ctx_where_sql}
        ),
        phase_base AS (
            SELECT
                competition,
                season,
                phase,
                SUM(bowler_runs_conceded) * 1.0
                    / NULLIF(SUM(CASE WHEN is_bowler_ball THEN 1 ELSE 0 END), 0) AS phase_brpb
            FROM ctx_deliveries
            GROUP BY competition, season, phase
        ),
        state_base AS (
            SELECT
                c.competition,
                c.season,
                c.phase,
                c.innings_band,
                c.wickets_band,
                ANY_VALUE(pb.phase_brpb) AS phase_brpb,
                (SUM(c.bowler_runs_conceded) + 100.0 * ANY_VALUE(pb.phase_brpb))
                    / NULLIF(SUM(CASE WHEN c.is_bowler_ball THEN 1 ELSE 0 END) + 100.0, 0) AS exp_brpb_state
            FROM ctx_deliveries c
            JOIN phase_base pb
              ON c.competition = pb.competition AND c.season = pb.season AND c.phase = pb.phase
            GROUP BY c.competition, c.season, c.phase, c.innings_band, c.wickets_band
        ),
        venue_adj AS (
            SELECT
                c.venue,
                SUM(c.bowler_runs_conceded - CASE WHEN c.is_bowler_ball THEN sb.exp_brpb_state ELSE 0.0 END)
                    / NULLIF(SUM(CASE WHEN c.is_bowler_ball THEN 1 ELSE 0 END) + 1200.0, 0) AS venue_brpb_offset
            FROM ctx_deliveries c
            JOIN state_base sb
              ON c.competition = sb.competition
             AND c.season = sb.season
             AND c.phase = sb.phase
             AND c.innings_band = sb.innings_band
             AND c.wickets_band = sb.wickets_band
            WHERE c.venue IS NOT NULL
            GROUP BY c.venue
        ),
        scoped_bowl_balls AS (
            SELECT
                d.*,
                m.venue,
                COALESCE(p.unique_name, p.register_name, d.bowler) AS player_name,
                {decay_expr} AS recency_w,
                GREATEST(0.25, sb.exp_brpb_state + COALESCE(va.venue_brpb_offset, 0.0)) AS exp_brpb,
                (CASE WHEN d.is_bowler_ball THEN GREATEST(0.25, sb.exp_brpb_state + COALESCE(va.venue_brpb_offset, 0.0)) ELSE 0.0 END)
                    - d.bowler_runs_conceded AS runs_saved_delivery
            FROM deliveries d
            LEFT JOIN matches m ON d.match_id = m.match_id
            LEFT JOIN players p ON d.bowler_id = p.player_id
            JOIN state_base sb
              ON d.competition = sb.competition
             AND d.season = sb.season
             AND d.phase = sb.phase
             AND LEAST(d.innings, 2) = sb.innings_band
             AND (
                CASE
                    WHEN d.innings_wickets_before <= 1 THEN '0_1'
                    WHEN d.innings_wickets_before <= 3 THEN '2_3'
                    WHEN d.innings_wickets_before <= 5 THEN '4_5'
                    ELSE '6_plus'
                END
             ) = sb.wickets_band
            LEFT JOIN venue_adj va ON m.venue = va.venue
            WHERE {where_sql}
        ),
        match_new_ball AS (
            SELECT
                bowler_id,
                match_id,
                innings,
                MAX(CASE WHEN over_idx IN (0, 1) THEN 1 ELSE 0 END) AS bowled_new_ball
            FROM scoped_bowl_balls
            WHERE bowler_id IS NOT NULL
            GROUP BY bowler_id, match_id, innings
        ),
        new_ball_agg AS (
            SELECT
                bowler_id,
                COUNT(*) AS innings_bowled,
                AVG(bowled_new_ball * 1.0) AS pct_new_ball
            FROM match_new_ball
            GROUP BY bowler_id
        ),
        bowl_agg AS (
            SELECT
                s.bowler_id AS player_id,
                ANY_VALUE(s.player_name) AS player_name,
                COUNT(DISTINCT s.match_id) AS matches_bowled,
                COUNT(DISTINCT s.season) AS seasons_bowled,
                MIN(s.match_date) AS first_bowl_date,
                MAX(s.match_date) AS last_bowl_date,
                SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END) AS legal_balls,
                SUM(CASE WHEN s.is_bowler_ball THEN s.recency_w ELSE 0.0 END) AS eff_legal_balls,
                SUM(s.bowler_runs_conceded) AS runs_conceded,
                SUM(s.bowler_runs_conceded * s.recency_w) AS w_runs_conceded,
                SUM(CASE WHEN s.is_bowler_wicket AND COALESCE(s.wicket_kind, '') NOT IN ('retired hurt', 'retired not out') THEN 1 ELSE 0 END) AS bowler_wickets,
                SUM(CASE WHEN s.is_bowler_wicket AND COALESCE(s.wicket_kind, '') NOT IN ('retired hurt', 'retired not out') THEN s.recency_w ELSE 0.0 END) AS w_bowler_wickets,
                SUM(CASE WHEN s.is_dot_legal THEN 1 ELSE 0 END) AS bowler_dots,
                SUM(CASE WHEN s.is_dot_legal THEN s.recency_w ELSE 0.0 END) AS w_bowler_dots,
                SUM(CASE WHEN (s.is_four OR s.is_six) THEN 1 ELSE 0 END) AS boundaries_conceded,
                SUM(CASE WHEN (s.is_four OR s.is_six) THEN s.recency_w ELSE 0.0 END) AS w_boundaries_conceded,
                SUM(s.runs_saved_delivery) AS runs_saved_above_context_avg,
                SUM(s.runs_saved_delivery * s.recency_w) AS w_runs_saved_above_context,
                -- Phase splits
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS pp_balls,
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_bowler_ball THEN s.recency_w ELSE 0.0 END) AS eff_pp_balls,
                SUM(CASE WHEN s.phase = 'powerplay' THEN s.runs_saved_delivery * s.recency_w ELSE 0.0 END) AS w_pp_runs_saved,
                SUM(CASE WHEN s.phase = 'powerplay' THEN s.bowler_runs_conceded ELSE 0 END) AS pp_runs_conceded,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS mid_balls,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_bowler_ball THEN s.recency_w ELSE 0.0 END) AS eff_mid_balls,
                SUM(CASE WHEN s.phase = 'middle' THEN s.runs_saved_delivery * s.recency_w ELSE 0.0 END) AS w_mid_runs_saved,
                SUM(CASE WHEN s.phase = 'middle' THEN s.bowler_runs_conceded ELSE 0 END) AS mid_runs_conceded,
                SUM(CASE WHEN s.phase = 'death' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS death_balls,
                SUM(CASE WHEN s.phase = 'death' AND s.is_bowler_ball THEN s.recency_w ELSE 0.0 END) AS eff_death_balls,
                SUM(CASE WHEN s.phase = 'death' THEN s.runs_saved_delivery * s.recency_w ELSE 0.0 END) AS w_death_runs_saved,
                SUM(CASE WHEN s.phase = 'death' THEN s.bowler_runs_conceded ELSE 0 END) AS death_runs_conceded
            FROM scoped_bowl_balls s
            WHERE s.bowler_id IS NOT NULL
            GROUP BY s.bowler_id
        ),
        ball_var AS (
            SELECT
                VAR_SAMP(CASE WHEN is_bowler_ball THEN runs_saved_delivery END) AS resid_ball_var,
                VAR_SAMP(CASE WHEN is_bowler_ball AND phase='powerplay' THEN runs_saved_delivery END) AS pp_ball_var,
                VAR_SAMP(CASE WHEN is_bowler_ball AND phase='middle' THEN runs_saved_delivery END) AS mid_ball_var,
                VAR_SAMP(CASE WHEN is_bowler_ball AND phase='death' THEN runs_saved_delivery END) AS death_ball_var
            FROM scoped_bowl_balls
        )
        SELECT
            b.*,
            COALESCE(nb.innings_bowled, b.matches_bowled) AS innings_bowled,
            COALESCE(nb.pct_new_ball, 0.0) AS pct_new_ball,
            bv.resid_ball_var,
            bv.pp_ball_var,
            bv.mid_ball_var,
            bv.death_ball_var
        FROM bowl_agg b
        LEFT JOIN new_ball_agg nb ON b.player_id = nb.bowler_id
        CROSS JOIN ball_var bv
        ORDER BY b.player_id;
        """
        bowl_df = con.execute(bowl_query, [*ctx_params, *params]).fetchdf()

        # Playing XI involvement & opportunity rates
        app_where_sql, app_params = _build_scope_filter(
            alias="a",
            competition=competition,
            season_from=season_from,
            season_to=season_to,
            cutoff_date=cutoff_date,
            window_days=window_days,
            resolved_cutoff=resolved_cutoff,
        )
        # Note player_match_appearances has no is_super_over column; replace that predicate
        app_where_sql = app_where_sql.replace("NOT a.is_super_over AND ", "").replace("NOT a.is_super_over", "TRUE")
        app_query = f"""
        SELECT
            a.player_id,
            COALESCE(ANY_VALUE(p.unique_name), ANY_VALUE(p.register_name), ANY_VALUE(a.player_name)) AS player_name,
            COUNT(DISTINCT a.match_id) AS xi_matches,
            COUNT(DISTINCT a.season) AS xi_seasons,
            AVG(CASE WHEN a.batted THEN 1.0 ELSE 0.0 END) AS pct_matches_batted,
            AVG(CASE WHEN a.bowled THEN 1.0 ELSE 0.0 END) AS pct_matches_bowled,
            MIN(a.match_date) AS first_match_date,
            MAX(a.match_date) AS last_match_date
        FROM player_match_appearances a
        LEFT JOIN players p ON a.player_id = p.player_id
        WHERE {app_where_sql}
        GROUP BY a.player_id
        ORDER BY a.player_id;
        """
        app_df = con.execute(app_query, app_params).fetchdf()

        return ExtractedPlayerFeatures(
            batting=bat_df,
            bowling=bowl_df,
            appearances=app_df,
            marginal_wicket_runs=marginal_wicket_runs,
            effective_cutoff_date=resolved_cutoff,
        )
    finally:
        con.close()
