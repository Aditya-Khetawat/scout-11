"""Baseline Phase 2 batting & bowling metrics with phase and context splits."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from scout11.config import PROCESSED_DIR


def compute_batting_baselines(
    competition: str = "ipl",
    min_balls: int = 60,
    season_from: str | None = None,
    season_to: str | None = None,
    cutoff_date: str | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Compute overall and phase-adjusted batting baselines for regulation T20 deliveries."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        filters = ["d.competition = ?", "NOT d.is_super_over"]
        params: list[str] = [competition]
        if season_from is not None:
            filters.append("d.season >= ?")
            params.append(season_from)
        if season_to is not None:
            filters.append("d.season <= ?")
            params.append(season_to)
        if cutoff_date is not None:
            filters.append("d.match_date <= ?")
            params.append(cutoff_date)
        where_sql = " AND ".join(filters)

        query = f"""
        WITH scoped AS (
            SELECT
                d.*,
                COALESCE(p.unique_name, p.register_name, d.batter) AS player_name
            FROM deliveries d
            LEFT JOIN players p ON d.batter_id = p.player_id
            WHERE {where_sql}
        ),
        phase_bench AS (
            SELECT
                season,
                phase,
                SUM(runs_batter) * 100.0 / NULLIF(SUM(CASE WHEN is_batter_ball THEN 1 ELSE 0 END), 0) AS bench_sr
            FROM scoped
            GROUP BY season, phase
        ),
        batter_deliveries AS (
            SELECT
                s.batter_id AS player_id,
                ANY_VALUE(s.player_name) AS player_name,
                COUNT(DISTINCT s.match_id) AS matches_batted,
                SUM(CASE WHEN s.is_batter_ball THEN 1 ELSE 0 END) AS balls_faced,
                SUM(s.runs_batter) AS runs,
                SUM(CASE WHEN s.is_four THEN 1 ELSE 0 END) AS fours,
                SUM(CASE WHEN s.is_six THEN 1 ELSE 0 END) AS sixes,
                SUM(CASE WHEN s.is_batter_ball AND s.runs_batter = 0 THEN 1 ELSE 0 END) AS dot_balls,
                SUM(CASE WHEN s.phase = 'powerplay' AND s.is_batter_ball THEN 1 ELSE 0 END) AS pp_balls,
                SUM(CASE WHEN s.phase = 'powerplay' THEN s.runs_batter ELSE 0 END) AS pp_runs,
                SUM(CASE WHEN s.phase = 'middle' AND s.is_batter_ball THEN 1 ELSE 0 END) AS mid_balls,
                SUM(CASE WHEN s.phase = 'middle' THEN s.runs_batter ELSE 0 END) AS mid_runs,
                SUM(CASE WHEN s.phase = 'death' AND s.is_batter_ball THEN 1 ELSE 0 END) AS death_balls,
                SUM(CASE WHEN s.phase = 'death' THEN s.runs_batter ELSE 0 END) AS death_runs,
                SUM(CASE WHEN s.is_batter_ball THEN pb.bench_sr / 100.0 ELSE 0.0 END) AS expected_runs_phase_season
            FROM scoped s
            JOIN phase_bench pb ON s.season = pb.season AND s.phase = pb.phase
            GROUP BY s.batter_id
        ),
        dismissals AS (
            SELECT
                player_out_id AS player_id,
                COUNT(*) AS outs
            FROM scoped
            WHERE is_wicket
              AND player_out_id IS NOT NULL
              AND COALESCE(wicket_kind, '') NOT IN ('retired hurt', 'retired not out')
            GROUP BY player_out_id
        )
        SELECT
            b.player_id,
            b.player_name,
            b.matches_batted,
            b.balls_faced,
            b.runs,
            COALESCE(d.outs, 0) AS dismissals,
            ROUND(b.runs * 1.0 / NULLIF(COALESCE(d.outs, 0), 0), 2) AS batting_avg,
            ROUND(b.runs * 100.0 / NULLIF(b.balls_faced, 0), 2) AS strike_rate,
            ROUND((b.runs - b.expected_runs_phase_season), 2) AS runs_above_phase_avg,
            ROUND((b.runs - b.expected_runs_phase_season) * 100.0 / NULLIF(b.balls_faced, 0), 2) AS sr_plus_phase_diff,
            ROUND((b.fours + b.sixes) * 100.0 / NULLIF(b.balls_faced, 0), 2) AS boundary_pct,
            ROUND(b.dot_balls * 100.0 / NULLIF(b.balls_faced, 0), 2) AS dot_pct,
            b.pp_balls,
            ROUND(b.pp_runs * 100.0 / NULLIF(b.pp_balls, 0), 2) AS pp_sr,
            b.mid_balls,
            ROUND(b.mid_runs * 100.0 / NULLIF(b.mid_balls, 0), 2) AS mid_sr,
            b.death_balls,
            ROUND(b.death_runs * 100.0 / NULLIF(b.death_balls, 0), 2) AS death_sr
        FROM batter_deliveries b
        LEFT JOIN dismissals d ON b.player_id = d.player_id
        WHERE b.balls_faced >= ?
        ORDER BY runs_above_phase_avg DESC;
        """
        return con.execute(query, [*params, min_balls]).fetchdf()
    finally:
        con.close()


def compute_bowling_baselines(
    competition: str = "ipl",
    min_balls: int = 60,
    season_from: str | None = None,
    season_to: str | None = None,
    cutoff_date: str | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Compute overall and phase-adjusted bowling baselines for regulation T20 deliveries."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        filters = ["d.competition = ?", "NOT d.is_super_over"]
        params: list[str] = [competition]
        if season_from is not None:
            filters.append("d.season >= ?")
            params.append(season_from)
        if season_to is not None:
            filters.append("d.season <= ?")
            params.append(season_to)
        if cutoff_date is not None:
            filters.append("d.match_date <= ?")
            params.append(cutoff_date)
        where_sql = " AND ".join(filters)

        query = f"""
        WITH scoped AS (
            SELECT
                d.*,
                COALESCE(p.unique_name, p.register_name, d.bowler) AS player_name
            FROM deliveries d
            LEFT JOIN players p ON d.bowler_id = p.player_id
            WHERE {where_sql}
        ),
        phase_bench AS (
            SELECT
                season,
                phase,
                SUM(bowler_runs_conceded) * 6.0 / NULLIF(SUM(CASE WHEN is_bowler_ball THEN 1 ELSE 0 END), 0) AS bench_econ
            FROM scoped
            GROUP BY season, phase
        )
        SELECT
            s.bowler_id AS player_id,
            ANY_VALUE(s.player_name) AS player_name,
            COUNT(DISTINCT s.match_id) AS matches_bowled,
            SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END) AS legal_balls,
            ROUND(SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END) / 6.0, 1) AS overs,
            SUM(s.bowler_runs_conceded) AS runs_conceded,
            SUM(CASE WHEN s.is_bowler_wicket THEN 1 ELSE 0 END) AS wickets,
            ROUND(SUM(s.bowler_runs_conceded) * 6.0 / NULLIF(SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END), 0), 2) AS economy,
            ROUND(SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END) * 1.0 / NULLIF(SUM(CASE WHEN s.is_bowler_wicket THEN 1 ELSE 0 END), 0), 2) AS bowling_sr,
            ROUND(SUM(CASE WHEN s.is_bowler_ball THEN pb.bench_econ / 6.0 ELSE 0.0 END) - SUM(s.bowler_runs_conceded), 2) AS runs_saved_vs_phase_avg,
            ROUND(SUM(CASE WHEN s.is_dot_legal THEN 1 ELSE 0 END) * 100.0 / NULLIF(SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END), 0), 2) AS dot_pct,
            SUM(CASE WHEN s.phase = 'powerplay' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS pp_balls,
            ROUND(SUM(CASE WHEN s.phase = 'powerplay' THEN s.bowler_runs_conceded ELSE 0 END) * 6.0 / NULLIF(SUM(CASE WHEN s.phase = 'powerplay' AND s.is_bowler_ball THEN 1 ELSE 0 END), 0), 2) AS pp_econ,
            SUM(CASE WHEN s.phase = 'middle' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS mid_balls,
            ROUND(SUM(CASE WHEN s.phase = 'middle' THEN s.bowler_runs_conceded ELSE 0 END) * 6.0 / NULLIF(SUM(CASE WHEN s.phase = 'middle' AND s.is_bowler_ball THEN 1 ELSE 0 END), 0), 2) AS mid_econ,
            SUM(CASE WHEN s.phase = 'death' AND s.is_bowler_ball THEN 1 ELSE 0 END) AS death_balls,
            ROUND(SUM(CASE WHEN s.phase = 'death' THEN s.bowler_runs_conceded ELSE 0 END) * 6.0 / NULLIF(SUM(CASE WHEN s.phase = 'death' AND s.is_bowler_ball THEN 1 ELSE 0 END), 0), 2) AS death_econ
        FROM scoped s
        JOIN phase_bench pb ON s.season = pb.season AND s.phase = pb.phase
        GROUP BY s.bowler_id
        HAVING SUM(CASE WHEN s.is_bowler_ball THEN 1 ELSE 0 END) >= ?
        ORDER BY runs_saved_vs_phase_avg DESC;
        """
        return con.execute(query, [*params, min_balls]).fetchdf()
    finally:
        con.close()
