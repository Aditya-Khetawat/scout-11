"""Leakage-safe temporal career snapshots and ground-truth IPL season outcomes for Engine B1."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_a.features import extract_player_features
from scout11.engine_a.ratings import EngineAResult, compute_player_intelligence
from scout11.engine_b1.overlap import MODEL_VERSION_ENGINE_B1


def get_ipl_pre_season_cutoffs(
    seasons: list[str] | None = None,
    db_path: Path | None = None,
) -> list[tuple[str, str]]:
    """Return (target_season, pre_season_cutoff_date) pairs where cutoff is day before season start."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        rows = con.execute(
            """
            SELECT season, MIN(match_date) AS start_date
            FROM matches
            WHERE competition = 'ipl' AND match_date IS NOT NULL
            GROUP BY season
            ORDER BY start_date ASC;
            """
        ).fetchall()
    finally:
        con.close()

    out: list[tuple[str, str]] = []
    allowed = set(seasons) if seasons is not None else None
    for s_val, start_str in rows:
        s_str = str(s_val)
        if allowed is not None and s_str not in allowed:
            continue
        start_dt = date.fromisoformat(str(start_str))
        cutoff_dt = start_dt - timedelta(days=1)
        out.append((s_str, cutoff_dt.isoformat()))
    return out


def _pivot_engine_a_metrics(res: EngineAResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot skill_estimates and ratings cleanly per player_id."""
    if res.skill_estimates.empty:
        return pd.DataFrame(), pd.DataFrame()

    sk = res.skill_estimates.pivot_table(
        index="player_id",
        columns="metric_name",
        values=["posterior_mean", "posterior_sd", "shrinkage_weight"],
        aggfunc="first",
    )
    sk.columns = [f"{stat}__{metric}" for stat, metric in sk.columns]
    sk = sk.reset_index()

    rt = res.ratings.pivot_table(
        index="player_id",
        columns="rating_name",
        values=["rating_0_100", "reliability_tier"],
        aggfunc="first",
    )
    rt.columns = [f"{stat}__{rname}" for stat, rname in rt.columns]
    rt = rt.reset_index()
    return sk, rt


def _snapshot_one_competition(
    competition: str,
    target_season: str,
    cutoff_date: str,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Build single-competition snapshot strictly using deliveries <= cutoff_date."""
    feats = extract_player_features(competition=competition, cutoff_date=cutoff_date, db_path=db_path)
    if feats.appearances.empty and feats.batting.empty and feats.bowling.empty:
        return pd.DataFrame()

    res = compute_player_intelligence(
        competition=competition,
        cutoff_date=cutoff_date,
        window_label="pre_season_cutoff",
        features_override=feats,
        db_path=db_path,
    )
    sk, rt = _pivot_engine_a_metrics(res)

    base = res.roles[
        [
            "player_id",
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
            "is_new_ball_bowler",
            "pp_bowl_share",
            "mid_bowl_share",
            "death_bowl_share",
        ]
    ].copy()

    if not feats.appearances.empty:
        app_dates = feats.appearances[["player_id", "first_match_date", "last_match_date"]]
        base = base.merge(app_dates, on="player_id", how="left")
    else:
        base["first_match_date"] = None
        base["last_match_date"] = None

    if not feats.batting.empty:
        bat_raw = feats.batting[
            [
                "player_id",
                "runs",
                "official_outs",
                "fours",
                "sixes",
                "batter_dots",
                "pp_balls",
                "pp_runs",
                "mid_balls",
                "mid_runs",
                "death_balls",
                "death_runs",
                "runs_above_context_avg",
            ]
        ].copy()
        bat_raw["raw_bat_avg"] = np.where(bat_raw["official_outs"] > 0, bat_raw["runs"] / bat_raw["official_outs"], np.nan)
        bat_raw["raw_bat_sr"] = np.nan
        bat_raw["raw_bat_boundary_rate"] = np.nan
        bat_raw["raw_bat_dot_rate"] = np.nan
        bat_raw["pp_bat_sr"] = np.where(bat_raw["pp_balls"] > 0, bat_raw["pp_runs"] * 100.0 / bat_raw["pp_balls"], np.nan)
        bat_raw["mid_bat_sr"] = np.where(bat_raw["mid_balls"] > 0, bat_raw["mid_runs"] * 100.0 / bat_raw["mid_balls"], np.nan)
        bat_raw["death_bat_sr"] = np.where(bat_raw["death_balls"] > 0, bat_raw["death_runs"] * 100.0 / bat_raw["death_balls"], np.nan)
        bat_raw = bat_raw.rename(
            columns={
                "runs": "runs_scored",
                "pp_balls": "pp_bat_balls",
                "mid_balls": "mid_bat_balls",
                "death_balls": "death_bat_balls",
            }
        )
        base = base.merge(bat_raw, on="player_id", how="left")
        base["raw_bat_sr"] = np.where(base["balls_faced"] > 0, base["runs_scored"] * 100.0 / base["balls_faced"], np.nan)
        base["raw_bat_boundary_rate"] = np.where(base["balls_faced"] > 0, (base["fours"] + base["sixes"]) / base["balls_faced"], np.nan)
        base["raw_bat_dot_rate"] = np.where(base["balls_faced"] > 0, base["batter_dots"] / base["balls_faced"], np.nan)

    if not feats.bowling.empty:
        bowl_raw = feats.bowling[
            [
                "player_id",
                "runs_conceded",
                "bowler_wickets",
                "bowler_dots",
                "boundaries_conceded",
                "pp_balls",
                "pp_runs_conceded",
                "mid_balls",
                "mid_runs_conceded",
                "death_balls",
                "death_runs_conceded",
                "runs_saved_above_context_avg",
            ]
        ].copy()
        bowl_raw["pp_bowl_econ"] = np.where(bowl_raw["pp_balls"] > 0, bowl_raw["pp_runs_conceded"] * 6.0 / bowl_raw["pp_balls"], np.nan)
        bowl_raw["mid_bowl_econ"] = np.where(bowl_raw["mid_balls"] > 0, bowl_raw["mid_runs_conceded"] * 6.0 / bowl_raw["mid_balls"], np.nan)
        bowl_raw["death_bowl_econ"] = np.where(bowl_raw["death_balls"] > 0, bowl_raw["death_runs_conceded"] * 6.0 / bowl_raw["death_balls"], np.nan)
        bowl_raw = bowl_raw.rename(
            columns={
                "pp_balls": "pp_bowl_balls",
                "mid_balls": "mid_bowl_balls",
                "death_balls": "death_bowl_balls",
            }
        )
        base = base.merge(bowl_raw, on="player_id", how="left")
        base["raw_bowl_econ"] = np.where(base["legal_balls_bowled"] > 0, base["runs_conceded"] * 6.0 / base["legal_balls_bowled"], np.nan)
        base["raw_bowl_sr"] = np.where(base["bowler_wickets"] > 0, base["legal_balls_bowled"] / base["bowler_wickets"], np.nan)
        base["raw_bowl_wicket_rate"] = np.where(base["legal_balls_bowled"] > 0, base["bowler_wickets"] / base["legal_balls_bowled"], np.nan)
        base["raw_bowl_dot_rate"] = np.where(base["legal_balls_bowled"] > 0, base["bowler_dots"] / base["legal_balls_bowled"], np.nan)

    if not sk.empty:
        base = base.merge(sk, on="player_id", how="left")
    if not rt.empty:
        base = base.merge(rt, on="player_id", how="left")

    # Rename Engine A columns cleanly with ea_ prefix
    rename_cols: dict[str, str] = {}
    for col in base.columns:
        if col.startswith("posterior_mean__"):
            rename_cols[col] = f"ea_{col.split('__', 1)[1]}"
        elif col.startswith("posterior_sd__"):
            rename_cols[col] = f"ea_{col.split('__', 1)[1]}_sd"
        elif col.startswith("shrinkage_weight__"):
            rename_cols[col] = f"ea_{col.split('__', 1)[1]}_w"
        elif col.startswith("rating_0_100__"):
            rename_cols[col] = f"ea_rating_{col.split('__', 1)[1]}"
        elif col.startswith("reliability_tier__"):
            rename_cols[col] = f"ea_rel_{col.split('__', 1)[1]}"
    base = base.rename(columns=rename_cols)

    base.insert(1, "competition", competition)
    base.insert(2, "target_season", target_season)
    base.insert(3, "cutoff_date", cutoff_date)
    base["age_at_cutoff"] = "unavailable_in_source"
    cutoff_ts = pd.Timestamp(cutoff_date)
    base["comp_tenure_years"] = np.round(
        (cutoff_ts - pd.to_datetime(base["first_match_date"], errors="coerce")).dt.days / 365.25,
        2,
    )
    base["model_version"] = MODEL_VERSION_ENGINE_B1
    return base


def build_temporal_snapshots(
    target_seasons: list[str] | None = None,
    competitions: tuple[str, ...] = ("ipl", "sma", "t20s_male"),
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Construct strictly pre-season snapshots across target IPL seasons and source competitions."""
    if target_seasons is None:
        target_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]

    cutoffs = get_ipl_pre_season_cutoffs(seasons=target_seasons, db_path=db_path)
    frames: list[pd.DataFrame] = []
    for t_season, c_date in cutoffs:
        print(f"  [snapshots] season={t_season} cutoff={c_date}", flush=True)
        for comp in competitions:
            snap = _snapshot_one_competition(
                competition=comp,
                target_season=t_season,
                cutoff_date=c_date,
                db_path=db_path,
            )
            if not snap.empty:
                frames.append(snap)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat([f.dropna(axis=1, how="all") for f in frames], ignore_index=True)

    # Add cross-competition career start tenure up to cutoff_date
    first_any = (
        combined.groupby(["player_id", "cutoff_date"])["first_match_date"]
        .min()
        .reset_index()
        .rename(columns={"first_match_date": "first_recorded_t20_date"})
    )
    combined = combined.merge(first_any, on=["player_id", "cutoff_date"], how="left")
    combined["career_tenure_years"] = np.round(
        (pd.to_datetime(combined["cutoff_date"]) - pd.to_datetime(combined["first_recorded_t20_date"], errors="coerce")).dt.days / 365.25,
        2,
    )
    return combined


def extract_target_ipl_season_outcomes(
    target_seasons: list[str] | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Extract observed (unshrunk) IPL season-t batting & bowling outcomes for evaluation only."""
    if target_seasons is None:
        target_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]

    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        seasons_avail = [
            str(r[0])
            for r in con.execute(
                "SELECT DISTINCT season FROM matches WHERE competition='ipl' ORDER BY season"
            ).fetchall()
        ]
    finally:
        con.close()

    seasons_to_eval = [s for s in target_seasons if s in seasons_avail]
    rows: list[pd.DataFrame] = []
    for s in seasons_to_eval:
        feats = extract_player_features(competition="ipl", season_from=s, season_to=s, db_path=db_path)
        bat = feats.batting
        bowl = feats.bowling

        bat_out = pd.DataFrame()
        if not bat.empty:
            bat_out = pd.DataFrame(
                {
                    "player_id": bat["player_id"],
                    "target_season": s,
                    "ipl_season_bat_balls": bat["balls_faced"],
                    "ipl_season_bat_runs": bat["runs"],
                    "ipl_season_bat_raw_sr": np.where(bat["balls_faced"] > 0, bat["runs"] * 100.0 / bat["balls_faced"], np.nan),
                    "ipl_season_bat_sr_diff": np.where(bat["balls_faced"] > 0, bat["runs_above_context_avg"] * 100.0 / bat["balls_faced"], np.nan),
                    "ipl_season_bat_boundary_rate": np.where(bat["balls_faced"] > 0, (bat["fours"] + bat["sixes"]) / bat["balls_faced"], np.nan),
                    "ipl_season_bat_pp_balls": bat["pp_balls"],
                    "ipl_season_bat_pp_sr_diff": np.where(bat["eff_pp_balls"] > 0, bat["w_pp_excess_runs"] * 100.0 / bat["eff_pp_balls"], np.nan),
                    "ipl_season_bat_mid_balls": bat["mid_balls"],
                    "ipl_season_bat_mid_sr_diff": np.where(bat["eff_mid_balls"] > 0, bat["w_mid_excess_runs"] * 100.0 / bat["eff_mid_balls"], np.nan),
                    "ipl_season_bat_death_balls": bat["death_balls"],
                    "ipl_season_bat_death_sr_diff": np.where(bat["eff_death_balls"] > 0, bat["w_death_excess_runs"] * 100.0 / bat["eff_death_balls"], np.nan),
                }
            )

        bowl_out = pd.DataFrame()
        if not bowl.empty:
            bowl_out = pd.DataFrame(
                {
                    "player_id": bowl["player_id"],
                    "target_season": s,
                    "ipl_season_bowl_balls": bowl["legal_balls"],
                    "ipl_season_bowl_wickets": bowl["bowler_wickets"],
                    "ipl_season_bowl_raw_econ": np.where(bowl["legal_balls"] > 0, bowl["runs_conceded"] * 6.0 / bowl["legal_balls"], np.nan),
                    "ipl_season_bowl_econ_saved": np.where(bowl["legal_balls"] > 0, bowl["runs_saved_above_context_avg"] * 6.0 / bowl["legal_balls"], np.nan),
                    "ipl_season_bowl_wicket_rate": np.where(bowl["legal_balls"] > 0, bowl["bowler_wickets"] / bowl["legal_balls"], np.nan),
                    "ipl_season_bowl_pp_balls": bowl["pp_balls"],
                    "ipl_season_bowl_pp_econ_saved": np.where(bowl["eff_pp_balls"] > 0, bowl["w_pp_runs_saved"] * 6.0 / bowl["eff_pp_balls"], np.nan),
                    "ipl_season_bowl_mid_balls": bowl["mid_balls"],
                    "ipl_season_bowl_mid_econ_saved": np.where(bowl["eff_mid_balls"] > 0, bowl["w_mid_runs_saved"] * 6.0 / bowl["eff_mid_balls"], np.nan),
                    "ipl_season_bowl_death_balls": bowl["death_balls"],
                    "ipl_season_bowl_death_econ_saved": np.where(bowl["eff_death_balls"] > 0, bowl["w_death_runs_saved"] * 6.0 / bowl["eff_death_balls"], np.nan),
                }
            )

        if not bat_out.empty and not bowl_out.empty:
            merged = bat_out.merge(bowl_out, on=["player_id", "target_season"], how="outer")
        elif not bat_out.empty:
            merged = bat_out
        else:
            merged = bowl_out
        if not merged.empty:
            rows.append(merged)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
