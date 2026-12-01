"""Chronological, leakage-safe player ability trajectories and time-windowed form snapshots."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_a.ratings import compute_player_intelligence


def get_season_cutoff_dates(
    competition: str = "ipl",
    seasons: list[str] | None = None,
    db_path: Path | None = None,
) -> list[tuple[str, str]]:
    """Return ordered (season, max_match_date) pairs from matches for chronological evaluation."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        if competition == "all":
            where = "1=1"
            params: list[str] = []
        else:
            where = "competition = ?"
            params = [competition]
        rows = con.execute(
            f"""
            SELECT season, MAX(match_date) AS cutoff_date
            FROM matches
            WHERE {where} AND match_date IS NOT NULL
            GROUP BY season
            ORDER BY cutoff_date ASC;
            """,
            params,
        ).fetchall()
    finally:
        con.close()

    pairs = [(str(s), str(d)) for s, d in rows]
    if seasons is not None:
        allowed = set(seasons)
        pairs = [(s, d) for s, d in pairs if s in allowed]
    return pairs


def build_rating_history(
    competition: str = "ipl",
    cutoff_date: str | None = None,
    seasons: list[str] | None = None,
    half_life_days: float = 365.0,
    include_windows_at_latest: bool = True,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Build leakage-safe historical rating snapshots across seasons and recency windows.

    Every snapshot strictly filters deliveries to match_date <= snapshot cutoff_date.
    """
    season_cutoffs = get_season_cutoff_dates(competition=competition, seasons=seasons, db_path=db_path)
    if cutoff_date is not None:
        season_cutoffs = [(s, d) for s, d in season_cutoffs if d <= cutoff_date]
        if not season_cutoffs:
            season_cutoffs = [("custom", cutoff_date)]

    frames: list[pd.DataFrame] = []

    # 1. Chronological season-by-season career_to_date & season_only snapshots
    for season_label, s_cutoff in season_cutoffs:
        career_res = compute_player_intelligence(
            competition=competition,
            cutoff_date=s_cutoff,
            window_label="career_to_date",
            db_path=db_path,
        )
        if not career_res.ratings.empty:
            df_c = career_res.ratings.copy()
            df_c["snapshot_season"] = season_label
            df_c["snapshot_type"] = "career_to_date"
            df_c["half_life_days"] = None
            frames.append(df_c)

        if season_label != "custom":
            season_res = compute_player_intelligence(
                competition=competition,
                season_from=season_label,
                season_to=season_label,
                cutoff_date=s_cutoff,
                window_label="season_only",
                roles_override=career_res.roles,
                db_path=db_path,
            )
            if not season_res.ratings.empty:
                df_s = season_res.ratings.copy()
                df_s["snapshot_season"] = season_label
                df_s["snapshot_type"] = "season_only"
                df_s["half_life_days"] = None
                frames.append(df_s)

    # 2. Multi-horizon form snapshots at the latest cutoff (last_12m, last_24m, recency_weighted)
    if include_windows_at_latest and season_cutoffs:
        latest_season, latest_cutoff = season_cutoffs[-1]
        if cutoff_date is not None:
            latest_cutoff = cutoff_date
        career_latest = compute_player_intelligence(
            competition=competition,
            cutoff_date=latest_cutoff,
            window_label="career_to_date",
            db_path=db_path,
        )
        for w_label, w_days, hl in [
            ("last_12m", 365, None),
            ("last_24m", 730, None),
            ("recency_weighted", None, half_life_days),
        ]:
            w_res = compute_player_intelligence(
                competition=competition,
                cutoff_date=latest_cutoff,
                window_days=w_days,
                half_life_days=hl,
                window_label=w_label,
                roles_override=career_latest.roles,
                db_path=db_path,
            )
            if not w_res.ratings.empty:
                df_w = w_res.ratings.copy()
                df_w["snapshot_season"] = latest_season
                df_w["snapshot_type"] = w_label
                df_w["half_life_days"] = hl
                frames.append(df_w)

    non_empty = [f.dropna(axis=1, how="all") for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame()

    history = pd.concat(non_empty, ignore_index=True)
    # Keep a clean, predictable column order
    priority_cols = [
        "player_id",
        "player_name",
        "competition",
        "snapshot_season",
        "cutoff_date",
        "snapshot_type",
        "window_label",
        "half_life_days",
        "discipline_scope",
        "discipline_profile",
        "primary_role",
        "rating_name",
        "metric_name",
        "status",
        "rating_0_100",
        "rating_ci_lower_90",
        "rating_ci_upper_90",
        "role_percentile",
        "raw_estimate",
        "adjusted_estimate",
        "sample_size",
        "effective_sample_size",
        "shrinkage_weight",
        "reliability_tier",
        "cumulative_contribution",
        "raw_volume",
        "model_version",
    ]
    existing = [c for c in priority_cols if c in history.columns]
    remaining = [c for c in history.columns if c not in existing]
    return history[existing + remaining]
