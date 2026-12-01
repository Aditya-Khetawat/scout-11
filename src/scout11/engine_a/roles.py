"""Data-driven behavioral role classification for batters, bowlers, and all-rounders."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_a.features import ExtractedPlayerFeatures, MODEL_VERSION_ENGINE_A

MIN_BAT_INNINGS = 5
MIN_BAT_BALLS = 40
MIN_BOWL_INNINGS = 5
MIN_BOWL_BALLS = 48


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    vals = np.array(list(scores.values()), dtype=float)
    vals = vals - np.max(vals)
    exp_v = np.exp(vals)
    probs = exp_v / np.sum(exp_v)
    return {k: float(p) for k, p in zip(scores.keys(), probs)}


def _classify_single_batter(row: pd.Series) -> dict[str, Any]:
    balls = float(row.get("balls_faced") or 0)
    inns = float(row.get("innings_batted") or 0)

    if balls < MIN_BAT_BALLS or inns < MIN_BAT_INNINGS:
        return {
            "primary_batting_role": "insufficient_sample",
            "secondary_batting_role": None,
            "batting_role_confidence": 0.0,
            "batting_position_stability": None,
            "prob_opener": None,
            "prob_top_order": None,
            "prob_middle_order": None,
            "prob_finisher": None,
            "prob_lower_order": None,
        }

    avg_pos = float(row.get("avg_entry_pos") or 4.0)
    std_pos = float(row.get("std_entry_pos") or 0.0)
    pct_open = float(row.get("pct_open") or 0.0)
    pct_pp = float(row.get("pct_enter_pp") or 0.0)
    pct_mid = float(row.get("pct_enter_mid") or 0.0)
    pct_death = float(row.get("pct_enter_death") or 0.0)
    death_share = float(row.get("death_balls") or 0.0) / max(balls, 1.0)
    balls_per_inn = balls / max(inns, 1.0)

    # Gaussian-like behavioral affinities over interpretable cricket dimensions
    scores = {
        "opener": (
            4.2 * pct_open
            + 1.2 * pct_pp
            - 1.4 * max(0.0, avg_pos - 2.0)
        ),
        "top_order": (
            2.4 * math.exp(-((avg_pos - 3.1) ** 2) / (2 * 0.75**2))
            + 1.6 * pct_pp
            - 2.2 * max(0.0, pct_open - 0.55)
        ),
        "middle_order": (
            2.5 * math.exp(-((avg_pos - 4.35) ** 2) / (2 * 0.85**2))
            + 1.8 * pct_mid
            - 1.0 * max(0.0, pct_death - 0.30)
        ),
        "finisher": (
            2.4 * math.exp(-((avg_pos - 5.6) ** 2) / (2 * 0.95**2))
            + 2.8 * death_share
            + 2.2 * pct_death
            + (0.5 if balls_per_inn >= 10.0 else -0.8)
            - 2.2 * max(0.0, avg_pos - 7.0)
        ),
        "lower_order": (
            3.0 * (1.0 / (1.0 + math.exp(-(avg_pos - 6.7) * 2.0)))
            + 1.2 * pct_death
            + (1.0 if balls_per_inn < 11.0 else -1.5)
        ),
    }

    probs = _softmax(scores)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    primary, p_top = ranked[0]
    secondary_name, p_sec = ranked[1]
    secondary = secondary_name if p_sec >= 0.22 else None

    stability = 1.0 / (1.0 + std_pos)
    sample_factor = min(1.0, inns / 15.0)
    spread_penalty = math.exp(-0.15 * max(0.0, std_pos - 1.0))
    confidence = round(float(p_top * sample_factor * spread_penalty), 4)

    return {
        "primary_batting_role": primary,
        "secondary_batting_role": secondary,
        "batting_role_confidence": confidence,
        "batting_position_stability": round(float(stability), 4),
        "prob_opener": round(probs["opener"], 4),
        "prob_top_order": round(probs["top_order"], 4),
        "prob_middle_order": round(probs["middle_order"], 4),
        "prob_finisher": round(probs["finisher"], 4),
        "prob_lower_order": round(probs["lower_order"], 4),
    }


def _classify_single_bowler(
    row: pd.Series,
    balls_per_xi: float | None,
    pct_matches_bowled: float,
) -> dict[str, Any]:
    balls = float(row.get("legal_balls") or 0)
    inns = float(row.get("innings_bowled") or 0)
    pct_new_ball = float(row.get("pct_new_ball") or 0.0)

    if balls == 0 or inns == 0:
        return {
            "primary_bowling_role": "non_bowler",
            "secondary_bowling_role": None,
            "is_new_ball_bowler": False,
            "bowling_role_confidence": 0.0,
            "pp_bowl_share": None,
            "mid_bowl_share": None,
            "death_bowl_share": None,
            "bowling_style": "unavailable_in_source",
        }

    pp_share = float(row.get("pp_balls") or 0.0) / balls
    mid_share = float(row.get("mid_balls") or 0.0) / balls
    death_share = float(row.get("death_balls") or 0.0) / balls

    is_regular_bowler = (
        balls >= MIN_BOWL_BALLS
        and inns >= MIN_BOWL_INNINGS
        and pct_matches_bowled >= 0.22
        and (balls_per_xi is None or balls_per_xi >= 4.0)
    )
    if not is_regular_bowler:
        if inns >= 2 and (balls >= 12):
            role = "occasional_bowler"
            conf = round(min(0.45, pct_matches_bowled * 1.5), 4)
        else:
            role = "insufficient_sample"
            conf = 0.0
        return {
            "primary_bowling_role": role,
            "secondary_bowling_role": None,
            "is_new_ball_bowler": False,
            "bowling_role_confidence": conf,
            "pp_bowl_share": round(pp_share, 4),
            "mid_bowl_share": round(mid_share, 4),
            "death_bowl_share": round(death_share, 4),
            "bowling_style": "unavailable_in_source",
        }

    # Normalize phase shares by regulation T20 phase supply (6/20, 9/20, 5/20)
    rel_spec = {
        "powerplay_specialist": pp_share / 0.30,
        "middle_overs_specialist": mid_share / 0.45,
        "death_specialist": death_share / 0.25,
    }
    raw_shares = {
        "powerplay_specialist": pp_share,
        "middle_overs_specialist": mid_share,
        "death_specialist": death_share,
    }
    ordered = sorted(rel_spec.items(), key=lambda kv: kv[1], reverse=True)
    top_role, top_rel = ordered[0]
    sec_role, sec_rel = ordered[1]

    # General-purpose multi-phase bowler when all three phases carry substantial workload
    is_balanced = (
        min(pp_share, mid_share, death_share) >= 0.20
        and max(pp_share, mid_share, death_share) < 0.48
    )
    if is_balanced:
        primary = "general_purpose_bowler"
        secondary = top_role if top_rel >= 1.15 else None
        phase_clarity = 1.0 - (max(pp_share, mid_share, death_share) - min(pp_share, mid_share, death_share))
    else:
        primary = top_role
        secondary = sec_role if (raw_shares[sec_role] >= 0.24 or sec_rel >= 1.05) else None
        phase_clarity = min(1.0, top_rel / 1.75)

    sample_factor = min(1.0, balls / 180.0)
    confidence = round(float(phase_clarity * sample_factor), 4)
    is_new_ball = bool(pct_new_ball >= 0.45 and balls >= MIN_BOWL_BALLS)

    return {
        "primary_bowling_role": primary,
        "secondary_bowling_role": secondary,
        "is_new_ball_bowler": is_new_ball,
        "bowling_role_confidence": confidence,
        "pp_bowl_share": round(pp_share, 4),
        "mid_bowl_share": round(mid_share, 4),
        "death_bowl_share": round(death_share, 4),
        "bowling_style": "unavailable_in_source",
    }


def _classify_discipline(
    bat_role: str,
    bowl_role: str,
    pct_matches_batted: float,
    pct_matches_bowled: float,
    balls_batted_per_xi: float,
    balls_bowled_per_xi: float,
    avg_entry_pos: float | None,
) -> str:
    bat_ok = bat_role not in ("insufficient_sample", "non_batter")
    bat_substantial = bat_ok and bat_role != "lower_order" and pct_matches_batted >= 0.45 and balls_batted_per_xi >= 8.0
    bowl_ok = bowl_role not in ("insufficient_sample", "non_bowler", "occasional_bowler")
    bowl_substantial = bowl_ok and pct_matches_bowled >= 0.50 and balls_bowled_per_xi >= 10.0

    if bat_substantial and bowl_substantial:
        return "all_rounder"
    if bat_substantial and (bowl_ok or (bowl_role == "occasional_bowler" and pct_matches_bowled >= 0.25)) and balls_bowled_per_xi >= 4.0:
        return "batting_all_rounder"
    if bowl_substantial and bat_ok and bat_role != "lower_order" and pct_matches_batted >= 0.35 and balls_batted_per_xi >= 5.0 and (avg_entry_pos or 9.0) <= 7.8:
        return "bowling_all_rounder"
    if bowl_substantial and not bat_substantial:
        return "bowler"
    if bat_substantial and not bowl_substantial:
        return "batter"
    if bowl_ok and (not bat_ok or bat_role == "lower_order" or balls_bowled_per_xi > balls_batted_per_xi):
        return "bowler"
    if bat_ok:
        return "batter"
    return "insufficient_sample"


def classify_roles(
    features: ExtractedPlayerFeatures,
    competition: str = "ipl",
) -> pd.DataFrame:
    """Classify batting, bowling, and all-rounder roles from historical match behavior."""
    bat = features.batting
    bowl = features.bowling
    app = features.appearances

    all_ids = sorted(
        set(bat["player_id"].tolist())
        | set(bowl["player_id"].tolist())
        | set(app["player_id"].tolist())
    )
    if not all_ids:
        return pd.DataFrame()

    bat_idx = bat.set_index("player_id") if not bat.empty else pd.DataFrame()
    bowl_idx = bowl.set_index("player_id") if not bowl.empty else pd.DataFrame()
    app_idx = app.set_index("player_id") if not app.empty else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for pid in all_ids:
        b_row = bat_idx.loc[pid] if pid in bat_idx.index else pd.Series(dtype=object)
        w_row = bowl_idx.loc[pid] if pid in bowl_idx.index else pd.Series(dtype=object)
        a_row = app_idx.loc[pid] if pid in app_idx.index else pd.Series(dtype=object)

        player_name = (
            a_row.get("player_name")
            or b_row.get("player_name")
            or w_row.get("player_name")
            or pid
        )

        xi_matches = int(a_row.get("xi_matches") or max(int(b_row.get("matches_batted") or 0), int(w_row.get("matches_bowled") or 0)))
        xi_seasons = int(a_row.get("xi_seasons") or max(int(b_row.get("seasons_batted") or 0), int(w_row.get("seasons_bowled") or 0)))

        balls_faced = float(b_row.get("balls_faced") or 0.0)
        legal_balls = float(w_row.get("legal_balls") or 0.0)
        balls_batted_per_xi = balls_faced / max(xi_matches, 1)
        balls_bowled_per_xi = legal_balls / max(xi_matches, 1)

        pct_bat = float(a_row.get("pct_matches_batted")) if pd.notna(a_row.get("pct_matches_batted")) else (
            float(b_row.get("matches_batted") or 0.0) / max(xi_matches, 1)
        )
        pct_bowl = float(a_row.get("pct_matches_bowled")) if pd.notna(a_row.get("pct_matches_bowled")) else (
            float(w_row.get("matches_bowled") or 0.0) / max(xi_matches, 1)
        )

        bat_res = _classify_single_batter(b_row) if balls_faced > 0 else {
            "primary_batting_role": "non_batter",
            "secondary_batting_role": None,
            "batting_role_confidence": 0.0,
            "batting_position_stability": None,
            "prob_opener": None,
            "prob_top_order": None,
            "prob_middle_order": None,
            "prob_finisher": None,
            "prob_lower_order": None,
        }
        bowl_res = _classify_single_bowler(w_row, balls_bowled_per_xi, pct_bowl)

        discipline = _classify_discipline(
            bat_role=bat_res["primary_batting_role"],
            bowl_role=bowl_res["primary_bowling_role"],
            pct_matches_batted=pct_bat,
            pct_matches_bowled=pct_bowl,
            balls_batted_per_xi=balls_batted_per_xi,
            balls_bowled_per_xi=balls_bowled_per_xi,
            avg_entry_pos=float(b_row.get("avg_entry_pos")) if pd.notna(b_row.get("avg_entry_pos")) else None,
        )

        rows.append(
            {
                "player_id": pid,
                "player_name": player_name,
                "competition": competition,
                "cutoff_date": features.effective_cutoff_date,
                "xi_matches": xi_matches,
                "seasons_played": xi_seasons,
                "discipline_profile": discipline,
                "innings_batted": int(b_row.get("innings_batted") or 0),
                "balls_faced": int(balls_faced),
                "avg_entry_pos": round(float(b_row.get("avg_entry_pos")), 2) if pd.notna(b_row.get("avg_entry_pos")) else None,
                "std_entry_pos": round(float(b_row.get("std_entry_pos")), 2) if pd.notna(b_row.get("std_entry_pos")) else None,
                "pct_open": round(float(b_row.get("pct_open")), 4) if pd.notna(b_row.get("pct_open")) else None,
                "pct_matches_batted": round(pct_bat, 4),
                "balls_batted_per_xi": round(balls_batted_per_xi, 2),
                **bat_res,
                "innings_bowled": int(w_row.get("innings_bowled") or 0),
                "legal_balls_bowled": int(legal_balls),
                "pct_matches_bowled": round(pct_bowl, 4),
                "balls_bowled_per_xi": round(balls_bowled_per_xi, 2),
                "pct_new_ball": round(float(w_row.get("pct_new_ball")), 4) if pd.notna(w_row.get("pct_new_ball")) else None,
                **bowl_res,
                "model_version": MODEL_VERSION_ENGINE_A,
            }
        )

    return pd.DataFrame(rows)
