"""Engine A Player Ratings, Skill Estimates, Reference Normalization & Uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_a.features import (
    ExtractedPlayerFeatures,
    MODEL_VERSION_ENGINE_A,
    extract_player_features,
)
from scout11.engine_a.roles import classify_roles
from scout11.engine_a.shrinkage import (
    Z_90,
    shrink_beta_binomial_with_roles,
    shrink_normal_with_roles,
)

# Minimum evaluation thresholds below which a rating is marked 'insufficient_sample'
MIN_EVAL_BAT_OVERALL = 40
MIN_EVAL_BAT_PHASE = 20
MIN_EVAL_BOWL_OVERALL = 48
MIN_EVAL_BOWL_PHASE = 24
MIN_EVAL_CONSISTENCY_INNS = 8

# Reference population thresholds used to define the 50 +/- 15 scale
REF_MIN_OVERALL_BALLS = 120
REF_MIN_PHASE_BALLS = 40
REF_MIN_CONSISTENCY_INNS = 10


@dataclass
class EngineAResult:
    roles: pd.DataFrame
    skill_estimates: pd.DataFrame
    ratings: pd.DataFrame
    uncertainty: pd.DataFrame
    marginal_wicket_runs: float
    cutoff_date: str | None


def _reliability_tier(shrinkage_weight: float, status: str) -> str:
    if status != "ok":
        return "insufficient_sample"
    if shrinkage_weight >= 0.70:
        return "high"
    if shrinkage_weight >= 0.40:
        return "moderate"
    return "low"


def _normalize_skill_to_rating(
    skill_df: pd.DataFrame,
    roles_df: pd.DataFrame,
    metric_name: str,
    rating_name: str,
    discipline_scope: str,
    higher_is_better: bool,
    min_eval_trials: int,
    ref_min_trials: int,
    cum_col_map: dict[str, tuple[float, float]],
    role_col_name: str,
    competition: str,
    cutoff_date: str | None,
    window_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Transform one shrunk skill metric into 0-100 ratings + uncertainty rows."""
    sub = skill_df[skill_df["metric_name"] == metric_name].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    role_lookup = roles_df.set_index("player_id")
    sign = 1.0 if higher_is_better else -1.0

    # Reference population for mean=50, sd=15
    ref_mask = sub["sample_size"] >= ref_min_trials
    if int(ref_mask.sum()) < 3:
        ref_mask = sub["sample_size"] >= min_eval_trials
    if int(ref_mask.sum()) < 2:
        ref_mask = sub["sample_size"] > 0

    ref_vals = sign * sub.loc[ref_mask, "posterior_mean"].to_numpy(dtype=float)
    ref_mu = float(np.mean(ref_vals)) if len(ref_vals) > 0 else 0.0
    ref_sd = float(np.std(ref_vals, ddof=1)) if len(ref_vals) > 1 else 1.0
    if not np.isfinite(ref_sd) or ref_sd < 1e-9:
        ref_sd = 1.0

    # Compute role-peer percentiles among qualified players (rounded to avoid float jitter tie-breaks)
    qualified_mask = sub["sample_size"] >= min_eval_trials
    sub["oriented_post"] = np.round(sign * sub["posterior_mean"], 8)
    sub["role_group_val"] = sub["player_id"].map(
        lambda pid: role_lookup.at[pid, role_col_name] if pid in role_lookup.index else "insufficient_sample"
    )
    role_percentiles: dict[str, float | None] = {}
    for role_val, grp in sub[qualified_mask].groupby("role_group_val"):
        if len(grp) < 3 or role_val in ("insufficient_sample", "non_batter", "non_bowler", "occasional_bowler"):
            for pid in grp["player_id"]:
                role_percentiles[pid] = None
        else:
            ranks = grp["oriented_post"].rank(pct=True, method="average") * 100.0
            for pid, pct in zip(grp["player_id"], ranks):
                role_percentiles[pid] = round(float(pct), 1)

    rating_rows: list[dict[str, Any]] = []
    unc_rows: list[dict[str, Any]] = []

    for _, row in sub.iterrows():
        pid = str(row["player_id"])
        n = float(row["sample_size"])
        is_ok = n >= min_eval_trials
        status = "ok" if is_ok else "insufficient_sample"
        sw = float(row["shrinkage_weight"])
        tier = _reliability_tier(sw, status)

        oriented_mean = sign * float(row["posterior_mean"])
        if higher_is_better:
            oriented_low = float(row["ci_lower_90"])
            oriented_high = float(row["ci_upper_90"])
        else:
            oriented_low = -float(row["ci_upper_90"])
            oriented_high = -float(row["ci_lower_90"])

        if is_ok:
            r_score = float(np.clip(50.0 + 15.0 * (oriented_mean - ref_mu) / ref_sd, 0.0, 100.0))
            r_low = float(np.clip(50.0 + 15.0 * (oriented_low - ref_mu) / ref_sd, 0.0, 100.0))
            r_high = float(np.clip(50.0 + 15.0 * (oriented_high - ref_mu) / ref_sd, 0.0, 100.0))
            cov_note = f"n={int(n)}; ref_n={int(ref_mask.sum())}; prior={row['prior_scope']}"
        else:
            r_score = None
            r_low = None
            r_high = None
            cov_note = f"below_min_threshold ({int(n)} < {min_eval_trials})"

        cum_contrib, raw_vol = cum_col_map.get(pid, (0.0, 0.0))
        r_info = role_lookup.loc[pid] if pid in role_lookup.index else pd.Series(dtype=object)

        rating_rows.append(
            {
                "player_id": pid,
                "player_name": row["player_name"],
                "competition": competition,
                "cutoff_date": cutoff_date,
                "window_label": window_label,
                "discipline_scope": discipline_scope,
                "discipline_profile": r_info.get("discipline_profile", "insufficient_sample"),
                "primary_role": row["role_group_val"],
                "rating_name": rating_name,
                "metric_name": metric_name,
                "status": status,
                "rating_0_100": round(r_score, 2) if r_score is not None else None,
                "rating_ci_lower_90": round(r_low, 2) if r_low is not None else None,
                "rating_ci_upper_90": round(r_high, 2) if r_high is not None else None,
                "role_percentile": role_percentiles.get(pid) if is_ok else None,
                "raw_estimate": round(float(row["raw_estimate"]), 4) if pd.notna(row["raw_estimate"]) else None,
                "adjusted_estimate": round(float(row["posterior_mean"]), 4),
                "sample_size": int(n),
                "effective_sample_size": round(float(row["effective_sample_size"]), 1),
                "shrinkage_weight": round(sw, 4),
                "reliability_tier": tier,
                "cumulative_contribution": round(float(cum_contrib), 2),
                "raw_volume": round(float(raw_vol), 1),
                "ref_mean": round(ref_mu, 4),
                "ref_sd": round(ref_sd, 4),
                "model_version": MODEL_VERSION_ENGINE_A,
            }
        )

        ci_w = float(row["ci_upper_90"]) - float(row["ci_lower_90"])
        unc_rows.append(
            {
                "player_id": pid,
                "player_name": row["player_name"],
                "competition": competition,
                "cutoff_date": cutoff_date,
                "window_label": window_label,
                "rating_name": rating_name,
                "status": status,
                "raw_estimate": round(float(row["raw_estimate"]), 4) if pd.notna(row["raw_estimate"]) else None,
                "adjusted_estimate": round(float(row["posterior_mean"]), 4),
                "ci_lower_90": round(float(row["ci_lower_90"]), 4),
                "ci_upper_90": round(float(row["ci_upper_90"]), 4),
                "ci_width_90": round(ci_w, 4),
                "rating_0_100": round(r_score, 2) if r_score is not None else None,
                "rating_ci_lower_90": round(r_low, 2) if r_low is not None else None,
                "rating_ci_upper_90": round(r_high, 2) if r_high is not None else None,
                "sample_size": int(n),
                "effective_sample_size": round(float(row["effective_sample_size"]), 1),
                "prior_strength": round(float(row["prior_strength"]), 1),
                "shrinkage_weight": round(sw, 4),
                "shrinkage_amount": round(float(row["shrinkage_amount"]), 4),
                "reliability_tier": tier,
                "data_coverage_note": cov_note,
                "model_version": MODEL_VERSION_ENGINE_A,
            }
        )

    return pd.DataFrame(rating_rows), pd.DataFrame(unc_rows)


def _assemble_skill_rows(
    base_df: pd.DataFrame,
    shrunk_df: pd.DataFrame,
    metric_name: str,
    discipline_scope: str,
    role_col: str,
    competition: str,
    cutoff_date: str | None,
    window_label: str,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "player_id": base_df["player_id"].values,
            "player_name": base_df["player_name"].values,
            "competition": competition,
            "cutoff_date": cutoff_date,
            "window_label": window_label,
            "discipline_scope": discipline_scope,
            "role_group": base_df[role_col].values,
            "metric_name": metric_name,
            "raw_estimate": shrunk_df["raw_estimate"].values,
            "posterior_mean": shrunk_df["posterior_mean"].values,
            "ci_lower_90": shrunk_df["ci_lower_90"].values,
            "ci_upper_90": shrunk_df["ci_upper_90"].values,
            "posterior_sd": shrunk_df["posterior_sd"].values,
            "prior_mean": shrunk_df["prior_mean"].values,
            "prior_strength": shrunk_df["prior_strength"].values,
            "shrinkage_weight": shrunk_df["shrinkage_weight"].values,
            "shrinkage_amount": shrunk_df["shrinkage_amount"].values,
            "sample_size": shrunk_df["sample_size"].values,
            "effective_sample_size": shrunk_df["effective_sample_size"].values,
            "prior_scope": shrunk_df["prior_scope"].values,
            "prior_n_players": shrunk_df["prior_n_players"].values,
            "model_version": MODEL_VERSION_ENGINE_A,
        }
    )
    return out


def compute_player_intelligence(
    competition: str = "ipl",
    season_from: str | None = None,
    season_to: str | None = None,
    cutoff_date: str | None = None,
    window_days: int | None = None,
    half_life_days: float | None = None,
    window_label: str = "career",
    roles_override: pd.DataFrame | None = None,
    features_override: ExtractedPlayerFeatures | None = None,
    db_path: Path | None = None,
) -> EngineAResult:
    """Run full Engine A pipeline: behavioral roles -> EB skill shrinkage -> 0-100 ratings & uncertainty."""
    features: ExtractedPlayerFeatures = (
        features_override
        if features_override is not None
        else extract_player_features(
            competition=competition,
            season_from=season_from,
            season_to=season_to,
            cutoff_date=cutoff_date,
            window_days=window_days,
            half_life_days=half_life_days,
            db_path=db_path,
        )
    )
    roles_df = roles_override if roles_override is not None else classify_roles(features, competition=competition)
    if roles_df.empty:
        empty = pd.DataFrame()
        return EngineAResult(roles_df, empty, empty, empty, features.marginal_wicket_runs, features.effective_cutoff_date)

    role_bat_map = roles_df.set_index("player_id")["primary_batting_role"].to_dict()
    role_bowl_map = roles_df.set_index("player_id")["primary_bowling_role"].to_dict()
    resolved_cutoff = features.effective_cutoff_date
    wicket_cost = features.marginal_wicket_runs

    skill_frames: list[pd.DataFrame] = []
    rating_frames: list[pd.DataFrame] = []
    unc_frames: list[pd.DataFrame] = []

    # --- BATTING SKILLS ---
    bat = features.batting.copy()
    if not bat.empty:
        bat["primary_batting_role"] = bat["player_id"].map(lambda p: role_bat_map.get(p, "insufficient_sample"))
        bat["raw_sr_diff"] = np.where(
            bat["eff_balls_faced"] > 0,
            bat["w_runs_above_context"] * 100.0 / bat["eff_balls_faced"],
            np.nan,
        )
        bat["raw_pp_sr_diff"] = np.where(
            bat["eff_pp_balls"] > 0,
            bat["w_pp_excess_runs"] * 100.0 / bat["eff_pp_balls"],
            np.nan,
        )
        bat["raw_mid_sr_diff"] = np.where(
            bat["eff_mid_balls"] > 0,
            bat["w_mid_excess_runs"] * 100.0 / bat["eff_mid_balls"],
            np.nan,
        )
        bat["raw_death_sr_diff"] = np.where(
            bat["eff_death_balls"] > 0,
            bat["w_death_excess_runs"] * 100.0 / bat["eff_death_balls"],
            np.nan,
        )
        bat["w_boundaries_all"] = bat["w_boundaries"]

        default_ball_var = float(bat["resid_ball_var"].iloc[0]) if pd.notna(bat["resid_ball_var"].iloc[0]) else 2.75
        s2_sr = max(default_ball_var, 0.5) * (100.0**2)
        s2_pp = max(float(bat["pp_ball_var"].iloc[0]) if pd.notna(bat["pp_ball_var"].iloc[0]) else default_ball_var, 0.5) * (100.0**2)
        s2_mid = max(float(bat["mid_ball_var"].iloc[0]) if pd.notna(bat["mid_ball_var"].iloc[0]) else default_ball_var, 0.5) * (100.0**2)
        s2_death = max(float(bat["death_ball_var"].iloc[0]) if pd.notna(bat["death_ball_var"].iloc[0]) else default_ball_var, 0.5) * (100.0**2)

        sr_eb = shrink_normal_with_roles(bat, "raw_sr_diff", "eff_balls_faced", "primary_batting_role", s2_sr, min_prior_trials=60.0)
        pp_sr_eb = shrink_normal_with_roles(bat, "raw_pp_sr_diff", "eff_pp_balls", "primary_batting_role", s2_pp, min_prior_trials=30.0)
        mid_sr_eb = shrink_normal_with_roles(bat, "raw_mid_sr_diff", "eff_mid_balls", "primary_batting_role", s2_mid, min_prior_trials=30.0)
        death_sr_eb = shrink_normal_with_roles(bat, "raw_death_sr_diff", "eff_death_balls", "primary_batting_role", s2_death, min_prior_trials=30.0)

        bnd_eb = shrink_beta_binomial_with_roles(bat, "w_boundaries_all", "eff_balls_faced", "primary_batting_role", min_prior_trials=60.0)
        dot_eb = shrink_beta_binomial_with_roles(bat, "w_batter_dots", "eff_balls_faced", "primary_batting_role", min_prior_trials=60.0)
        out_eb = shrink_beta_binomial_with_roles(bat, "w_official_outs", "eff_balls_faced", "primary_batting_role", min_prior_trials=60.0)

        # Consistency: within-player innings SR residual SD shrunk via Normal-Normal EB
        cons_var_vals = bat.loc[bat["consistency_innings_n"] >= 8, "innings_sr_resid_std"].dropna()
        med_cons_sd = float(cons_var_vals.median()) if len(cons_var_vals) > 0 else 45.0
        # Sampling variance of sample SD ~ sigma^2 / 2
        s2_cons = max((med_cons_sd**2) / 2.0, 200.0)
        cons_eb = shrink_normal_with_roles(
            bat,
            "innings_sr_resid_std",
            "consistency_innings_n",
            "primary_batting_role",
            within_unit_var=s2_cons,
            min_prior_trials=10.0,
        )

        # Composite Batting Net Value per 100 balls: scoring rate excess + wicket preservation value
        raw_out_rate = np.where(bat["eff_balls_faced"] > 0, bat["w_official_outs"] / bat["eff_balls_faced"], np.nan)
        raw_net_val = bat["raw_sr_diff"] + (out_eb["prior_mean"] - raw_out_rate) * wicket_cost * 100.0
        post_net_val = sr_eb["posterior_mean"] + (out_eb["prior_mean"] - out_eb["posterior_mean"]) * wicket_cost * 100.0
        net_var = (sr_eb["posterior_sd"] ** 2) + ((wicket_cost * 100.0) ** 2) * (out_eb["posterior_sd"] ** 2)
        net_sd = np.sqrt(np.maximum(net_var, 1e-6))
        net_sw = (sr_eb["shrinkage_weight"] + out_eb["shrinkage_weight"]) / 2.0
        net_ps = (sr_eb["prior_strength"] + out_eb["prior_strength"]) / 2.0

        net_eb = pd.DataFrame(
            {
                "raw_estimate": raw_net_val,
                "posterior_mean": post_net_val,
                "ci_lower_90": post_net_val - Z_90 * net_sd,
                "ci_upper_90": post_net_val + Z_90 * net_sd,
                "posterior_sd": net_sd,
                "prior_mean": sr_eb["prior_mean"],
                "prior_strength": net_ps,
                "shrinkage_weight": net_sw,
                "shrinkage_amount": 1.0 - net_sw,
                "sample_size": bat["balls_faced"],
                "effective_sample_size": bat["balls_faced"] + net_ps,
                "prior_scope": sr_eb["prior_scope"],
                "prior_n_players": sr_eb["prior_n_players"],
            },
            index=bat.index,
        )

        # Preserve unweighted raw sample_size for evaluation thresholds
        for df_eb, col_n in [
            (sr_eb, "balls_faced"),
            (pp_sr_eb, "pp_balls"),
            (mid_sr_eb, "mid_balls"),
            (death_sr_eb, "death_balls"),
            (bnd_eb, "balls_faced"),
            (dot_eb, "balls_faced"),
            (out_eb, "balls_faced"),
            (cons_eb, "consistency_innings_n"),
        ]:
            df_eb["sample_size"] = bat[col_n].values

        bat_metrics = [
            ("bat_net_value_per_100b", net_eb, "batting_overall", True, MIN_EVAL_BAT_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bat_sr_diff", sr_eb, "batting_scoring_efficiency", True, MIN_EVAL_BAT_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bat_pp_sr_diff", pp_sr_eb, "batting_powerplay", True, MIN_EVAL_BAT_PHASE, REF_MIN_PHASE_BALLS),
            ("bat_mid_sr_diff", mid_sr_eb, "batting_middle", True, MIN_EVAL_BAT_PHASE, REF_MIN_PHASE_BALLS),
            ("bat_death_sr_diff", death_sr_eb, "batting_death", True, MIN_EVAL_BAT_PHASE, REF_MIN_PHASE_BALLS),
            ("bat_boundary_rate", bnd_eb, "batting_boundary_hitting", True, MIN_EVAL_BAT_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bat_dot_rate", dot_eb, "batting_dot_avoidance", False, MIN_EVAL_BAT_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bat_dismissal_rate", out_eb, None, False, MIN_EVAL_BAT_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bat_innings_sr_std", cons_eb, "batting_consistency", False, MIN_EVAL_CONSISTENCY_INNS, REF_MIN_CONSISTENCY_INNS),
        ]

        bat_cum_map = {
            str(r["player_id"]): (float(r["runs_above_context_avg"]), float(r["runs"]))
            for _, r in bat.iterrows()
        }

        bat_skills = pd.concat(
            [
                _assemble_skill_rows(bat, df_eb, m_name, "batting", "primary_batting_role", competition, resolved_cutoff, window_label)
                for m_name, df_eb, _, _, _, _ in bat_metrics
            ],
            ignore_index=True,
        )
        skill_frames.append(bat_skills)

        for m_name, _, r_name, hib, min_ev, ref_min in bat_metrics:
            if r_name is None:
                continue
            r_df, u_df = _normalize_skill_to_rating(
                skill_df=bat_skills,
                roles_df=roles_df,
                metric_name=m_name,
                rating_name=r_name,
                discipline_scope="batting",
                higher_is_better=hib,
                min_eval_trials=min_ev,
                ref_min_trials=ref_min,
                cum_col_map=bat_cum_map,
                role_col_name="primary_batting_role",
                competition=competition,
                cutoff_date=resolved_cutoff,
                window_label=window_label,
            )
            rating_frames.append(r_df)
            unc_frames.append(u_df)

    # --- BOWLING SKILLS ---
    bowl = features.bowling.copy()
    if not bowl.empty:
        bowl["primary_bowling_role"] = bowl["player_id"].map(lambda p: role_bowl_map.get(p, "insufficient_sample"))
        bowl["raw_econ_saved"] = np.where(
            bowl["eff_legal_balls"] > 0,
            bowl["w_runs_saved_above_context"] * 6.0 / bowl["eff_legal_balls"],
            np.nan,
        )
        bowl["raw_pp_econ_saved"] = np.where(
            bowl["eff_pp_balls"] > 0,
            bowl["w_pp_runs_saved"] * 6.0 / bowl["eff_pp_balls"],
            np.nan,
        )
        bowl["raw_mid_econ_saved"] = np.where(
            bowl["eff_mid_balls"] > 0,
            bowl["w_mid_runs_saved"] * 6.0 / bowl["eff_mid_balls"],
            np.nan,
        )
        bowl["raw_death_econ_saved"] = np.where(
            bowl["eff_death_balls"] > 0,
            bowl["w_death_runs_saved"] * 6.0 / bowl["eff_death_balls"],
            np.nan,
        )

        default_bowl_var = float(bowl["resid_ball_var"].iloc[0]) if pd.notna(bowl["resid_ball_var"].iloc[0]) else 2.75
        s2_ec = max(default_bowl_var, 0.5) * (6.0**2)
        s2_pp_ec = max(float(bowl["pp_ball_var"].iloc[0]) if pd.notna(bowl["pp_ball_var"].iloc[0]) else default_bowl_var, 0.5) * (6.0**2)
        s2_mid_ec = max(float(bowl["mid_ball_var"].iloc[0]) if pd.notna(bowl["mid_ball_var"].iloc[0]) else default_bowl_var, 0.5) * (6.0**2)
        s2_death_ec = max(float(bowl["death_ball_var"].iloc[0]) if pd.notna(bowl["death_ball_var"].iloc[0]) else default_bowl_var, 0.5) * (6.0**2)

        ec_eb = shrink_normal_with_roles(bowl, "raw_econ_saved", "eff_legal_balls", "primary_bowling_role", s2_ec, min_prior_trials=60.0)
        pp_ec_eb = shrink_normal_with_roles(bowl, "raw_pp_econ_saved", "eff_pp_balls", "primary_bowling_role", s2_pp_ec, min_prior_trials=30.0)
        mid_ec_eb = shrink_normal_with_roles(bowl, "raw_mid_econ_saved", "eff_mid_balls", "primary_bowling_role", s2_mid_ec, min_prior_trials=30.0)
        death_ec_eb = shrink_normal_with_roles(bowl, "raw_death_econ_saved", "eff_death_balls", "primary_bowling_role", s2_death_ec, min_prior_trials=30.0)

        wkt_eb = shrink_beta_binomial_with_roles(bowl, "w_bowler_wickets", "eff_legal_balls", "primary_bowling_role", min_prior_trials=60.0)
        bdot_eb = shrink_beta_binomial_with_roles(bowl, "w_bowler_dots", "eff_legal_balls", "primary_bowling_role", min_prior_trials=60.0)
        bcon_eb = shrink_beta_binomial_with_roles(bowl, "w_boundaries_conceded", "eff_legal_balls", "primary_bowling_role", min_prior_trials=60.0)

        # Composite Bowling Net Value per 4-Over Spell (24 balls): 4 * econ_saved + 24 * (wkt_rate - prior_wkt) * wicket_cost
        raw_wkt_rate = np.where(bowl["eff_legal_balls"] > 0, bowl["w_bowler_wickets"] / bowl["eff_legal_balls"], np.nan)
        raw_bowl_net = 4.0 * bowl["raw_econ_saved"] + 24.0 * (raw_wkt_rate - wkt_eb["prior_mean"]) * wicket_cost
        post_bowl_net = 4.0 * ec_eb["posterior_mean"] + 24.0 * (wkt_eb["posterior_mean"] - wkt_eb["prior_mean"]) * wicket_cost
        bowl_net_var = (4.0**2) * (ec_eb["posterior_sd"] ** 2) + ((24.0 * wicket_cost) ** 2) * (wkt_eb["posterior_sd"] ** 2)
        bowl_net_sd = np.sqrt(np.maximum(bowl_net_var, 1e-6))
        bowl_net_sw = (ec_eb["shrinkage_weight"] + wkt_eb["shrinkage_weight"]) / 2.0
        bowl_net_ps = (ec_eb["prior_strength"] + wkt_eb["prior_strength"]) / 2.0

        bowl_net_eb = pd.DataFrame(
            {
                "raw_estimate": raw_bowl_net,
                "posterior_mean": post_bowl_net,
                "ci_lower_90": post_bowl_net - Z_90 * bowl_net_sd,
                "ci_upper_90": post_bowl_net + Z_90 * bowl_net_sd,
                "posterior_sd": bowl_net_sd,
                "prior_mean": 4.0 * ec_eb["prior_mean"],
                "prior_strength": bowl_net_ps,
                "shrinkage_weight": bowl_net_sw,
                "shrinkage_amount": 1.0 - bowl_net_sw,
                "sample_size": bowl["legal_balls"],
                "effective_sample_size": bowl["legal_balls"] + bowl_net_ps,
                "prior_scope": ec_eb["prior_scope"],
                "prior_n_players": ec_eb["prior_n_players"],
            },
            index=bowl.index,
        )

        for df_eb, col_n in [
            (ec_eb, "legal_balls"),
            (pp_ec_eb, "pp_balls"),
            (mid_ec_eb, "mid_balls"),
            (death_ec_eb, "death_balls"),
            (wkt_eb, "legal_balls"),
            (bdot_eb, "legal_balls"),
            (bcon_eb, "legal_balls"),
        ]:
            df_eb["sample_size"] = bowl[col_n].values

        bowl_metrics = [
            ("bowl_net_value_per_4ov", bowl_net_eb, "bowling_overall", True, MIN_EVAL_BOWL_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bowl_econ_saved_per_over", ec_eb, "bowling_economy_control", True, MIN_EVAL_BOWL_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bowl_pp_econ_saved", pp_ec_eb, "bowling_powerplay", True, MIN_EVAL_BOWL_PHASE, REF_MIN_PHASE_BALLS),
            ("bowl_mid_econ_saved", mid_ec_eb, "bowling_middle", True, MIN_EVAL_BOWL_PHASE, REF_MIN_PHASE_BALLS),
            ("bowl_death_econ_saved", death_ec_eb, "bowling_death", True, MIN_EVAL_BOWL_PHASE, REF_MIN_PHASE_BALLS),
            ("bowl_wicket_rate", wkt_eb, "bowling_wicket_taking", True, MIN_EVAL_BOWL_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bowl_dot_rate", bdot_eb, "bowling_dot_generation", True, MIN_EVAL_BOWL_OVERALL, REF_MIN_OVERALL_BALLS),
            ("bowl_boundary_conceded_rate", bcon_eb, "bowling_boundary_prevention", False, MIN_EVAL_BOWL_OVERALL, REF_MIN_OVERALL_BALLS),
        ]

        bowl_cum_map = {
            str(r["player_id"]): (float(r["runs_saved_above_context_avg"]), float(r["bowler_wickets"]))
            for _, r in bowl.iterrows()
        }

        bowl_skills = pd.concat(
            [
                _assemble_skill_rows(bowl, df_eb, m_name, "bowling", "primary_bowling_role", competition, resolved_cutoff, window_label)
                for m_name, df_eb, _, _, _, _ in bowl_metrics
            ],
            ignore_index=True,
        )
        skill_frames.append(bowl_skills)

        for m_name, _, r_name, hib, min_ev, ref_min in bowl_metrics:
            r_df, u_df = _normalize_skill_to_rating(
                skill_df=bowl_skills,
                roles_df=roles_df,
                metric_name=m_name,
                rating_name=r_name,
                discipline_scope="bowling",
                higher_is_better=hib,
                min_eval_trials=min_ev,
                ref_min_trials=ref_min,
                cum_col_map=bowl_cum_map,
                role_col_name="primary_bowling_role",
                competition=competition,
                cutoff_date=resolved_cutoff,
                window_label=window_label,
            )
            rating_frames.append(r_df)
            unc_frames.append(u_df)

    non_empty_skills = [f.dropna(axis=1, how="all") for f in skill_frames if not f.empty]
    non_empty_ratings = [f.dropna(axis=1, how="all") for f in rating_frames if not f.empty]
    non_empty_unc = [f.dropna(axis=1, how="all") for f in unc_frames if not f.empty]
    skills_all = pd.concat(non_empty_skills, ignore_index=True) if non_empty_skills else pd.DataFrame()
    ratings_all = pd.concat(non_empty_ratings, ignore_index=True) if non_empty_ratings else pd.DataFrame()
    unc_all = pd.concat(non_empty_unc, ignore_index=True) if non_empty_unc else pd.DataFrame()

    return EngineAResult(
        roles=roles_df,
        skill_estimates=skills_all,
        ratings=ratings_all,
        uncertainty=unc_all,
        marginal_wicket_runs=wicket_cost,
        cutoff_date=resolved_cutoff,
    )
