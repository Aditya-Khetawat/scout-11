"""Propagate opportunity and conditional skill uncertainty into player_season_projections."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_b2.dataset import MODEL_VERSION_ENGINE_B2

Z_80 = 1.2815515655446004


def select_best_models(validation_df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Select the best-validated model per (layer, target_name) on overall out-of-sample MAE."""
    if validation_df.empty:
        return {}
    ov = validation_df[validation_df["slice_type"] == "overall"].copy()
    selected: dict[tuple[str, str], str] = {}
    for (layer, t_name), grp in ov.groupby(["layer", "target_name"]):
        if t_name == "appeared_in_ipl" and "brier_score" in grp.columns and grp["brier_score"].notna().any():
            best_row = grp.sort_values("brier_score", ascending=True).iloc[0]
        else:
            best_row = grp.sort_values("mae", ascending=True).iloc[0]
        selected[(str(layer), str(t_name))] = str(best_row["model_name"])
    return selected


def build_player_season_projections(
    features_df: pd.DataFrame,
    opp_preds: pd.DataFrame,
    skill_preds: pd.DataFrame,
    validation_df: pd.DataFrame,
    n_draws: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Combine Layer A and Layer B predictive distributions via Monte Carlo uncertainty propagation."""
    if features_df.empty:
        return pd.DataFrame()

    selected = select_best_models(validation_df)
    p_appear_model = selected.get(("layer_a_opportunity", "appeared_in_ipl"), "model_opp_logistic")
    xi_model = selected.get(("layer_a_opportunity", "xi_matches"), "model_opp_ridge")
    balls_model = selected.get(("layer_a_opportunity", "balls_faced"), "model_opp_ridge")
    overs_model = selected.get(("layer_a_opportunity", "overs_bowled"), "model_opp_ridge")
    bat_sr_model = selected.get(("layer_b_conditional_skill", "bat_sr_diff"), "model_b2_ridge")
    bat_bnd_model = selected.get(("layer_b_conditional_skill", "bat_boundary_rate"), "model_b2_ridge")
    bowl_ec_model = selected.get(("layer_b_conditional_skill", "bowl_econ_saved"), "model_engine_a_eb")
    bowl_wkt_model = selected.get(("layer_b_conditional_skill", "bowl_wicket_rate"), "model_engine_a_eb")

    # Index predictions by (player_id, target_season) for fast lookup
    def _extract_pred_slice(df: pd.DataFrame, col_name: str, target_val: str, model_val: str, prefix: str) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["player_id", "target_season"])
        sub = df[(df[col_name] == target_val) & (df["model_name"] == model_val)][
            ["player_id", "target_season", "predicted", "pred_ci_lower_80", "pred_ci_upper_80"]
        ].drop_duplicates(subset=["player_id", "target_season"])
        return sub.rename(
            columns={
                "predicted": f"{prefix}_mean",
                "pred_ci_lower_80": f"{prefix}_p10",
                "pred_ci_upper_80": f"{prefix}_p90",
            }
        )

    # Restrict projections to seasons covered in evaluation predictions
    eval_seasons = sorted(set(opp_preds["target_season"].unique()) | set(skill_preds["target_season"].unique()))
    base = features_df[features_df["target_season"].isin(eval_seasons)][
        [
            "player_id",
            "player_name",
            "target_season",
            "cutoff_date",
            "eligibility_cohort",
            "bat_experience_group",
            "bowl_experience_group",
            "pre_cutoff_discipline",
            "pre_cutoff_bat_role",
            "pre_cutoff_bowl_role",
            "ipl_balls_faced",
            "ipl_legal_balls_bowled",
            "sma_balls_faced",
            "sma_legal_balls_bowled",
            "t20i_balls_faced",
            "t20i_legal_balls_bowled",
        ]
    ].copy()

    slices = [
        _extract_pred_slice(opp_preds, "target_name", "appeared_in_ipl", p_appear_model, "prob_appear"),
        _extract_pred_slice(opp_preds, "target_name", "xi_matches", xi_model, "cond_xi"),
        _extract_pred_slice(opp_preds, "target_name", "balls_faced", balls_model, "cond_balls"),
        _extract_pred_slice(opp_preds, "target_name", "overs_bowled", overs_model, "cond_overs"),
        _extract_pred_slice(skill_preds, "target_name", "bat_sr_diff", bat_sr_model, "cond_bat_sr_diff"),
        _extract_pred_slice(skill_preds, "target_name", "bat_boundary_rate", bat_bnd_model, "cond_bat_bnd"),
        _extract_pred_slice(skill_preds, "target_name", "bowl_econ_saved", bowl_ec_model, "cond_bowl_econ_saved"),
        _extract_pred_slice(skill_preds, "target_name", "bowl_wicket_rate", bowl_wkt_model, "cond_bowl_wkt_rate"),
    ]
    for sl in slices:
        if not sl.empty:
            base = base.merge(sl, on=["player_id", "target_season"], how="left")

    # Fill missing conditional slices cleanly ONLY for rows with valid Layer A/B predictions
    rng = np.random.default_rng(seed)
    n_rows = len(base)

    def _sd_from_80(p10: np.ndarray, p90: np.ndarray, default_sd: float) -> np.ndarray:
        half = (p90 - p10) / (2.0 * Z_80)
        return np.where(np.isfinite(half) & (half > 0), half, default_sd)

    p_app = np.clip(base.get("prob_appear_mean", pd.Series(0.0, index=base.index)).fillna(0.0).to_numpy(dtype=float), 0.0, 1.0)
    b_mu = base.get("cond_balls_mean", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float)
    b_sd = _sd_from_80(
        base.get("cond_balls_p10", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        base.get("cond_balls_p90", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        80.0,
    )
    sr_mu = base.get("cond_bat_sr_diff_mean", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float)
    sr_sd = _sd_from_80(
        base.get("cond_bat_sr_diff_p10", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        base.get("cond_bat_sr_diff_p90", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        18.0,
    )

    o_mu = base.get("cond_overs_mean", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float)
    o_sd = _sd_from_80(
        base.get("cond_overs_p10", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        base.get("cond_overs_p90", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        12.0,
    )
    ec_mu = base.get("cond_bowl_econ_saved_mean", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float)
    ec_sd = _sd_from_80(
        base.get("cond_bowl_econ_saved_p10", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        base.get("cond_bowl_econ_saved_p90", pd.Series(np.nan, index=base.index)).to_numpy(dtype=float),
        1.1,
    )

    # Monte Carlo uncertainty propagation across (appeared) x (opportunity | appeared) x (rate skill)
    cond_bat_mean = np.full(n_rows, np.nan)
    cond_bat_p10 = np.full(n_rows, np.nan)
    cond_bat_p90 = np.full(n_rows, np.nan)
    uncond_bat_mean = np.full(n_rows, np.nan)
    uncond_bat_p10 = np.full(n_rows, np.nan)
    uncond_bat_p90 = np.full(n_rows, np.nan)

    bat_valid = np.isfinite(b_mu) & np.isfinite(sr_mu)
    if np.any(bat_valid):
        idx_b = np.where(bat_valid)[0]
        balls_draws = np.clip(rng.normal(b_mu[idx_b, None], b_sd[idx_b, None], size=(len(idx_b), n_draws)), 0.0, 750.0)
        sr_draws = rng.normal(sr_mu[idx_b, None], sr_sd[idx_b, None], size=(len(idx_b), n_draws))
        app_draws = rng.binomial(1, p_app[idx_b, None], size=(len(idx_b), n_draws))
        cond_runs = balls_draws * (sr_draws / 100.0)
        uncond_runs = app_draws * cond_runs

        cond_bat_mean[idx_b] = np.round(np.mean(cond_runs, axis=1), 2)
        cond_bat_p10[idx_b] = np.round(np.quantile(cond_runs, 0.10, axis=1), 2)
        cond_bat_p90[idx_b] = np.round(np.quantile(cond_runs, 0.90, axis=1), 2)
        uncond_bat_mean[idx_b] = np.round(np.mean(uncond_runs, axis=1), 2)
        uncond_bat_p10[idx_b] = np.round(np.quantile(uncond_runs, 0.10, axis=1), 2)
        uncond_bat_p90[idx_b] = np.round(np.quantile(uncond_runs, 0.90, axis=1), 2)

    cond_bowl_mean = np.full(n_rows, np.nan)
    cond_bowl_p10 = np.full(n_rows, np.nan)
    cond_bowl_p90 = np.full(n_rows, np.nan)
    uncond_bowl_mean = np.full(n_rows, np.nan)
    uncond_bowl_p10 = np.full(n_rows, np.nan)
    uncond_bowl_p90 = np.full(n_rows, np.nan)

    bowl_valid = np.isfinite(o_mu) & np.isfinite(ec_mu)
    if np.any(bowl_valid):
        idx_w = np.where(bowl_valid)[0]
        overs_draws = np.clip(rng.normal(o_mu[idx_w, None], o_sd[idx_w, None], size=(len(idx_w), n_draws)), 0.0, 70.0)
        ec_draws = rng.normal(ec_mu[idx_w, None], ec_sd[idx_w, None], size=(len(idx_w), n_draws))
        app_draws = rng.binomial(1, p_app[idx_w, None], size=(len(idx_w), n_draws))
        cond_saved = overs_draws * ec_draws
        uncond_saved = app_draws * cond_saved

        cond_bowl_mean[idx_w] = np.round(np.mean(cond_saved, axis=1), 2)
        cond_bowl_p10[idx_w] = np.round(np.quantile(cond_saved, 0.10, axis=1), 2)
        cond_bowl_p90[idx_w] = np.round(np.quantile(cond_saved, 0.90, axis=1), 2)
        uncond_bowl_mean[idx_w] = np.round(np.mean(uncond_saved, axis=1), 2)
        uncond_bowl_p10[idx_w] = np.round(np.quantile(uncond_saved, 0.10, axis=1), 2)
        uncond_bowl_p90[idx_w] = np.round(np.quantile(uncond_saved, 0.90, axis=1), 2)

    base["cond_bat_runs_above_avg_mean"] = cond_bat_mean
    base["cond_bat_runs_above_avg_p10"] = cond_bat_p10
    base["cond_bat_runs_above_avg_p90"] = cond_bat_p90
    base["uncond_bat_runs_above_avg_mean"] = uncond_bat_mean
    base["uncond_bat_runs_above_avg_p10"] = uncond_bat_p10
    base["uncond_bat_runs_above_avg_p90"] = uncond_bat_p90

    base["cond_bowl_runs_saved_mean"] = cond_bowl_mean
    base["cond_bowl_runs_saved_p10"] = cond_bowl_p10
    base["cond_bowl_runs_saved_p90"] = cond_bowl_p90
    base["uncond_bowl_runs_saved_mean"] = uncond_bowl_mean
    base["uncond_bowl_runs_saved_p10"] = uncond_bowl_p10
    base["uncond_bowl_runs_saved_p90"] = uncond_bowl_p90

    base["opp_appearance_model"] = p_appear_model
    base["bat_skill_model_selected"] = bat_sr_model
    base["bowl_skill_model_selected"] = bowl_ec_model
    base["model_version"] = MODEL_VERSION_ENGINE_B2
    return base
