"""Statistical cross-league translation models (baselines, Ridge, role-calibrated Ridge)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

BAT_ROLES = ("opener", "top_order", "middle_order", "finisher", "lower_order")
BOWL_ROLES = ("powerplay_specialist", "middle_overs_specialist", "death_specialist", "general_purpose_bowler")


@dataclass
class TargetSpec:
    target_metric: str
    discipline: str
    target_col: str
    target_balls_col: str
    min_target_balls: int
    ipl_ea_col: str
    ipl_raw_col: str
    sma_ea_col: str
    sma_raw_col: str
    t20i_ea_col: str
    t20i_raw_col: str
    aux_sma_col: str
    aux_t20i_col: str


TARGET_SPECS: dict[str, TargetSpec] = {
    "bat_sr_diff": TargetSpec(
        target_metric="bat_sr_diff",
        discipline="batting",
        target_col="ipl_season_bat_sr_diff",
        target_balls_col="ipl_season_bat_balls",
        min_target_balls=40,
        ipl_ea_col="ea_bat_sr_diff",
        ipl_raw_col="raw_bat_sr_diff",
        sma_ea_col="ea_bat_sr_diff",
        sma_raw_col="raw_bat_sr_diff",
        t20i_ea_col="ea_bat_sr_diff",
        t20i_raw_col="raw_bat_sr_diff",
        aux_sma_col="ea_bat_boundary_rate",
        aux_t20i_col="ea_bat_boundary_rate",
    ),
    "bat_boundary_rate": TargetSpec(
        target_metric="bat_boundary_rate",
        discipline="batting",
        target_col="ipl_season_bat_boundary_rate",
        target_balls_col="ipl_season_bat_balls",
        min_target_balls=40,
        ipl_ea_col="ea_bat_boundary_rate",
        ipl_raw_col="raw_bat_boundary_rate",
        sma_ea_col="ea_bat_boundary_rate",
        sma_raw_col="raw_bat_boundary_rate",
        t20i_ea_col="ea_bat_boundary_rate",
        t20i_raw_col="raw_bat_boundary_rate",
        aux_sma_col="ea_bat_sr_diff",
        aux_t20i_col="ea_bat_sr_diff",
    ),
    "bowl_econ_saved": TargetSpec(
        target_metric="bowl_econ_saved",
        discipline="bowling",
        target_col="ipl_season_bowl_econ_saved",
        target_balls_col="ipl_season_bowl_balls",
        min_target_balls=48,
        ipl_ea_col="ea_bowl_econ_saved_per_over",
        ipl_raw_col="raw_bowl_econ_saved_per_over",
        sma_ea_col="ea_bowl_econ_saved_per_over",
        sma_raw_col="raw_bowl_econ_saved_per_over",
        t20i_ea_col="ea_bowl_econ_saved_per_over",
        t20i_raw_col="raw_bowl_econ_saved_per_over",
        aux_sma_col="ea_bowl_dot_rate",
        aux_t20i_col="ea_bowl_dot_rate",
    ),
    "bowl_wicket_rate": TargetSpec(
        target_metric="bowl_wicket_rate",
        discipline="bowling",
        target_col="ipl_season_bowl_wicket_rate",
        target_balls_col="ipl_season_bowl_balls",
        min_target_balls=48,
        ipl_ea_col="ea_bowl_wicket_rate",
        ipl_raw_col="raw_bowl_wicket_rate",
        sma_ea_col="ea_bowl_wicket_rate",
        sma_raw_col="raw_bowl_wicket_rate",
        t20i_ea_col="ea_bowl_wicket_rate",
        t20i_raw_col="raw_bowl_wicket_rate",
        aux_sma_col="ea_bowl_econ_saved_per_over",
        aux_t20i_col="ea_bowl_econ_saved_per_over",
    ),
}


def _build_design_matrix(
    df: pd.DataFrame,
    spec: TargetSpec,
    means: dict[str, float],
    include_ipl: bool = True,
    include_role_interactions: bool = False,
) -> np.ndarray:
    roles = BAT_ROLES if spec.discipline == "batting" else BOWL_ROLES
    cols: list[np.ndarray] = []

    has_sma = (df["sma_balls"] > 0).to_numpy(dtype=float)
    has_t20i = (df["t20i_balls"] > 0).to_numpy(dtype=float)

    sma_skill = np.where(has_sma > 0, df["sma_ea_skill"].fillna(means["sma_skill"]).to_numpy(dtype=float) - means["sma_skill"], 0.0)
    sma_aux = np.where(has_sma > 0, df["sma_aux"].fillna(means["sma_aux"]).to_numpy(dtype=float) - means["sma_aux"], 0.0)
    sma_logb = np.log1p(df["sma_balls"].fillna(0.0).to_numpy(dtype=float))

    t20i_skill = np.where(has_t20i > 0, df["t20i_ea_skill"].fillna(means["t20i_skill"]).to_numpy(dtype=float) - means["t20i_skill"], 0.0)
    t20i_aux = np.where(has_t20i > 0, df["t20i_aux"].fillna(means["t20i_aux"]).to_numpy(dtype=float) - means["t20i_aux"], 0.0)
    t20i_logb = np.log1p(df["t20i_balls"].fillna(0.0).to_numpy(dtype=float))

    cols.extend([has_sma, sma_skill, sma_aux, sma_logb, has_t20i, t20i_skill, t20i_aux, t20i_logb])

    if include_ipl:
        has_ipl = (df["ipl_prior_balls"] > 0).to_numpy(dtype=float)
        ipl_skill = np.where(has_ipl > 0, df["ipl_ea_skill"].fillna(means["ipl_skill"]).to_numpy(dtype=float) - means["ipl_skill"], 0.0)
        ipl_logb = np.log1p(df["ipl_prior_balls"].fillna(0.0).to_numpy(dtype=float))
        cols.extend([has_ipl, ipl_skill, ipl_logb])

    role_series = df["pre_cutoff_role"].fillna("unknown").astype(str)
    for role in roles:
        r_ind = (role_series == role).to_numpy(dtype=float)
        cols.append(r_ind)
        if include_role_interactions:
            cols.append(r_ind * sma_skill)
            cols.append(r_ind * t20i_skill)

    return np.column_stack(cols)


def _compute_train_means(train_df: pd.DataFrame) -> dict[str, float]:
    def safe_mean(series: pd.Series) -> float:
        vals = series.dropna().to_numpy(dtype=float)
        return float(np.mean(vals)) if len(vals) > 0 else 0.0

    return {
        "target": safe_mean(train_df["target_y"]),
        "ipl_skill": safe_mean(train_df.loc[train_df["ipl_prior_balls"] > 0, "ipl_ea_skill"]),
        "sma_skill": safe_mean(train_df.loc[train_df["sma_balls"] > 0, "sma_ea_skill"]),
        "sma_aux": safe_mean(train_df.loc[train_df["sma_balls"] > 0, "sma_aux"]),
        "t20i_skill": safe_mean(train_df.loc[train_df["t20i_balls"] > 0, "t20i_ea_skill"]),
        "t20i_aux": safe_mean(train_df.loc[train_df["t20i_balls"] > 0, "t20i_aux"]),
    }


def fit_and_predict_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: TargetSpec,
) -> dict[str, np.ndarray]:
    """Fit baseline and cross-league Ridge models on train_df and predict on test_df."""
    means = _compute_train_means(train_df)
    y_train = train_df["target_y"].to_numpy(dtype=float)
    sample_w = np.sqrt(np.maximum(train_df["target_balls"].to_numpy(dtype=float), 1.0))

    preds: dict[str, np.ndarray] = {}

    # 1. Baseline: IPL-only (Engine A prior IPL skill, else training population mean)
    ipl_only = np.where(
        (test_df["ipl_prior_balls"] > 0) & np.isfinite(test_df["ipl_ea_skill"]),
        test_df["ipl_ea_skill"].to_numpy(dtype=float),
        means["target"],
    )
    preds["baseline_ipl_only"] = ipl_only

    # 2. Baseline: Naive uncalibrated other-league (raw SMAT -> raw T20I -> train mean for <120 IPL balls)
    naive = np.full(len(test_df), means["target"], dtype=float)
    for i, (_, row) in enumerate(test_df.iterrows()):
        if row["ipl_prior_balls"] >= 120 and pd.notna(row["ipl_raw_skill"]):
            naive[i] = float(row["ipl_raw_skill"])
        elif row["sma_balls"] >= 40 and pd.notna(row["sma_raw_skill"]):
            naive[i] = float(row["sma_raw_skill"])
        elif row["t20i_balls"] >= 40 and pd.notna(row["t20i_raw_skill"]):
            naive[i] = float(row["t20i_raw_skill"])
        elif row["ipl_prior_balls"] > 0 and pd.notna(row["ipl_raw_skill"]):
            naive[i] = float(row["ipl_raw_skill"])
    preds["baseline_naive_other_league"] = naive

    # 3. Cross-league Ridge (IPL + SMAT + T20I + role)
    for m_name, inc_ipl, inc_int in [
        ("model_cross_league_ridge", True, False),
        ("model_cross_league_role_cal", True, True),
        ("model_cross_league_no_ipl", False, False),
    ]:
        X_tr = _build_design_matrix(train_df, spec, means, include_ipl=inc_ipl, include_role_interactions=inc_int)
        X_te = _build_design_matrix(test_df, spec, means, include_ipl=inc_ipl, include_role_interactions=inc_int)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        reg = RidgeCV(alphas=np.array([1.0, 5.0, 15.0, 50.0, 150.0, 400.0]))
        reg.fit(X_tr_s, y_train, sample_weight=sample_w)
        preds[m_name] = reg.predict(X_te_s)

    return preds
