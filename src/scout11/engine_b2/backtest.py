"""End-to-end Engine B2 chronological backtesting, calibration checks, and projection builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_b2.dataset import (
    MODEL_VERSION_ENGINE_B2,
    build_forecast_features,
    extract_season_target_actuals,
)
from scout11.engine_b2.opportunity import run_opportunity_backtest
from scout11.engine_b2.projections import build_player_season_projections, select_best_models
from scout11.engine_b2.skill_models import run_skill_backtest


@dataclass
class EngineB2Result:
    forecast_features: pd.DataFrame
    opportunity_predictions: pd.DataFrame
    skill_predictions: pd.DataFrame
    projections: pd.DataFrame
    validation: pd.DataFrame
    calibration_buckets: pd.DataFrame
    selected_models: dict[tuple[str, str], str]


def _compute_calibration_buckets(
    opp_preds: pd.DataFrame,
    skill_preds: pd.DataFrame,
    selected: dict[tuple[str, str], str],
) -> pd.DataFrame:
    """Compute predicted-bucket calibration curves for binary appearance and conditional skills."""
    rows: list[dict[str, Any]] = []

    # Binary appearance calibration by eligibility cohort (deciles / quantile bins)
    app_m = selected.get(("layer_a_opportunity", "appeared_in_ipl"), "model_opp_logistic")
    for cohort in ("active_ipl_pool", "cross_league_prospect_pool"):
        sub = opp_preds[
            (opp_preds["target_name"] == "appeared_in_ipl")
            & (opp_preds["model_name"] == app_m)
            & (opp_preds["eligibility_cohort"] == cohort)
        ].copy()
        if len(sub) < 20:
            continue
        sub["bucket"] = pd.qcut(sub["predicted"].rank(method="first"), q=5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"])
        for b_val, grp in sub.groupby("bucket", observed=True):
            rows.append(
                {
                    "target_name": f"appeared_in_ipl ({cohort})",
                    "model_name": app_m,
                    "bucket": str(b_val),
                    "n": int(len(grp)),
                    "mean_predicted": round(float(grp["predicted"].mean()), 4),
                    "mean_actual": round(float(grp["actual"].mean()), 4),
                }
            )

    # Conditional skill calibration (quintiles)
    for t_name in ("bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved"):
        m_name = selected.get(("layer_b_conditional_skill", t_name))
        if not m_name:
            continue
        sub = skill_preds[(skill_preds["target_name"] == t_name) & (skill_preds["model_name"] == m_name)].copy()
        if len(sub) < 25:
            continue
        sub["bucket"] = pd.qcut(sub["predicted"].rank(method="first"), q=5, labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"])
        for b_val, grp in sub.groupby("bucket", observed=True):
            rows.append(
                {
                    "target_name": t_name,
                    "model_name": m_name,
                    "bucket": str(b_val),
                    "n": int(len(grp)),
                    "mean_predicted": round(float(grp["predicted"].mean()), 4),
                    "mean_actual": round(float(grp["actual"].mean()), 4),
                }
            )

    return pd.DataFrame(rows)


def run_engine_b2(
    target_seasons: list[str] | None = None,
    eval_seasons: list[str] | None = None,
    db_path: Path | None = None,
) -> EngineB2Result:
    """Execute full Engine B2 dataset build, Layer A & B backtests, and Monte Carlo projections."""
    if target_seasons is None:
        target_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    if eval_seasons is None:
        eval_seasons = [s for s in target_seasons if s > target_seasons[0]]

    features_df = build_forecast_features(target_seasons=target_seasons, db_path=db_path)
    actuals_df = extract_season_target_actuals(target_seasons=target_seasons, db_path=db_path)

    # Join actual targets strictly inside the backtest panel (never stored inside forecast_features)
    panel = features_df.merge(actuals_df, on=["player_id", "target_season"], how="left")
    for col in ("appeared_in_ipl", "used_as_bowler", "actual_xi_matches", "actual_innings_batted", "actual_innings_bowled", "actual_balls_faced", "actual_legal_balls_bowled", "actual_overs_bowled"):
        if col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(0.0)
    panel["appeared_in_ipl"] = panel["appeared_in_ipl"].astype(int)
    panel["used_as_bowler"] = panel["used_as_bowler"].astype(int)

    opp_preds, opp_val = run_opportunity_backtest(panel=panel, eval_seasons=eval_seasons)
    skill_preds, skill_val = run_skill_backtest(panel=panel, eval_seasons=eval_seasons)

    non_empty_v = [v.dropna(axis=1, how="all") for v in (opp_val, skill_val) if not v.empty]
    val_all = pd.concat(non_empty_v, ignore_index=True) if non_empty_v else pd.DataFrame()
    selected = select_best_models(val_all)
    cal_df = _compute_calibration_buckets(opp_preds, skill_preds, selected)

    projections_df = build_player_season_projections(
        features_df=features_df,
        opp_preds=opp_preds,
        skill_preds=skill_preds,
        validation_df=val_all,
    )

    return EngineB2Result(
        forecast_features=features_df,
        opportunity_predictions=opp_preds,
        skill_predictions=skill_preds,
        projections=projections_df,
        validation=val_all,
        calibration_buckets=cal_df,
        selected_models=selected,
    )
