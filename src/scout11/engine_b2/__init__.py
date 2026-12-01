"""Engine B2: Future Performance Projection (Opportunity + Conditional Skill Forecasting)."""

from scout11.engine_b2.backtest import EngineB2Result, run_engine_b2
from scout11.engine_b2.dataset import (
    build_forecast_features,
    extract_season_target_actuals,
)
from scout11.engine_b2.opportunity import run_opportunity_backtest
from scout11.engine_b2.projections import build_player_season_projections, select_best_models
from scout11.engine_b2.skill_models import run_skill_backtest
from scout11.engine_b2.visuals import generate_engine_b2_figures

__all__ = [
    "EngineB2Result",
    "build_forecast_features",
    "build_player_season_projections",
    "extract_season_target_actuals",
    "generate_engine_b2_figures",
    "run_engine_b2",
    "run_opportunity_backtest",
    "run_skill_backtest",
    "select_best_models",
]
