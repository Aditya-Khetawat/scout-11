"""Engine B1: Cross-League Translation, Overlap Audit & Selection Bias Research."""

from scout11.engine_b1.analysis import (
    SelectionBiasResult,
    analyze_selection_bias,
    compute_cross_league_translation,
)
from scout11.engine_b1.backtest import run_chronological_backtest
from scout11.engine_b1.overlap import build_player_competition_overlap, summarize_overlap
from scout11.engine_b1.snapshots import (
    build_temporal_snapshots,
    extract_target_ipl_season_outcomes,
    get_ipl_pre_season_cutoffs,
)
from scout11.engine_b1.visuals import generate_engine_b1_figures

__all__ = [
    "SelectionBiasResult",
    "analyze_selection_bias",
    "build_player_competition_overlap",
    "build_temporal_snapshots",
    "compute_cross_league_translation",
    "extract_target_ipl_season_outcomes",
    "generate_engine_b1_figures",
    "get_ipl_pre_season_cutoffs",
    "run_chronological_backtest",
    "summarize_overlap",
]
