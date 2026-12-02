"""Engine D: Constraint-Aware Franchise Squad Construction, Playing XI Optimisation, and Historical Validation."""

from scout11.engine_d.alternatives import build_default_strategies, generate_squad_alternatives
from scout11.engine_d.constraints import (
    CONSTRAINTS_VERSION_ENGINE_D,
    MODEL_VERSION_ENGINE_D,
    SeasonFranchiseRuleConfig,
    load_season_franchise_rule_configs,
    validate_squad_feasibility,
    validate_xi_feasibility,
)
from scout11.engine_d.objective import compute_squad_role_coverage, evaluate_squad_scenarios
from scout11.engine_d.scenarios import (
    FranchiseDecisionContext,
    ScenarioPack,
    build_franchise_decision_context,
    generate_crn_scenarios,
    preload_season_warehouse_bundle,
)
from scout11.engine_d.squad_optimizer import SquadStrategySpec, optimize_auction_squad
from scout11.engine_d.validation import run_engine_d, run_sensitivity_suite
from scout11.engine_d.visuals import generate_engine_d_figures
from scout11.engine_d.xi_optimizer import optimize_playing_xi

__all__ = [
    "CONSTRAINTS_VERSION_ENGINE_D",
    "MODEL_VERSION_ENGINE_D",
    "FranchiseDecisionContext",
    "ScenarioPack",
    "SeasonFranchiseRuleConfig",
    "SquadStrategySpec",
    "build_default_strategies",
    "build_franchise_decision_context",
    "compute_squad_role_coverage",
    "evaluate_squad_scenarios",
    "generate_crn_scenarios",
    "generate_engine_d_figures",
    "generate_squad_alternatives",
    "load_season_franchise_rule_configs",
    "optimize_auction_squad",
    "optimize_playing_xi",
    "preload_season_warehouse_bundle",
    "run_engine_d",
    "run_sensitivity_suite",
    "validate_squad_feasibility",
    "validate_xi_feasibility",
]
