"""Engine C — Franchise Intelligence for SCOUT//11."""

from scout11.engine_c.intelligence import (
    FUNCTIONAL_ROLES,
    build_pre_cutoff_player_profiles,
    compute_franchise_intelligence,
)
from scout11.engine_c.reconstruction import MODEL_VERSION_ENGINE_C, reconstruct_franchise_squads
from scout11.engine_c.validation import run_engine_c, run_franchise_intelligence_validation
from scout11.engine_c.valuation import compute_franchise_marginal_valuations_and_rankings
from scout11.engine_c.visuals import generate_engine_c_figures

__all__ = [
    "FUNCTIONAL_ROLES",
    "MODEL_VERSION_ENGINE_C",
    "build_pre_cutoff_player_profiles",
    "compute_franchise_intelligence",
    "compute_franchise_marginal_valuations_and_rankings",
    "generate_engine_c_figures",
    "reconstruct_franchise_squads",
    "run_engine_c",
    "run_franchise_intelligence_validation",
]
