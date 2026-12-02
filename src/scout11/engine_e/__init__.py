"""Engine E: Auction Strategy & Decision Intelligence for SCOUT//11.

Stages 2–4 public API cover pre-simulation models (candidate pool separation,
dynamic WTP anchored on B3.1 Models D & E, structural-proxy competitor demand,
two-stage OOS clearing-price models), auction-room mechanics (dynamic state,
season-exact rules & RTM, discrete increments, reconciliation, CRN simulator),
and Stage 4 paired strategy policies & diagnostics.
"""

from scout11.engine_e.auction_simulator import (
    BiddingAgent,
    DeterministicCeilingBidder,
    SimulationRunResult,
    StructuralProxyCompetitorBidder,
    resolve_lot_ascending_auction,
    run_sequential_auction,
)
from scout11.engine_e.auction_state import (
    AuctionState,
    FranchiseAuctionState,
    SeasonAuctionRules,
    apply_sale_transaction,
    apply_unsold_transaction,
    build_auction_lot_sequence,
    build_season_auction_rules,
    initialize_auction_state_from_bundle,
    initialize_synthetic_auction_state,
)
from scout11.engine_e.candidate_pool import (
    MODEL_VERSION_ENGINE_E,
    load_season_official_pool,
)
from scout11.engine_e.clearing_price import (
    ClearingPriceBundle,
    fit_and_predict_clearing_models,
)
from scout11.engine_e.competitor_demand import (
    CompetitorDemandBundle,
    estimate_competitor_demand_oos,
)
from scout11.engine_e.policies import (
    ALL_STAGE4_POLICIES,
    BASELINE_POLICIES,
    STRATEGIC_POLICIES,
    PolicyAuctionAgent,
    PolicyDecision,
    PolicyEvaluationContext,
    evaluate_auction_policy,
)
from scout11.engine_e.policy_evaluation import (
    Stage4EvaluationBundle,
    run_paired_policy_evaluation,
)
from scout11.engine_e.reconciliation import (
    audit_simulation_event_invariants,
    build_candidate_reconciliation_table,
)
from scout11.engine_e.willingness_to_pay import (
    WTPBundle,
    calibrate_and_score_wtp_oos,
    compute_dynamic_player_franchise_marginal_rar,
    floor_to_ipl_bid_increment,
    next_ipl_bid_increment,
    score_dynamic_franchise_wtp,
    score_single_candidate_dynamic,
)

__all__ = [
    "ALL_STAGE4_POLICIES",
    "BASELINE_POLICIES",
    "MODEL_VERSION_ENGINE_E",
    "STRATEGIC_POLICIES",
    "AuctionState",
    "BiddingAgent",
    "ClearingPriceBundle",
    "CompetitorDemandBundle",
    "DeterministicCeilingBidder",
    "FranchiseAuctionState",
    "PolicyAuctionAgent",
    "PolicyDecision",
    "PolicyEvaluationContext",
    "SeasonAuctionRules",
    "SimulationRunResult",
    "Stage4EvaluationBundle",
    "StructuralProxyCompetitorBidder",
    "WTPBundle",
    "apply_sale_transaction",
    "apply_unsold_transaction",
    "audit_simulation_event_invariants",
    "build_auction_lot_sequence",
    "build_candidate_reconciliation_table",
    "build_season_auction_rules",
    "calibrate_and_score_wtp_oos",
    "compute_dynamic_player_franchise_marginal_rar",
    "estimate_competitor_demand_oos",
    "evaluate_auction_policy",
    "fit_and_predict_clearing_models",
    "floor_to_ipl_bid_increment",
    "initialize_auction_state_from_bundle",
    "initialize_synthetic_auction_state",
    "load_season_official_pool",
    "next_ipl_bid_increment",
    "resolve_lot_ascending_auction",
    "run_paired_policy_evaluation",
    "run_sequential_auction",
    "score_dynamic_franchise_wtp",
    "score_single_candidate_dynamic",
]
