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
    ALL_ENGINE_E_POLICIES,
    ALL_STAGE4_POLICIES,
    BASELINE_POLICIES,
    STAGE5_OPPORTUNITY_POLICIES,
    STRATEGIC_POLICIES,
    PolicyAuctionAgent,
    PolicyDecision,
    PolicyEvaluationContext,
    evaluate_auction_policy,
)
from scout11.engine_e.continuation_value import (
    ContinuationEstimate,
    SeasonContinuationCache,
    benchmark_continuation_vs_exact_milp,
    build_season_continuation_cache,
    estimate_continuation_value,
    fast_evaluate_squad_subset,
    select_future_shortlist,
)
from scout11.engine_e.opportunity_cost import (
    OpportunityCostDecision,
    evaluate_acquire_vs_pass,
)
from scout11.engine_e.policy_evaluation import (
    Stage4EvaluationBundle,
    run_paired_policy_evaluation,
)
from scout11.engine_e.reconciliation import (
    audit_simulation_event_invariants,
    build_candidate_reconciliation_table,
)
from scout11.engine_e.stage5_evaluation import (
    Stage5EvaluationBundle,
    run_stage5_evaluation,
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
    "ALL_ENGINE_E_POLICIES",
    "ALL_STAGE4_POLICIES",
    "BASELINE_POLICIES",
    "MODEL_VERSION_ENGINE_E",
    "STAGE5_OPPORTUNITY_POLICIES",
    "STRATEGIC_POLICIES",
    "AuctionState",
    "BiddingAgent",
    "ClearingPriceBundle",
    "CompetitorDemandBundle",
    "ContinuationEstimate",
    "DeterministicCeilingBidder",
    "FranchiseAuctionState",
    "OpportunityCostDecision",
    "PolicyAuctionAgent",
    "PolicyDecision",
    "PolicyEvaluationContext",
    "SeasonAuctionRules",
    "SeasonContinuationCache",
    "SimulationRunResult",
    "Stage4EvaluationBundle",
    "Stage5EvaluationBundle",
    "StructuralProxyCompetitorBidder",
    "WTPBundle",
    "apply_sale_transaction",
    "apply_unsold_transaction",
    "audit_simulation_event_invariants",
    "benchmark_continuation_vs_exact_milp",
    "build_auction_lot_sequence",
    "build_candidate_reconciliation_table",
    "build_season_auction_rules",
    "build_season_continuation_cache",
    "calibrate_and_score_wtp_oos",
    "compute_dynamic_player_franchise_marginal_rar",
    "estimate_competitor_demand_oos",
    "estimate_continuation_value",
    "evaluate_acquire_vs_pass",
    "evaluate_auction_policy",
    "fast_evaluate_squad_subset",
    "fit_and_predict_clearing_models",
    "floor_to_ipl_bid_increment",
    "initialize_auction_state_from_bundle",
    "initialize_synthetic_auction_state",
    "load_season_official_pool",
    "next_ipl_bid_increment",
    "resolve_lot_ascending_auction",
    "run_paired_policy_evaluation",
    "run_sequential_auction",
    "run_stage5_evaluation",
    "select_future_shortlist",
    "score_dynamic_franchise_wtp",
    "score_single_candidate_dynamic",
]
