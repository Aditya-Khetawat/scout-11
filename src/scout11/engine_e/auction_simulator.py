"""Sequential Multi-Franchise Ascending-Bid Auction Simulator with Season-Exact RTM.

Stage 3 focuses strictly on auction rules, English ascending bid increments, 2025 RTM
counter-raise clearing mechanics, CRN reproducibility, dynamic state recalculation after
each acquisition, and structural-proxy stochastic competitor bidding (never claiming
simulated bids represent observed historical bidder logs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from scout11.engine_e.auction_state import (
    AuctionState,
    FranchiseAuctionState,
    apply_sale_transaction,
    apply_unsold_transaction,
)
from scout11.engine_e.willingness_to_pay import (
    floor_to_ipl_bid_increment,
    next_ipl_bid_increment,
    score_dynamic_franchise_wtp,
)


class BiddingAgent(Protocol):
    """Protocol for any franchise decision agent participating in the ascending simulator."""

    def get_lot_ceiling(
        self,
        lot_row: pd.Series,
        franchise_state: FranchiseAuctionState,
        auction_state: AuctionState,
        rng: np.random.Generator,
    ) -> tuple[bool, float, float]:
        """Return (willing_to_participate, max_bid_lakh, rtm_willing_max_lakh)."""


class DeterministicCeilingBidder:
    """Simple fixed-valuation table bidder for deterministic unit & analytical verification."""

    def __init__(
        self,
        max_bids_by_key: dict[str, float],
        rtm_bids_by_key: dict[str, float] | None = None,
    ) -> None:
        self.max_bids_by_key = dict(max_bids_by_key)
        self.rtm_bids_by_key = dict(rtm_bids_by_key or {})

    def get_lot_ceiling(
        self,
        lot_row: pd.Series,
        franchise_state: FranchiseAuctionState,
        auction_state: AuctionState,
        rng: np.random.Generator,
    ) -> tuple[bool, float, float]:
        ck = str(lot_row["candidate_key"])
        bp = float(lot_row["base_price_lakh"])
        is_ovs = bool(lot_row["is_overseas"])
        ok, _ = franchise_state.can_bid(bp, is_overseas=is_ovs)
        if not ok:
            return False, 0.0, 0.0
        raw_cap = float(self.max_bids_by_key.get(ck, 0.0))
        eff_cap = floor_to_ipl_bid_increment(min(raw_cap, franchise_state.budget_max_bid_lakh), min_floor_lakh=bp)
        raw_rtm = float(self.rtm_bids_by_key.get(ck, raw_cap))
        eff_rtm = floor_to_ipl_bid_increment(min(raw_rtm, franchise_state.budget_max_bid_lakh), min_floor_lakh=bp)
        return (eff_cap >= bp), eff_cap, eff_rtm


class StructuralProxyCompetitorBidder:
    """Stochastic structural-proxy competitor using live state-dependent Model E / OOS Central WTP.

    Preserves Stage 2 uncertainty (`wtp_uncertainty_sd_pct` and `p_compete_proxy`) via CRN
    draws and dynamically recomputes marginal RAR whenever the franchise's roster changes.
    """

    def __init__(
        self,
        calibrator: dict[str, Any],
        p_compete_lookup: dict[tuple[str, str], float] | None = None,
        wtp_anchor_mode: str = "calibrated_central_wtp",
        noise_scale: float = 0.28,
    ) -> None:
        self.calibrator = calibrator
        self.p_compete_lookup = dict(p_compete_lookup or {})
        self.wtp_anchor_mode = wtp_anchor_mode
        self.noise_scale = float(noise_scale)

    def get_lot_ceiling(
        self,
        lot_row: pd.Series,
        franchise_state: FranchiseAuctionState,
        auction_state: AuctionState,
        rng: np.random.Generator,
    ) -> tuple[bool, float, float]:
        bp = float(lot_row["base_price_lakh"])
        is_ovs = bool(lot_row["is_overseas"])
        ok, _ = franchise_state.can_bid(bp, is_overseas=is_ovs)
        if not ok:
            # Consume identical CRN draws cleanly even when passed for slot alignment
            _ = rng.random()
            _ = rng.normal(0.0, 1.0)
            return False, 0.0, 0.0

        # Dynamically evaluate ONLY the single candidate row against live roster & remaining purse
        single_df = lot_row.to_frame().T.reset_index(drop=True)
        scored = score_dynamic_franchise_wtp(
            single_df,
            franchise_state.live_summary,
            self.calibrator,
            use_static_ec_when_unchanged=False,
        )
        r = scored.iloc[0]

        if self.wtp_anchor_mode == "anchor_model_e":
            base_wtp = float(r["wtp_anchor_model_e_nominal_lakh"])
        elif self.wtp_anchor_mode == "anchor_model_d":
            base_wtp = float(r["wtp_anchor_model_d_nominal_lakh"])
        else:
            # Primary default reference: calibrated central WTP (never aggressive 2.90x tier)
            base_wtp = float(r["wtp_calibrated_central_nominal_lakh"])

        ck = str(lot_row["candidate_key"])
        # Participation draw reflecting Stage 2 weak structural proxy uncertainty
        p_comp_base = float(self.p_compete_lookup.get((ck, franchise_state.franchise_id), 0.30))
        gap_boost = 0.25 * min(float(r["role_gap_score"]), 1.2)
        if franchise_state.remaining_min_required > 0 and franchise_state.remaining_min_required >= max(1, auction_state.remaining_lots_count() // 12):
            gap_boost += 0.35
        p_enter = float(np.clip(p_comp_base + gap_boost, 0.08, 0.92))

        u_enter = float(rng.random())
        z_noise = float(rng.normal(0.0, self.noise_scale))
        if u_enter > p_enter and not bool(
            auction_state.rules.rtm_enabled
            and str(lot_row.get("prior_season_team") or "") == franchise_state.franchise_id
        ):
            return False, 0.0, 0.0

        noisy_wtp = base_wtp * float(np.exp(np.clip(z_noise, -0.65, 0.65)))
        # Ensure late-auction slot completion if franchise needs minimum squad slots and player is cheap
        if franchise_state.remaining_min_required > 0 and bp <= franchise_state.budget_max_bid_lakh and noisy_wtp < bp:
            if auction_state.remaining_lots_count() <= 25 * len(auction_state.franchises):
                noisy_wtp = bp

        eff_cap = floor_to_ipl_bid_increment(min(noisy_wtp, franchise_state.budget_max_bid_lakh), min_floor_lakh=bp)
        eff_rtm = floor_to_ipl_bid_increment(
            min(noisy_wtp * 1.05, franchise_state.budget_max_bid_lakh), min_floor_lakh=bp
        )
        return (eff_cap >= bp), eff_cap, eff_rtm


def resolve_lot_ascending_auction(
    state: AuctionState,
    agents: dict[str, BiddingAgent],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Execute one ascending-bid auction lot (+ conditional 2025 RTM round) and update AuctionState."""
    if state.current_lot_idx >= len(state.lot_sequence):
        raise StopIteration("All lots in sequence have been processed.")

    ck = state.lot_sequence[state.current_lot_idx]
    if ck in state.acquired_by_any_keys:
        # Defensive advance if somehow already claimed
        state.current_lot_idx += 1
        return {"skipped_already_acquired": ck}

    lot_row = state.pool_df[state.pool_df["candidate_key"] == ck].iloc[0]
    bp = float(lot_row["base_price_lakh"])
    is_ovs = bool(lot_row["is_overseas"])
    prior_tm = str(lot_row["prior_season_team"]) if pd.notna(lot_row.get("prior_season_team")) else None

    # Gather every franchise's lot valuation & hard budget check
    active_ceilings: dict[str, float] = {}
    rtm_ceilings: dict[str, float] = {}
    tie_scores: dict[str, float] = {}
    for fid in sorted(state.franchises.keys()):
        fs = state.franchises[fid]
        agent = agents[fid]
        participate, max_bid, rtm_max = agent.get_lot_ceiling(lot_row, fs, state, rng)
        ok, _ = fs.can_bid(bp, is_overseas=is_ovs)
        tie_scores[fid] = float(rng.random())
        rtm_ceilings[fid] = floor_to_ipl_bid_increment(min(rtm_max, fs.budget_max_bid_lakh), min_floor_lakh=bp) if ok else 0.0
        if participate and ok and max_bid >= bp:
            active_ceilings[fid] = floor_to_ipl_bid_increment(min(max_bid, fs.budget_max_bid_lakh), min_floor_lakh=bp)

    if not active_ceilings:
        return apply_unsold_transaction(state, ck, reason="zero_active_bidders_above_base_price")

    # Sort bidders descending by (ceiling, random CRN tiebreaker)
    ranked_bidders = sorted(
        active_ceilings.keys(),
        key=lambda f: (active_ceilings[f], tie_scores[f]),
        reverse=True,
    )

    if len(ranked_bidders) == 1:
        top_bidder = ranked_bidders[0]
        hammer_price = bp
        num_bids = 1
        bid_trace = f"{top_bidder}@{bp:.0f}"
    else:
        top_bidder = ranked_bidders[0]
        second_bidder = ranked_bidders[1]
        top_cap = active_ceilings[top_bidder]
        sec_cap = active_ceilings[second_bidder]

        # Simulate genuine step-by-step ascending bid ladder up to drop-out of 2nd bidder
        cur_bid = bp
        num_bids = 1
        # Alternating leader tracking starting from second_bidder opening or top_bidder opening
        leader = second_bidder if tie_scores[second_bidder] > tie_scores[top_bidder] else top_bidder
        while True:
            nxt = round(cur_bid + next_ipl_bid_increment(cur_bid), 2)
            other = top_bidder if leader == second_bidder else second_bidder
            if active_ceilings[other] >= nxt:
                cur_bid = nxt
                leader = other
                num_bids += 1
            else:
                break
        hammer_price = cur_bid
        top_bidder = leader
        bid_trace = f"{top_bidder}@{hammer_price:.0f} (vs {second_bidder}@{sec_cap:.0f}, rounds={num_bids})"

    # Final safety clamp (should never trigger since ascending loop respects ceilings)
    assert hammer_price <= active_ceilings[top_bidder] + 1e-6

    # Check 2025 Season-Specific RTM Window
    rtm_exercised = False
    final_winner = top_bidder
    final_price = hammer_price

    if (
        state.rules.rtm_enabled
        and prior_tm
        and prior_tm in state.franchises
        and prior_tm != top_bidder
    ):
        p_fs = state.franchises[prior_tm]
        ok_rtm, _ = p_fs.can_bid(hammer_price, is_overseas=is_ovs)
        if ok_rtm and p_fs.rtm_remaining > 0 and rtm_ceilings.get(prior_tm, 0.0) >= hammer_price:
            # Under 2025 BCCI RTM rule, highest bidder gets one optional final counter-raise
            # before prior franchise decides whether to match!
            top_fs = state.franchises[top_bidder]
            top_cap = active_ceilings[top_bidder]
            counter_price = hammer_price
            if top_cap > hammer_price:
                nxt_step = round(hammer_price + next_ipl_bid_increment(hammer_price), 2)
                # Rational bidder raises incrementally toward min(top_cap, p_rtm_expectation)
                ok_c, _ = top_fs.can_bid(min(top_cap, max(nxt_step, hammer_price)), is_overseas=is_ovs)
                if ok_c:
                    counter_price = top_cap

            ok_match, _ = p_fs.can_bid(counter_price, is_overseas=is_ovs)
            if ok_match and rtm_ceilings[prior_tm] >= counter_price:
                rtm_exercised = True
                final_winner = prior_tm
                final_price = counter_price
                bid_trace += f" -> RTM_MATCH@{prior_tm}@{final_price:.0f}"
            else:
                final_winner = top_bidder
                final_price = counter_price
                bid_trace += f" -> RTM_DECLINED({prior_tm}_max={rtm_ceilings[prior_tm]:.0f})_COUNTER@{final_price:.0f}"

    return apply_sale_transaction(
        state=state,
        candidate_key=ck,
        winning_franchise_id=final_winner,
        winning_price_lakh=final_price,
        rtm_exercised=rtm_exercised,
        num_bids=num_bids,
        bid_trace=bid_trace,
    )


@dataclass
class SimulationRunResult:
    """Reproducible output summary & event ledger from a single sequential auction simulation."""

    run_id: str
    playing_season: int
    sequence_mode: str
    seed: int
    events_df: pd.DataFrame
    franchise_summary_df: pd.DataFrame
    final_state: AuctionState


def run_sequential_auction(
    initial_state: AuctionState,
    agents: dict[str, BiddingAgent],
    seed: int | None = None,
    max_lots: int | None = None,
) -> SimulationRunResult:
    """Simulate a full sequential multi-franchise auction deterministically under `seed`."""
    sim_state = initial_state.clone()
    run_seed = int(sim_state.seed if seed is None else seed)
    sim_state.seed = run_seed
    rng = np.random.default_rng(run_seed)

    processed = 0
    while not sim_state.is_auction_complete():
        if max_lots is not None and processed >= max_lots:
            break
        resolve_lot_ascending_auction(sim_state, agents, rng)
        processed += 1

    # Flush any unvisited tail lots cleanly as terminal UNSOLD when all franchises saturate early,
    # so every candidate in lot_sequence has an explicit terminal event in events_df.
    if max_lots is None:
        while sim_state.current_lot_idx < len(sim_state.lot_sequence):
            tail_ck = sim_state.lot_sequence[sim_state.current_lot_idx]
            apply_unsold_transaction(
                sim_state,
                tail_ck,
                reason="auction_closed_all_franchises_saturated",
            )

    ev_df = pd.DataFrame(sim_state.event_log)
    fr_rows: list[dict[str, Any]] = []
    for fid in sorted(sim_state.franchises.keys()):
        fs = sim_state.franchises[fid]
        ls = fs.live_summary
        fr_rows.append(
            {
                "run_id": sim_state.run_id,
                "playing_season": sim_state.playing_season,
                "sequence_mode": sim_state.sequence_mode,
                "seed": run_seed,
                "franchise_id": fid,
                "opening_auction_purse_lakh": fs.opening_auction_purse_lakh,
                "auction_spent_lakh": fs.auction_spent_lakh,
                "rtm_spent_lakh": fs.rtm_spent_lakh,
                "total_spent_lakh": round(fs.auction_spent_lakh + fs.rtm_spent_lakh, 2),
                "remaining_purse_lakh": fs.remaining_purse_lakh,
                "retained_count": fs.retained_count,
                "acquired_count": fs.acquired_count,
                "final_squad_size": fs.squad_size,
                "final_overseas_count": fs.overseas_count,
                "rtm_used_count": fs.rtm_used_count,
                "rtm_remaining": fs.rtm_remaining,
                "viable_bowlers_count": ls["viable_bowlers_count"],
                "role_balance_penalty": ls["role_balance_penalty"],
                "squad_feasible_min_size": fs.squad_size >= fs.min_squad_size,
                "squad_feasible_max_size": fs.squad_size <= fs.max_squad_size,
                "squad_feasible_overseas": fs.overseas_count <= fs.max_overseas_squad,
            }
        )
    fr_df = pd.DataFrame(fr_rows)
    return SimulationRunResult(
        run_id=sim_state.run_id,
        playing_season=sim_state.playing_season,
        sequence_mode=sim_state.sequence_mode,
        seed=run_seed,
        events_df=ev_df,
        franchise_summary_df=fr_df,
        final_state=sim_state,
    )
