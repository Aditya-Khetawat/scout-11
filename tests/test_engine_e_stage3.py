"""Stage 3 Unit & Synthetic-Auction Tests for Engine E: State, Rules, Increments, RTM & Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scout11.config import PROCESSED_DIR
from scout11.engine_e import (
    DeterministicCeilingBidder,
    StructuralProxyCompetitorBidder,
    apply_sale_transaction,
    audit_simulation_event_invariants,
    build_auction_lot_sequence,
    build_candidate_reconciliation_table,
    build_season_auction_rules,
    calibrate_and_score_wtp_oos,
    estimate_competitor_demand_oos,
    floor_to_ipl_bid_increment,
    initialize_auction_state_from_bundle,
    initialize_synthetic_auction_state,
    load_season_official_pool,
    next_ipl_bid_increment,
    run_sequential_auction,
)
from scout11.engine_e.willingness_to_pay import compute_dynamic_player_franchise_marginal_rar


def _make_synthetic_pool() -> pd.DataFrame:
    """Create a small deterministic 5-lot synthetic auction pool including 1 cold-start entrant."""
    return pd.DataFrame(
        [
            {
                "candidate_key": "p_wk_star",
                "player_id": "id_wk_1",
                "player_name": "Alpha Keeper",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": True,
                "is_wicketkeeper": True,
                "capped_status": "capped",
                "auction_role": "Wicket-Keeper",
                "base_price_lakh": 200.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.90,
                "cond_total_rar_mean": 30.0,
                "cond_total_rar_sd": 10.0,
                "uncond_total_rar_mean": 27.0,
                "uncond_total_rar_sd": 10.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2200.0,
                "lpw_2024_model_e": 600.0,
                "prior_season_team": "CSK",
                "role_w_opener": 0.6,
                "role_w_top_order": 0.3,
                "role_w_middle_order": 0.1,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
            {
                "candidate_key": "p_death_ovs",
                "player_id": "id_bowl_1",
                "player_name": "Bravo Pacer",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": True,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "Bowler",
                "base_price_lakh": 150.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.85,
                "cond_total_rar_mean": 26.0,
                "cond_total_rar_sd": 11.0,
                "uncond_total_rar_mean": 22.1,
                "uncond_total_rar_sd": 10.0,
                "cond_overs_mean": 48.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2200.0,
                "lpw_2024_model_e": 600.0,
                "prior_season_team": "MI",
                "role_w_opener": 0.0,
                "role_w_top_order": 0.0,
                "role_w_middle_order": 0.0,
                "role_w_finisher": 0.1,
                "role_w_lower_order": 0.9,
                "role_w_pp": 0.35,
                "role_w_mid": 0.25,
                "role_w_death": 0.40,
            },
            {
                "candidate_key": "p_ind_bat",
                "player_id": "id_bat_1",
                "player_name": "Charlie IndBat",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "Batsman",
                "base_price_lakh": 100.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.80,
                "cond_total_rar_mean": 18.0,
                "cond_total_rar_sd": 9.0,
                "uncond_total_rar_mean": 14.4,
                "uncond_total_rar_sd": 8.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2200.0,
                "lpw_2024_model_e": 600.0,
                "prior_season_team": None,
                "role_w_opener": 0.1,
                "role_w_top_order": 0.6,
                "role_w_middle_order": 0.3,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
            {
                "candidate_key": "cold_rookie_1",
                "player_id": None,
                "player_name": "Delta Uncapped ColdStart",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "cold_start_official_pool",
                "is_rankable_cricketing": False,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "uncapped",
                "auction_role": "Bowler",
                "base_price_lakh": 30.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.08,
                "cond_total_rar_mean": -3.0,
                "cond_total_rar_sd": 15.0,
                "uncond_total_rar_mean": -0.24,
                "uncond_total_rar_sd": 6.75,
                "cond_overs_mean": 12.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2200.0,
                "lpw_2024_model_e": 600.0,
                "prior_season_team": None,
                "role_w_opener": 0.0,
                "role_w_top_order": 0.02,
                "role_w_middle_order": 0.06,
                "role_w_finisher": 0.22,
                "role_w_lower_order": 0.70,
                "role_w_pp": 0.15,
                "role_w_mid": 0.23,
                "role_w_death": 0.12,
            },
            {
                "candidate_key": "p_overpriced_unsold",
                "player_id": "id_unsold_1",
                "player_name": "Echo Unsold",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": True,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "Batsman",
                "base_price_lakh": 200.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.20,
                "cond_total_rar_mean": 2.0,
                "cond_total_rar_sd": 8.0,
                "uncond_total_rar_mean": 0.4,
                "uncond_total_rar_sd": 4.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2200.0,
                "lpw_2024_model_e": 600.0,
                "prior_season_team": None,
                "role_w_opener": 0.2,
                "role_w_top_order": 0.3,
                "role_w_middle_order": 0.4,
                "role_w_finisher": 0.1,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
        ]
    )


def test_ipl_bid_increments_and_floor_grid() -> None:
    """Verify exact IPL discrete increment tiers and floor rounding."""
    assert next_ipl_bid_increment(30.0) == 5.0
    assert next_ipl_bid_increment(95.0) == 5.0
    assert next_ipl_bid_increment(100.0) == 10.0
    assert next_ipl_bid_increment(190.0) == 10.0
    assert next_ipl_bid_increment(200.0) == 20.0
    assert next_ipl_bid_increment(480.0) == 20.0
    assert next_ipl_bid_increment(500.0) == 25.0
    assert next_ipl_bid_increment(1800.0) == 25.0

    assert floor_to_ipl_bid_increment(97.0, min_floor_lakh=20.0) == 95.0
    assert floor_to_ipl_bid_increment(149.0, min_floor_lakh=20.0) == 140.0
    assert floor_to_ipl_bid_increment(415.0, min_floor_lakh=20.0) == 400.0
    assert floor_to_ipl_bid_increment(1162.0, min_floor_lakh=30.0) == 1150.0
    assert floor_to_ipl_bid_increment(25.0, min_floor_lakh=30.0) == 0.0


def test_state_constraints_dynamic_mrar_and_cold_start() -> None:
    """Verify purse reserve guards, overseas cap, duplicate block, cold-start retention, and live mRAR shift."""
    pool = _make_synthetic_pool()
    # Team A has 290L purse, min_squad_size=3, min_base_price=30L -> max first bid = 290 - 2*30 = 230L
    # Team B has 600L purse, max_overseas=1 -> cannot acquire 2 overseas players
    state = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"CSK": 290.0, "KKR": 600.0},
        candidates_df=pool,
        min_squad_size=3,
        max_squad_size=5,
        max_overseas_squad=1,
        min_base_price_lakh=30.0,
        rtm_enabled=True,
        max_retention_plus_rtm=4,
    )
    csk = state.franchises["CSK"]
    assert csk.budget_max_bid_lakh == 230.0
    assert not csk.can_bid(240.0, is_overseas=False)[0]
    assert csk.can_bid(230.0, is_overseas=False)[0]

    # Measure initial dynamic mRAR for p_wk_star (WK + Opener gap is huge!)
    mrar_before = compute_dynamic_player_franchise_marginal_rar(pool, csk.live_summary)
    wk_before = float(mrar_before.loc[mrar_before["candidate_key"] == "p_wk_star", "marginal_rar_mean"].iloc[0])
    assert wk_before > 15.0

    # Sell p_wk_star to KKR for 220L; verify atomic update across pool and franchise
    ev = apply_sale_transaction(state, "p_wk_star", "KKR", 220.0, rtm_exercised=False)
    assert ev["event_outcome"] == "SOLD"
    assert "p_wk_star" not in set(state.available_pool_df()["candidate_key"])
    kkr = state.franchises["KKR"]
    assert kkr.remaining_purse_lakh == 380.0
    assert kkr.overseas_count == 1
    assert kkr.remaining_overseas_slots == 0
    assert not kkr.can_bid(150.0, is_overseas=True)[0]  # 2nd overseas player strictly blocked!
    # Cold-start rookie stays in available pool, unranked
    avail_cold = state.available_pool_df()
    cold_row = avail_cold[avail_cold["candidate_key"] == "cold_rookie_1"].iloc[0]
    assert bool(cold_row["is_rankable_cricketing"]) is False

    # Re-evaluating another player / role gap after acquisition shows dynamic state shift (no static freeze)
    mrar_after_kkr = compute_dynamic_player_franchise_marginal_rar(pool, kkr.live_summary)
    assert kkr.live_summary["role_gaps"]["wicketkeeper"] < state.franchises["CSK"].live_summary["role_gaps"]["wicketkeeper"]
    # Duplicate acquisition raises ValueError
    with pytest.raises(ValueError, match="already been sold"):
        apply_sale_transaction(state, "p_wk_star", "CSK", 200.0)


def test_2025_rtm_mechanics_vs_non_rtm_seasons_and_sequence_modes() -> None:
    """Verify exact 2025 RTM counter-raise matching vs declining, card exhaustion, and disabled 2026 RTM."""
    pool = _make_synthetic_pool()

    # Scenario 1: 2025 RTM ENABLED. CSK has 1 RTM card (retained 3 of max 4).
    # For p_wk_star (prior CSK): KKR max=300L, CSK ceiling=220L + RTM max=340L
    # Ascending hammer ends at KKR=240L -> KKR counter-raises to 300L -> CSK matches via RTM at 300L!
    st_2025 = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"CSK": 1000.0, "KKR": 1000.0, "MI": 1000.0},
        candidates_df=pool,
        rtm_enabled=True,
        max_retention_plus_rtm=1,  # 1 RTM total per franchise so 2nd RTM is blocked
    )
    agents_2025 = {
        "CSK": DeterministicCeilingBidder(
            {"p_wk_star": 220.0, "p_death_ovs": 150.0, "p_ind_bat": 180.0, "cold_rookie_1": 35.0},
            rtm_bids_by_key={"p_wk_star": 340.0},
        ),
        "KKR": DeterministicCeilingBidder(
            {"p_wk_star": 300.0, "p_death_ovs": 260.0, "p_ind_bat": 150.0, "cold_rookie_1": 40.0}
        ),
        "MI": DeterministicCeilingBidder(
            {"p_wk_star": 200.0, "p_death_ovs": 150.0, "p_ind_bat": 100.0},
            rtm_bids_by_key={"p_death_ovs": 200.0},  # MI RTM 200L < KKR counter 260L -> RTM DECLINED!
        ),
    }
    res_25 = run_sequential_auction(st_2025, agents_2025, seed=42)
    ev25 = res_25.events_df.set_index("candidate_key")

    assert ev25.loc["p_wk_star", "event_outcome"] == "RTM"
    assert ev25.loc["p_wk_star", "winning_franchise_id"] == "CSK"
    assert float(ev25.loc["p_wk_star", "winning_price_lakh"]) == 300.0
    assert res_25.final_state.franchises["CSK"].rtm_remaining == 0
    assert res_25.final_state.franchises["CSK"].rtm_spent_lakh == 300.0
    assert ev25.loc["p_ind_bat", "winning_franchise_id"] == "CSK"
    ind_p = float(ev25.loc["p_ind_bat", "winning_price_lakh"])
    assert ind_p in (150.0, 160.0)
    assert res_25.final_state.franchises["CSK"].auction_spent_lakh == ind_p  # Also won p_ind_bat non-RTM!

    # MI declines RTM because KKR counter-raises above MI's 200L ceiling -> KKR wins at counter price 260L
    assert ev25.loc["p_death_ovs", "event_outcome"] == "SOLD"
    assert ev25.loc["p_death_ovs", "winning_franchise_id"] == "KKR"
    assert float(ev25.loc["p_death_ovs", "winning_price_lakh"]) == 260.0

    # Cold-start player clears to KKR (40L vs CSK 35L -> KKR wins at 40L) and flagged non-rankable
    assert ev25.loc["cold_rookie_1", "event_outcome"] == "SOLD"
    assert bool(ev25.loc["cold_rookie_1", "is_rankable_cricketing"]) is False
    # Echo Unsold exceeds all ceilings -> UNSOLD
    assert ev25.loc["p_overpriced_unsold", "event_outcome"] == "UNSOLD"

    # Scenario 2: 2026 RTM DISABLED. Same bidders -> KKR wins p_wk_star outright at 240L without counter-raise!
    st_2026 = initialize_synthetic_auction_state(
        season=2026,
        team_purses_lakh={"CSK": 1000.0, "KKR": 1000.0, "MI": 1000.0},
        candidates_df=pool,
        rtm_enabled=False,
    )
    res_26 = run_sequential_auction(st_2026, agents_2025, seed=42)
    ev26 = res_26.events_df.set_index("candidate_key")
    assert ev26.loc["p_wk_star", "event_outcome"] == "SOLD"
    assert ev26.loc["p_wk_star", "winning_franchise_id"] == "KKR"
    assert float(ev26.loc["p_wk_star", "winning_price_lakh"]) in (220.0, 240.0)

    # Verify approximate_ipl_tier_order vs perturbed_lot_order keep full pool non-destructively
    seq_tier, lbl_t = build_auction_lot_sequence(pool, "approximate_ipl_tier_order", seed=42)
    seq_shuf, lbl_s = build_auction_lot_sequence(pool, "perturbed_lot_order", seed=99)
    assert lbl_t == "approximate_ipl_tier_order" and lbl_s == "perturbed_lot_order"
    assert set(seq_tier) == set(pool["candidate_key"]) == set(seq_shuf)
    # Capped marquee 200L/150L appear before 30L uncapped cold-start in approximate_ipl_tier_order
    assert seq_tier.index("p_wk_star") < seq_tier.index("cold_rookie_1")


def test_early_saturation_flushes_all_unsold_lots_and_invariants() -> None:
    """Verify early team saturation flushes every remaining candidate as UNSOLD with full invariants."""
    pool = _make_synthetic_pool()  # 5 candidates
    st = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"CSK": 500.0, "KKR": 500.0},
        candidates_df=pool,
        min_squad_size=1,
        max_squad_size=1,  # Both teams saturate after 1 acquisition each (2 lots total out of 5)
        max_overseas_squad=1,
        min_base_price_lakh=30.0,
        rtm_enabled=False,
    )
    agents = {
        "CSK": DeterministicCeilingBidder({"p_wk_star": 220.0, "p_death_ovs": 180.0, "p_ind_bat": 120.0}),
        "KKR": DeterministicCeilingBidder({"p_wk_star": 200.0, "p_death_ovs": 200.0, "p_ind_bat": 150.0}),
    }
    res = run_sequential_auction(st, agents, seed=42)
    ev = res.events_df
    assert len(ev) == len(pool) == 5
    assert int((ev["event_outcome"] == "SOLD").sum()) == 2
    assert int((ev["event_outcome"] == "UNSOLD").sum()) == 3
    assert int((ev["bid_trace"] == "auction_closed_all_franchises_saturated").sum()) == 3
    inv = audit_simulation_event_invariants(res)
    assert inv["all_passed"] is True


def test_real_warehouse_season_rules_reproducibility_and_smoke_simulation() -> None:
    """Verify real 2021-2026 season rules, exact reconciliation (575/369), invariants, and CRN reproducibility."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    # Check exact season rules & RTM boundaries
    r24 = build_season_auction_rules(bundle, 2024)
    r25 = build_season_auction_rules(bundle, 2025)
    r26 = build_season_auction_rules(bundle, 2026)
    assert r24.rtm_enabled is False and r24.min_base_price_lakh == 20.0 and r24.applicable_salary_cap_lakh == 11000.0
    assert r25.rtm_enabled is True and r25.min_base_price_lakh == 30.0 and r25.applicable_salary_cap_lakh == 14600.0
    assert r26.rtm_enabled is False and r26.min_base_price_lakh == 30.0 and r26.applicable_salary_cap_lakh == 15100.0

    wtp_b = calibrate_and_score_wtp_oos(bundle)
    comp_b = estimate_competitor_demand_oos(bundle, wtp_b)
    sim_results: dict[int, Any] = {}

    for yr, expected_n in ((2025, 575), (2026, 369)):
        st = initialize_auction_state_from_bundle(bundle, season=yr, sequence_mode="approximate_ipl_tier_order", seed=42)
        c_yr = st.pool_df
        assert "cold_start_official_pool" in set(c_yr["pool_cohort"])
        p_comp = {
            (str(r.candidate_key), str(r.franchise_id)): float(r.p_compete_proxy)
            for r in comp_b.competitor_demand_df[comp_b.competitor_demand_df["playing_season"] == yr].itertuples()
        }
        cal = wtp_b.season_calibrators[yr]
        agents = {
            fid: StructuralProxyCompetitorBidder(cal, p_comp, wtp_anchor_mode="calibrated_central_wtp", noise_scale=0.28)
            for fid in st.franchises
        }

        res1 = run_sequential_auction(st, agents, seed=42)
        res2 = run_sequential_auction(st, agents, seed=42)
        res3 = run_sequential_auction(st, agents, seed=101)
        sim_results[yr] = res1

        # Complete candidate reconciliation & 10-point invariant verification
        assert len(res1.events_df) == expected_n
        inv = audit_simulation_event_invariants(res1)
        assert inv["all_passed"] is True

        # Identical seeds produce byte-identical event traces and franchise summaries
        pd.testing.assert_frame_equal(res1.events_df, res2.events_df)
        pd.testing.assert_frame_equal(res1.franchise_summary_df, res2.franchise_summary_df)
        # Distinct seeds diverge on noisy bids/outcomes
        assert not res1.franchise_summary_df["remaining_purse_lakh"].equals(
            res3.franchise_summary_df["remaining_purse_lakh"]
        )

        # Hard invariants across ALL 10 franchises
        fs_df = res1.franchise_summary_df
        assert (fs_df["remaining_purse_lakh"] >= 0.0).all()
        assert (
            np.abs(fs_df["opening_auction_purse_lakh"] - (fs_df["total_spent_lakh"] + fs_df["remaining_purse_lakh"]))
            <= 0.1
        ).all()
        assert (fs_df["final_squad_size"] <= r25.max_squad_size).all()
        assert (fs_df["final_overseas_count"] <= r25.max_overseas_squad).all()
        if yr == 2026:
            assert (fs_df["rtm_used_count"] == 0).all()

    recon_df = build_candidate_reconciliation_table(bundle, sim_results, db_path=db_path)
    assert len(recon_df) == 2
    assert recon_df["reconciliation_exact_parity"].all()
    assert (recon_df["excluded_by_filter_count"] == 0).all()
    r25_row = recon_df[recon_df["playing_season"] == 2025].iloc[0]
    r26_row = recon_df[recon_df["playing_season"] == 2026].iloc[0]
    assert int(r25_row["official_entrant_count"]) == int(r25_row["simulated_terminal_events_count"]) == 575
    assert int(r26_row["official_entrant_count"]) == int(r26_row["simulated_terminal_events_count"]) == 369
