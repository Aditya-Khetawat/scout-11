"""Stage 4 Unit & Paired CRN Integration Tests for Engine E Strategy Policies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scout11.config import PROCESSED_DIR
from scout11.engine_e import (
    ALL_STAGE4_POLICIES,
    PolicyEvaluationContext,
    calibrate_and_score_wtp_oos,
    estimate_competitor_demand_oos,
    evaluate_auction_policy,
    fit_and_predict_clearing_models,
    initialize_synthetic_auction_state,
    load_season_official_pool,
    run_paired_policy_evaluation,
    score_dynamic_franchise_wtp,
    score_single_candidate_dynamic,
)


def _dummy_calibrator() -> dict[str, object]:
    return {
        "model": None,
        "scaler": None,
        "q_lo10_abs": 0.65,
        "q_hi90_pos": 0.60,
        "league_mean_purse_per_need_2024": 300.0,
        "regime": "cold_year_no_prior_bff_buys",
    }


def _make_roster_batter_heavy() -> pd.DataFrame:
    """Create a retained squad truly saturated at opener/top_order (units > target), lacking WK/death."""
    rows = []
    for idx in range(5):
        rows.append(
            {
                "franchise_id": "TM",
                "player_id": f"ret_{idx}",
                "candidate_key": f"ret_{idx}",
                "player_name": f"Retained Bat {idx}",
                "playing_season": 2025,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "prob_appear_mean": 0.90,
                "cond_total_rar_mean": 18.0,
                "cond_total_rar_sd": 8.0,
                "cond_overs_mean": 0.0,
                "role_w_opener": 0.85 if idx < 3 else 0.05,
                "role_w_top_order": 0.15 if idx < 3 else 0.75,
                "role_w_middle_order": 0.0 if idx < 3 else 0.20,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _make_cand_pool_stage4() -> pd.DataFrame:
    """Create contrasting candidates: saturated opener, risky high-var batter, overpriced vs Model E, bargain WK, cheap cold-start."""
    return pd.DataFrame(
        [
            {
                "candidate_key": "c_sat_opener",
                "player_id": "p_op",
                "player_name": "Saturated Opener Star",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "Batsman",
                "base_price_lakh": 150.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.90,
                "prob_appear_p10": 0.78,
                "prob_appear_p90": 0.98,
                "cond_total_rar_mean": 17.5,
                "cond_total_rar_sd": 7.0,
                "uncond_total_rar_mean": 15.8,
                "uncond_total_rar_sd": 6.5,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 550.0,
                "prior_season_team": None,
                "role_w_opener": 0.85,
                "role_w_top_order": 0.15,
                "role_w_middle_order": 0.0,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
            {
                "candidate_key": "c_high_var_boom",
                "player_id": "p_var",
                "player_name": "Boom Bust Slugger",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "Batsman",
                "base_price_lakh": 150.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.55,
                "prob_appear_p10": 0.12,
                "prob_appear_p90": 0.88,  # Very wide 0.76 appearance uncertainty
                "cond_total_rar_mean": 24.0,
                "cond_total_rar_sd": 28.0,  # Massive projection variance
                "uncond_total_rar_mean": 13.2,
                "uncond_total_rar_sd": 26.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 550.0,
                "prior_season_team": None,
                "role_w_opener": 0.0,
                "role_w_top_order": 0.0,
                "role_w_middle_order": 0.2,
                "role_w_finisher": 0.8,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
            {
                "candidate_key": "c_overpriced_marq",
                "player_id": "p_ovp",
                "player_name": "Expensive Name",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "capped",
                "auction_role": "All-Rounder",
                "base_price_lakh": 200.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.85,
                "prob_appear_p10": 0.75,
                "prob_appear_p90": 0.95,
                "cond_total_rar_mean": 16.0,
                "cond_total_rar_sd": 7.0,
                "uncond_total_rar_mean": 13.6,
                "uncond_total_rar_sd": 6.5,
                "cond_overs_mean": 20.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 500.0,  # Model E marginal value ~300L while clearing expectation=600L!
                "prior_season_team": None,
                "role_w_opener": 0.0,
                "role_w_top_order": 0.0,
                "role_w_middle_order": 0.2,
                "role_w_finisher": 0.6,
                "role_w_lower_order": 0.2,
                "role_w_pp": 0.0,
                "role_w_mid": 0.2,
                "role_w_death": 0.6,
            },
            {
                "candidate_key": "c_wk_need",
                "player_id": "p_wk",
                "player_name": "Reliable Gap Keeper",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": True,
                "is_wicketkeeper": True,
                "capped_status": "capped",
                "auction_role": "Wicket-Keeper",
                "base_price_lakh": 100.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.92,
                "prob_appear_p10": 0.84,
                "prob_appear_p90": 0.98,
                "cond_total_rar_mean": 22.0,
                "cond_total_rar_sd": 6.5,
                "uncond_total_rar_mean": 20.2,
                "uncond_total_rar_sd": 6.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 650.0,
                "prior_season_team": None,
                "role_w_opener": 0.0,
                "role_w_top_order": 0.1,
                "role_w_middle_order": 0.3,
                "role_w_finisher": 0.6,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
            {
                "candidate_key": "cold_cheap_flyer",
                "player_id": None,
                "player_name": "Uncapped ColdStart",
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
                "prob_appear_p10": 0.01,
                "prob_appear_p90": 0.35,
                "cond_total_rar_mean": -3.0,
                "cond_total_rar_sd": 15.0,
                "uncond_total_rar_mean": -0.24,
                "uncond_total_rar_sd": 6.75,
                "cond_overs_mean": 12.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 550.0,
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
                "candidate_key": "c_cheap_no_val",
                "player_id": "p_cheap0",
                "player_name": "Cheap Saturated Zero",
                "playing_season": 2025,
                "auction_type": "mega",
                "pool_cohort": "projected_b2_pool",
                "is_rankable_cricketing": True,
                "is_overseas": False,
                "is_wicketkeeper": False,
                "capped_status": "uncapped",
                "auction_role": "Batsman",
                "base_price_lakh": 30.0,
                "cpi_inflation_factor_2024": 1.0,
                "prob_appear_mean": 0.25,
                "prob_appear_p10": 0.10,
                "prob_appear_p90": 0.45,
                "cond_total_rar_mean": -5.0,
                "cond_total_rar_sd": 8.0,
                "uncond_total_rar_mean": -1.25,
                "uncond_total_rar_sd": 5.0,
                "cond_overs_mean": 0.0,
                "runs_per_win": 75.0,
                "lpw_2024_model_d": 2500.0,
                "lpw_2024_model_e": 550.0,
                "prior_season_team": None,
                "role_w_opener": 0.90,
                "role_w_top_order": 0.10,
                "role_w_middle_order": 0.0,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            },
        ]
    )


def test_scalar_dynamic_wtp_exact_parity() -> None:
    """Ensure fast scalar dynamic WTP equals vectorized DataFrame evaluator to 0.01 precision."""
    pool = _make_cand_pool_stage4()
    st = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"TM": 1500.0},
        candidates_df=pool,
        team_rosters={"TM": _make_roster_batter_heavy()},
        min_squad_size=10,
        max_squad_size=18,
        max_overseas_squad=4,
    )
    fs = st.franchises["TM"]
    cal = _dummy_calibrator()
    df_out = score_dynamic_franchise_wtp(pool, fs.live_summary, cal).set_index("candidate_key")

    for row in pool.itertuples():
        s_row = pool[pool["candidate_key"] == row.candidate_key].iloc[0]
        sc = score_single_candidate_dynamic(s_row, fs.live_summary, cal)
        ref = df_out.loc[row.candidate_key]
        assert abs(sc["marginal_rar_mean"] - float(ref["marginal_rar_mean"])) <= 0.01
        assert abs(sc["marginal_rar_sd"] - float(ref["marginal_rar_sd"])) <= 0.01
        assert abs(sc["wtp_anchor_model_e_nominal_lakh"] - float(ref["wtp_anchor_model_e_nominal_lakh"])) <= 0.05
        assert abs(sc["wtp_calibrated_central_nominal_lakh"] - float(ref["wtp_calibrated_central_nominal_lakh"])) <= 0.05
        assert abs(sc["max_rational_bid_nominal_lakh"] - float(ref["max_rational_bid_nominal_lakh"])) <= 0.01


def test_policies_make_distinct_decisions_in_targeted_scenarios() -> None:
    """Verify genuine strategic divergence across Policies A, B, C, D and baselines on edge scenarios."""
    pool = _make_cand_pool_stage4()
    # Expand pool with harmless filler rows so remaining_lots_count() > urgent_slot_need threshold
    fillers = pd.concat([pool.iloc[[-1]].assign(candidate_key=f"fill_{i}", player_name=f"Filler {i}") for i in range(45)], ignore_index=True)
    full_pool = pd.concat([pool, fillers], ignore_index=True)

    st = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"TM": 1500.0, "OPP": 1500.0},
        candidates_df=full_pool,
        team_rosters={"TM": _make_roster_batter_heavy()},
        min_squad_size=6,
        max_squad_size=12,
        max_overseas_squad=4,
    )
    cal = _dummy_calibrator()
    # Add realistic clearing & competitor expectations (high expected clearing for overpriced star)
    ctx = PolicyEvaluationContext(
        calibrator=cal,
        clearing_lookup={
            "c_sat_opener": {"p_sold": 0.85, "pred_clear_price_if_sold_nominal_lakh": 260.0, "clear_price_p80_nominal_lakh": 350.0, "clearing_price_sd_log": 0.60},
            "c_high_var_boom": {"p_sold": 0.70, "pred_clear_price_if_sold_nominal_lakh": 240.0, "clear_price_p80_nominal_lakh": 360.0, "clearing_price_sd_log": 1.15},
            "c_overpriced_marq": {"p_sold": 0.90, "pred_clear_price_if_sold_nominal_lakh": 620.0, "clear_price_p80_nominal_lakh": 850.0, "clearing_price_sd_log": 0.75},
            "c_wk_need": {"p_sold": 0.85, "pred_clear_price_if_sold_nominal_lakh": 220.0, "clear_price_p80_nominal_lakh": 300.0, "clearing_price_sd_log": 0.50},
            "cold_cheap_flyer": {"p_sold": 0.15, "pred_clear_price_if_sold_nominal_lakh": 35.0, "clear_price_p80_nominal_lakh": 50.0, "clearing_price_sd_log": 0.80},
        },
        competitor_lookup={},
        static_wtp_lookup={},
    )
    fs = st.franchises["TM"]

    # 1. Saturated Opener while WK + Death gaps are massive -> Balanced Squad Builder WAITS, EV Bids
    r_sat = pool[pool["candidate_key"] == "c_sat_opener"].iloc[0]
    dec_ev_sat = evaluate_auction_policy("expected_value_maximiser", r_sat, fs, st, ctx)
    dec_bal_sat = evaluate_auction_policy("balanced_squad_builder", r_sat, fs, st, ctx)
    assert dec_ev_sat.participate is True
    assert dec_bal_sat.participate is False
    assert dec_bal_sat.recommended_action == "WAIT"
    assert dec_bal_sat.constraint_flag == "critical_gap_purse_reserve"

    # When evaluating Reliable Gap Keeper (fills wicketkeeper critical gap), Balanced Squad Builder BIDS strongly
    r_wk = pool[pool["candidate_key"] == "c_wk_need"].iloc[0]
    dec_bal_wk = evaluate_auction_policy("balanced_squad_builder", r_wk, fs, st, ctx)
    assert dec_bal_wk.participate is True
    assert dec_bal_wk.maximum_bid_lakh >= 200.0
    assert dec_bal_wk.best_gap_role == "wicketkeeper"

    # 2. High-Variance Boom-Bust Batter -> Risk-Adjusted Strategist PASSES due to uncertainty, EV BIDS
    r_var = pool[pool["candidate_key"] == "c_high_var_boom"].iloc[0]
    dec_ev_var = evaluate_auction_policy("expected_value_maximiser", r_var, fs, st, ctx)
    dec_risk_var = evaluate_auction_policy("risk_adjusted_strategist", r_var, fs, st, ctx)
    assert dec_ev_var.participate is True
    assert dec_risk_var.participate is False
    assert dec_risk_var.uncertainty_flag == "projected_high_uncertainty"
    assert dec_risk_var.maximum_bid_lakh == 0.0

    # 3. Overpriced vs Model E -> Cost-Efficient Value Hunter rejects when expected clearing=620L >> Model E WTP
    r_ovp = pool[pool["candidate_key"] == "c_overpriced_marq"].iloc[0]
    dec_cost_ovp = evaluate_auction_policy("cost_efficient_value_hunter", r_ovp, fs, st, ctx)
    assert dec_cost_ovp.participate is False
    assert "model_e" in dec_cost_ovp.decision_reason
    # Rejects cheap Rs 30L low-mRAR candidate (not fooled by low price!) & explicit cold-start checks
    r_ch0 = pool[pool["candidate_key"] == "c_cheap_no_val"].iloc[0]
    dec_cost_ch0 = evaluate_auction_policy("cost_efficient_value_hunter", r_ch0, fs, st, ctx)
    assert dec_cost_ch0.participate is False
    assert dec_cost_ch0.decision_reason == "reject_cheap_negative_or_low_mrar"

    r_cold = pool[pool["candidate_key"] == "cold_cheap_flyer"].iloc[0]
    dec_cost_cold = evaluate_auction_policy("cost_efficient_value_hunter", r_cold, fs, st, ctx)
    dec_risk_cold = evaluate_auction_policy("risk_adjusted_strategist", r_cold, fs, st, ctx)
    assert dec_risk_cold.participate is False
    assert dec_risk_cold.uncertainty_flag == "cold_start_explicit_fallback"
    assert dec_cost_cold.uncertainty_flag == "cold_start_explicit_fallback"

    # 4. Hard budget & determinism checks across all 6 policies
    for pname in ALL_STAGE4_POLICIES:
        d1 = evaluate_auction_policy(pname, r_wk, fs, st, ctx)
        d2 = evaluate_auction_policy(pname, r_wk, fs, st, ctx)
        assert d1 == d2
        assert d1.maximum_bid_lakh <= fs.budget_max_bid_lakh + 1e-6


def test_paired_crn_warehouse_differentiation_and_invariants() -> None:
    """Verify paired CRN simulation across Stage 4 policies on real 2025/2026 warehouse data."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    wtp_b = calibrate_and_score_wtp_oos(bundle)
    comp_b = estimate_competitor_demand_oos(bundle, wtp_b)
    clr_b = fit_and_predict_clearing_models(bundle, comp_b)

    eval_1 = run_paired_policy_evaluation(
        bundle,
        wtp_b,
        comp_b,
        clr_b,
        seasons=[2025, 2026],
        seeds=[42],
        franchises_filter=["KKR"],
        n_team_scenarios=120,
    )
    eval_2 = run_paired_policy_evaluation(
        bundle,
        wtp_b,
        comp_b,
        clr_b,
        seasons=[2025, 2026],
        seeds=[42],
        franchises_filter=["KKR"],
        n_team_scenarios=120,
    )

    # Strict CRN reproducibility
    pd.testing.assert_frame_equal(eval_1.results_df, eval_2.results_df)
    pd.testing.assert_frame_equal(eval_1.comparison_df, eval_2.comparison_df)

    # All Stage 3.1 accounting & squad invariants hold across all 12 policy runs
    assert len(eval_1.results_df) == 12
    assert eval_1.results_df["invariants_all_passed"].all()
    assert (eval_1.results_df["remaining_purse_lakh"] >= 0.0).all()
    assert (eval_1.results_df["final_squad_size"] >= 18).all()
    assert (eval_1.results_df["final_overseas_count"] <= 8).all()

    # Policies produce genuinely different squads & financial profiles (Jaccard < 1.0 between strategic pairs)
    strat_pairs = eval_1.comparison_df[
        eval_1.comparison_df["policy_a"].isin(["expected_value_maximiser", "risk_adjusted_strategist", "balanced_squad_builder", "cost_efficient_value_hunter"])
        & eval_1.comparison_df["policy_b"].isin(["expected_value_maximiser", "risk_adjusted_strategist", "balanced_squad_builder", "cost_efficient_value_hunter"])
    ]
    assert not strat_pairs.empty
    assert (strat_pairs["jaccard_acquisitions"] < 0.99).any()
