"""Stage 5 Unit, No-Leakage Poisoning, Economic Intuition & Warehouse Tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scout11.config import PROCESSED_DIR
from scout11.engine_d.constraints import SeasonFranchiseRuleConfig
from scout11.engine_d.objective import evaluate_squad_scenarios
from scout11.engine_e import (
    STAGE5_OPPORTUNITY_POLICIES,
    PolicyEvaluationContext,
    build_season_continuation_cache,
    calibrate_and_score_wtp_oos,
    estimate_competitor_demand_oos,
    estimate_continuation_value,
    evaluate_acquire_vs_pass,
    evaluate_auction_policy,
    fast_evaluate_squad_subset,
    fit_and_predict_clearing_models,
    initialize_synthetic_auction_state,
    load_season_official_pool,
    run_stage5_evaluation,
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


def _cand(
    ck: str,
    name: str,
    bp: float,
    tot_rar: float,
    p_app: float = 0.85,
    overs: float = 0.0,
    is_wk: bool = False,
    is_ovs: bool = False,
    rw: dict[str, float] | None = None,
) -> dict[str, object]:
    r_def = {
        "role_w_opener": 0.0,
        "role_w_top_order": 0.0,
        "role_w_middle_order": 0.0,
        "role_w_finisher": 0.0,
        "role_w_lower_order": 0.0,
        "role_w_pp": 0.0,
        "role_w_mid": 0.0,
        "role_w_death": 0.0,
    }
    if rw:
        r_def.update(rw)
    bat_rar = tot_rar if overs < 10.0 else tot_rar * 0.25
    bowl_rar = 0.0 if overs < 10.0 else tot_rar * 0.75
    return {
        "candidate_key": ck,
        "player_id": ck,
        "player_name": name,
        "is_fixed_incumbent": False,
        "is_overseas": is_ovs,
        "is_wicketkeeper": is_wk,
        "base_price_lakh": bp,
        "prob_appear_mean": p_app,
        "prob_appear_p10": max(0.05, p_app - 0.15),
        "prob_appear_p90": min(0.98, p_app + 0.10),
        "cond_overs_mean": overs,
        "cond_bat_rar_mean": bat_rar,
        "cond_bat_rar_sd": 5.0,
        "cond_bowl_rar_mean": bowl_rar,
        "cond_bowl_rar_sd": 5.0,
        "cond_total_rar_mean": tot_rar,
        "cond_total_rar_sd": 6.0,
        "uncond_total_rar_mean": p_app * tot_rar,
        "b3_pred_price_2024_lakh": bp * 2.5,
        "runs_per_win": 80.0,
        "cpi_inflation_factor_2024": 1.0,
        "lpw_2024_model_d": 650.0,
        "lpw_2024_model_e": 520.0,
        "regime_purse_lakh": 12000.0,
        "eligible_team_count": 10,
        "is_rankable_cricketing": True,
        "is_rtm_eligible": False,
        "incumbent_franchise_id": None,
        "pool_cohort": "projected_b2_pool",
        "actual_is_sold": False,
        "actual_nominal_price_lakh": np.nan,
        "actual_total_rar": np.nan,
        **r_def,
    }


def _make_base_roster(fid: str = "TM") -> pd.DataFrame:
    rows = []
    # Balanced partial retained core of 10 batters/mid/death minus a specialist WK
    for i in range(6):
        rows.append(
            {
                "franchise_id": fid,
                "player_id": f"inc_{i}",
                "candidate_key": f"inc_{i}",
                "player_name": f"Incumbent {i}",
                "is_overseas": i == 0,
                "is_wicketkeeper": False,
                "prob_appear_mean": 0.90,
                "prob_appear_p10": 0.75,
                "prob_appear_p90": 0.96,
                "cond_overs_mean": 28.0 if i >= 3 else 0.0,
                "cond_bat_rar_mean": 18.0 if i < 3 else 2.0,
                "cond_bat_rar_sd": 5.0,
                "cond_bowl_rar_mean": 0.0 if i < 3 else 14.0,
                "cond_bowl_rar_sd": 5.0,
                "cond_total_rar_mean": 18.0 if i < 3 else 16.0,
                "cond_total_rar_sd": 6.0,
                "role_w_opener": 1.0 if i == 0 else 0.0,
                "role_w_top_order": 1.0 if i == 1 else 0.0,
                "role_w_middle_order": 1.0 if i == 2 else 0.0,
                "role_w_finisher": 0.5 if i == 2 else 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 1.0 if i in (3, 4) else 0.0,
                "role_w_mid": 1.0 if i == 4 else 0.0,
                "role_w_death": 0.5 if i == 5 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_fast_evaluator_parity_with_engine_d() -> None:
    """Verify vectorized fast_evaluate_squad_subset reproduces Engine D ordering & penalty parity."""
    roster = _make_base_roster("TM")
    wk_good = _cand("wk1", "WK Star", 100.0, 26.0, is_wk=True, rw={"role_w_middle_order": 0.7, "role_w_finisher": 0.3})
    bowl_good = _cand("b1", "Death Pace", 100.0, 24.0, overs=38.0, rw={"role_w_pp": 0.5, "role_w_death": 0.8})
    bat_dup = _cand("bat_d", "Extra Opener", 100.0, 8.0, rw={"role_w_opener": 1.0})
    uni_df = pd.concat([roster, pd.DataFrame([wk_good, bowl_good, bat_dup])], ignore_index=True)
    key_to_pos = {str(r.candidate_key): idx for idx, r in enumerate(uni_df.itertuples())}
    cache = build_season_continuation_cache(uni_df, key_to_pos, season=2025, n_scenarios=40, seed=42)

    cfg = SeasonFranchiseRuleConfig(
        franchise_id="TM",
        playing_season=2025,
        auction_type="mega",
        auction_date="2024-11-24",
        completeness_status="complete",
        eligible_for_optimisation=True,
        ineligible_reason=None,
        purse_reconciliation_status="exact",
        official_auction_purse_lakh=12000.0,
        total_retention_deduction_lakh=4000.0,
        opening_auction_purse_lakh=8000.0,
        applicable_salary_cap_lakh=None,
        min_squad_size=18,
        max_squad_size=25,
        pre_auction_retained_count=6,
        pre_auction_overseas_count=1,
        remaining_squad_slots_pre_auction=19,
        remaining_overseas_slots_pre_auction=7,
        max_overseas_squad=8,
        max_overseas_xi=4,
        playing_xi_size=11,
        impact_player_active=True,
        min_wicketkeepers_squad=2,
        min_wicketkeepers_xi=1,
        min_xi_bowling_overs=20.0,
        min_xi_viable_bowlers=5,
        min_xi_batters_or_ar=6.0,
        min_base_price_lakh=30.0,
    )

    pos_balanced = list(range(6)) + [key_to_pos["wk1"], key_to_pos["b1"]]
    pos_unbal = list(range(6)) + [key_to_pos["bat_d"]]
    ev_fast_b, cv_fast_b, pen_b, xi_b = fast_evaluate_squad_subset(pos_balanced, cache)
    ev_fast_u, _cv_u, pen_u, _xi_u = fast_evaluate_squad_subset(pos_unbal, cache)
    ed_b = evaluate_squad_scenarios(pos_balanced, uni_df, cache.scen_pack, cfg, runs_per_win=80.0)
    ed_u = evaluate_squad_scenarios(pos_unbal, uni_df, cache.scen_pack, cfg, runs_per_win=80.0)

    # Exact role penalty equality & tight XI/team EV parity against full Engine D evaluator
    assert pen_b == pytest.approx(ed_b["role_balance_penalty"], abs=0.05)
    assert pen_u == pytest.approx(ed_u["role_balance_penalty"], abs=0.05)
    assert ev_fast_b > ev_fast_u
    assert abs(ev_fast_b - ed_b["expected_team_rar"]) <= 4.0
    assert abs(cv_fast_b - ed_b["cvar_20_rar"]) <= 6.0


def test_acquire_vs_pass_scarcity_and_zero_double_counting() -> None:
    """Abundant future role substitutes increase V(Pass), raise opportunity cost, & lower reservation bid."""
    roster = _make_base_roster("TM")
    lot_target = _cand("wk_now", "Current WK Target", 100.0, 22.0, is_wk=True, rw={"role_w_finisher": 0.6})
    alt_wk_1 = _cand("wk_alt1", "Future Cheap WK 1", 50.0, 25.0, is_wk=True, rw={"role_w_finisher": 0.7})
    alt_wk_2 = _cand("wk_alt2", "Future Cheap WK 2", 50.0, 23.0, is_wk=True, rw={"role_w_middle_order": 0.7})
    filler_1 = _cand("fill1", "Low Batter 1", 30.0, 4.0, rw={"role_w_opener": 0.5})
    filler_2 = _cand("fill2", "Low Batter 2", 30.0, 3.0, rw={"role_w_top_order": 0.5})

    # Scenario A: scarce future pool (only low-value batters after lot 0)
    pool_scarce = pd.DataFrame([lot_target, filler_1, filler_2])
    # Scenario B: abundant future pool (2 superior & cheaper future WKs available after lot 0)
    pool_abund = pd.DataFrame([lot_target, alt_wk_1, alt_wk_2, filler_1, filler_2])

    uni_all = pd.concat([roster, pool_abund], ignore_index=True).drop_duplicates(subset=["candidate_key"])
    key_to_pos = {str(r.candidate_key): idx for idx, r in enumerate(uni_all.itertuples())}
    cache = build_season_continuation_cache(uni_all, key_to_pos, season=2025, n_scenarios=30, seed=42)

    clr_lookup = {
        "wk_now": {"p_sold": 0.8, "pred_clear_price_if_sold_nominal_lakh": 350.0, "clearing_price_sd_log": 0.4},
        "wk_alt1": {"p_sold": 0.7, "pred_clear_price_if_sold_nominal_lakh": 90.0, "clearing_price_sd_log": 0.35},
        "wk_alt2": {"p_sold": 0.7, "pred_clear_price_if_sold_nominal_lakh": 100.0, "clearing_price_sd_log": 0.35},
        "fill1": {"p_sold": 0.4, "pred_clear_price_if_sold_nominal_lakh": 30.0, "clearing_price_sd_log": 0.3},
        "fill2": {"p_sold": 0.4, "pred_clear_price_if_sold_nominal_lakh": 30.0, "clearing_price_sd_log": 0.3},
    }
    comp_lookup = {
        k: {"p_two_plus_competitors": 0.15 if "alt" in k else 0.55} for k in clr_lookup
    }

    rosters_by_fid = {"TM": roster, "RIVAL": _make_base_roster("RIVAL")}
    purses_by_fid = {"TM": 700.0, "RIVAL": 1200.0}

    st_scarce = initialize_synthetic_auction_state(
        season=2025, team_purses_lakh=purses_by_fid, candidates_df=pool_scarce,
        team_rosters=rosters_by_fid, max_squad_size=12, min_squad_size=10, seed=42,
    )
    st_scarce.lot_sequence = ["wk_now", "fill1", "fill2"]
    st_abund = initialize_synthetic_auction_state(
        season=2025, team_purses_lakh=purses_by_fid, candidates_df=pool_abund,
        team_rosters=rosters_by_fid, max_squad_size=12, min_squad_size=10, seed=42,
    )
    st_abund.lot_sequence = ["wk_now", "wk_alt1", "wk_alt2", "fill1", "fill2"]

    row_t = pool_scarce.iloc[0]
    oc_scarce = evaluate_acquire_vs_pass(
        row_t, st_scarce.franchises["TM"], st_scarce, cache, clr_lookup, comp_lookup,
        proposed_cost_lakh=350.0, wtp_upper_probe_lakh=550.0, n_future_scenarios=4, compute_breakeven=True,
    )
    oc_abund = evaluate_acquire_vs_pass(
        row_t, st_abund.franchises["TM"], st_abund, cache, clr_lookup, comp_lookup,
        proposed_cost_lakh=350.0, wtp_upper_probe_lakh=550.0, n_future_scenarios=4, compute_breakeven=True,
    )

    # With superior cheaper WKs coming up later, passing is far more valuable and opp cost increases!
    assert oc_abund.v_pass_expected_rar > oc_scarce.v_pass_expected_rar + 5.0
    assert oc_abund.purse_slot_opportunity_cost_rar > oc_scarce.purse_slot_opportunity_cost_rar
    assert oc_abund.continuation_reservation_bid_lakh <= oc_scarce.continuation_reservation_bid_lakh
    assert oc_scarce.candidate_standalone_delta_rar == pytest.approx(oc_abund.candidate_standalone_delta_rar, abs=1e-6)


def test_sequence_position_and_availability_sensitivity() -> None:
    """Continuation reacts consistently to sequence position (early vs late lot) & competition surge."""
    roster = _make_base_roster("TM")
    p_early = _cand("c0", "Candidate C0", 100.0, 18.0, is_wk=True)
    p_star1 = _cand("s1", "Future Star 1", 100.0, 28.0, overs=40.0, rw={"role_w_death": 0.9})
    p_star2 = _cand("s2", "Future Star 2", 100.0, 26.0, rw={"role_w_finisher": 0.9})
    pool = pd.DataFrame([p_early, p_star1, p_star2])

    uni = pd.concat([roster, pool], ignore_index=True)
    k2p = {str(r.candidate_key): idx for idx, r in enumerate(uni.itertuples())}
    cache = build_season_continuation_cache(uni, k2p, season=2025, n_scenarios=30, seed=42)
    clr = {k: {"p_sold": 0.7, "pred_clear_price_if_sold_nominal_lakh": 150.0, "clearing_price_sd_log": 0.4} for k in ("c0", "s1", "s2")}
    cmp_lo = {k: {"p_two_plus_competitors": 0.15} for k in ("c0", "s1", "s2")}

    st_early = initialize_synthetic_auction_state(
        season=2025, team_purses_lakh={"TM": 500.0}, candidates_df=pool,
        team_rosters={"TM": roster}, max_squad_size=12, min_squad_size=8, seed=42,
    )
    st_early.lot_sequence = ["c0", "s1", "s2"]
    st_late = st_early.clone()
    st_late.lot_sequence = ["s1", "s2", "c0"]
    st_late.current_lot_idx = 2  # No future lots remain after c0

    est_early = estimate_continuation_value(st_early.franchises["TM"], pool.iloc[1:], cache, clr, cmp_lo, n_future_scenarios=4, seed=42)
    est_early_tight = estimate_continuation_value(
        st_early.franchises["TM"], pool.iloc[1:], cache, clr, cmp_lo,
        n_future_scenarios=4, seed=42, competition_intensity_mult=3.0,
    )
    est_late = estimate_continuation_value(st_late.franchises["TM"], pd.DataFrame(), cache, clr, cmp_lo, n_future_scenarios=4, seed=42)

    assert est_early.continuation_gain_rar > est_late.continuation_gain_rar
    assert est_early.expected_total_squad_value_rar > est_early_tight.expected_total_squad_value_rar


def test_zero_future_leakage_poisoning_stage5() -> None:
    """Poisoning post-auction outcome & realized winning price columns causes zero change in Stage 5."""
    roster = _make_base_roster("TM")
    c_main = _cand("c_main", "Target Prospect", 100.0, 20.0, is_wk=True, rw={"role_w_finisher": 0.8})
    c_fut = _cand("c_fut", "Future Option", 75.0, 22.0, overs=38.0, rw={"role_w_death": 0.9})
    pool_clean = pd.DataFrame([c_main, c_fut])
    pool_poison = pool_clean.copy()
    pool_poison["actual_is_sold"] = True
    pool_poison["actual_nominal_price_lakh"] = 2400.0
    pool_poison["actual_total_rar"] = 999.0

    uni = pd.concat([roster, pool_clean], ignore_index=True)
    k2p = {str(r.candidate_key): idx for idx, r in enumerate(uni.itertuples())}
    cache = build_season_continuation_cache(uni, k2p, season=2025, n_scenarios=30, seed=42)
    clr = {k: {"p_sold": 0.75, "pred_clear_price_if_sold_nominal_lakh": 180.0, "clearing_price_sd_log": 0.4} for k in ("c_main", "c_fut")}
    cmp = {k: {"p_two_plus_competitors": 0.4} for k in ("c_main", "c_fut")}
    ctx = PolicyEvaluationContext(
        calibrator=_dummy_calibrator(),
        clearing_lookup=clr,
        competitor_lookup=cmp,
        static_wtp_lookup={},
        continuation_cache=cache,
        n_future_scenarios=4,
    )

    st_clean = initialize_synthetic_auction_state(
        season=2025, team_purses_lakh={"TM": 1500.0}, candidates_df=pool_clean,
        team_rosters={"TM": roster}, max_squad_size=12, min_squad_size=8, seed=42,
    )
    st_clean.lot_sequence = ["c_main", "c_fut"]
    st_poison = initialize_synthetic_auction_state(
        season=2025, team_purses_lakh={"TM": 1500.0}, candidates_df=pool_poison,
        team_rosters={"TM": roster}, max_squad_size=12, min_squad_size=8, seed=42,
    )
    st_poison.lot_sequence = ["c_main", "c_fut"]

    oc_clean = evaluate_acquire_vs_pass(
        pool_clean.iloc[0], st_clean.franchises["TM"], st_clean, cache, clr, cmp,
        proposed_cost_lakh=180.0, n_future_scenarios=4,
    )
    oc_poison = evaluate_acquire_vs_pass(
        pool_poison.iloc[0], st_poison.franchises["TM"], st_poison, cache, clr, cmp,
        proposed_cost_lakh=180.0, n_future_scenarios=4,
    )
    # All economic & continuation attributes must be identical (wall-clock runtime_ms excluded)
    for k, v in oc_clean.to_dict().items():
        if k != "runtime_ms":
            assert oc_poison.to_dict()[k] == v

    for pname in STAGE5_OPPORTUNITY_POLICIES:
        d_clean = evaluate_auction_policy(pname, pool_clean.iloc[0], st_clean.franchises["TM"], st_clean, ctx)
        d_poison = evaluate_auction_policy(pname, pool_poison.iloc[0], st_poison.franchises["TM"], st_poison, ctx)
        assert d_clean == d_poison


def test_stage5_warehouse_paired_reproducibility_invariants_and_milp_benchmark() -> None:
    """Verify full paired Stage 5 evaluation reproducibility, hard invariants & MILP benchmark on DuckDB."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    wtp_b = calibrate_and_score_wtp_oos(bundle)
    comp_b = estimate_competitor_demand_oos(bundle, wtp_b)
    clr_b = fit_and_predict_clearing_models(bundle, comp_b)

    e1 = run_stage5_evaluation(
        bundle, wtp_b, comp_b, clr_b,
        seasons=[2025, 2026], seeds=[42], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
    )
    e2 = run_stage5_evaluation(
        bundle, wtp_b, comp_b, clr_b,
        seasons=[2025, 2026], seeds=[42], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
    )

    pd.testing.assert_frame_equal(
        e1.results_df.drop(columns=["run_wall_ms"]),
        e2.results_df.drop(columns=["run_wall_ms"]),
    )
    pd.testing.assert_frame_equal(
        e1.paired_deltas_df.drop(columns=["mean_wall_ms_s4", "mean_wall_ms_oc"]),
        e2.paired_deltas_df.drop(columns=["mean_wall_ms_s4", "mean_wall_ms_oc"]),
    )
    timing_cols = ["fast_ms", "det_fast_ms", "milp_ms", "speedup_factor"]
    pd.testing.assert_frame_equal(
        e1.continuation_diagnostics_df.drop(columns=timing_cols),
        e2.continuation_diagnostics_df.drop(columns=timing_cols),
    )

    # All 10 policies (4 Stage 4 + 4 Stage 5 _oc + 2 baselines) x 2 seasons = 20 runs pass all invariants
    assert len(e1.results_df) == 20
    assert e1.results_df["invariants_all_passed"].all()
    assert (e1.results_df["remaining_purse_lakh"] >= 0.0).all()
    assert (e1.results_df["final_squad_size"] >= 18).all()
    assert (e1.results_df["final_overseas_count"] <= 8).all()

    # Exact MILP benchmark & decision flip diagnostics populated cleanly
    assert len(e1.paired_deltas_df) == 8  # 4 families x 2 seasons
    assert not e1.decision_flip_summary_df.empty
    assert (e1.decision_flip_summary_df["n_participation_flips"] > 0).any()
    assert not e1.continuation_diagnostics_df.empty
    assert (e1.continuation_diagnostics_df["milp_ms"] > e1.continuation_diagnostics_df["fast_ms"]).all()
