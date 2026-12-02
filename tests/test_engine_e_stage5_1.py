"""Stage 5.1 Regression, Open-Rebuild Shortlist, Perturbed Sequence & Warehouse Poisoning Tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scout11.config import PROCESSED_DIR
from scout11.engine_e import (
    STAGE5_OPPORTUNITY_POLICIES,
    PolicyEvaluationContext,
    build_season_continuation_cache,
    calibrate_and_score_wtp_oos,
    estimate_competitor_demand_oos,
    evaluate_auction_policy,
    fit_and_predict_clearing_models,
    initialize_auction_state_from_bundle,
    initialize_synthetic_auction_state,
    load_season_official_pool,
    run_stage5_evaluation,
    select_future_shortlist,
)
from scout11.engine_e.policy_evaluation import (
    _build_policy_context_for_season,
    _build_season_engine_d_universe,
)


def _make_synthetic_open_rebuild_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic open rebuild needing 15 domestic + 8 overseas slots (like PBKS 2025),
    where unconstrained top-N by RAR would contain 16 overseas stars and starve domestic slots.
    """
    roster = pd.DataFrame(
        [
            {
                "franchise_id": "TM",
                "player_id": f"inc_{i}",
                "candidate_key": f"inc_{i}",
                "player_name": f"Retained {i}",
                "is_overseas": False,
                "is_wicketkeeper": False,
                "prob_appear_mean": 0.90,
                "prob_appear_p10": 0.75,
                "prob_appear_p90": 0.96,
                "cond_overs_mean": 0.0,
                "cond_bat_rar_mean": 18.0,
                "cond_bat_rar_sd": 5.0,
                "cond_bowl_rar_mean": 0.0,
                "cond_bowl_rar_sd": 2.0,
                "cond_total_rar_mean": 18.0,
                "cond_total_rar_sd": 6.0,
                "role_w_opener": 1.0 if i == 0 else 0.0,
                "role_w_top_order": 1.0 if i == 1 else 0.0,
                "role_w_middle_order": 0.0,
                "role_w_finisher": 0.0,
                "role_w_lower_order": 0.0,
                "role_w_pp": 0.0,
                "role_w_mid": 0.0,
                "role_w_death": 0.0,
            }
            for i in range(2)
        ]
    )
    rows = []
    # 18 very strong overseas players (high score_rank)
    for j in range(18):
        rows.append(
            {
                "candidate_key": f"ovs_{j}",
                "player_id": f"ovs_{j}",
                "player_name": f"Overseas Star {j}",
                "is_overseas": True,
                "is_wicketkeeper": j == 0,
                "base_price_lakh": 150.0,
                "prob_appear_mean": 0.90,
                "cond_overs_mean": 30.0 if j >= 9 else 0.0,
                "cond_total_rar_mean": 45.0 - j * 0.5,
                "uncond_total_rar_mean": 40.0 - j * 0.5,
                "role_w_opener": 0.5 if j < 4 else 0.0,
                "role_w_top_order": 0.5 if j < 6 else 0.0,
                "role_w_middle_order": 0.6 if 4 <= j < 10 else 0.0,
                "role_w_finisher": 0.5 if 6 <= j < 10 else 0.0,
                "role_w_lower_order": 0.3 if j >= 10 else 0.0,
                "role_w_pp": 0.6 if j >= 10 else 0.0,
                "role_w_mid": 0.6 if j >= 12 else 0.0,
                "role_w_death": 0.6 if j >= 14 else 0.0,
            }
        )
    # 22 domestic players with slightly lower RAR than the overseas stars
    for k in range(22):
        rows.append(
            {
                "candidate_key": f"dom_{k}",
                "player_id": f"dom_{k}",
                "player_name": f"Domestic Player {k}",
                "is_overseas": False,
                "is_wicketkeeper": k in (0, 1),
                "base_price_lakh": 30.0 if k >= 10 else 75.0,
                "prob_appear_mean": 0.85,
                "cond_overs_mean": 28.0 if k >= 10 else 0.0,
                "cond_total_rar_mean": 24.0 - k * 0.4,
                "uncond_total_rar_mean": 20.0 - k * 0.4,
                "role_w_opener": 0.4 if k < 4 else 0.0,
                "role_w_top_order": 0.4 if k < 6 else 0.0,
                "role_w_middle_order": 0.5 if 4 <= k < 12 else 0.0,
                "role_w_finisher": 0.5 if 6 <= k < 12 else 0.0,
                "role_w_lower_order": 0.4 if k >= 12 else 0.0,
                "role_w_pp": 0.5 if k >= 10 else 0.0,
                "role_w_mid": 0.5 if k >= 12 else 0.0,
                "role_w_death": 0.5 if k >= 14 else 0.0,
            }
        )
    return roster, pd.DataFrame(rows)


def test_open_rebuild_shortlist_never_starves_domestic_slots() -> None:
    """Regression test: quota-aware shortlist guarantees >= (rem_slots - rem_ovs) domestic players."""
    roster, pool = _make_synthetic_open_rebuild_pool()
    st = initialize_synthetic_auction_state(
        season=2025,
        team_purses_lakh={"TM": 11050.0},
        candidates_df=pool,
        team_rosters={"TM": roster},
        min_squad_size=18,
        max_squad_size=25,
        max_overseas_squad=8,
        seed=42,
    )
    fs = st.franchises["TM"]
    clr_lookup = {
        str(r.candidate_key): {"p_sold": 0.7, "pred_clear_price_if_sold_nominal_lakh": 250.0}
        for r in pool.itertuples()
    }
    short = select_future_shortlist(pool, fs, clr_lookup, {}, max_shortlist=28)

    n_dom = int((~short["is_overseas"].astype(bool)).sum())
    n_ovs = int(short["is_overseas"].astype(bool).sum())
    min_dom_required = fs.remaining_slots - fs.remaining_overseas_slots  # 23 - 8 = 15

    assert n_dom >= min_dom_required + 2
    assert n_ovs <= fs.remaining_overseas_slots + 3
    assert len(short) <= 38


def test_real_warehouse_pbks_shortlist_and_perturbed_sequence_reproducibility() -> None:
    """Verify real-warehouse PBKS 2025 open-rebuild quota coverage & Stage 5 perturbed-order determinism."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    wtp_b = calibrate_and_score_wtp_oos(bundle)
    comp_b = estimate_competitor_demand_oos(bundle, wtp_b)
    clr_b = fit_and_predict_clearing_models(bundle, comp_b)

    st_25 = initialize_auction_state_from_bundle(bundle, season=2025, sequence_mode="approximate_ipl_tier_order", seed=42)
    pbks = st_25.franchises["PBKS"]
    ctx_25 = _build_policy_context_for_season(2025, wtp_b, comp_b, clr_b)
    short_pb = select_future_shortlist(st_25.pool_df, pbks, ctx_25.clearing_lookup, ctx_25.competitor_lookup, max_shortlist=28)
    n_dom_pb = int((~short_pb["is_overseas"].astype(bool)).sum())
    assert n_dom_pb >= (pbks.remaining_slots - pbks.remaining_overseas_slots)

    # Perturbed sequence determinism & invariants on single-franchise warehouse slice
    p1 = run_stage5_evaluation(
        bundle, wtp_b, comp_b, clr_b,
        seasons=[2026], seeds=[303], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
        sequence_mode="perturbed_lot_order",
    )
    p2 = run_stage5_evaluation(
        bundle, wtp_b, comp_b, clr_b,
        seasons=[2026], seeds=[303], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
        sequence_mode="perturbed_lot_order",
    )
    pd.testing.assert_frame_equal(
        p1.results_df.drop(columns=["run_wall_ms"]),
        p2.results_df.drop(columns=["run_wall_ms"]),
    )
    assert (p1.results_df["sequence_mode"] == "perturbed_lot_order").all()
    assert p1.results_df["invariants_all_passed"].all()


def test_real_warehouse_full_future_poisoning_zero_leakage() -> None:
    """Poisoning ALL 2026 realized target prices, SOLD flags, & actual RAR leaves Stage 5 _oc identical."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle_clean = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    bundle_poison = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)

    # Structural check: candidate feature table itself holds zero realized outcomes or prices
    for forbidden_col in ("actual_is_sold", "actual_total_rar", "actual_nominal_price_lakh"):
        assert forbidden_col not in bundle_clean.candidates_df.columns

    # Poison every 2026 held-out target outcome (alternating 0/1 so post-hoc log_loss diagnostic stays two-class),
    # price, & realized performance row
    m26_h = bundle_poison.heldout_outcomes_df["playing_season"] == 2026
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_is_sold"] = (np.arange(int(m26_h.sum())) % 2)
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_total_rar"] = 9999.0
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_xi_matches"] = 14.0
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_nominal_price_lakh"] = 8888.0
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_real_price_2024_lakh"] = 8888.0
    bundle_poison.heldout_outcomes_df.loc[m26_h, "actual_log_real_price"] = 9.09

    wtp_c = calibrate_and_score_wtp_oos(bundle_clean)
    comp_c = estimate_competitor_demand_oos(bundle_clean, wtp_c)
    clr_c = fit_and_predict_clearing_models(bundle_clean, comp_c)

    wtp_p = calibrate_and_score_wtp_oos(bundle_poison)
    comp_p = estimate_competitor_demand_oos(bundle_poison, wtp_p)
    clr_p = fit_and_predict_clearing_models(bundle_poison, comp_p)

    # Check Stage 5 evaluation results end-to-end on KKR 2026
    e_c = run_stage5_evaluation(
        bundle_clean, wtp_c, comp_c, clr_c,
        seasons=[2026], seeds=[42], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
    )
    e_p = run_stage5_evaluation(
        bundle_poison, wtp_p, comp_p, clr_p,
        seasons=[2026], seeds=[42], franchises_filter=["KKR"],
        n_continuation_scenarios=24, n_future_scenarios=4, n_team_scenarios=120,
    )

    drop_cols = ["run_wall_ms", "descriptive_realized_matched_buys", "descriptive_realized_rar_sum"]
    pd.testing.assert_frame_equal(
        e_c.results_df.drop(columns=drop_cols),
        e_p.results_df.drop(columns=drop_cols),
    )

    # Also check lot-level decision equality on marquee Lot 0 across all four Stage 5 _oc policies
    st_c = initialize_auction_state_from_bundle(bundle_clean, season=2026, seed=42)
    st_p = initialize_auction_state_from_bundle(bundle_poison, season=2026, seed=42)
    uni_c, k2p_c, _ = _build_season_engine_d_universe(bundle_clean, 2026, n_scenarios=24, seed=42)
    cache_c = build_season_continuation_cache(uni_c, k2p_c, season=2026, n_scenarios=24, seed=42)
    ctx_c = _build_policy_context_for_season(2026, wtp_c, comp_c, clr_c)
    ctx_c.continuation_cache = cache_c
    ctx_c.n_future_scenarios = 4

    lot0 = st_c.get_lot_row(st_c.lot_sequence[0])
    lot0_p = st_p.get_lot_row(st_p.lot_sequence[0])
    for pname in STAGE5_OPPORTUNITY_POLICIES:
        dc = evaluate_auction_policy(pname, lot0, st_c.franchises["KKR"], st_c, ctx_c)
        dp = evaluate_auction_policy(pname, lot0_p, st_p.franchises["KKR"], st_p, ctx_c)
        assert dc == dp
