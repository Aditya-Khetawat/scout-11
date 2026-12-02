"""Stage 4.1 Policy Evaluation Integrity, Squad Accounting & Fairness Regression Tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scout11.config import PROCESSED_DIR
from scout11.engine_e import (
    ALL_STAGE4_POLICIES,
    STRATEGIC_POLICIES,
    calibrate_and_score_wtp_oos,
    estimate_competitor_demand_oos,
    fit_and_predict_clearing_models,
    load_season_official_pool,
    run_paired_policy_evaluation,
)


def test_efficiency_metric_reconciliation_and_zero_future_leakage() -> None:
    """Verify exact incremental RAR/Cr definitions, squad accounting, and zero future target leakage."""
    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Warehouse DuckDB not present.")

    bundle_clean = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    wtp_clean = calibrate_and_score_wtp_oos(bundle_clean)
    comp_clean = estimate_competitor_demand_oos(bundle_clean, wtp_clean)
    clr_clean = fit_and_predict_clearing_models(bundle_clean, comp_clean)

    # Create a poisoned target-season heldout ledger for 2026 to prove decisions never touch realized outcomes
    bundle_poison = load_season_official_pool(seasons=[2024, 2025, 2026], db_path=db_path, include_cold_start=True)
    m26 = bundle_poison.heldout_outcomes_df["playing_season"] == 2026
    bundle_poison.heldout_outcomes_df.loc[m26, "actual_total_rar"] = 9999.0
    bundle_poison.heldout_outcomes_df.loc[m26, "actual_xi_matches"] = 14.0
    bundle_poison.heldout_outcomes_df.loc[m26, "actual_nominal_price_lakh"] = 9999.0
    wtp_poison = calibrate_and_score_wtp_oos(bundle_poison)
    comp_poison = estimate_competitor_demand_oos(bundle_poison, wtp_poison)
    clr_poison = fit_and_predict_clearing_models(bundle_poison, comp_poison)

    ev_c = run_paired_policy_evaluation(
        bundle_clean,
        wtp_clean,
        comp_clean,
        clr_clean,
        seasons=[2026],
        seeds=[42],
        franchises_filter=["MI", "KKR"],
        n_team_scenarios=120,
    )
    ev_p = run_paired_policy_evaluation(
        bundle_poison,
        wtp_poison,
        comp_poison,
        clr_poison,
        seasons=[2026],
        seeds=[42],
        franchises_filter=["MI", "KKR"],
        n_team_scenarios=120,
    )

    # Compare all non-descriptive columns: bit-for-bit identical even when 2026 realized prices/RAR are poisoned!
    drop_desc = ["descriptive_realized_matched_buys", "descriptive_realized_rar_sum"]
    pd.testing.assert_frame_equal(
        ev_c.results_df.drop(columns=drop_desc),
        ev_p.results_df.drop(columns=drop_desc),
    )
    pd.testing.assert_frame_equal(ev_c.decisions_df, ev_p.decisions_df)

    # Exact metric identity checks on returned results_df
    rdf = ev_c.results_df
    assert np.allclose(
        rdf["incremental_acquisition_rar"],
        rdf["expected_team_rar"] - rdf["pre_auction_team_rar"],
        atol=0.02,
    )
    assert np.allclose(
        rdf["total_committed_purse_lakh"],
        rdf["retention_slab_deduction_lakh"] + rdf["total_spend_lakh"],
        atol=0.05,
    )
    assert np.allclose(
        rdf["total_rar_per_committed_crore"],
        np.round(rdf["expected_team_rar"] / np.maximum(rdf["total_committed_purse_lakh"] / 100.0, 0.25), 2),
        atol=0.02,
    )
    # Check MI small-spend protection: total_rar_per_committed_crore stays realistic (~2-4), never > 100x
    mi_rows = rdf[rdf["target_franchise_id"] == "MI"]
    assert (mi_rows["total_rar_per_committed_crore"] < 10.0).all()
    assert (rdf["expected_rar_per_crore_spent"] == rdf["total_rar_per_auction_crore"]).all()


def test_persisted_stage4_warehouse_audit_completeness() -> None:
    """Verify persisted Stage 4 warehouse tables satisfy 30-run pairing, invariants, and metric identities."""
    res_path = PROCESSED_DIR / "auction_simulation_results.parquet"
    cmp_path = PROCESSED_DIR / "auction_strategy_comparison.parquet"
    if not res_path.exists() or not cmp_path.exists():
        pytest.skip("Persisted Stage 4 parquet files not found.")

    res = pd.read_parquet(res_path)
    cmp = pd.read_parquet(cmp_path)

    # Exact 2 seasons x 10 franchises x 3 seeds x 6 policies = 360 runs
    assert len(res) == 360
    assert res["invariants_all_passed"].all()
    assert sorted(res["playing_season"].unique().tolist()) == [2025, 2026]
    assert sorted(res["seed"].unique().tolist()) == [42, 101, 202]
    assert res["target_franchise_id"].nunique() == 10
    assert set(res["policy_name"].unique()) == set(ALL_STAGE4_POLICIES)

    # Every (season, policy) cell has exactly 30 paired runs (10 franchises x 3 seeds)
    counts = res.groupby(["playing_season", "policy_name"]).size()
    assert (counts == 30).all()

    # Check audited efficiency columns exist and reconcile cleanly
    req_cols = {
        "pre_auction_team_rar",
        "incremental_acquisition_rar",
        "retention_slab_deduction_lakh",
        "retained_actual_remuneration_lakh",
        "total_committed_purse_lakh",
        "total_rar_per_auction_crore",
        "total_rar_per_committed_crore",
        "incremental_rar_per_auction_crore",
    }
    assert req_cols <= set(res.columns)
    assert np.allclose(
        res["incremental_acquisition_rar"],
        res["expected_team_rar"] - res["pre_auction_team_rar"],
        atol=0.02,
    )
    assert np.allclose(
        res["total_committed_purse_lakh"],
        res["retention_slab_deduction_lakh"] + res["total_spend_lakh"],
        atol=0.05,
    )
    # Pairwise comparison rows: 2 seasons x 3 seeds x 10 teams x C(6,2)=15 = 900
    assert len(cmp) == 900
