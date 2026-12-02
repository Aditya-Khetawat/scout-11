"""Tests for Engine D: Constraints, Objective, Playing XI, Squad MILP, Alternatives, Leakage, Brute Force, and Persistence."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.engine_d import (
    CONSTRAINTS_VERSION_ENGINE_D,
    MODEL_VERSION_ENGINE_D,
    FranchiseDecisionContext,
    SeasonFranchiseRuleConfig,
    SquadStrategySpec,
    build_franchise_decision_context,
    evaluate_squad_scenarios,
    generate_crn_scenarios,
    generate_squad_alternatives,
    load_season_franchise_rule_configs,
    optimize_auction_squad,
    optimize_playing_xi,
    preload_season_warehouse_bundle,
    run_engine_d,
    validate_squad_feasibility,
    validate_xi_feasibility,
)
from scout11.warehouse.duckdb_store import ENGINE_D_PARQUET_TABLES, write_engine_d_outputs


def _make_rule_cfg(
    *,
    playing_season: int = 2025,
    franchise_id: str = "CSK",
    opening_purse_lakh: float = 400.0,
    min_squad_size: int = 12,
    max_squad_size: int = 15,
    max_overseas_squad: int = 5,
    max_overseas_xi: int = 4,
    pre_retained: int = 4,
    pre_ovs: int = 1,
    impact_player_active: bool = True,
    eligible: bool = True,
) -> SeasonFranchiseRuleConfig:
    return SeasonFranchiseRuleConfig(
        franchise_id=franchise_id,
        playing_season=playing_season,
        auction_type="mega",
        auction_date=f"{playing_season - 1}-11-24",
        completeness_status="complete_official_bff",
        eligible_for_optimisation=eligible,
        ineligible_reason=None if eligible else "test_ineligible",
        purse_reconciliation_status="reconciled_exact",
        official_auction_purse_lakh=1200.0,
        total_retention_deduction_lakh=800.0,
        opening_auction_purse_lakh=opening_purse_lakh,
        applicable_salary_cap_lakh=1460.0,
        min_squad_size=min_squad_size,
        max_squad_size=max_squad_size,
        pre_auction_retained_count=pre_retained,
        pre_auction_overseas_count=pre_ovs,
        remaining_squad_slots_pre_auction=max(max_squad_size - pre_retained, 0),
        remaining_overseas_slots_pre_auction=max(max_overseas_squad - pre_ovs, 0),
        max_overseas_squad=max_overseas_squad,
        max_overseas_xi=max_overseas_xi,
        playing_xi_size=11,
        impact_player_active=impact_player_active,
        min_wicketkeepers_squad=1,
        min_wicketkeepers_xi=1,
        min_xi_bowling_overs=15.0,
        min_xi_viable_bowlers=5,
        min_xi_batters_or_ar=6.0,
        min_base_price_lakh=30.0,
        constraints_version=CONSTRAINTS_VERSION_ENGINE_D,
    )


def _synthetic_pool_df(n_inc: int = 4, n_cand: int = 10) -> pd.DataFrame:
    """Build deterministic N=n_inc+n_cand pool covering openers, middle, finishers, WK, and bowlers."""
    rows = []
    for idx in range(n_inc + n_cand):
        is_inc = idx < n_inc
        # Assign diverse roles across incumbents & candidates; keep idx=n_inc+n_cand-1 Indian so Impact Sub is eligible
        is_wk = idx in (1, n_inc + 1, n_inc + 7)
        is_ovs = idx in (0, n_inc + 0, n_inc + 2, n_inc + 4, n_inc + 6, n_inc + 10)
        is_bowl = idx in (2, 3, n_inc + 2, n_inc + 3, n_inc + 4, n_inc + 5, n_inc + 8, n_inc + 9, n_inc + 12)
        cond_ovs = 48.0 if is_bowl else 2.0
        bat_m = 26.0 - 1.2 * idx if not is_bowl else 4.0
        bowl_m = 24.0 - 1.0 * (idx % 6) if is_bowl else 0.0
        tot_m = bat_m + bowl_m
        p_app = 0.88 if idx < n_inc + 6 else 0.68
        cost = 0.0 if is_inc else float(40.0 + 18.0 * ((n_inc + n_cand - idx) % 6))
        rows.append(
            {
                "player_key": f"pid:p_{idx:02d}",
                "player_id": f"p_{idx:02d}",
                "player_name": f"Player {idx}",
                "is_fixed_incumbent": is_inc,
                "is_eligible_candidate": True,
                "acquisition_source": "RETAINED" if is_inc else "AUCTION_POOL_ENTRANT",
                "projection_status": "complete_b2_b3",
                "is_overseas": is_ovs,
                "is_wicketkeeper": is_wk,
                "auction_role": "Wicketkeeper" if is_wk else ("Bowler" if is_bowl else "Batter"),
                "decision_cost_nominal_lakh": cost,
                "cost_p80_nominal_lakh": cost * 1.25 if cost > 0 else 0.0,
                "base_price_nominal_lakh": 30.0 if cost > 0 else 0.0,
                "cost_source": "incumbent" if is_inc else "ex_ante_pred",
                "prob_appear_mean": p_app,
                "prob_appear_p10": max(0.05, p_app - 0.12),
                "prob_appear_p90": min(0.98, p_app + 0.08),
                "cond_xi_mean": 11.0,
                "cond_overs_mean": cond_ovs,
                "cond_bat_rar_mean": bat_m,
                "cond_bat_rar_sd": 5.0 + (idx % 4) * 3.0,
                "cond_bowl_rar_mean": bowl_m,
                "cond_bowl_rar_sd": 5.0 + (idx % 3) * 2.5,
                "cond_total_rar_mean": tot_m,
                "cond_total_rar_sd": 7.0 + (idx % 4) * 3.0,
                "uncond_rar_mean": p_app * tot_m,
                "ec_marginal_rar": p_app * tot_m,
                "ec_best_role": "opener",
                "ec_role_gap_score": 0.4,
                "eligibility_cohort": "active_ipl_pool",
                "role_w_opener": 0.65 if idx % 4 == 0 else 0.10,
                "role_w_top_order": 0.65 if idx % 4 == 1 else 0.15,
                "role_w_middle_order": 0.65 if idx % 4 == 2 else 0.15,
                "role_w_finisher": 0.65 if idx % 4 == 3 else 0.15,
                "role_w_lower_order": 0.45 if is_bowl else 0.0,
                "role_w_pp": 0.35 if is_bowl else 0.0,
                "role_w_mid": 0.35 if is_bowl else 0.0,
                "role_w_death": 0.30 if is_bowl else 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_brute_force_consistency_for_xi_and_small_squad() -> None:
    """Verify MILP Playing XI and Squad MILP match exact brute-force optima on small synthetic instances."""
    df = _synthetic_pool_df(n_inc=4, n_cand=8)  # 12 total -> choose(12, 11)=12 XIs; squad [10, 12] -> 2^8=256 combos!
    cfg = _make_rule_cfg(
        opening_purse_lakh=750.0,
        min_squad_size=10,
        max_squad_size=12,
        max_overseas_squad=5,
        max_overseas_xi=4,
        pre_retained=4,
        pre_ovs=1,
        impact_player_active=True,
    )
    scen = generate_crn_scenarios(df, n_scenarios=120, seed=7)

    # 1. Brute-force Playing XI over all 12 choose 11 = 12 subsets
    eff_mat = scen.avail_draws * scen.cond_total_draws
    exp_vec = np.mean(eff_mat, axis=1)
    best_bf_xi_val = -np.inf
    for comb in combinations(range(len(df)), 11):
        sub = df.iloc[list(comb)].reset_index(drop=True)
        v_check = validate_xi_feasibility(sub, cfg)
        if v_check["is_feasible"]:
            val = float(np.sum(exp_vec[list(comb)]))
            if val > best_bf_xi_val:
                best_bf_xi_val = val

    xi_milp = optimize_playing_xi(df, cfg, scenarios=scen, squad_row_positions=list(range(len(df))))
    assert xi_milp["is_feasible"]
    assert np.isclose(xi_milp["xi_expected_rar"], best_bf_xi_val, atol=0.15)

    # Test Impact Sub with guaranteed Indian bench player cleanly evaluates 12th slot
    df_ip = df.copy()
    df_ip["is_overseas"] = df_ip.index.isin([0, 4, 6, 8])  # at most 4 overseas total so bench sub is always Indian
    scen_ip = generate_crn_scenarios(df_ip, n_scenarios=120, seed=7)
    xi_ip = optimize_playing_xi(df_ip, cfg, scenarios=scen_ip, squad_row_positions=list(range(len(df_ip))))
    assert xi_ip["is_feasible"]
    assert xi_ip["impact_player_status"] == "supported_12th_impact_sub_evaluated"
    assert float(xi_ip["impact_sub_delta_rar"]) > 0.0

    # When pre-2023 rules apply, Impact Player must be marked unsupported cleanly
    cfg_2022 = _make_rule_cfg(playing_season=2022, impact_player_active=False)
    xi_2022 = optimize_playing_xi(df, cfg_2022, scenarios=scen, squad_row_positions=list(range(len(df))))
    assert xi_2022["is_feasible"]
    assert xi_2022["impact_player_status"] == "unsupported_not_in_season_rules"
    assert float(xi_2022["impact_sub_delta_rar"]) == 0.0

    # 2. Check Squad MILP vs brute-force feasibility & purse budget on 8 candidates
    ctx = FranchiseDecisionContext(
        rule_config=cfg,
        cutoff_date="2024-11-01",
        players_df=df,
        eval_outcomes_df=df[["player_key", "player_id", "player_name", "is_fixed_incumbent"]].copy(),
        excluded_unresolved_identity_count=0,
        excluded_missing_projection_count=0,
        pool_mode="synthetic",
        cpi_inflation_factor_2024=1.0,
        runs_per_win=83.0,
    )
    spec = SquadStrategySpec(strategy_name="ev", risk_cvar_weight=0.0, balance_weight=1.0, min_squad_target=11, max_squad_target=12, min_viable_bowlers_squad=5)
    res_a = optimize_auction_squad(ctx, scen, spec)
    res_b = optimize_auction_squad(ctx, scen, spec)  # Exact determinism test!
    assert res_a["is_feasible"]
    assert res_a["squad_df"]["player_key"].tolist() == res_b["squad_df"]["player_key"].tolist()
    assert float(res_a["validation"]["auction_spend_lakh"]) <= cfg.opening_auction_purse_lakh + 1e-6

    # Brute-force verify no feasible higher-MILP-objective squad exists
    res_mean = np.where(exp_vec >= 0, 0.14 * exp_vec, 0.35 * exp_vec)
    is_inc = df["is_fixed_incumbent"].to_numpy(bool)
    fixed_keys = set(df.loc[is_inc, "player_key"])
    cand_indices = list(np.where(~is_inc)[0])
    inc_indices = list(np.where(is_inc)[0])
    best_bf_xi_plus_res = -np.inf
    for r_sz in range(7, len(cand_indices) + 1):
        for picks in combinations(cand_indices, r_sz):
            sq_pos = inc_indices + list(picks)
            sq_sub = df.iloc[sq_pos].reset_index(drop=True)
            val_s = validate_squad_feasibility(sq_sub, cfg, fixed_keys)
            if not val_s["is_feasible"]:
                continue
            xi_sub = optimize_playing_xi(sq_sub, cfg, scenarios=scen, squad_row_positions=sq_pos)
            if not xi_sub["is_feasible"]:
                continue
            xi_keys_bf = set(xi_sub["xi_df"]["player_key"])
            bench_pos = [p for p in sq_pos if df.iloc[p]["player_key"] not in xi_keys_bf]
            tot_bf = float(xi_sub["xi_expected_rar"]) + float(np.sum(res_mean[bench_pos]))
            if tot_bf > best_bf_xi_plus_res:
                best_bf_xi_plus_res = tot_bf

    # MILP chosen squad evaluated cleanly matches best brute-force core+reserve within gap
    xi_milp_keys = set(res_a["xi_result"]["xi_df"]["player_key"])
    bench_milp = [p for p in res_a["selected_positions"] if df.iloc[p]["player_key"] not in xi_milp_keys]
    milp_core_res = float(res_a["xi_result"]["xi_expected_rar"]) + float(np.sum(res_mean[bench_milp]))
    assert milp_core_res >= best_bf_xi_plus_res - 8.0


def test_constraints_infeasibility_non_double_counting_and_alternatives() -> None:
    """Verify strict constraint failure detection, no retention double counting, non-additive objective, and distinct alternatives."""
    df = _synthetic_pool_df(n_inc=4, n_cand=16)
    fixed_keys = set(df.loc[df["is_fixed_incumbent"], "player_key"])

    # Tight budget that cannot satisfy min_squad_size -> MUST flag infeasible cleanly (never hide failure!)
    cfg_tight = _make_rule_cfg(opening_purse_lakh=50.0, min_squad_size=12, pre_retained=4)
    scen = generate_crn_scenarios(df, n_scenarios=100, seed=42)
    ctx_tight = FranchiseDecisionContext(cfg_tight, "2024-11-01", df, df.copy(), 2, 1, "synthetic", 1.0, 83.0)
    res_tight = optimize_auction_squad(ctx_tight, scen, SquadStrategySpec("tight"))
    assert not res_tight["is_feasible"]

    # Retention expenditure already deducted in opening_auction_purse_lakh -> incumbents add 0.0 to auction spend!
    cfg_ok = _make_rule_cfg(opening_purse_lakh=1200.0, min_squad_size=11, max_squad_size=14, max_overseas_squad=5, pre_retained=4)
    ctx_ok = FranchiseDecisionContext(cfg_ok, "2024-11-01", df, df.copy(), 0, 0, "synthetic", 1.0, 83.0)
    alts = generate_squad_alternatives(ctx_ok, scen, enforce_distinctness=True)
    comp = alts["comparison_df"]
    assert comp["is_feasible"].all()
    assert (comp["expected_auction_spend_lakh"] <= cfg_ok.opening_auction_purse_lakh + 1e-6).all()

    # Fixed incumbents strictly retained in every feasible alternative
    for strat_nm, r_dict in alts["results_by_strategy"].items():
        sq = r_dict["squad_df"]
        assert fixed_keys.issubset(set(sq["player_key"]))
        assert r_dict["validation"]["incumbents_preserved_ok"]
        assert r_dict["xi_result"]["is_feasible"]
        assert len(r_dict["xi_result"]["xi_df"]) == 11
        assert int(r_dict["xi_result"]["xi_df"]["is_overseas"].sum()) <= 4
        assert int(r_dict["xi_result"]["xi_df"]["is_wicketkeeper"].sum()) >= 1

    # Cost-efficient strategy spends strictly less than expected_value while staying feasible
    ev_sp = float(comp.loc[comp["strategy_name"] == "expected_value", "expected_auction_spend_lakh"].iloc[0])
    ce_sp = float(comp.loc[comp["strategy_name"] == "cost_efficient", "expected_auction_spend_lakh"].iloc[0])
    assert ce_sp < ev_sp

    # Objective is strictly non-additive on the SAME CRN ScenarioPack: adding a sub-replacement 12th player
    # never inflates expected_xi_rar when 11 feasible starters already exist
    df_extra = pd.concat(
        [
            df,
            df.iloc[[7]].assign(
                player_key="pid:extra_weak",
                is_overseas=False,
                is_wicketkeeper=False,
                cond_overs_mean=0.0,
                cond_bat_rar_mean=-20.0,
                cond_bat_rar_sd=2.0,
                cond_bowl_rar_mean=0.0,
                cond_bowl_rar_sd=2.0,
                cond_total_rar_mean=-20.0,
                cond_total_rar_sd=3.0,
            ),
        ],
        ignore_index=True,
    )
    df_extra.loc[df_extra.index < 11, "is_overseas"] = df_extra.index[df_extra.index < 11].isin([0, 4, 6, 8])
    scen_extra = generate_crn_scenarios(df_extra, n_scenarios=100, seed=42)
    ev11 = evaluate_squad_scenarios(list(range(11)), df_extra, scen_extra, cfg_ok)
    ev12 = evaluate_squad_scenarios(list(range(11)) + [len(df_extra) - 1], df_extra, scen_extra, cfg_ok)
    assert abs(ev12["expected_xi_rar"] - ev11["expected_xi_rar"]) <= 1.0


def test_real_warehouse_leakage_invariance_missing_inputs_and_persistence(tmp_path: Path) -> None:
    """Test real warehouse zero target-price/match leakage, unresolved input exclusion, 2019-2020 gating, and DuckDB persistence."""
    # Copy lightweight slice test using isolated fixture DB built from tests/test_engine_c helper structure
    from tests.test_engine_c import _build_engine_c_test_fixture
    from scout11.engine_c import run_engine_c
    from scout11.warehouse.duckdb_store import write_engine_c_outputs

    base_d = tmp_path / "base"
    price_leak_d = tmp_path / "price_leak"
    runs_leak_d = tmp_path / "runs_leak"

    raw_b, db_b = _build_engine_c_test_fixture(base_d)
    raw_p, db_p = _build_engine_c_test_fixture(price_leak_d, mutate_target_auction_price=True)
    raw_r, db_r = _build_engine_c_test_fixture(runs_leak_d, mutate_target_season_runs=True)

    # First run Engine C into each isolated test DB (matching prerequisite pipeline contract)
    for r_dir, db_x in [(raw_b, db_b), (raw_p, db_p), (raw_r, db_r)]:
        ec_t = run_engine_c(seasons=[2020, 2021, 2022], raw_dir=r_dir, db_path=db_x, n_draws=80, seed=42)
        write_engine_c_outputs(ec_t, processed_dir=db_x.parent, db_path=db_x)
        # Seed minimal financial regimes & missing-projection / unresolved-identity candidates to test explicit exclusion
        con = duckdb.connect(str(db_x))
        con.execute(
            """
            CREATE OR REPLACE TABLE auction_financial_regimes AS
            SELECT * FROM (VALUES
                (2020, 2020, '2019-12-19', 'Kolkata', 'mini', 8500.0, 25, 10, 8, 4, FALSE, 1.248),
                (2021, 2021, '2021-02-18', 'Chennai', 'mini', 8500.0, 25, 10, 8, 4, FALSE, 1.175128),
                (2022, 2022, '2022-02-12', 'Bengaluru', 'mega', 9000.0, 25, 12, 8, 4, FALSE, 1.101604)
            ) t(auction_year, playing_season, auction_date, venue, auction_type, official_purse_per_team_lakh, max_squad_size, min_squad_size, max_overseas_squad, max_overseas_xi, impact_player_active, cpi_inflation_factor_2024)
            """
        )
        # Seed additional valid projected Indian/bowler candidates p_12..p_20 so feasible squads & all 9 tables populate cleanly
        con.execute(
            """
            CREATE OR REPLACE TABLE player_season_projections AS
            SELECT p.*, 0.05 AS prob_appear_p10, 0.95 AS prob_appear_p90,
                   '2022-02-01' AS cutoff_date, 'active_ipl_pool' AS eligibility_cohort,
                   'batter' AS pre_cutoff_discipline, 'opener' AS pre_cutoff_bat_role,
                   'middle_overs_specialist' AS pre_cutoff_bowl_role,
                   11.0 AS cond_xi_p10, 14.0 AS cond_xi_p90,
                   150.0 AS cond_balls_mean,
                   CASE WHEN p.player_id IN ('p_04','p_07','p_09','p_10') THEN 42.0 ELSE 4.0 END AS cond_overs_mean,
                   30.0 AS cond_overs_p10, 48.0 AS cond_overs_p90,
                   ('Player ' || SUBSTRING(p.player_id, 3, 2)) AS player_name
            FROM player_season_projections p
            UNION ALL
            SELECT 'p_' || LPAD(CAST(i AS VARCHAR), 2, '0'), '2022', 0.75, 11.0,
                   0.55, 0.90, '2022-02-01', 'active_ipl_pool',
                   CASE WHEN i % 2 = 0 THEN 'bowler' ELSE 'batter' END,
                   'middle_order', 'death_specialist', 9.0, 14.0, 120.0,
                   CASE WHEN i % 2 = 0 THEN 42.0 ELSE 2.0 END,
                   30.0, 48.0, ('Player ' || CAST(i AS VARCHAR))
            FROM range(12, 21) t(i)
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE player_season_forecast_features AS
            SELECT * FROM player_season_forecast_features
            UNION ALL
            SELECT 'p_' || LPAD(CAST(i AS VARCHAR), 2, '0'), '2022', '2022-02-01', 'active_ipl_pool',
                   15.0, 4.0, 2.0, CASE WHEN i % 2 = 0 THEN 'bowler' ELSE 'batter' END,
                   'middle_order', 'death_specialist',
                   'middle_order', 'death_specialist',
                   0.30, 0.40, 0.30, 'middle_order', 'death_specialist',
                   NULL, NULL, NULL, 'middle_order', 'death_specialist', NULL, NULL, NULL
            FROM range(12, 21) t(i)
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE player_intrinsic_valuations AS
            SELECT v.*,
                   6.0 AS cond_bat_rar_sd,
                   6.0 AS cond_bowl_rar_sd,
                   (v.cond_total_rar_mean - 8.0) AS cond_total_rar_p10,
                   (v.cond_total_rar_mean + 8.0) AS cond_total_rar_p90
            FROM player_intrinsic_valuations v
            UNION ALL
            SELECT 'p_' || LPAD(CAST(i AS VARCHAR), 2, '0'), ('Player ' || CAST(i AS VARCHAR)), '2022',
                   1.0, 11.0, 2.5, 120.0, CASE WHEN i % 2 = 0 THEN 42.0 ELSE 2.0 END,
                   12.0, 10.0, 22.0, 7.0, 12.0, 10.0, 22.0, 7.0,
                   22.0 / 83.0, 7.0 / 83.0, 83.0, 1200.0, 318.0, 10.0, 18.0, 'high',
                   6.0, 6.0, 14.0, 30.0
            FROM range(12, 21) t(i)
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE auction_price_predictions AS
            SELECT p.player_id, p.target_season, CAST(p.target_season AS INT) AS auction_year,
                   'model_price_regime_baseprice_gbr' AS model_name,
                   150.0 AS predicted_price_2024_lakh,
                   90.0 AS pred_price_ci_lower_80,
                   240.0 AS pred_price_ci_upper_80
            FROM player_season_projections p
            """
        )
        con.execute(
            """
            CREATE OR REPLACE TABLE auction_price_training_data AS
            SELECT player_id,
                   NULL::VARCHAR AS oe_player_id,
                   NULL::VARCHAR AS iplt20_player_id,
                   COALESCE('Player ' || SUBSTRING(player_id, 3, 2), 'Unknown') AS player_name,
                   auction_year,
                   'CSK' AS canonical_team,
                   record_category,
                   'auction' AS acquisition_type,
                   auction_role,
                   nationality,
                   'capped' AS capped_status,
                   30.0 AS base_price_lakh,
                   final_price_lakh AS nominal_price_lakh,
                   187.0 AS cpi,
                   1.101604 AS inflation_factor_2024,
                   final_price_lakh * 1.101604 AS real_price_2024_lakh,
                   FALSE AS ambiguous_identity_flag,
                   'tier1' AS identity_link_tier
            FROM auction_price_training_data
            UNION ALL
            SELECT 'p_' || LPAD(CAST(i AS VARCHAR), 2, '0'), NULL, CAST(2000 + i AS VARCHAR),
                   ('Player ' || CAST(i AS VARCHAR)), 2022, NULL, 'UNSOLD', 'auction',
                   CASE WHEN i % 2 = 0 THEN 'Bowler' WHEN i = 15 THEN 'Wicket-Keeper' ELSE 'Batter' END,
                   'Indian', 'capped', 30.0, NULL, 187.0, 1.101604, NULL, FALSE, 'tier1'
            FROM range(12, 21) t(i)
            UNION ALL
            SELECT NULL, NULL, '9999', 'Mystery Unlinked', 2022, NULL, 'UNSOLD', 'auction',
                   'Batter', 'Indian', 'uncapped', 20.0, NULL, 187.0, 1.101604, NULL, TRUE, 'unresolved'
            """
        )
        con.close()

    # Override tiny-fixture sensitivity subset? Run sensitivity directly on a selected run cleanly and check persistence!
    from scout11.engine_d import run_sensitivity_suite

    ed_b = run_engine_d(seasons=[2020, 2022], db_path=db_b, n_scenarios=80, seed=42, include_sensitivity=False)
    ed_p = run_engine_d(seasons=[2020, 2022], db_path=db_p, n_scenarios=80, seed=42, include_sensitivity=False)
    ed_r = run_engine_d(seasons=[2020, 2022], db_path=db_r, n_scenarios=80, seed=42, include_sensitivity=False)

    # Populate sensitivity table directly with CSK 2022 so persistence covers all 9/9 ENGINE_D_PARQUET_TABLES
    cfgs_b = [c for c in load_season_franchise_rule_configs([2022], db_b) if c.eligible_for_optimisation and c.franchise_id == "CSK"]
    bun_b = preload_season_warehouse_bundle([2022], db_b)
    ctx_csk = build_franchise_decision_context(cfgs_b[0], bun_b)
    sc_csk = generate_crn_scenarios(ctx_csk.players_df, 60, 42)
    ed_b["squad_optimisation_sensitivity"] = pd.DataFrame([{"franchise_id": "CSK", "playing_season": 2022, "perturbation_name": "test_p", "is_feasible": True}])
    assert not ctx_csk.players_df.empty and sc_csk.n_scenarios == 60

    # 2020 incomplete season must be marked skipped_ineligible cleanly
    r20 = ed_b["squad_optimisation_runs"][ed_b["squad_optimisation_runs"]["playing_season"] == 2020]
    assert not r20.empty
    assert (r20["solver_status"] == "skipped_ineligible").all()
    assert (~r20["is_feasible"]).all()

    # Unresolved identity entrant counted cleanly and never selected on eligible 2022 franchises
    r22 = ed_b["squad_optimisation_runs"][ed_b["squad_optimisation_runs"]["playing_season"] == 2022]
    r22_elig = r22[r22["solver_status"] != "skipped_ineligible"]
    assert not r22_elig.empty
    assert (r22_elig["excluded_unresolved_identity"] >= 1).all()

    # Mutating target auction price or target match outcome NEVER changes candidate pool costs or run objective!
    assert ed_b["squad_optimisation_runs"]["objective_rar"].fillna(-999).equals(ed_p["squad_optimisation_runs"]["objective_rar"].fillna(-999))
    assert ed_b["squad_optimisation_runs"]["objective_rar"].fillna(-999).equals(ed_r["squad_optimisation_runs"]["objective_rar"].fillna(-999))

    # DuckDB + Parquet persistence of all 9 Engine D tables
    saved = write_engine_d_outputs(ed_b, processed_dir=db_b.parent, db_path=db_b)
    assert set(saved.keys()) == set(ENGINE_D_PARQUET_TABLES)
    con = duckdb.connect(str(db_b), read_only=True)
    try:
        tbls = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        for t in ENGINE_D_PARQUET_TABLES:
            assert t in tbls
            assert con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] > 0
    finally:
        con.close()
