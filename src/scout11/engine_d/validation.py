"""Phase 6: Historical Pre-Auction Backtesting, Baseline Comparisons, Sensitivity Analysis & Orchestrator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_d.alternatives import generate_squad_alternatives
from scout11.engine_d.constraints import (
    CONSTRAINTS_VERSION_ENGINE_D,
    MODEL_VERSION_ENGINE_D,
    SeasonFranchiseRuleConfig,
    load_season_franchise_rule_configs,
    validate_squad_feasibility,
)
from scout11.engine_d.objective import evaluate_squad_scenarios
from scout11.engine_d.scenarios import (
    FranchiseDecisionContext,
    ScenarioPack,
    build_franchise_decision_context,
    generate_crn_scenarios,
    preload_season_warehouse_bundle,
)
from scout11.engine_d.squad_optimizer import SquadStrategySpec, optimize_auction_squad
from scout11.engine_d.xi_optimizer import optimize_playing_xi


def _greedy_baseline_indices(
    ctx: FranchiseDecisionContext,
    rank_col: str,
    seed: int = 42,
    random_mode: bool = False,
) -> list[int]:
    """Build deterministic feasible baseline indices using greedy ranking or uniform feasible sampling."""
    cfg = ctx.rule_config
    df = ctx.players_df.reset_index(drop=True)
    if df.empty:
        return []

    is_inc = df["is_fixed_incumbent"].astype(bool).to_numpy(dtype=bool)
    is_ovs = df["is_overseas"].astype(bool).to_numpy(dtype=bool)
    is_wk = df["is_wicketkeeper"].astype(bool).to_numpy(dtype=bool)
    ovs_mu = pd.to_numeric(df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    is_bowl = ovs_mu >= 10.0
    costs = np.where(
        is_inc,
        0.0,
        pd.to_numeric(df["decision_cost_nominal_lakh"], errors="coerce").fillna(cfg.min_base_price_lakh).to_numpy(dtype=float),
    )

    chosen = list(np.where(is_inc)[0])
    chosen_set = set(chosen)
    rem_purse = float(cfg.opening_auction_purse_lakh)
    ovs_cnt = int(np.sum(is_ovs[chosen]))
    wk_cnt = int(np.sum(is_wk[chosen]))
    bowl_cnt = int(np.sum(is_bowl[chosen]))

    cands = [int(i) for i in np.where(~is_inc)[0]]
    if random_mode:
        rng = np.random.default_rng(seed)
        rng.shuffle(cands)
        target_cap = int(rng.integers(max(cfg.min_squad_size, len(chosen)), cfg.max_squad_size + 1))
    else:
        if rank_col == "value_per_lakh":
            raw_v = pd.to_numeric(df["uncond_rar_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            score = raw_v / np.maximum(costs / 100.0, 0.25)
        elif rank_col == "ec_marginal_rar":
            raw_m = pd.to_numeric(df["ec_marginal_rar"], errors="coerce")
            raw_u = pd.to_numeric(df["uncond_rar_mean"], errors="coerce").fillna(0.0)
            score = raw_m.fillna(raw_u).to_numpy(dtype=float)
        else:
            score = pd.to_numeric(df[rank_col], errors="coerce").fillna(-99.0).to_numpy(dtype=float)
        cands.sort(key=lambda idx: float(score[idx]), reverse=True)
        target_cap = cfg.max_squad_size

    def _min_reserve_cost(next_chosen_len: int) -> float:
        still_need = max(0, cfg.min_squad_size - next_chosen_len)
        return still_need * float(cfg.min_base_price_lakh)

    # First ensure WK & viable bowlers if deficient while slots/budget remain
    if wk_cnt < cfg.min_wicketkeepers_squad:
        for idx in cands:
            if idx in chosen_set or not is_wk[idx]:
                continue
            if is_ovs[idx] and ovs_cnt >= cfg.max_overseas_squad:
                continue
            if costs[idx] + _min_reserve_cost(len(chosen) + 1) <= rem_purse + 1e-6:
                chosen.append(idx)
                chosen_set.add(idx)
                rem_purse -= costs[idx]
                ovs_cnt += int(is_ovs[idx])
                wk_cnt += 1
                bowl_cnt += int(is_bowl[idx])
                break

    while bowl_cnt < cfg.min_xi_viable_bowlers and len(chosen) < target_cap:
        added = False
        for idx in cands:
            if idx in chosen_set or not is_bowl[idx]:
                continue
            if is_ovs[idx] and ovs_cnt >= cfg.max_overseas_squad:
                continue
            if costs[idx] + _min_reserve_cost(len(chosen) + 1) <= rem_purse + 1e-6:
                chosen.append(idx)
                chosen_set.add(idx)
                rem_purse -= costs[idx]
                ovs_cnt += int(is_ovs[idx])
                wk_cnt += int(is_wk[idx])
                bowl_cnt += 1
                added = True
                break
        if not added:
            break

    for idx in cands:
        if len(chosen) >= target_cap:
            break
        if idx in chosen_set:
            continue
        if is_ovs[idx] and ovs_cnt >= cfg.max_overseas_squad:
            continue
        need_wk_reserve = float(cfg.min_base_price_lakh) if wk_cnt < cfg.min_wicketkeepers_squad and not is_wk[idx] else 0.0
        if costs[idx] + _min_reserve_cost(len(chosen) + 1) + need_wk_reserve <= rem_purse + 1e-6:
            # Stop positive-value greedy filling once min_squad_size met and next candidate is negative RAR
            if not random_mode and len(chosen) >= cfg.min_squad_size:
                val_check = float(df.iloc[idx]["uncond_rar_mean"])
                if val_check <= 0.0:
                    continue
            chosen.append(idx)
            chosen_set.add(idx)
            rem_purse -= costs[idx]
            ovs_cnt += int(is_ovs[idx])
            wk_cnt += int(is_wk[idx])
            bowl_cnt += int(is_bowl[idx])

    return chosen


def _evaluate_realized_matched_outcomes(
    sel_positions: list[int] | np.ndarray,
    ctx: FranchiseDecisionContext,
) -> dict[str, Any]:
    """Compute descriptive post-hoc target-season outcomes STRICTLY for matched observed players (no hallucination)."""
    if len(sel_positions) == 0:
        return {
            "matched_observed_count": 0,
            "unobserved_counterfactual_count": 0,
            "matched_realized_rar_sum": np.nan,
            "matched_realized_xi_top11_rar": np.nan,
            "matched_realized_xi_matches_sum": 0.0,
        }
    sub = ctx.eval_outcomes_df.iloc[np.asarray(sel_positions, dtype=int)].copy()
    obs = sub[sub["actual_total_rar"].notna()].copy()
    unobs_n = int(len(sub) - len(obs))
    if obs.empty:
        return {
            "matched_observed_count": 0,
            "unobserved_counterfactual_count": unobs_n,
            "matched_realized_rar_sum": np.nan,
            "matched_realized_xi_top11_rar": np.nan,
            "matched_realized_xi_matches_sum": 0.0,
        }
    top11_r = float(obs.sort_values("actual_total_rar", ascending=False)["actual_total_rar"].head(11).sum())
    return {
        "matched_observed_count": int(len(obs)),
        "unobserved_counterfactual_count": unobs_n,
        "matched_realized_rar_sum": round(float(obs["actual_total_rar"].sum()), 2),
        "matched_realized_xi_top11_rar": round(top11_r, 2),
        "matched_realized_xi_matches_sum": round(float(obs["actual_xi_matches"].fillna(0.0).sum()), 1),
    }


def _reconstruct_actual_post_auction_eval(
    ctx: FranchiseDecisionContext,
    bundle: dict[str, Any],
    scenarios: ScenarioPack,
) -> dict[str, Any]:
    """Evaluate the actual post-auction historical squad on exact identical CRN scenarios for apples-to-apples comparison."""
    cfg = ctx.rule_config
    yr = cfg.playing_season
    tm = cfg.franchise_id
    sq_post = bundle["sq_post"][(bundle["sq_post"]["playing_season"] == yr) & (bundle["sq_post"]["franchise_id"] == tm)].copy()
    if sq_post.empty:
        return {"is_feasible": False, "actual_squad_size": 0}

    key_to_pos = {str(k): idx for idx, k in enumerate(ctx.players_df["player_key"].astype(str))}
    matched_pos: list[int] = []
    unprojected_buys = 0
    act_buys_spend = 0.0
    act_buys_count = 0
    for r in sq_post.itertuples():
        if str(getattr(r, "acquisition_method", "")) in ("AUCTION_BOUGHT", "RTM_ACQUIRED"):
            act_buys_count += 1
            if pd.notna(getattr(r, "contract_price_lakh", np.nan)):
                act_buys_spend += float(r.contract_price_lakh)
        pid = str(r.player_id) if pd.notna(r.player_id) else None
        k_try = f"pid:{pid}" if pid else f"inc:{str(r.iplt20_player_id or r.player_name).strip()}"
        if k_try in key_to_pos:
            pos_i = key_to_pos[k_try]
            if pos_i not in matched_pos:
                matched_pos.append(pos_i)
        else:
            unprojected_buys += 1

    ev = evaluate_squad_scenarios(matched_pos, ctx.players_df, scenarios, cfg, runs_per_win=ctx.runs_per_win)
    xi_r = optimize_playing_xi(
        ctx.players_df.iloc[matched_pos].reset_index(drop=True),
        cfg,
        scenarios=scenarios,
        squad_row_positions=matched_pos,
    ) if len(matched_pos) >= cfg.playing_xi_size else {"is_feasible": False, "xi_expected_rar": np.nan}

    realized = _evaluate_realized_matched_outcomes(matched_pos, ctx)
    # Full Cricsheet post-auction actual total RAR across all squad members in val_df
    post_pids = sq_post["player_id"].dropna().astype(str).unique().tolist()
    val_post = bundle["val_df"][(bundle["val_df"]["playing_season"] == yr) & bundle["val_df"]["player_id"].astype(str).isin(post_pids)]
    full_actual_rar_sum = float(val_post["actual_total_rar"].dropna().sum()) if not val_post.empty else np.nan
    full_actual_xi_sum = float(val_post["actual_xi_matches"].dropna().sum()) if not val_post.empty else 0.0

    return {
        "is_feasible": True,
        "actual_squad_size": int(len(sq_post)),
        "actual_new_buys_count": act_buys_count,
        "actual_projected_matched_count": len(matched_pos),
        "actual_unprojected_buys": unprojected_buys,
        "actual_spend_nominal_lakh": round(act_buys_spend, 2),
        "actual_overseas_count": int(sq_post["is_overseas"].astype(bool).sum()),
        "actual_wk_count": int(sq_post["auction_role"].astype(str).str.lower().str.contains("wicket").sum()),
        "expected_team_rar": float(ev["expected_team_rar"]),
        "cvar_20_rar": float(ev["cvar_20_rar"]),
        "expected_xi_rar": float(xi_r.get("xi_expected_rar", ev["expected_xi_rar"])),
        "rar_sd": float(ev["rar_sd"]),
        "rar_p10": float(ev["rar_p10"]),
        "roles_covered_count": int(ev["roles_covered_count"]),
        "role_balance_penalty": float(ev["role_balance_penalty"]),
        "rar_per_100l_spent": round(float(ev["expected_team_rar"]) / max(act_buys_spend / 100.0, 0.5), 2),
        "realized_matched_rar_sum": round(full_actual_rar_sum, 2) if pd.notna(full_actual_rar_sum) else realized["matched_realized_rar_sum"],
        "realized_xi_top11_rar": round(float(val_post.sort_values("actual_total_rar", ascending=False)["actual_total_rar"].head(11).sum()), 2) if not val_post.empty else np.nan,
        "realized_xi_matches_sum": round(full_actual_xi_sum, 1),
    }


def run_sensitivity_suite(
    configs: list[SeasonFranchiseRuleConfig],
    bundle: dict[str, Any],
    n_scenarios: int = 300,
    seed: int = 42,
) -> pd.DataFrame:
    """Test how squad composition and objective respond to systematic assumption & rule perturbations."""
    # Sample representative tight/deep mega and mini franchise-seasons cleanly
    target_pairs = {
        ("KKR", 2025), ("RCB", 2025), ("PBKS", 2025), ("CSK", 2025), ("MI", 2025),
        ("KKR", 2026), ("CSK", 2026), ("MI", 2026), ("LSG", 2026), ("SRH", 2024), ("KKR", 2023),
    }
    sub_cfgs = [c for c in configs if c.eligible_for_optimisation and (c.franchise_id, c.playing_season) in target_pairs]
    if not sub_cfgs:
        sub_cfgs = [c for c in configs if c.eligible_for_optimisation][:6]

    perturbations: list[tuple[str, str]] = [
        ("avail_downside_0.75x", "Scale availability probability 0.75x"),
        ("uncertainty_2x_sd_risk", "Double bat/bowl SD + risk-adjusted objective"),
        ("cost_inflation_p80", "Optimize budget under 80th-percentile price risk"),
        ("purse_haircut_25pct", "Cut usable opening auction purse by 25%"),
        ("overseas_xi_cap_3", "Tighten Playing XI overseas cap from 4 to 3"),
        ("min_squad_22", "Raise minimum squad size floor from 18 to 22"),
        ("bowling_workload_17.5ov", "Raise XI minimum bowling overs from 15.0 to 17.5"),
        ("replacement_bar_shift_minus5", "Shift expected RAR down -5.0 (tougher replacement bar)"),
    ]

    sens_rows: list[dict[str, Any]] = []
    for cfg in sub_cfgs:
        ctx = build_franchise_decision_context(cfg, bundle)
        scen_base = generate_crn_scenarios(ctx.players_df, n_scenarios=n_scenarios, seed=seed)
        base_spec = SquadStrategySpec(strategy_name="baseline_ev", risk_cvar_weight=0.05, balance_weight=0.50)
        base_res = optimize_auction_squad(ctx, scen_base, base_spec)
        if not base_res["is_feasible"] or base_res["squad_df"].empty:
            continue
        base_sq = base_res["squad_df"]
        base_buys = set(base_sq.loc[~base_sq["is_fixed_incumbent"].astype(bool), "player_key"].astype(str))
        base_ev_rar = float(base_res["evaluation"]["expected_team_rar"])
        base_cvar = float(base_res["evaluation"]["cvar_20_rar"])
        base_spend = float(base_res["validation"]["auction_spend_lakh"])

        for p_key, p_desc in perturbations:
            mod_df = ctx.players_df.copy()
            mod_cfg = cfg
            spec_use = SquadStrategySpec(strategy_name=p_key, risk_cvar_weight=0.05, balance_weight=0.50)

            if p_key == "avail_downside_0.75x":
                mod_df["prob_appear_mean"] = np.clip(mod_df["prob_appear_mean"] * 0.75, 0.02, 0.98)
            elif p_key == "uncertainty_2x_sd_risk":
                mod_df["cond_bat_rar_sd"] = mod_df["cond_bat_rar_sd"] * 2.0
                mod_df["cond_bowl_rar_sd"] = mod_df["cond_bowl_rar_sd"] * 2.0
                spec_use = SquadStrategySpec(strategy_name=p_key, risk_cvar_weight=0.72, balance_weight=0.80)
            elif p_key == "cost_inflation_p80":
                spec_use = SquadStrategySpec(strategy_name=p_key, risk_cvar_weight=0.05, balance_weight=0.50, cost_column="cost_p80_nominal_lakh")
            elif p_key == "purse_haircut_25pct":
                mod_cfg = SeasonFranchiseRuleConfig(**{**cfg.to_dict(), "opening_auction_purse_lakh": round(cfg.opening_auction_purse_lakh * 0.75, 2)})
            elif p_key == "overseas_xi_cap_3":
                mod_cfg = SeasonFranchiseRuleConfig(**{**cfg.to_dict(), "max_overseas_xi": 3})
            elif p_key == "min_squad_22":
                mod_cfg = SeasonFranchiseRuleConfig(**{**cfg.to_dict(), "min_squad_size": 22})
            elif p_key == "bowling_workload_17.5ov":
                mod_cfg = SeasonFranchiseRuleConfig(**{**cfg.to_dict(), "min_xi_bowling_overs": 17.5})
            elif p_key == "replacement_bar_shift_minus5":
                mod_df["cond_bat_rar_mean"] = mod_df["cond_bat_rar_mean"] - 3.0
                mod_df["cond_bowl_rar_mean"] = mod_df["cond_bowl_rar_mean"] - 2.0
                mod_df["cond_total_rar_mean"] = mod_df["cond_total_rar_mean"] - 5.0

            mod_ctx = FranchiseDecisionContext(
                rule_config=mod_cfg,
                cutoff_date=ctx.cutoff_date,
                players_df=mod_df,
                eval_outcomes_df=ctx.eval_outcomes_df,
                excluded_unresolved_identity_count=ctx.excluded_unresolved_identity_count,
                excluded_missing_projection_count=ctx.excluded_missing_projection_count,
                pool_mode=ctx.pool_mode,
                cpi_inflation_factor_2024=ctx.cpi_inflation_factor_2024,
                runs_per_win=ctx.runs_per_win,
            )
            mod_scen = generate_crn_scenarios(mod_df, n_scenarios=n_scenarios, seed=seed)
            m_res = optimize_auction_squad(mod_ctx, mod_scen, spec_use)
            feas = bool(m_res.get("is_feasible", False))
            if feas and not m_res["squad_df"].empty:
                m_buys = set(m_res["squad_df"].loc[~m_res["squad_df"]["is_fixed_incumbent"].astype(bool), "player_key"].astype(str))
                u = len(base_buys | m_buys)
                jacc = round(len(base_buys & m_buys) / u, 3) if u > 0 else 1.0
                # Evaluate perturbed squad on baseline CRN scenarios to measure true value trade-off under fixed environment
                eval_on_base = evaluate_squad_scenarios(
                    m_res["selected_positions"], ctx.players_df, scen_base, cfg, runs_per_win=ctx.runs_per_win
                )
                d_ev = round(float(eval_on_base["expected_team_rar"]) - base_ev_rar, 2)
                d_cvar = round(float(eval_on_base["cvar_20_rar"]) - base_cvar, 2)
                d_sp = round(float(m_res["validation"]["auction_spend_lakh"]) - base_spend, 2)
                dropped = base_buys - m_buys
                added = m_buys - base_buys
                drop_names = ", ".join(base_sq[base_sq["player_key"].isin(dropped)]["player_name"].head(3).astype(str).tolist())
                add_names = ", ".join(m_res["squad_df"][m_res["squad_df"]["player_key"].isin(added)]["player_name"].head(3).astype(str).tolist())
            else:
                jacc, d_ev, d_cvar, d_sp = np.nan, np.nan, np.nan, np.nan
                drop_names, add_names = "infeasible", str(m_res.get("solver_status", "infeasible"))

            sens_rows.append(
                {
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "auction_type": cfg.auction_type,
                    "perturbation_name": p_key,
                    "perturbation_description": p_desc,
                    "is_feasible": feas,
                    "solver_status": str(m_res.get("solver_status", "")),
                    "jaccard_buys_vs_baseline": jacc,
                    "ev_rar_delta_vs_baseline": d_ev,
                    "cvar_20_delta_vs_baseline": d_cvar,
                    "spend_delta_lakh": d_sp,
                    "sensitive_dropped_players": drop_names or "none",
                    "sensitive_added_players": add_names or "none",
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )

    return pd.DataFrame(sens_rows)


def run_engine_d(
    seasons: list[int] | None = None,
    db_path: Path | None = None,
    n_scenarios: int = 400,
    seed: int = 42,
    include_sensitivity: bool = True,
) -> dict[str, pd.DataFrame]:
    """Execute complete Engine D pipeline: Squad & XI Optimization, Alternatives, Backtest & Sensitivity."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    target_seasons = sorted(seasons or [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026])

    configs = load_season_franchise_rule_configs(seasons=target_seasons, db_path=target_db)
    elig_seasons = sorted({c.playing_season for c in configs if c.eligible_for_optimisation})
    bundle = preload_season_warehouse_bundle(elig_seasons or [2021, 2022, 2023, 2024, 2025, 2026], db_path=target_db)

    sq_run_rows: list[dict[str, Any]] = []
    opt_sq_rows: list[dict[str, Any]] = []
    opt_sq_player_rows: list[dict[str, Any]] = []
    xi_run_rows: list[dict[str, Any]] = []
    opt_xi_rows: list[dict[str, Any]] = []
    opt_xi_player_rows: list[dict[str, Any]] = []
    alt_comp_frames: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    # Record ineligible seasons/franchises honestly in squad_optimisation_runs (never silently skipped!)
    for cfg in configs:
        if cfg.eligible_for_optimisation:
            continue
        sq_run_rows.append(
            {
                "run_id": f"{cfg.playing_season}_{cfg.franchise_id}_ineligible",
                "franchise_id": cfg.franchise_id,
                "playing_season": cfg.playing_season,
                "auction_type": cfg.auction_type,
                "decision_cutoff": cfg.auction_date,
                "strategy_name": "ineligible_audit",
                "constraints_version": CONSTRAINTS_VERSION_ENGINE_D,
                "model_version": MODEL_VERSION_ENGINE_D,
                "seed": seed,
                "n_scenarios": n_scenarios,
                "pool_mode": "excluded_before_optimisation",
                "candidate_pool_size": 0,
                "excluded_unresolved_identity": 0,
                "excluded_missing_projection": 0,
                "purse_reconciliation_status": cfg.purse_reconciliation_status,
                "opening_auction_purse_lakh": cfg.opening_auction_purse_lakh,
                "solver_status": "skipped_ineligible",
                "is_feasible": False,
                "objective_rar": np.nan,
                "cvar_20_rar": np.nan,
                "runtime_ms": 0.0,
                "provenance_notes": cfg.ineligible_reason,
            }
        )

    for cfg in [c for c in configs if c.eligible_for_optimisation]:
        t0 = time.perf_counter()
        ctx = build_franchise_decision_context(cfg, bundle)
        scen = generate_crn_scenarios(ctx.players_df, n_scenarios=n_scenarios, seed=seed)
        alts = generate_squad_alternatives(ctx, scen, enforce_distinctness=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        alt_comp_frames.append(alts["comparison_df"])
        cand_n = int((~ctx.players_df["is_fixed_incumbent"].astype(bool)).sum())
        fixed_keys = set(ctx.players_df.loc[ctx.players_df["is_fixed_incumbent"].astype(bool), "player_key"].astype(str))

        for strat_name, res in alts["results_by_strategy"].items():
            run_id = f"{cfg.playing_season}_{cfg.franchise_id}_{strat_name}"
            ev = res["evaluation"]
            val = res["validation"]
            sq_df = res["squad_df"]
            xi_res = res["xi_result"]

            sq_run_rows.append(
                {
                    "run_id": run_id,
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "auction_type": cfg.auction_type,
                    "decision_cutoff": ctx.cutoff_date,
                    "strategy_name": strat_name,
                    "constraints_version": CONSTRAINTS_VERSION_ENGINE_D,
                    "model_version": MODEL_VERSION_ENGINE_D,
                    "seed": seed,
                    "n_scenarios": n_scenarios,
                    "pool_mode": ctx.pool_mode,
                    "candidate_pool_size": cand_n,
                    "excluded_unresolved_identity": ctx.excluded_unresolved_identity_count,
                    "excluded_missing_projection": ctx.excluded_missing_projection_count,
                    "purse_reconciliation_status": cfg.purse_reconciliation_status,
                    "opening_auction_purse_lakh": cfg.opening_auction_purse_lakh,
                    "solver_status": res["solver_status"],
                    "is_feasible": bool(res["is_feasible"]),
                    "objective_rar": ev["expected_team_rar"],
                    "cvar_20_rar": ev["cvar_20_rar"],
                    "runtime_ms": elapsed_ms,
                    "provenance_notes": f"incumbents={cfg.pre_auction_retained_count}, impact_player_active={cfg.impact_player_active}",
                }
            )

            opt_sq_rows.append(
                {
                    "run_id": run_id,
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "strategy_name": strat_name,
                    "is_feasible": bool(res["is_feasible"]),
                    "squad_size": val["squad_size"],
                    "incumbents_count": int(sq_df["is_fixed_incumbent"].astype(bool).sum()) if not sq_df.empty else 0,
                    "new_signings_count": int((~sq_df["is_fixed_incumbent"].astype(bool)).sum()) if not sq_df.empty else 0,
                    "overseas_count": val["overseas_count"],
                    "wicketkeeper_count": val["wicketkeeper_count"],
                    "viable_bowlers_count": ev["viable_bowlers_count"],
                    "roles_covered_count": ev["roles_covered_count"],
                    "expected_auction_spend_lakh": float(sq_df.loc[~sq_df["is_fixed_incumbent"].astype(bool), "decision_cost_nominal_lakh"].sum()) if not sq_df.empty else 0.0,
                    "remaining_purse_lakh": val["remaining_purse_lakh"],
                    "expected_team_rar": ev["expected_team_rar"],
                    "expected_xi_rar": ev["expected_xi_rar"],
                    "expected_depth_insurance_rar": ev["expected_depth_insurance_rar"],
                    "expected_bat_rar": ev["expected_bat_rar"],
                    "expected_bowl_rar": ev["expected_bowl_rar"],
                    "expected_team_war": ev["expected_team_war"],
                    "rar_sd": ev["rar_sd"],
                    "rar_p10": ev["rar_p10"],
                    "rar_p50": ev["rar_p50"],
                    "rar_p90": ev["rar_p90"],
                    "cvar_20_rar": ev["cvar_20_rar"],
                    "injury_downside_rar": ev["injury_downside_rar"],
                    "role_balance_penalty": ev["role_balance_penalty"],
                    "squad_weaknesses": "; ".join(ev["weaknesses"]) or "none",
                    "failure_reasons": "; ".join(val["failure_reasons"]) or "none",
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )

            if not sq_df.empty:
                xi_keys = set(xi_res.get("xi_df", pd.DataFrame()).get("player_key", pd.Series(dtype=str)).astype(str))
                for r in sq_df.itertuples():
                    opt_sq_player_rows.append(
                        {
                            "run_id": run_id,
                            "franchise_id": cfg.franchise_id,
                            "playing_season": cfg.playing_season,
                            "strategy_name": strat_name,
                            "player_key": str(r.player_key),
                            "player_id": r.player_id,
                            "player_name": str(r.player_name),
                            "is_fixed_incumbent": bool(r.is_fixed_incumbent),
                            "selected_for_primary_xi": str(r.player_key) in xi_keys,
                            "acquisition_source": str(r.acquisition_source),
                            "projection_status": str(r.projection_status),
                            "is_overseas": bool(r.is_overseas),
                            "is_wicketkeeper": bool(r.is_wicketkeeper),
                            "auction_role": str(r.auction_role),
                            "decision_cost_nominal_lakh": float(r.decision_cost_nominal_lakh),
                            "cost_p80_nominal_lakh": float(r.cost_p80_nominal_lakh),
                            "cost_source": str(r.cost_source),
                            "prob_appear_mean": round(float(r.prob_appear_mean), 4),
                            "cond_total_rar_mean": round(float(r.cond_total_rar_mean), 2),
                            "uncond_rar_mean": round(float(r.uncond_rar_mean), 2),
                            "ec_marginal_rar": round(float(r.ec_marginal_rar), 2) if pd.notna(r.ec_marginal_rar) else np.nan,
                            "model_version": MODEL_VERSION_ENGINE_D,
                        }
                    )

            # Separate XI run & XI player outputs
            xi_run_id = f"{run_id}_xi"
            xi_val = xi_res.get("validation", {})
            xi_run_rows.append(
                {
                    "xi_run_id": xi_run_id,
                    "squad_run_id": run_id,
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "strategy_name": strat_name,
                    "decision_cutoff": ctx.cutoff_date,
                    "constraints_version": CONSTRAINTS_VERSION_ENGINE_D,
                    "impact_player_active": cfg.impact_player_active,
                    "impact_player_status": str(xi_res.get("impact_player_status", "")),
                    "solver_status": str(xi_res.get("solver_status", "")),
                    "is_feasible": bool(xi_res.get("is_feasible", False)),
                    "xi_expected_rar": xi_res.get("xi_expected_rar", np.nan),
                    "xi_cvar_20_rar": xi_res.get("xi_cvar_20_rar", np.nan),
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )
            opt_xi_rows.append(
                {
                    "xi_run_id": xi_run_id,
                    "squad_run_id": run_id,
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "strategy_name": strat_name,
                    "is_feasible": bool(xi_res.get("is_feasible", False)),
                    "xi_size": int(xi_val.get("xi_size", 0)),
                    "xi_overseas_count": int(xi_val.get("xi_overseas_count", 0)),
                    "xi_wicketkeepers": int(xi_val.get("xi_wicketkeepers", 0)),
                    "xi_projected_overs_per_match": float(xi_val.get("xi_projected_overs_per_match", 0.0)),
                    "xi_viable_bowlers": int(xi_val.get("xi_viable_bowlers", 0)),
                    "xi_batting_units": float(xi_val.get("xi_batting_units", 0.0)),
                    "xi_expected_rar": xi_res.get("xi_expected_rar", np.nan),
                    "xi_rar_sd": xi_res.get("xi_rar_sd", np.nan),
                    "xi_rar_p10": xi_res.get("xi_rar_p10", np.nan),
                    "xi_rar_p90": xi_res.get("xi_rar_p90", np.nan),
                    "xi_cvar_20_rar": xi_res.get("xi_cvar_20_rar", np.nan),
                    "impact_sub_player_id": xi_res.get("impact_sub_player_id"),
                    "impact_sub_player_name": xi_res.get("impact_sub_player_name"),
                    "impact_sub_delta_rar": xi_res.get("impact_sub_delta_rar", np.nan),
                    "failure_reasons": "; ".join(xi_val.get("failure_reasons", [])) or "none",
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )
            xi_df_s = xi_res.get("xi_df", pd.DataFrame())
            if not xi_df_s.empty:
                for slot_i, r in enumerate(xi_df_s.itertuples(), start=1):
                    opt_xi_player_rows.append(
                        {
                            "xi_run_id": xi_run_id,
                            "franchise_id": cfg.franchise_id,
                            "playing_season": cfg.playing_season,
                            "strategy_name": strat_name,
                            "slot_order": slot_i,
                            "player_key": str(r.player_key),
                            "player_id": r.player_id,
                            "player_name": str(r.player_name),
                            "is_fixed_incumbent": bool(r.is_fixed_incumbent),
                            "is_overseas": bool(r.is_overseas),
                            "is_wicketkeeper": bool(r.is_wicketkeeper),
                            "auction_role": str(r.auction_role),
                            "prob_appear_mean": round(float(r.prob_appear_mean), 4),
                            "cond_overs_mean": round(float(r.cond_overs_mean), 1),
                            "xi_expected_contribution_rar": float(getattr(r, "xi_expected_contribution_rar", r.uncond_rar_mean)),
                            "model_version": MODEL_VERSION_ENGINE_D,
                        }
                    )

            # Validation row for each Engine D strategy (ex-ante + descriptive realized matched outcomes)
            real_d = _evaluate_realized_matched_outcomes(res.get("selected_positions", []), ctx)
            exp_sp = float(sq_df.loc[~sq_df["is_fixed_incumbent"].astype(bool), "decision_cost_nominal_lakh"].sum()) if not sq_df.empty else 0.0
            val_rows.append(
                {
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "auction_type": cfg.auction_type,
                    "method_name": f"engine_d_{strat_name}",
                    "method_category": "engine_d_optimiser",
                    "comparison_scope": "chronological_ex_ante_with_descriptive_realized",
                    "is_feasible": bool(res["is_feasible"]),
                    "squad_size": int(val["squad_size"]),
                    "new_signings_count": int((~sq_df["is_fixed_incumbent"].astype(bool)).sum()) if not sq_df.empty else 0,
                    "overseas_count": int(val["overseas_count"]),
                    "wicketkeeper_count": int(val["wicketkeeper_count"]),
                    "roles_covered_count": int(ev["roles_covered_count"]),
                    "role_balance_penalty": float(ev["role_balance_penalty"]),
                    "auction_spend_lakh": round(exp_sp, 2),
                    "expected_team_rar": float(ev["expected_team_rar"]),
                    "cvar_20_rar": float(ev["cvar_20_rar"]),
                    "expected_xi_rar": float(xi_res.get("xi_expected_rar", ev["expected_xi_rar"])),
                    "rar_sd": float(ev["rar_sd"]),
                    "rar_p10": float(ev["rar_p10"]),
                    "rar_per_100l_spent": round(float(ev["expected_team_rar"]) / max(exp_sp / 100.0, 0.5), 2),
                    **real_d,
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )

        # Baselines evaluated on EXACT same CRN ScenarioPack & feasibility validator
        actual_eval = _reconstruct_actual_post_auction_eval(ctx, bundle, scen)
        if actual_eval.get("actual_squad_size", 0) > 0:
            val_rows.append(
                {
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "auction_type": cfg.auction_type,
                    "method_name": "actual_historical",
                    "method_category": "historical_benchmark",
                    "comparison_scope": "observed_historical_benchmark",
                    "is_feasible": bool(actual_eval["is_feasible"]),
                    "squad_size": int(actual_eval["actual_squad_size"]),
                    "new_signings_count": int(actual_eval["actual_new_buys_count"]),
                    "overseas_count": int(actual_eval["actual_overseas_count"]),
                    "wicketkeeper_count": int(actual_eval["actual_wk_count"]),
                    "roles_covered_count": int(actual_eval["roles_covered_count"]),
                    "role_balance_penalty": float(actual_eval["role_balance_penalty"]),
                    "auction_spend_lakh": float(actual_eval["actual_spend_nominal_lakh"]),
                    "expected_team_rar": float(actual_eval["expected_team_rar"]),
                    "cvar_20_rar": float(actual_eval["cvar_20_rar"]),
                    "expected_xi_rar": float(actual_eval["expected_xi_rar"]),
                    "rar_sd": float(actual_eval["rar_sd"]),
                    "rar_p10": float(actual_eval["rar_p10"]),
                    "rar_per_100l_spent": float(actual_eval["rar_per_100l_spent"]),
                    "matched_observed_count": int(actual_eval["actual_projected_matched_count"]),
                    "unobserved_counterfactual_count": int(actual_eval["actual_unprojected_buys"]),
                    "matched_realized_rar_sum": actual_eval["realized_matched_rar_sum"],
                    "matched_realized_xi_top11_rar": actual_eval["realized_xi_top11_rar"],
                    "matched_realized_xi_matches_sum": actual_eval["realized_xi_matches_sum"],
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )

        for b_name, rank_col in [
            ("baseline_greedy_intrinsic", "uncond_rar_mean"),
            ("baseline_greedy_marginal_c", "ec_marginal_rar"),
            ("baseline_greedy_cost_eff", "value_per_lakh"),
        ]:
            b_pos = _greedy_baseline_indices(ctx, rank_col=rank_col, seed=seed)
            b_sq = ctx.players_df.iloc[b_pos].reset_index(drop=True)
            b_ev = evaluate_squad_scenarios(b_pos, ctx.players_df, scen, cfg, runs_per_win=ctx.runs_per_win)
            b_val = validate_squad_feasibility(b_sq, cfg, fixed_keys)
            b_xi = optimize_playing_xi(b_sq, cfg, scenarios=scen, squad_row_positions=b_pos)
            b_real = _evaluate_realized_matched_outcomes(b_pos, ctx)
            b_sp = float(b_val.get("auction_spend_lakh", 0.0) or 0.0)
            val_rows.append(
                {
                    "franchise_id": cfg.franchise_id,
                    "playing_season": cfg.playing_season,
                    "auction_type": cfg.auction_type,
                    "method_name": b_name,
                    "method_category": "heuristic_baseline",
                    "comparison_scope": "chronological_ex_ante_with_descriptive_realized",
                    "is_feasible": bool(b_val["is_feasible"] and b_xi["is_feasible"]),
                    "squad_size": int(b_val["squad_size"]),
                    "new_signings_count": int((~b_sq["is_fixed_incumbent"].astype(bool)).sum()),
                    "overseas_count": int(b_val["overseas_count"]),
                    "wicketkeeper_count": int(b_val["wicketkeeper_count"]),
                    "roles_covered_count": int(b_ev["roles_covered_count"]),
                    "role_balance_penalty": float(b_ev["role_balance_penalty"]),
                    "auction_spend_lakh": round(b_sp, 2),
                    "expected_team_rar": float(b_ev["expected_team_rar"]),
                    "cvar_20_rar": float(b_ev["cvar_20_rar"]),
                    "expected_xi_rar": float(b_xi.get("xi_expected_rar", b_ev["expected_xi_rar"])),
                    "rar_sd": float(b_ev["rar_sd"]),
                    "rar_p10": float(b_ev["rar_p10"]),
                    "rar_per_100l_spent": round(float(b_ev["expected_team_rar"]) / max(b_sp / 100.0, 0.5), 2),
                    **b_real,
                    "model_version": MODEL_VERSION_ENGINE_D,
                }
            )

        # Random Feasible baseline (average over 10 seed-deterministic random draws)
        rnd_metrics = []
        for r_k in range(10):
            r_pos = _greedy_baseline_indices(ctx, rank_col="uncond_rar_mean", seed=seed + r_k * 37, random_mode=True)
            r_sq = ctx.players_df.iloc[r_pos].reset_index(drop=True)
            r_ev = evaluate_squad_scenarios(r_pos, ctx.players_df, scen, cfg, runs_per_win=ctx.runs_per_win)
            r_val = validate_squad_feasibility(r_sq, cfg, fixed_keys)
            r_xi = optimize_playing_xi(r_sq, cfg, scenarios=scen, squad_row_positions=r_pos)
            r_sp = float(r_val.get("auction_spend_lakh", 0.0) or 0.0)
            rnd_metrics.append(
                {
                    "feas": int(r_val["is_feasible"] and r_xi["is_feasible"]),
                    "sq": int(r_val["squad_size"]),
                    "new_n": int((~r_sq["is_fixed_incumbent"].astype(bool)).sum()),
                    "ovs": int(r_val["overseas_count"]),
                    "wk": int(r_val["wicketkeeper_count"]),
                    "cov": int(r_ev["roles_covered_count"]),
                    "pen": float(r_ev["role_balance_penalty"]),
                    "sp": r_sp,
                    "ev": float(r_ev["expected_team_rar"]),
                    "cvar": float(r_ev["cvar_20_rar"]),
                    "xi": float(b_xi_val) if pd.notna(b_xi_val := r_xi.get("xi_expected_rar")) else float(r_ev["expected_xi_rar"]),
                    "sd": float(r_ev["rar_sd"]),
                    "p10": float(r_ev["rar_p10"]),
                }
            )
        rm_df = pd.DataFrame(rnd_metrics)
        mean_sp = float(rm_df["sp"].mean())
        mean_ev = float(rm_df["ev"].mean())
        val_rows.append(
            {
                "franchise_id": cfg.franchise_id,
                "playing_season": cfg.playing_season,
                "auction_type": cfg.auction_type,
                "method_name": "baseline_random_feasible",
                "method_category": "heuristic_baseline",
                "comparison_scope": "chronological_ex_ante_random_benchmark",
                "is_feasible": bool(rm_df["feas"].mean() >= 0.8),
                "squad_size": int(round(rm_df["sq"].mean())),
                "new_signings_count": int(round(rm_df["new_n"].mean())),
                "overseas_count": int(round(rm_df["ovs"].mean())),
                "wicketkeeper_count": int(round(rm_df["wk"].mean())),
                "roles_covered_count": int(round(rm_df["cov"].mean())),
                "role_balance_penalty": round(float(rm_df["pen"].mean()), 2),
                "auction_spend_lakh": round(mean_sp, 2),
                "expected_team_rar": round(mean_ev, 2),
                "cvar_20_rar": round(float(rm_df["cvar"].mean()), 2),
                "expected_xi_rar": round(float(rm_df["xi"].mean()), 2),
                "rar_sd": round(float(rm_df["sd"].mean()), 2),
                "rar_p10": round(float(rm_df["p10"].mean()), 2),
                "rar_per_100l_spent": round(mean_ev / max(mean_sp / 100.0, 0.5), 2),
                "matched_observed_count": 0,
                "unobserved_counterfactual_count": 0,
                "matched_realized_rar_sum": np.nan,
                "matched_realized_xi_top11_rar": np.nan,
                "matched_realized_xi_matches_sum": np.nan,
                "model_version": MODEL_VERSION_ENGINE_D,
            }
        )

    sens_df = (
        run_sensitivity_suite(configs, bundle, n_scenarios=min(300, n_scenarios), seed=seed)
        if include_sensitivity
        else pd.DataFrame()
    )

    return {
        "squad_optimisation_runs": pd.DataFrame(sq_run_rows),
        "optimised_squads": pd.DataFrame(opt_sq_rows),
        "optimised_squad_players": pd.DataFrame(opt_sq_player_rows),
        "xi_optimisation_runs": pd.DataFrame(xi_run_rows),
        "optimised_playing_xis": pd.DataFrame(opt_xi_rows),
        "optimised_xi_players": pd.DataFrame(opt_xi_player_rows),
        "squad_alternative_comparison": pd.concat(alt_comp_frames, ignore_index=True) if alt_comp_frames else pd.DataFrame(),
        "squad_optimisation_validation": pd.DataFrame(val_rows),
        "squad_optimisation_sensitivity": sens_df,
    }
