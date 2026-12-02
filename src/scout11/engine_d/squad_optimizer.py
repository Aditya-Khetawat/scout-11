"""Two-Tier MILP Auction Squad Constructor (Starter Core + Reserve Depth + Scenario CVaR) via HiGHS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from scout11.engine_d.constraints import validate_squad_feasibility
from scout11.engine_d.objective import SQUAD_BALANCE_TARGETS, evaluate_squad_scenarios
from scout11.engine_d.scenarios import FranchiseDecisionContext, ScenarioPack
from scout11.engine_d.xi_optimizer import optimize_playing_xi


@dataclass(frozen=True)
class SquadStrategySpec:
    """Parameterized risk, balance, budget, and squad-target specification for squad MILP."""

    strategy_name: str
    risk_cvar_weight: float = 0.0  # weight in [0, 1] on K-scenario 20%-CVaR vs mean team strength
    balance_weight: float = 1.0  # multiplier on functional role deficit slack penalties
    cost_penalty_per_100l: float = 0.0  # penalty in RAR per 100L spent (pushes cost-efficiency)
    purse_fraction_limit: float = 1.0  # maximum fraction of opening_auction_purse_lakh usable
    cost_column: str = "decision_cost_nominal_lakh"
    min_squad_target: int | None = None
    max_squad_target: int | None = None
    min_wk_squad: int | None = None
    min_viable_bowlers_squad: int = 6
    reserve_depth_multiplier: float = 0.14


def optimize_auction_squad(
    ctx: FranchiseDecisionContext,
    scenarios: ScenarioPack,
    strategy: SquadStrategySpec,
    diversity_avoid_keys: set[str] | None = None,
    min_new_signings_different: int = 0,
) -> dict[str, Any]:
    """Solve the pre-auction squad selection MILP for a franchise and re-evaluate under full scenarios + XI."""
    rule_cfg = ctx.rule_config
    df = ctx.players_df.reset_index(drop=True).copy()
    N = len(df)
    if N == 0:
        return {
            "is_feasible": False,
            "solver_status": "empty_player_pool",
            "squad_df": pd.DataFrame(),
            "xi_result": {},
            "evaluation": evaluate_squad_scenarios([], df, scenarios, rule_cfg, ctx.runs_per_win),
            "validation": validate_squad_feasibility(pd.DataFrame(), rule_cfg, set()),
        }

    is_inc = df["is_fixed_incumbent"].astype(bool).to_numpy(dtype=bool)
    is_ovs = df["is_overseas"].astype(bool).to_numpy(dtype=float)
    is_wk = df["is_wicketkeeper"].astype(bool).to_numpy(dtype=float)
    fixed_keys = set(df.loc[is_inc, "player_key"].astype(str))

    cost_col = strategy.cost_column if strategy.cost_column in df.columns else "decision_cost_nominal_lakh"
    costs = np.where(
        is_inc,
        0.0,
        pd.to_numeric(df[cost_col], errors="coerce").fillna(rule_cfg.min_base_price_lakh).to_numpy(dtype=float),
    )

    overs_vec = pd.to_numeric(df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    match_ovs = np.minimum(4.0, overs_vec / 14.0)
    viab_bowl = (overs_vec >= 10.0).astype(float)
    bat_units = (
        pd.to_numeric(df["role_w_opener"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(df["role_w_top_order"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(df["role_w_middle_order"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(df["role_w_finisher"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    p_app_floor = np.maximum(
        pd.to_numeric(df["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float),
        0.25,
    )

    # Compute scenario expectations & marginal variance penalty directly from S CRN draws.
    # Penalizing individual (avail * RAR) standard deviation avoids picking volatile boom/bust players
    # without collapsing star valuations due to uncorrelated individual bottom-25% injury draws.
    eff_full = scenarios.avail_draws * scenarios.cond_total_draws  # (N, S)
    mean_eff = np.mean(eff_full, axis=1)
    sd_eff = np.std(eff_full, axis=1)

    res_mult = float(strategy.reserve_depth_multiplier)
    res_mean_eff = np.where(mean_eff >= 0, res_mult * mean_eff, 0.35 * mean_eff)

    # Decision vector layout:
    # [ x_0..x_{N-1} (N), y_0..y_{N-1} (N), deficit_slacks (R) ]
    role_keys = list(SQUAD_BALANCE_TARGETS.keys())
    R = len(role_keys)
    off_x = 0
    off_y = N
    off_d = 2 * N
    total_vars = 2 * N + R

    c = np.zeros(total_vars, dtype=float)
    integrality = np.zeros(total_vars, dtype=int)
    integrality[: 2 * N] = 1

    lb_v = np.zeros(total_vars, dtype=float)
    ub_v = np.ones(total_vars, dtype=float)
    # Pin incumbents x_i = 1
    inc_idx = np.where(is_inc)[0]
    lb_v[off_x + inc_idx] = 1.0
    ub_v[off_x + inc_idx] = 1.0
    # Deficit slacks d_r >= 0
    lb_v[off_d : off_d + R] = 0.0
    ub_v[off_d : off_d + R] = 10.0

    # Objective coefficients (minimize c -> negate maximization terms):
    w_r = float(np.clip(strategy.risk_cvar_weight, 0.0, 1.5))
    xi_val_vec = mean_eff - 0.30 * w_r * sd_eff
    res_val_vec = np.where(res_mean_eff >= 0, res_mean_eff - 0.25 * w_r * res_mult * sd_eff, res_mean_eff)
    c[off_x : off_x + N] = -res_val_vec + (float(strategy.cost_penalty_per_100l) / 100.0) * costs
    c[off_y : off_y + N] = -(xi_val_vec - res_val_vec)

    for r_idx, r_nm in enumerate(role_keys):
        _, tgt_u, pen_wt = SQUAD_BALANCE_TARGETS[r_nm]
        c[off_d + r_idx] = float(strategy.balance_weight) * (pen_wt / max(tgt_u, 1e-6))

    # Assemble linear constraints cleanly
    A_list: list[np.ndarray] = []
    lb_list: list[float] = []
    ub_list: list[float] = []

    def _add_row(row_vec: np.ndarray, lo: float, hi: float) -> None:
        A_list.append(row_vec)
        lb_list.append(float(lo))
        ub_list.append(float(hi))

    # 1. y_i - x_i <= 0 for every player i (starter must be in squad)
    for i in range(N):
        rv = np.zeros(total_vars, dtype=float)
        rv[off_y + i] = 1.0
        rv[off_x + i] = -1.0
        _add_row(rv, -1.0, 0.0)

    # 2. Effective budget cap <= purse_limit (never double-counting retained salaries!)
    effective_budget = float(rule_cfg.opening_auction_purse_lakh) * float(strategy.purse_fraction_limit)
    # Guard edge cases where tight purse_fraction_limit could drop below minimum slot fill costs
    min_needed_add = max(0, (strategy.min_squad_target or rule_cfg.min_squad_size) - int(np.sum(is_inc)))
    if min_needed_add > 0:
        min_pool_costs = np.sort(costs[~is_inc])[:min_needed_add]
        min_fill_floor = float(np.sum(min_pool_costs)) if len(min_pool_costs) == min_needed_add else 0.0
        effective_budget = max(effective_budget, min(float(rule_cfg.opening_auction_purse_lakh), min_fill_floor + 5.0))
    rv_b = np.zeros(total_vars, dtype=float)
    rv_b[off_x : off_x + N] = costs
    _add_row(rv_b, 0.0, effective_budget + 1e-4)

    # 3. Squad size min & max bounds
    min_sq = max(int(np.sum(is_inc)), int(strategy.min_squad_target or rule_cfg.min_squad_size))
    max_sq = min(N, int(strategy.max_squad_target or rule_cfg.max_squad_size))
    if max_sq < min_sq:
        max_sq = min_sq
    rv_sq = np.zeros(total_vars, dtype=float)
    rv_sq[off_x : off_x + N] = 1.0
    _add_row(rv_sq, float(min_sq), float(max_sq))

    # 4. Overseas limits: squad <= max_overseas_squad AND XI <= max_overseas_xi
    rv_os = np.zeros(total_vars, dtype=float)
    rv_os[off_x : off_x + N] = is_ovs
    _add_row(rv_os, 0.0, float(rule_cfg.max_overseas_squad))

    rv_oxi = np.zeros(total_vars, dtype=float)
    rv_oxi[off_y : off_y + N] = is_ovs
    _add_row(rv_oxi, 0.0, float(rule_cfg.max_overseas_xi))

    # 5. Playing XI exact count = 11 & core structural requirements
    rv_xi = np.zeros(total_vars, dtype=float)
    rv_xi[off_y : off_y + N] = 1.0
    _add_row(rv_xi, float(rule_cfg.playing_xi_size), float(rule_cfg.playing_xi_size))

    min_wk_sq = int(strategy.min_wk_squad or rule_cfg.min_wicketkeepers_squad)
    rv_wk_sq = np.zeros(total_vars, dtype=float)
    rv_wk_sq[off_x : off_x + N] = is_wk
    _add_row(rv_wk_sq, float(min_wk_sq), float(N))

    rv_wk_xi = np.zeros(total_vars, dtype=float)
    rv_wk_xi[off_y : off_y + N] = is_wk
    _add_row(rv_wk_xi, float(rule_cfg.min_wicketkeepers_xi), float(N))

    rv_ov_xi = np.zeros(total_vars, dtype=float)
    rv_ov_xi[off_y : off_y + N] = match_ovs
    _add_row(rv_ov_xi, float(rule_cfg.min_xi_bowling_overs), float(4 * N))

    rv_vb_xi = np.zeros(total_vars, dtype=float)
    rv_vb_xi[off_y : off_y + N] = viab_bowl
    _add_row(rv_vb_xi, float(rule_cfg.min_xi_viable_bowlers), float(N))

    rv_vb_sq = np.zeros(total_vars, dtype=float)
    rv_vb_sq[off_x : off_x + N] = viab_bowl
    _add_row(rv_vb_sq, float(strategy.min_viable_bowlers_squad), float(N))

    rv_bat_xi = np.zeros(total_vars, dtype=float)
    rv_bat_xi[off_y : off_y + N] = bat_units
    _add_row(rv_bat_xi, float(rule_cfg.min_xi_batters_or_ar), float(N))

    # 6. Soft functional depth targets with deficit slack variables d_r
    # sum_i (role_w_{r,i} * p_app_floor_i) * x_i + d_r >= target_u
    for r_idx, r_nm in enumerate(role_keys):
        col_nm, tgt_u, _ = SQUAD_BALANCE_TARGETS[r_nm]
        if col_nm == "is_wicketkeeper":
            vec = is_wk
        else:
            vec = pd.to_numeric(df[col_nm], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        rv_r = np.zeros(total_vars, dtype=float)
        rv_r[off_x : off_x + N] = vec * p_app_floor
        rv_r[off_d + r_idx] = 1.0
        _add_row(rv_r, float(tgt_u), float(N) + 10.0)

    # 7. Optional diversity constraint against prior alternative's non-incumbent buys
    if diversity_avoid_keys and min_new_signings_different > 0:
        cand_mask_avoid = (~is_inc) & df["player_key"].astype(str).isin(diversity_avoid_keys).to_numpy(dtype=bool)
        if np.sum(cand_mask_avoid) >= min_new_signings_different:
            rv_div = np.zeros(total_vars, dtype=float)
            rv_div[off_x : off_x + N] = cand_mask_avoid.astype(float)
            max_allowed = max(0, int(np.sum(cand_mask_avoid)) - int(min_new_signings_different))
            _add_row(rv_div, 0.0, float(max_allowed))

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb_v, ub_v),
        constraints=LinearConstraint(np.vstack(A_list), np.array(lb_list), np.array(ub_list)),
        options={"mip_rel_gap": 0.008, "time_limit": 5.0},
    )

    if (not res.success or res.x is None) and strategy.min_wk_squad and strategy.min_wk_squad > rule_cfg.min_wicketkeepers_squad:
        # Retry strictly once if extra-WK soft preference was too tight for purse, preserving hard rule min_wicketkeepers_squad
        relaxed = SquadStrategySpec(**{**strategy.__dict__, "min_wk_squad": rule_cfg.min_wicketkeepers_squad})
        return optimize_auction_squad(
            ctx,
            scenarios,
            relaxed,
            diversity_avoid_keys=diversity_avoid_keys,
            min_new_signings_different=min_new_signings_different,
        )

    if (not res.success or res.x is None) and diversity_avoid_keys and min_new_signings_different > 1:
        return optimize_auction_squad(
            ctx,
            scenarios,
            strategy,
            diversity_avoid_keys=diversity_avoid_keys,
            min_new_signings_different=max(1, min_new_signings_different - 1),
        )

    if not res.success or res.x is None:
        return {
            "is_feasible": False,
            "solver_status": f"infeasible:{res.message}",
            "squad_df": pd.DataFrame(),
            "xi_result": {},
            "evaluation": evaluate_squad_scenarios([], df, scenarios, rule_cfg, ctx.runs_per_win),
            "validation": validate_squad_feasibility(pd.DataFrame(), rule_cfg, fixed_keys, cost_col=cost_col),
        }

    x_sol = np.round(res.x[off_x : off_x + N]).astype(int) == 1
    sel_pos = np.where(x_sol)[0]
    sq_df = df.iloc[sel_pos].copy().reset_index(drop=True)
    sq_df["strategy_name"] = strategy.strategy_name
    sq_df["milp_core_xi_slot"] = np.round(res.x[off_y : off_y + N]).astype(int)[sel_pos] == 1

    # Full S=400 CRN Scenario Re-evaluation & Strict Validation
    eval_res = evaluate_squad_scenarios(sel_pos, df, scenarios, rule_cfg, runs_per_win=ctx.runs_per_win)
    val_res = validate_squad_feasibility(sq_df, rule_cfg, fixed_keys, cost_col=cost_col)

    # Separate Problem B: Optimize Playing XI on the completed squad
    xi_risk_lam = 0.35 if strategy.risk_cvar_weight >= 0.40 else 0.0
    xi_res = optimize_playing_xi(
        squad_df=sq_df,
        rule_cfg=rule_cfg,
        scenarios=scenarios,
        squad_row_positions=sel_pos,
        objective_mode="risk_adjusted" if xi_risk_lam > 0 else "expected",
        risk_lambda=xi_risk_lam,
    )

    return {
        "is_feasible": bool(val_res["is_feasible"] and xi_res["is_feasible"]),
        "solver_status": "optimal" if (val_res["is_feasible"] and xi_res["is_feasible"]) else f"constraint_warning:{','.join(val_res['failure_reasons'] + xi_res['validation']['failure_reasons'])}",
        "squad_df": sq_df,
        "selected_positions": sel_pos,
        "xi_result": xi_res,
        "evaluation": eval_res,
        "validation": val_res,
        "milp_objective_value": round(float(-res.fun), 3),
    }
