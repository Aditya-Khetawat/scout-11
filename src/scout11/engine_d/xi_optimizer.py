"""Playing XI (+ optional seasonal Impact Player) MILP optimiser using scipy.optimize.milp."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from scout11.engine_d.constraints import SeasonFranchiseRuleConfig, validate_xi_feasibility
from scout11.engine_d.scenarios import ScenarioPack


def optimize_playing_xi(
    squad_df: pd.DataFrame,
    rule_cfg: SeasonFranchiseRuleConfig,
    scenarios: ScenarioPack | None = None,
    squad_row_positions: np.ndarray | list[int] | None = None,
    objective_mode: str = "expected",
    risk_lambda: float = 0.0,
    evaluate_impact_sub: bool = True,
) -> dict[str, Any]:
    """Select an optimal feasible 11-player Playing XI from a completed squad under season rules."""
    if squad_df.empty or len(squad_df) < rule_cfg.playing_xi_size:
        return {
            "is_feasible": False,
            "solver_status": f"insufficient_squad_size:{len(squad_df)}<{rule_cfg.playing_xi_size}",
            "xi_df": pd.DataFrame(),
            "bench_df": squad_df.copy(),
            "xi_expected_rar": np.nan,
            "xi_rar_sd": np.nan,
            "xi_rar_p10": np.nan,
            "xi_rar_p90": np.nan,
            "xi_cvar_20_rar": np.nan,
            "impact_player_status": "not_evaluated_infeasible_xi",
            "impact_sub_player_id": None,
            "impact_sub_player_name": None,
            "impact_sub_delta_rar": np.nan,
            "validation": validate_xi_feasibility(pd.DataFrame(), rule_cfg),
        }

    sq = squad_df.reset_index(drop=True).copy()
    K = len(sq)

    # Align player-level scenario expectations (falling back cleanly to point estimates if no ScenarioPack)
    if scenarios is not None and squad_row_positions is not None:
        pos = np.asarray(squad_row_positions, dtype=int)
        eff_mat = scenarios.avail_draws[pos, :] * scenarios.cond_total_draws[pos, :]
        exp_vec = np.mean(eff_mat, axis=1)
        sd_vec = np.std(eff_mat, axis=1)
    else:
        p_app = np.clip(pd.to_numeric(sq["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float), 0.01, 0.98)
        cond_mu = pd.to_numeric(sq["cond_total_rar_mean"], errors="coerce").fillna(-2.0).to_numpy(dtype=float)
        cond_sd = np.maximum(3.0, pd.to_numeric(sq["cond_total_rar_sd"], errors="coerce").fillna(6.0).to_numpy(dtype=float))
        exp_vec = p_app * cond_mu
        sd_vec = p_app * cond_sd
        eff_mat = None

    obj_scores = exp_vec - float(risk_lambda) * sd_vec
    c = -obj_scores  # scipy.optimize.milp minimizes c @ y

    is_ovs = sq["is_overseas"].astype(bool).to_numpy(dtype=float)
    is_wk = sq["is_wicketkeeper"].astype(bool).to_numpy(dtype=float)
    overs_vec = pd.to_numeric(sq["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    match_ovs = np.minimum(4.0, overs_vec / 14.0)
    viab_bowl = (overs_vec >= 10.0).astype(float)
    bat_units = (
        pd.to_numeric(sq["role_w_opener"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(sq["role_w_top_order"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(sq["role_w_middle_order"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        + pd.to_numeric(sq["role_w_finisher"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )

    A_rows = [
        np.ones(K, dtype=float),
        is_ovs,
        is_wk,
        match_ovs,
        viab_bowl,
        bat_units,
    ]
    lb = np.array(
        [
            float(rule_cfg.playing_xi_size),
            0.0,
            float(rule_cfg.min_wicketkeepers_xi),
            float(rule_cfg.min_xi_bowling_overs),
            float(rule_cfg.min_xi_viable_bowlers),
            float(rule_cfg.min_xi_batters_or_ar),
        ],
        dtype=float,
    )
    ub = np.array(
        [
            float(rule_cfg.playing_xi_size),
            float(rule_cfg.max_overseas_xi),
            float(K),
            float(4 * K),
            float(K),
            float(K),
        ],
        dtype=float,
    )

    res = milp(
        c=c,
        integrality=np.ones(K, dtype=int),
        bounds=Bounds(np.zeros(K), np.ones(K)),
        constraints=LinearConstraint(np.vstack(A_rows), lb, ub),
    )

    if not res.success or res.x is None:
        return {
            "is_feasible": False,
            "solver_status": f"infeasible_xi_milp:{res.message}",
            "xi_df": pd.DataFrame(),
            "bench_df": sq,
            "xi_expected_rar": np.nan,
            "xi_rar_sd": np.nan,
            "xi_rar_p10": np.nan,
            "xi_rar_p90": np.nan,
            "xi_cvar_20_rar": np.nan,
            "impact_player_status": "not_evaluated_infeasible_xi",
            "impact_sub_player_id": None,
            "impact_sub_player_name": None,
            "impact_sub_delta_rar": np.nan,
            "validation": validate_xi_feasibility(pd.DataFrame(), rule_cfg),
        }

    sel_mask = np.round(res.x).astype(int) == 1
    xi_df = sq[sel_mask].copy().reset_index(drop=True)
    bench_df = sq[~sel_mask].copy().reset_index(drop=True)

    # Assign scenario statistics for the chosen static XI
    xi_local = np.where(sel_mask)[0]
    if eff_mat is not None:
        xi_scen = np.sum(eff_mat[xi_local, :], axis=0)
        xi_exp = float(np.mean(xi_scen))
        xi_sd = float(np.std(xi_scen))
        xi_p10 = float(np.quantile(xi_scen, 0.10))
        xi_p90 = float(np.quantile(xi_scen, 0.90))
        n_t = max(1, int(np.ceil(0.20 * len(xi_scen))))
        xi_cvar = float(np.mean(np.sort(xi_scen)[:n_t]))
    else:
        xi_exp = float(np.sum(exp_vec[xi_local]))
        xi_sd = float(np.sqrt(np.sum(sd_vec[xi_local] ** 2)))
        xi_p10 = xi_exp - 1.2816 * xi_sd
        xi_p90 = xi_exp + 1.2816 * xi_sd
        xi_cvar = xi_exp - 1.40 * xi_sd

    # Optional Impact Player 12th participant strictly ONLY for 2023-2026 seasons where active
    ip_row: pd.Series | None = None
    ip_status = "unsupported_not_in_season_rules"
    ip_pid: str | None = None
    ip_name: str | None = None
    ip_delta = 0.0

    if rule_cfg.impact_player_active and evaluate_impact_sub and not bench_df.empty:
        xi_ovs_used = int(xi_df["is_overseas"].astype(bool).sum())
        bench_pos = np.where(~sel_mask)[0]
        best_ip_idx = -1
        best_ip_gain = -np.inf
        for b_local, b_orig in enumerate(bench_pos):
            cand_ovs = int(bool(sq.iloc[b_orig]["is_overseas"]))
            if xi_ovs_used + cand_ovs > rule_cfg.max_overseas_xi:
                continue
            # Impact sub realizes tactical specialization boost (~55% of marginal season RAR contribution without adding a 12th wicket!)
            gain = 0.55 * max(0.0, float(exp_vec[b_orig]))
            if gain > best_ip_gain:
                best_ip_gain = gain
                best_ip_idx = b_local
        if best_ip_idx >= 0 and best_ip_gain > 0:
            ip_row = bench_df.iloc[best_ip_idx]
            ip_status = "supported_12th_impact_sub_evaluated"
            ip_pid = str(ip_row["player_id"]) if pd.notna(ip_row["player_id"]) else None
            ip_name = str(ip_row["player_name"])
            ip_delta = round(best_ip_gain, 2)
        else:
            ip_status = "supported_no_eligible_positive_bench_sub"

    val = validate_xi_feasibility(xi_df, rule_cfg, impact_sub_row=ip_row)

    # Annotate bench exclusion explanations cleanly
    if not bench_df.empty:
        xi_ovs_used = int(xi_df["is_overseas"].astype(bool).sum())
        xi_min_score = float(np.min(obj_scores[xi_local]))
        bench_pos = np.where(~sel_mask)[0]
        reasons = []
        for b_orig in bench_pos:
            if bool(sq.iloc[b_orig]["is_overseas"]) and xi_ovs_used >= rule_cfg.max_overseas_xi and obj_scores[b_orig] > xi_min_score:
                reasons.append("blocked_by_4_overseas_xi_cap")
            elif float(obj_scores[b_orig]) <= 0:
                reasons.append("negative_or_sub_replacement_projection")
            else:
                reasons.append("outscored_by_selected_xi_starters")
        bench_df["exclusion_reason"] = reasons

    xi_df["xi_expected_contribution_rar"] = np.round(exp_vec[xi_local], 2)
    xi_df["xi_selection_score"] = np.round(obj_scores[xi_local], 2)

    return {
        "is_feasible": bool(val["is_feasible"]),
        "solver_status": "optimal" if val["is_feasible"] else f"validation_failed:{','.join(val['failure_reasons'])}",
        "xi_df": xi_df,
        "bench_df": bench_df,
        "xi_expected_rar": round(xi_exp, 2),
        "xi_rar_sd": round(xi_sd, 2),
        "xi_rar_p10": round(xi_p10, 2),
        "xi_rar_p90": round(xi_p90, 2),
        "xi_cvar_20_rar": round(xi_cvar, 2),
        "impact_player_status": ip_status,
        "impact_sub_player_id": ip_pid,
        "impact_sub_player_name": ip_name,
        "impact_sub_delta_rar": ip_delta,
        "validation": val,
    }
