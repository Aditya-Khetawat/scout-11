"""Team-level scenario-based objective and structural balance evaluator for Engine D.

Avoids naive additive summation of player marginal values by evaluating explicit active Playing XIs
across S Common-Random-Numbers scenarios, granting only diminishing-returns backup cover to reserves
(12th+ squad members) and penalizing uncovered functional squad roles.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_d.constraints import SeasonFranchiseRuleConfig
from scout11.engine_d.scenarios import ScenarioPack

# Minimum effective availability-weighted squad depth targets (calibrated from Engine C functional roles)
SQUAD_BALANCE_TARGETS: dict[str, tuple[str, float, float]] = {
    "wicketkeeper": ("is_wicketkeeper", 1.25, 14.0),
    "opener": ("role_w_opener", 1.60, 12.0),
    "top_order": ("role_w_top_order", 1.35, 9.0),
    "middle_order": ("role_w_middle_order", 1.70, 10.0),
    "finisher": ("role_w_finisher", 1.45, 11.0),
    "powerplay_bowling": ("role_w_pp", 1.15, 11.0),
    "middle_overs_bowling": ("role_w_mid", 1.50, 10.0),
    "death_bowling": ("role_w_death", 0.90, 13.0),
}


def compute_squad_role_coverage(squad_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize squad functional role units, bowling capacity, and structural balance penalty."""
    if squad_df.empty:
        return {
            "role_units": {k: 0.0 for k in SQUAD_BALANCE_TARGETS},
            "roles_covered_count": 0,
            "role_balance_penalty": 90.0,
            "viable_bowlers_count": 0,
            "total_bowling_overs_capacity": 0.0,
            "weaknesses": list(SQUAD_BALANCE_TARGETS.keys()),
        }

    p_app = np.maximum(pd.to_numeric(squad_df["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float), 0.25)
    role_units: dict[str, float] = {}
    penalty = 0.0
    covered = 0
    weaknesses: list[str] = []

    for r_name, (col, target_u, pen_wt) in SQUAD_BALANCE_TARGETS.items():
        if col == "is_wicketkeeper":
            vec = squad_df[col].astype(bool).to_numpy(dtype=float)
        else:
            vec = pd.to_numeric(squad_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        units = float(np.sum(vec * p_app))
        role_units[r_name] = round(units, 3)
        if units >= target_u * 0.85:
            covered += 1
        if units < target_u:
            short_frac = (target_u - units) / max(target_u, 1e-6)
            penalty += pen_wt * short_frac
            if short_frac >= 0.30:
                weaknesses.append(f"{r_name}({units:.2f}<{target_u:.2f})")

    ovs_vec = pd.to_numeric(squad_df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    viab_bowlers = int(np.sum(ovs_vec >= 10.0))
    if viab_bowlers < 6:
        penalty += 6.0 * (6 - viab_bowlers)
        weaknesses.append(f"bowling_depth({viab_bowlers}<6)")

    return {
        "role_units": role_units,
        "roles_covered_count": covered,
        "role_balance_penalty": round(float(penalty), 2),
        "viable_bowlers_count": viab_bowlers,
        "total_bowling_overs_capacity": round(float(np.sum(np.minimum(4.0, ovs_vec / 14.0))), 2),
        "weaknesses": weaknesses,
    }


def _select_scenario_xi_indices(
    scores_1d: np.ndarray,
    is_ovs: np.ndarray,
    is_wk: np.ndarray,
    is_bowl: np.ndarray,
    max_ovs_xi: int = 4,
    xi_size: int = 11,
) -> list[int]:
    """Fast constraint-preserving per-scenario XI allocator (local index space 0..K-1)."""
    K = len(scores_1d)
    if K <= xi_size:
        # Respect overseas constraint if possible
        chosen: list[int] = []
        ovs = 0
        for idx in np.argsort(-scores_1d):
            if len(chosen) >= xi_size:
                break
            if is_ovs[idx] and ovs >= max_ovs_xi:
                continue
            chosen.append(int(idx))
            if is_ovs[idx]:
                ovs += 1
        return chosen

    selected: list[int] = []
    sel_set: set[int] = set()
    ovs_cnt = 0

    def _can_pick(idx: int) -> bool:
        if idx in sel_set:
            return False
        if is_ovs[idx] and ovs_cnt >= max_ovs_xi:
            return False
        return True

    # 1. Guarantee >= 1 WK if any WK exists on squad
    wk_order = [int(i) for i in np.argsort(-scores_1d) if is_wk[i]]
    for idx in wk_order:
        if _can_pick(idx):
            selected.append(idx)
            sel_set.add(idx)
            if is_ovs[idx]:
                ovs_cnt += 1
            break

    # 2. Guarantee up to 5 viable bowlers (or all available) respecting max_ovs_xi
    bowl_order = [int(i) for i in np.argsort(-scores_1d) if is_bowl[i]]
    bowl_need = 5
    for idx in bowl_order:
        if len(selected) >= xi_size or bowl_need <= 0:
            break
        if _can_pick(idx):
            selected.append(idx)
            sel_set.add(idx)
            if is_ovs[idx]:
                ovs_cnt += 1
            bowl_need -= 1

    # 3. Fill remaining XI slots greedily by scenario RAR subject to max_ovs_xi
    for idx in np.argsort(-scores_1d):
        if len(selected) >= xi_size:
            break
        i = int(idx)
        if _can_pick(i):
            selected.append(i)
            sel_set.add(i)
            if is_ovs[i]:
                ovs_cnt += 1

    # 4. Fallback only if overseas cap left < xi_size domestic players
    if len(selected) < xi_size:
        for idx in np.argsort(-scores_1d):
            i = int(idx)
            if i not in sel_set:
                selected.append(i)
                sel_set.add(i)
            if len(selected) >= xi_size:
                break

    return selected


def evaluate_squad_scenarios(
    selected_positions: np.ndarray | list[int],
    players_df: pd.DataFrame,
    scenarios: ScenarioPack,
    rule_cfg: SeasonFranchiseRuleConfig,
    runs_per_win: float = 83.0,
) -> dict[str, Any]:
    """Evaluate expected team contribution, downside CVaR, and role coverage across S CRN scenarios."""
    pos = np.asarray(selected_positions, dtype=int)
    sq_df = players_df.iloc[pos]
    cov_info = compute_squad_role_coverage(sq_df)

    K = len(pos)
    S = scenarios.n_scenarios
    if K == 0 or S == 0:
        return {
            "expected_team_rar": 0.0,
            "expected_xi_rar": 0.0,
            "expected_depth_insurance_rar": 0.0,
            "expected_bat_rar": 0.0,
            "expected_bowl_rar": 0.0,
            "expected_team_war": 0.0,
            "rar_sd": 0.0,
            "rar_p10": 0.0,
            "rar_p50": 0.0,
            "rar_p90": 0.0,
            "cvar_20_rar": 0.0,
            "injury_downside_rar": 0.0,
            "mean_xi_availability": 0.0,
            **cov_info,
        }

    av = scenarios.avail_draws[pos, :]  # (K, S)
    bat = scenarios.cond_bat_draws[pos, :]
    bowl = scenarios.cond_bowl_draws[pos, :]
    tot = scenarios.cond_total_draws[pos, :]

    is_ovs = sq_df["is_overseas"].astype(bool).to_numpy(dtype=bool)
    is_wk = sq_df["is_wicketkeeper"].astype(bool).to_numpy(dtype=bool)
    ovs_mu = pd.to_numeric(sq_df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    is_bowl = ovs_mu >= 10.0

    # Expected realized contribution per scenario
    eff_tot = av * tot  # (K, S)
    eff_bat = av * bat
    eff_bowl = av * bowl

    xi_vals = np.zeros(S, dtype=float)
    bat_vals = np.zeros(S, dtype=float)
    bowl_vals = np.zeros(S, dtype=float)
    ins_vals = np.zeros(S, dtype=float)
    xi_avail_means = np.zeros(S, dtype=float)
    total_avail_sq = np.mean(av, axis=0)

    all_local = set(range(K))
    for s in range(S):
        sc_vec = eff_tot[:, s]
        xi_idx = _select_scenario_xi_indices(
            sc_vec,
            is_ovs=is_ovs,
            is_wk=is_wk,
            is_bowl=is_bowl,
            max_ovs_xi=rule_cfg.max_overseas_xi,
            xi_size=min(rule_cfg.playing_xi_size, K),
        )
        xi_arr = np.asarray(xi_idx, dtype=int)
        xi_vals[s] = float(np.sum(sc_vec[xi_arr]))
        bat_vals[s] = float(np.sum(eff_bat[xi_arr, s]))
        bowl_vals[s] = float(np.sum(eff_bowl[xi_arr, s]))

        xi_av_sum = float(np.sum(av[xi_arr, s]))
        xi_avail_means[s] = xi_av_sum / max(len(xi_arr), 1)
        xi_miss_frac = max(0.0, (len(xi_arr) - xi_av_sum) / max(len(xi_arr), 1))

        bench_idx = sorted(all_local - set(xi_idx))
        if bench_idx:
            b_arr = np.asarray(bench_idx, dtype=int)
            # Reserves step in proportionally to starter unavailability + standard rotation (~10% base + 35% * miss fraction)
            cover_wt = min(0.28, 0.10 + 0.35 * xi_miss_frac)
            # Sort top-5 available reserves by scenario value (positive backup cover capped cleanly)
            b_scores = np.maximum(0.0, sc_vec[b_arr])
            top_b = np.sort(b_scores)[-5:]
            ins_vals[s] = cover_wt * float(np.sum(top_b))

    role_pen = float(cov_info["role_balance_penalty"])
    team_vals = xi_vals + ins_vals - role_pen

    n_tail = max(1, int(np.ceil(0.20 * S)))
    cvar_20 = float(np.mean(np.sort(team_vals)[:n_tail]))
    inj_idx = np.argsort(total_avail_sq)[:n_tail]
    inj_downside = float(np.mean(team_vals[inj_idx]))

    exp_rar = float(np.mean(team_vals))
    return {
        "expected_team_rar": round(exp_rar, 2),
        "expected_xi_rar": round(float(np.mean(xi_vals)), 2),
        "expected_depth_insurance_rar": round(float(np.mean(ins_vals)), 2),
        "expected_bat_rar": round(float(np.mean(bat_vals)), 2),
        "expected_bowl_rar": round(float(np.mean(bowl_vals)), 2),
        "expected_team_war": round(exp_rar / max(runs_per_win, 50.0), 4),
        "rar_sd": round(float(np.std(team_vals)), 2),
        "rar_p10": round(float(np.quantile(team_vals, 0.10)), 2),
        "rar_p50": round(float(np.quantile(team_vals, 0.50)), 2),
        "rar_p90": round(float(np.quantile(team_vals, 0.90)), 2),
        "cvar_20_rar": round(cvar_20, 2),
        "injury_downside_rar": round(inj_downside, 2),
        "mean_xi_availability": round(float(np.mean(xi_avail_means)), 3),
        **cov_info,
    }
