"""Stage 5: Non-Additive Continuation Value Estimator & Exact MILP Benchmark.

Estimates expected achievable final squad RAR and CVaR-20% from any mid-auction
FranchiseAuctionState `(Q, remaining_purse, remaining_pool)` over M stochastic CRN
future-opportunity scenarios incorporating availability uncertainty, clearing-price
variance, sequence uncertainty, overseas caps, and Engine D's 8-role portfolio objective.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_d.constraints import SeasonFranchiseRuleConfig
from scout11.engine_d.objective import SQUAD_BALANCE_TARGETS, evaluate_squad_scenarios
from scout11.engine_d.scenarios import FranchiseDecisionContext, ScenarioPack, generate_crn_scenarios
from scout11.engine_d.squad_optimizer import SquadStrategySpec, optimize_auction_squad
from scout11.engine_e.auction_state import FranchiseAuctionState

_ROLE_KEYS = list(SQUAD_BALANCE_TARGETS.keys())
_ROLE_COLS = [SQUAD_BALANCE_TARGETS[r][0] for r in _ROLE_KEYS]
_ROLE_TARGETS = np.array([SQUAD_BALANCE_TARGETS[r][1] for r in _ROLE_KEYS], dtype=float)
_ROLE_PENS = np.array([SQUAD_BALANCE_TARGETS[r][2] for r in _ROLE_KEYS], dtype=float)


@dataclass
class SeasonContinuationCache:
    """Pre-indexed Engine D arrays & ScenarioPack for ultra-fast non-additive lookahead evaluation."""

    playing_season: int
    n_scenarios: int
    uni_df: pd.DataFrame
    key_to_pos: dict[str, int]
    scen_pack: ScenarioPack
    eff_tot: np.ndarray  # shape (N_uni, S)
    is_ovs: np.ndarray  # shape (N_uni,)
    is_wk: np.ndarray  # shape (N_uni,)
    is_bowl: np.ndarray  # shape (N_uni,)
    p_app: np.ndarray  # shape (N_uni,)
    role_mat: np.ndarray  # shape (N_uni, 8) availability-weighted unit contribution
    uncond_mean: np.ndarray  # shape (N_uni,)


def build_season_continuation_cache(
    uni_df: pd.DataFrame,
    key_to_pos: dict[str, int],
    season: int,
    n_scenarios: int = 120,
    seed: int = 42,
) -> SeasonContinuationCache:
    """Construct compact precomputed matrices once per season for sub-millisecond squad evaluation."""
    pack = generate_crn_scenarios(uni_df, n_scenarios=n_scenarios, seed=seed)
    eff_tot = pack.avail_draws * pack.cond_total_draws
    is_ovs = uni_df["is_overseas"].astype(bool).to_numpy()
    is_wk = uni_df["is_wicketkeeper"].astype(bool).to_numpy()
    ovs_mu = pd.to_numeric(uni_df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    is_bowl = ovs_mu >= 10.0
    p_app = np.maximum(pd.to_numeric(uni_df["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float), 0.25)

    w_raw = np.column_stack(
        [
            is_wk.astype(float)
            if col == "is_wicketkeeper"
            else pd.to_numeric(uni_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            for col in _ROLE_COLS
        ]
    )
    role_mat = w_raw * p_app[:, None]
    uncond_mean = np.mean(eff_tot, axis=1)

    return SeasonContinuationCache(
        playing_season=int(season),
        n_scenarios=int(n_scenarios),
        uni_df=uni_df,
        key_to_pos=dict(key_to_pos),
        scen_pack=pack,
        eff_tot=eff_tot,
        is_ovs=is_ovs,
        is_wk=is_wk,
        is_bowl=is_bowl,
        p_app=p_app,
        role_mat=role_mat,
        uncond_mean=uncond_mean,
    )


def fast_evaluate_squad_subset(
    pos_indices: list[int] | np.ndarray,
    cache: SeasonContinuationCache,
    max_ovs_xi: int = 4,
    xi_size: int = 11,
) -> tuple[float, float, float, float]:
    """Vectorized non-additive Engine D team evaluator across cached scenarios.

    Returns (expected_team_rar, cvar_20_rar, role_balance_penalty, expected_xi_rar).
    Preserves XI selection rules (>=1 WK, up to 5 bowlers, <= max_ovs_xi overseas),
    diminishing backup reserve cover, and exact 8-role SQUAD_BALANCE_TARGETS penalties.
    """
    pos = np.asarray(pos_indices, dtype=int)
    K = len(pos)
    S = cache.n_scenarios
    if K == 0 or S == 0:
        return -90.0, -90.0, 90.0, 0.0

    # Structural balance penalty matching compute_squad_role_coverage()
    role_units = np.sum(cache.role_mat[pos, :], axis=0)
    short_frac = np.maximum(0.0, (_ROLE_TARGETS - role_units) / np.maximum(_ROLE_TARGETS, 1e-6))
    role_pen = float(np.sum(_ROLE_PENS * short_frac))
    viab_bowlers = int(np.sum(cache.is_bowl[pos]))
    if viab_bowlers < 6:
        role_pen += 6.0 * (6 - viab_bowlers)

    sc_mat = cache.eff_tot[pos, :]  # (K, S)
    is_o = cache.is_ovs[pos]
    is_w = cache.is_wk[pos]
    is_b = cache.is_bowl[pos]
    av_sub = cache.scen_pack.avail_draws[pos, :]

    # Fast scenario XI allocation: native Python bool/int lists avoid numpy scalar boxing
    order = np.argsort(-sc_mat, axis=0)  # (K, S)
    ord_rows = order.T.tolist()
    is_o_l = is_o.tolist()
    is_w_l = is_w.tolist()
    is_b_l = is_b.tolist()
    xi_lim = min(xi_size, K)

    sel_mat = np.zeros((S, K), dtype=bool)
    sel_rows = sel_mat.tolist()  # wait: populate numpy rows cleanly via list-of-indices
    sel_cnt_arr = np.full(S, xi_lim, dtype=float)

    for s in range(S):
        ord_s = ord_rows[s]
        row_sel = [False] * K
        sel_cnt = 0
        ovs_cnt = 0
        bowl_cnt = 0

        # Priority pass: 1 WK & up to 5 bowlers respecting max_ovs_xi
        for idx in ord_s:
            if is_w_l[idx] and (not is_o_l[idx] or ovs_cnt < max_ovs_xi):
                row_sel[idx] = True
                sel_cnt = 1
                if is_o_l[idx]:
                    ovs_cnt = 1
                if is_b_l[idx]:
                    bowl_cnt = 1
                break

        for idx in ord_s:
            if sel_cnt >= xi_lim or bowl_cnt >= 5:
                break
            if not row_sel[idx] and is_b_l[idx] and (not is_o_l[idx] or ovs_cnt < max_ovs_xi):
                row_sel[idx] = True
                sel_cnt += 1
                bowl_cnt += 1
                if is_o_l[idx]:
                    ovs_cnt += 1

        for idx in ord_s:
            if sel_cnt >= xi_lim:
                break
            if not row_sel[idx] and (not is_o_l[idx] or ovs_cnt < max_ovs_xi):
                row_sel[idx] = True
                sel_cnt += 1
                if is_o_l[idx]:
                    ovs_cnt += 1

        if sel_cnt < xi_lim:
            for idx in ord_s:
                if sel_cnt >= xi_lim:
                    break
                if not row_sel[idx]:
                    row_sel[idx] = True
                    sel_cnt += 1

        sel_rows[s] = row_sel
        sel_cnt_arr[s] = float(sel_cnt)

    sel_mat = np.asarray(sel_rows, dtype=bool)
    sc_t = sc_mat.T  # (S, K)
    xi_vals = np.sum(sc_t * sel_mat, axis=1)
    if K > xi_lim:
        xi_av_sum = np.sum(av_sub.T * sel_mat, axis=1)
        miss_frac = np.maximum(0.0, (sel_cnt_arr - xi_av_sum) / np.maximum(sel_cnt_arr, 1.0))
        cover_wt = np.minimum(0.28, 0.10 + 0.35 * miss_frac)
        bench_scores = np.where(~sel_mat & (sc_t > 0.0), sc_t, 0.0)
        if K > 5:
            top_b = np.sort(bench_scores, axis=1)[:, -5:]
            ins_vals = cover_wt * np.sum(top_b, axis=1)
        else:
            ins_vals = cover_wt * np.sum(bench_scores, axis=1)
    else:
        ins_vals = np.zeros(S, dtype=float)

    team_vals = xi_vals + ins_vals - role_pen
    n_tail = max(1, int(np.ceil(0.20 * S)))
    cvar_20 = float(np.mean(np.partition(team_vals, n_tail - 1)[:n_tail]))
    return round(float(np.mean(team_vals)), 3), round(cvar_20, 3), round(role_pen, 2), round(float(np.mean(xi_vals)), 3)


def select_future_shortlist(
    remaining_pool_df: pd.DataFrame,
    franchise_state: FranchiseAuctionState,
    clearing_lookup: dict[str, dict[str, Any]],
    competitor_lookup: dict[str, dict[str, Any]],
    max_shortlist: int = 28,
) -> pd.DataFrame:
    """Filter strictly future remaining lots to the most relevant affordable role/value alternatives."""
    if remaining_pool_df.empty or franchise_state.remaining_slots <= 0:
        return pd.DataFrame()

    bcap = float(franchise_state.budget_max_bid_lakh)
    rem_ovs = int(franchise_state.remaining_overseas_slots)
    bp_all = pd.to_numeric(remaining_pool_df["base_price_lakh"], errors="coerce").fillna(30.0).to_numpy(dtype=float)
    ovs_all = remaining_pool_df["is_overseas"].astype(bool).to_numpy(dtype=bool)
    mask = (bp_all <= bcap + 1e-6) & ((~ovs_all) | (rem_ovs > 0))
    if not np.any(mask):
        return pd.DataFrame()

    keep_cols = ["candidate_key", "player_name", "base_price_lakh", "is_overseas", "uncond_total_rar_mean"] + [
        c for c in _ROLE_COLS if c in remaining_pool_df.columns
    ]
    df = remaining_pool_df.loc[mask, list(dict.fromkeys(keep_cols))].reset_index(drop=True)
    ovs_f = df["is_overseas"].astype(bool).to_numpy(dtype=bool) if "is_overseas" in df.columns else ovs_all[mask]

    gaps = franchise_state.live_summary["role_gaps"]
    uncond = pd.to_numeric(df["uncond_total_rar_mean"], errors="coerce").fillna(-3.0).to_numpy(dtype=float)
    bp = pd.to_numeric(df["base_price_lakh"], errors="coerce").fillna(30.0).to_numpy(dtype=float)
    cks = df["candidate_key"].astype(str).tolist()
    exp_c = np.array(
        [
            max(bp[i], float(clearing_lookup.get(k, {}).get("pred_clear_price_if_sold_nominal_lakh", bp[i])))
            for i, k in enumerate(cks)
        ],
        dtype=float,
    )
    role_need_align = np.zeros(len(df), dtype=float)
    for r_name, col in zip(_ROLE_KEYS, _ROLE_COLS):
        g_r = float(gaps.get(r_name, 0.0))
        if g_r > 0 and col in df.columns:
            w_r = (
                df[col].astype(bool).to_numpy(dtype=float)
                if col == "is_wicketkeeper"
                else pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            )
            role_need_align = np.maximum(role_need_align, w_r * g_r)

    roi = (np.maximum(uncond, 0.0) + 2.0 * role_need_align) / np.maximum(exp_c / 100.0, 0.25)
    score_rank = uncond + 10.0 * role_need_align + 0.5 * roi - 0.004 * exp_c

    # Quota-aware shortlist sizing: never starve domestic slots in open rebuilds nor clog with unusable overseas
    rem_slots = int(franchise_state.remaining_slots)
    min_dom_needed = max(rem_slots - rem_ovs, 0)
    dom_idx = np.where(~ovs_f)[0]
    ovs_idx = np.where(ovs_f)[0]

    dom_cap = min(len(dom_idx), max(min_dom_needed + 4, 16, int(round(0.65 * max_shortlist))))
    ovs_cap = min(len(ovs_idx), max(rem_ovs + 3, int(round(0.35 * max_shortlist)))) if rem_ovs > 0 else 0
    eff_max = max(int(max_shortlist), min(len(df), dom_cap + ovs_cap))

    # Reserve at least ~25% of domestic quota for low-base-price fillers so squad size stays feasible
    n_cheap_dom = min(len(dom_idx), max(4, min_dom_needed // 3 + 2))
    dom_top = dom_idx[np.argsort(-score_rank[dom_idx])[:dom_cap]] if len(dom_idx) > 0 else np.array([], dtype=int)
    dom_cheap = dom_idx[np.lexsort((-score_rank[dom_idx], bp[dom_idx]))[:n_cheap_dom]] if len(dom_idx) > 0 else np.array([], dtype=int)
    ovs_top = ovs_idx[np.argsort(-score_rank[ovs_idx])[:ovs_cap]] if ovs_cap > 0 else np.array([], dtype=int)

    combined = list(dict.fromkeys(dom_top.tolist() + ovs_top.tolist() + dom_cheap.tolist()))
    if len(combined) > eff_max:
        # Preserve mandatory cheap domestic & domestic coverage floor before trimming tail
        core_dom = list(dict.fromkeys(dom_top[: min(len(dom_top), max(min_dom_needed + 2, 12))].tolist() + dom_cheap.tolist()))
        rest = [i for i in combined if i not in set(core_dom)]
        rest_sorted = sorted(rest, key=lambda idx: float(score_rank[idx]), reverse=True)
        sel_idx = (core_dom + rest_sorted)[:eff_max]
    else:
        sel_idx = combined
    return df.iloc[sel_idx].reset_index(drop=True)


@dataclass
class ContinuationEstimate:
    """Expected non-additive future portfolio value & uncertainty from remaining auction lots."""

    current_squad_static_rar: float
    current_squad_cvar20: float
    expected_total_squad_value_rar: float
    expected_cvar20_squad_value_rar: float
    continuation_gain_rar: float
    expected_future_spend_lakh: float
    expected_future_acquisitions: float
    shadow_price_per_100l_rar: float
    influential_future_roles: str
    top_future_alternatives: str
    n_shortlist_candidates: int
    n_future_scenarios: int
    runtime_ms: float


def estimate_continuation_value(
    franchise_state: FranchiseAuctionState,
    remaining_pool_df: pd.DataFrame,
    cache: SeasonContinuationCache,
    clearing_lookup: dict[str, dict[str, Any]],
    competitor_lookup: dict[str, dict[str, Any]],
    n_future_scenarios: int = 6,
    seed: int = 42,
    shortlist_df: pd.DataFrame | None = None,
    competition_intensity_mult: float = 1.0,
    deterministic_avail: bool = False,
    max_picks_cap: int = 8,
) -> ContinuationEstimate:
    """Estimate expected achievable squad value across M CRN future availability & clearing draws."""
    t0 = time.perf_counter()
    rk = getattr(franchise_state, "_roster_keys", None)
    cur_keys = list(rk) if rk is not None else franchise_state.roster_df["candidate_key"].astype(str).tolist()
    cur_pos = [cache.key_to_pos[k] for k in cur_keys if k in cache.key_to_pos]
    cur_ev, cur_cvar, cur_pen, _ = fast_evaluate_squad_subset(cur_pos, cache)

    rem_slots = int(franchise_state.remaining_slots)
    rem_purse = float(franchise_state.remaining_purse_lakh)
    rem_ovs = int(franchise_state.remaining_overseas_slots)
    rem_min = int(franchise_state.remaining_min_required)
    min_bp = float(franchise_state.min_base_price_lakh)

    if rem_slots <= 0 or rem_purse < min_bp or remaining_pool_df.empty:
        return ContinuationEstimate(
            current_squad_static_rar=cur_ev,
            current_squad_cvar20=cur_cvar,
            expected_total_squad_value_rar=cur_ev,
            expected_cvar20_squad_value_rar=cur_cvar,
            continuation_gain_rar=0.0,
            expected_future_spend_lakh=0.0,
            expected_future_acquisitions=0.0,
            shadow_price_per_100l_rar=0.0,
            influential_future_roles="none_saturated",
            top_future_alternatives="none",
            n_shortlist_candidates=0,
            n_future_scenarios=int(n_future_scenarios),
            runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    short = (
        shortlist_df
        if shortlist_df is not None
        else select_future_shortlist(remaining_pool_df, franchise_state, clearing_lookup, competitor_lookup)
    )
    if short.empty:
        return ContinuationEstimate(
            current_squad_static_rar=cur_ev,
            current_squad_cvar20=cur_cvar,
            expected_total_squad_value_rar=cur_ev,
            expected_cvar20_squad_value_rar=cur_cvar,
            continuation_gain_rar=0.0,
            expected_future_spend_lakh=0.0,
            expected_future_acquisitions=0.0,
            shadow_price_per_100l_rar=0.0,
            influential_future_roles="none_affordable",
            top_future_alternatives="none",
            n_shortlist_candidates=0,
            n_future_scenarios=int(n_future_scenarios),
            runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Pre-extract shortlist arrays
    s_keys = short["candidate_key"].astype(str).tolist()
    s_pos = np.array([cache.key_to_pos.get(k, -1) for k in s_keys], dtype=int)
    valid_m = s_pos >= 0
    short = short[valid_m].reset_index(drop=True)
    s_pos = s_pos[valid_m]
    s_keys = [s_keys[i] for i, v in enumerate(valid_m) if v]
    K = len(s_pos)
    if K == 0:
        return ContinuationEstimate(
            current_squad_static_rar=cur_ev,
            current_squad_cvar20=cur_cvar,
            expected_total_squad_value_rar=cur_ev,
            expected_cvar20_squad_value_rar=cur_cvar,
            continuation_gain_rar=0.0,
            expected_future_spend_lakh=0.0,
            expected_future_acquisitions=0.0,
            shadow_price_per_100l_rar=0.0,
            influential_future_roles="none",
            top_future_alternatives="none",
            n_shortlist_candidates=0,
            n_future_scenarios=int(n_future_scenarios),
            runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    s_names = short["player_name"].astype(str).tolist()
    s_ovs = cache.is_ovs[s_pos]
    s_bowl = cache.is_bowl[s_pos]
    s_bp = pd.to_numeric(short["base_price_lakh"], errors="coerce").fillna(min_bp).to_numpy(dtype=float)
    s_roles = cache.role_mat[s_pos, :]  # (K, 8)
    s_uncond = cache.uncond_mean[s_pos]

    pred_c = np.zeros(K, dtype=float)
    sd_log = np.zeros(K, dtype=float)
    p_win_avail = np.zeros(K, dtype=float)
    for i, ck in enumerate(s_keys):
        cl = clearing_lookup.get(ck, {})
        cm = competitor_lookup.get(ck, {})
        p_c = max(s_bp[i], float(cl.get("pred_clear_price_if_sold_nominal_lakh", s_bp[i])))
        pred_c[i] = p_c
        sd_log[i] = float(cl.get("clearing_price_sd_log", 0.65))
        p_two = float(cm.get("p_two_plus_competitors", 0.35)) * float(competition_intensity_mult)
        # Future sequence / rival availability uncertainty: strongly contested stars may be sniped
        p_win_avail[i] = float(np.clip(0.92 - 0.45 * min(p_two, 1.0), 0.28, 0.94))

    rng = np.random.default_rng(int(seed))
    M = int(max(1, n_future_scenarios))
    u_mat = rng.random((M, K))
    z_mat = rng.normal(0.0, 1.0, size=(M, K))

    cur_roles_sum = np.sum(cache.role_mat[cur_pos, :], axis=0) if cur_pos else np.zeros(8, dtype=float)
    cur_viab_bowl = int(np.sum(cache.is_bowl[cur_pos])) if cur_pos else 0
    init_uncond_desc = sorted((float(x) for x in cache.uncond_mean[cur_pos]), reverse=True) if cur_pos else []
    init_ovs_desc = sorted((float(x) for x in cache.uncond_mean[cur_pos][cache.is_ovs[cur_pos]]), reverse=True) if cur_pos else []

    scen_evs = np.zeros(M, dtype=float)
    scen_cvars = np.zeros(M, dtype=float)
    scen_spends = np.zeros(M, dtype=float)
    scen_acqs = np.zeros(M, dtype=float)
    alt_pick_counts: dict[str, int] = {}
    max_picks = min(rem_slots, int(max_picks_cap))

    for m in range(M):
        if deterministic_avail:
            avail_m = np.ones(K, dtype=bool)
            price_m = np.maximum(s_bp, pred_c)
        else:
            avail_m = u_mat[m] <= p_win_avail
            price_m = np.maximum(s_bp, pred_c * np.exp(np.clip(0.35 * sd_log * z_mat[m], -0.55, 0.70)))

        b_left = rem_purse
        sl_left = rem_slots
        min_left = rem_min
        ov_left = rem_ovs
        roles_cur = cur_roles_sum.copy()
        bowl_cur = cur_viab_bowl
        cur_tot_list = list(init_uncond_desc)
        cur_ovs_list = list(init_ovs_desc)
        chosen_local: list[int] = []
        used_m = np.zeros(K, dtype=bool)
        spent_m = 0.0

        for _step in range(max_picks):
            if sl_left <= 0 or b_left < min_bp:
                break
            reserve_req = max(min_left - 1, 0) * min_bp
            max_pay = b_left - reserve_req
            feas = avail_m & (~used_m) & (price_m <= max_pay + 1e-6) & ((~s_ovs) | (ov_left > 0))
            if not np.any(feas):
                break

            # Incremental non-additive score: live XI cutoff, bench cover & exact 8-role penalty drop!
            short_before = np.maximum(0.0, (_ROLE_TARGETS - roles_cur) / np.maximum(_ROLE_TARGETS, 1e-6))
            pen_before = float(np.sum(_ROLE_PENS * short_before))

            roles_after = np.minimum(_ROLE_TARGETS[None, :], roles_cur[None, :] + s_roles)
            short_after = np.maximum(0.0, (_ROLE_TARGETS[None, :] - roles_after) / np.maximum(_ROLE_TARGETS, 1e-6))
            pen_drop = pen_before - np.sum(_ROLE_PENS * short_after, axis=1)
            bowl_gain = np.where((bowl_cur < 6) & s_bowl, 6.0, 0.0)

            n_tot_cur = len(cur_tot_list)
            xi_hurdle = cur_tot_list[10] if n_tot_cur >= 11 else -3.5
            hovs4_live = cur_ovs_list[3] if len(cur_ovs_list) >= 4 else -4.0
            eff_hurdle = np.where(s_ovs & (len(cur_ovs_list) >= 4), np.maximum(xi_hurdle, hovs4_live), xi_hurdle)
            xi_gain = np.maximum(0.0, s_uncond - eff_hurdle) * (0.85 if n_tot_cur < 11 else 0.65)
            bench_gain = 0.16 * np.maximum(0.0, s_uncond + 2.0)

            # Marginal RAR gained per candidate minus slight spend friction so budget spreads intelligently
            marg_gain = xi_gain + bench_gain + pen_drop + bowl_gain
            net_step_score = np.where(feas, marg_gain - 0.0025 * price_m, -1e9)
            # When minimum squad slots are unfilled and purse tight, ensure cheap slot completion stays attractive
            if min_left > 0 and max_pay <= min_bp * max(min_left, 2) * 1.5:
                net_step_score = np.where(feas, marg_gain + 15.0 - 0.05 * price_m, -1e9)

            best_i = int(np.argmax(net_step_score))
            if marg_gain[best_i] <= 0.0 and min_left <= 0:
                break

            chosen_local.append(best_i)
            used_m[best_i] = True
            u_val = float(s_uncond[best_i])
            cur_tot_list.append(u_val)
            cur_tot_list.sort(reverse=True)
            if s_ovs[best_i]:
                cur_ovs_list.append(u_val)
                cur_ovs_list.sort(reverse=True)
            p_paid = float(price_m[best_i])
            b_left -= p_paid
            spent_m += p_paid
            sl_left -= 1
            min_left = max(min_left - 1, 0)
            if s_ovs[best_i]:
                ov_left = max(ov_left - 1, 0)
            roles_cur = roles_cur + s_roles[best_i]
            if s_bowl[best_i]:
                bowl_cur += 1
            alt_pick_counts[s_names[best_i]] = alt_pick_counts.get(s_names[best_i], 0) + 1

        # Exact non-additive Engine D re-evaluation of Q U {chosen_local}
        full_pos = cur_pos + [int(s_pos[i]) for i in chosen_local]
        ev_m, cvar_m, _p_m, _xi_m = fast_evaluate_squad_subset(full_pos, cache)
        scen_evs[m] = ev_m
        scen_cvars[m] = cvar_m
        scen_spends[m] = spent_m
        scen_acqs[m] = len(chosen_local)

    exp_tot = round(float(np.mean(scen_evs)), 3)
    exp_cvar = round(float(np.mean(scen_cvars)), 3)
    exp_spend = round(float(np.mean(scen_spends)), 2)
    exp_acq = round(float(np.mean(scen_acqs)), 2)
    cont_gain = round(max(0.0, exp_tot - cur_ev), 3)
    shadow_100l = round(cont_gain / max(rem_purse / 100.0, 0.5), 3)

    # Identify top structural roles & frequent future alternatives driving continuation value
    gaps_cur = franchise_state.live_summary["role_gaps"]
    top_roles = [r for r, g in sorted(gaps_cur.items(), key=lambda kv: kv[1], reverse=True) if g >= 0.25][:3]
    top_alts = [nm for nm, _c in sorted(alt_pick_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]]

    return ContinuationEstimate(
        current_squad_static_rar=cur_ev,
        current_squad_cvar20=cur_cvar,
        expected_total_squad_value_rar=exp_tot,
        expected_cvar20_squad_value_rar=exp_cvar,
        continuation_gain_rar=cont_gain,
        expected_future_spend_lakh=exp_spend,
        expected_future_acquisitions=exp_acq,
        shadow_price_per_100l_rar=shadow_100l,
        influential_future_roles=", ".join(top_roles) if top_roles else "balanced_depth",
        top_future_alternatives=", ".join(top_alts) if top_alts else "none",
        n_shortlist_candidates=K,
        n_future_scenarios=M,
        runtime_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def benchmark_continuation_vs_exact_milp(
    franchise_state: FranchiseAuctionState,
    remaining_pool_df: pd.DataFrame,
    cache: SeasonContinuationCache,
    rule_cfg: SeasonFranchiseRuleConfig,
    clearing_lookup: dict[str, dict[str, Any]],
    competitor_lookup: dict[str, dict[str, Any]],
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark fast M-scenario CRN continuation against exact Engine D HiGHS MILP (`optimize_auction_squad`)."""
    est = estimate_continuation_value(
        franchise_state,
        remaining_pool_df,
        cache,
        clearing_lookup,
        competitor_lookup,
        n_future_scenarios=4,
        seed=seed,
    )
    est_det = estimate_continuation_value(
        franchise_state,
        remaining_pool_df,
        cache,
        clearing_lookup,
        competitor_lookup,
        n_future_scenarios=1,
        seed=seed,
        deterministic_avail=True,
        max_picks_cap=25,
    )

    t_milp0 = time.perf_counter()
    # Construct combined Engine D players_df for fixed incumbents + remaining pool at expected clearing cost
    rem = remaining_pool_df[
        pd.to_numeric(remaining_pool_df["base_price_lakh"], errors="coerce").fillna(30.0) <= franchise_state.budget_max_bid_lakh + 1e-6
    ].copy()
    if rem.empty or franchise_state.remaining_slots <= 0:
        return {"fast_ms": est.runtime_ms, "milp_ms": 0.0, "abs_diff_rar": 0.0}

    inc = franchise_state.roster_df.copy()
    inc["player_key"] = inc["candidate_key"].astype(str)
    inc["is_fixed_incumbent"] = True
    inc["is_eligible_candidate"] = False
    inc["decision_cost_nominal_lakh"] = 0.0
    for c in ("prob_appear_p10", "prob_appear_p90", "cond_bat_rar_mean", "cond_bat_rar_sd", "cond_bowl_rar_mean", "cond_bowl_rar_sd"):
        if c not in inc.columns:
            inc[c] = np.nan

    rem["player_key"] = rem["candidate_key"].astype(str)
    rem["is_fixed_incumbent"] = False
    rem["is_eligible_candidate"] = True
    rem["decision_cost_nominal_lakh"] = [
        max(float(r.base_price_lakh), float(clearing_lookup.get(str(r.candidate_key), {}).get("pred_clear_price_if_sold_nominal_lakh", r.base_price_lakh)))
        for r in rem.itertuples()
    ]
    for df_part in (inc, rem):
        tot_mu = pd.to_numeric(df_part.get("cond_total_rar_mean", 0.0), errors="coerce").fillna(0.0)
        tot_sd = pd.to_numeric(df_part.get("cond_total_rar_sd", 6.0), errors="coerce").fillna(6.0).clip(lower=3.0)
        if "cond_bat_rar_mean" not in df_part.columns or df_part["cond_bat_rar_mean"].isna().all():
            df_part["cond_bat_rar_mean"] = tot_mu
            df_part["cond_bat_rar_sd"] = tot_sd
            df_part["cond_bowl_rar_mean"] = 0.0
            df_part["cond_bowl_rar_sd"] = 2.0
        else:
            bat_na = df_part["cond_bat_rar_mean"].isna() & df_part["cond_bowl_rar_mean"].isna()
            if bat_na.any():
                df_part.loc[bat_na, "cond_bat_rar_mean"] = tot_mu.loc[bat_na]
                df_part.loc[bat_na, "cond_bat_rar_sd"] = tot_sd.loc[bat_na]
                df_part.loc[bat_na, "cond_bowl_rar_mean"] = 0.0
                df_part.loc[bat_na, "cond_bowl_rar_sd"] = 2.0
        if "prob_appear_mean" not in df_part.columns:
            df_part["prob_appear_mean"] = 0.25
        else:
            df_part["prob_appear_mean"] = pd.to_numeric(df_part["prob_appear_mean"], errors="coerce").fillna(0.25)

    common_cols = [
        "player_key", "player_id", "player_name", "is_fixed_incumbent", "is_eligible_candidate", "is_overseas", "is_wicketkeeper",
        "decision_cost_nominal_lakh", "prob_appear_mean", "prob_appear_p10", "prob_appear_p90",
        "cond_overs_mean", "cond_bat_rar_mean", "cond_bat_rar_sd", "cond_bowl_rar_mean", "cond_bowl_rar_sd",
        "cond_total_rar_mean", "cond_total_rar_sd", "role_w_opener", "role_w_top_order", "role_w_middle_order",
        "role_w_finisher", "role_w_lower_order", "role_w_pp", "role_w_mid", "role_w_death",
    ]
    for col in common_cols:
        if col not in inc.columns:
            inc[col] = 0.0
        if col not in rem.columns:
            rem[col] = 0.0
    p_df = pd.concat([inc[common_cols], rem[common_cols]], ignore_index=True).drop_duplicates(subset=["player_key"]).reset_index(drop=True)
    # Adjust rule_cfg opening purse cleanly to current remaining purse for exact MILP continuation benchmark
    adj_cfg = SeasonFranchiseRuleConfig(
        **{**rule_cfg.to_dict(), "opening_auction_purse_lakh": float(franchise_state.remaining_purse_lakh)}
    )
    milp_ctx = FranchiseDecisionContext(
        rule_config=adj_cfg,
        cutoff_date="pre_auction",
        players_df=p_df,
        eval_outcomes_df=pd.DataFrame(),
        excluded_unresolved_identity_count=0,
        excluded_missing_projection_count=0,
        pool_mode="stage5_continuation_milp_benchmark",
        cpi_inflation_factor_2024=1.0,
        runs_per_win=80.0,
    )
    scen_pack = generate_crn_scenarios(p_df, n_scenarios=120, seed=seed)
    strat = SquadStrategySpec(strategy_name="stage5_milp_benchmark", risk_cvar_weight=0.0, balance_weight=1.0)
    opt_res = optimize_auction_squad(ctx=milp_ctx, scenarios=scen_pack, strategy=strat)
    milp_ms = round((time.perf_counter() - t_milp0) * 1000.0, 2)
    milp_eval = opt_res.get("evaluation", {})
    milp_rar = float(milp_eval.get("expected_team_rar", est.expected_total_squad_value_rar)) if opt_res.get("is_feasible") else est.expected_total_squad_value_rar
    return {
        "stochastic_fast_expected_rar": est.expected_total_squad_value_rar,
        "deterministic_fast_expected_rar": est_det.expected_total_squad_value_rar,
        "milp_expected_rar": round(milp_rar, 2),
        "signed_diff_det_fast_minus_milp": round(est_det.expected_total_squad_value_rar - milp_rar, 2),
        "abs_diff_det_rar": round(abs(est_det.expected_total_squad_value_rar - milp_rar), 2),
        "competition_uncertainty_discount_rar": round(est_det.expected_total_squad_value_rar - est.expected_total_squad_value_rar, 2),
        "fast_ms": est.runtime_ms,
        "det_fast_ms": est_det.runtime_ms,
        "milp_ms": milp_ms,
        "speedup_factor": round(milp_ms / max(est.runtime_ms, 0.05), 1),
    }
