"""Layer A: State-dependent Franchise Willingness-to-Pay (WTP) & Dynamic Marginal Value.

Preserves B3.1 Models D and E as separate economic anchors without arbitrary blending:
- Model D Anchor: Average full-roster replacement-shadow LPW scaled dynamically by team purse liquidity.
- Model E Anchor: Strictly < t OOS marginal clearing slope LPW + reserve slot floor.
- Chronological OOS Calibrated WTP: Fitted strictly on < auction_year franchise buyer prices
  (without target-season leakage), alongside sensitivity metrics for both Model D and Model E.
Both CPI-adjusted 2024 INR and nominal auction-year INR lakhs are preserved separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from scout11.engine_d.constraints import REGIME_MIN_BASE_PRICE_LAKH, SeasonFranchiseRuleConfig
from scout11.engine_d.objective import SQUAD_BALANCE_TARGETS, compute_squad_role_coverage
from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle

# Standard IPL auction ascending bid increment schedule (INR Lakhs)
def next_ipl_bid_increment(current_bid_lakh: float) -> float:
    """Return the IPL auction ascending bid step at `current_bid_lakh`."""
    if current_bid_lakh < 100.0:
        return 5.0
    if current_bid_lakh < 200.0:
        return 10.0
    if current_bid_lakh < 500.0:
        return 20.0
    return 25.0


def floor_to_ipl_bid_increment(price_lakh: float, min_floor_lakh: float = 0.0) -> float:
    """Floor an unconstrained monetary ceiling onto a valid IPL auction increment grid."""
    if not np.isfinite(price_lakh) or price_lakh <= 0.0:
        return 0.0
    if min_floor_lakh > 0.0 and price_lakh < min_floor_lakh:
        return 0.0
    if price_lakh < 100.0:
        step = 5.0
        base = 0.0
    elif price_lakh < 200.0:
        step = 10.0
        base = 100.0
    elif price_lakh < 500.0:
        step = 20.0
        base = 200.0
    else:
        step = 25.0
        base = 500.0
    val = base + np.floor((price_lakh - base + 1e-9) / step) * step
    return round(float(max(val, 0.0)), 2)


def compute_franchise_live_state_summary(
    squad_df: pd.DataFrame,
    remaining_purse_lakh: float,
    max_squad_size: int = 25,
    min_squad_size: int = 18,
    max_overseas_squad: int = 8,
    min_base_price_lakh: float = 30.0,
) -> dict[str, Any]:
    """Summarize live roster hurdles, role gaps, and hard budget ceiling from any current squad."""
    cov = compute_squad_role_coverage(squad_df)
    n_cur = int(len(squad_df))
    n_ovs = int(squad_df["is_overseas"].astype(bool).sum()) if not squad_df.empty and "is_overseas" in squad_df.columns else 0
    rem_slots = max(max_squad_size - n_cur, 0)
    rem_ovs = max(max_overseas_squad - n_ovs, 0)
    rem_min_needed = max(min_squad_size - n_cur, 0)

    # Hard reserve floor so franchise can always afford remaining slots up to min_squad_size
    reserve_after_one = max(rem_min_needed - 1, 0) * float(min_base_price_lakh)
    budget_max_bid = max(0.0, float(remaining_purse_lakh) - reserve_after_one) if rem_slots > 0 else 0.0

    # Incumbent XI hurdles H_inc and H_ovs4 (4th best retained overseas player's expected uncond RAR)
    if squad_df.empty:
        h_xi_11 = -5.0
        h_ovs_4 = -5.0
    else:
        p_app = pd.to_numeric(squad_df["prob_appear_mean"], errors="coerce").fillna(0.25).to_numpy(dtype=float)
        c_tot = pd.to_numeric(squad_df["cond_total_rar_mean"], errors="coerce").fillna(-2.0).to_numpy(dtype=float)
        uncond_rar = np.sort(p_app * c_tot)[::-1]
        h_xi_11 = float(uncond_rar[10]) if len(uncond_rar) >= 11 else -3.5
        ovs_mask = squad_df["is_overseas"].astype(bool).to_numpy()
        ovs_rars = np.sort((p_app * c_tot)[ovs_mask])[::-1]
        h_ovs_4 = float(ovs_rars[3]) if len(ovs_rars) >= 4 else -4.0

    # Role gap scores matching Engine C structural target ratios in [0, 1.5]
    role_gaps: dict[str, float] = {}
    for r_name, (_col, target_u, _pw) in SQUAD_BALANCE_TARGETS.items():
        u = float(cov["role_units"].get(r_name, 0.0))
        role_gaps[r_name] = round(max(0.0, (target_u - u) / max(target_u, 1e-6)), 4)

    return {
        "squad_size": n_cur,
        "overseas_count": n_ovs,
        "remaining_slots": rem_slots,
        "remaining_overseas_slots": rem_ovs,
        "remaining_min_required": rem_min_needed,
        "remaining_purse_lakh": float(remaining_purse_lakh),
        "budget_max_bid_lakh": round(budget_max_bid, 2),
        "h_xi_11": round(h_xi_11, 3),
        "h_ovs_4": round(h_ovs_4, 3),
        "role_units": cov["role_units"],
        "role_gaps": role_gaps,
        "viable_bowlers_count": cov["viable_bowlers_count"],
        "role_balance_penalty": cov["role_balance_penalty"],
    }


def compute_dynamic_player_franchise_marginal_rar(
    candidates_df: pd.DataFrame,
    live_state: dict[str, Any],
    ec_pre_auction_map: dict[str, Any] | None = None,
    use_static_ec_when_unchanged: bool = False,
) -> pd.DataFrame:
    """Calculate live state-dependent marginal RAR for every candidate given current roster state.

    When `use_static_ec_when_unchanged=True` and pre-computed Engine C rows exist for the exact
    initial pre-auction roster, anchors on Engine C and computes coherent live state-dependent
    updates cleanly for all candidates (including 2021-2023 UNSOLD & cold-start entrants). After
    any auction acquisition, dynamic hurdle/gap recalculation updates every remaining candidate.
    """
    if candidates_df.empty:
        return pd.DataFrame()

    df = candidates_df.copy()
    rem_slots = int(live_state["remaining_slots"])
    rem_ovs = int(live_state["remaining_overseas_slots"])
    h_xi = float(live_state["h_xi_11"])
    h_ovs4 = float(live_state["h_ovs_4"])
    role_gaps: dict[str, float] = live_state["role_gaps"]

    uncond_rar = pd.to_numeric(df["uncond_total_rar_mean"], errors="coerce").fillna(-3.0).to_numpy(dtype=float)
    uncond_sd = pd.to_numeric(df["uncond_total_rar_sd"], errors="coerce").fillna(8.0).to_numpy(dtype=float)
    p_app = np.clip(pd.to_numeric(df["prob_appear_mean"], errors="coerce").fillna(0.15).to_numpy(dtype=float), 0.02, 0.99)
    is_ovs = df["is_overseas"].astype(bool).to_numpy()
    is_wk = df["is_wicketkeeper"].astype(bool).to_numpy()
    cond_ovs = pd.to_numeric(df["cond_overs_mean"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # Role weights matrix across the 8 Engine D functional roles
    role_names = list(SQUAD_BALANCE_TARGETS.keys())
    w_cols = [SQUAD_BALANCE_TARGETS[r][0] for r in role_names]
    W = np.column_stack(
        [
            df[c].astype(bool).to_numpy(dtype=float)
            if c == "is_wicketkeeper"
            else pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            for c in w_cols
        ]
    )
    g_vec = np.array([float(role_gaps.get(r, 0.0)) for r in role_names], dtype=float)
    # Candidate's highest-leverage gap fit & weighted role-gap need score
    w_gaps = W * g_vec[None, :]
    best_idx = np.argmax(w_gaps, axis=1)
    best_gap_score = w_gaps[np.arange(len(df)), best_idx]
    sum_gap_score = np.sum(w_gaps, axis=1)
    best_role = [role_names[i] for i in best_idx]

    # Dynamic Hurdle & Crowding Drag
    # When squad has < 11 players or filling gaps, P(XI) rises smoothly; overseas faces H_ovs4 when >= 4 OVS held
    sq_size = int(live_state["squad_size"])
    n_ovs = int(live_state["overseas_count"])
    vacancy_mult = np.where(sq_size < 11, 0.85, np.clip(0.35 + 0.55 * best_gap_score, 0.25, 0.90))
    eff_hurdle = np.where(is_ovs & (n_ovs >= 4), np.maximum(h_xi, h_ovs4), h_xi)
    ovs_drag = np.where(is_ovs & (n_ovs >= 4), np.maximum(0.0, h_ovs4 - h_xi) * 0.45 * p_app, 0.0)

    # Active XI probability increases when uncond_rar beats hurdle or player fills critical WK/bowl need
    bowl_need_boost = np.where((cond_ovs >= 10.0) & (int(live_state["viable_bowlers_count"]) < 6), 0.25, 0.0)
    wk_need_boost = np.where(is_wk & (role_gaps.get("wicketkeeper", 0.0) >= 0.4), 0.35, 0.0)
    z_hurdle = (uncond_rar - eff_hurdle) / np.maximum(uncond_sd * 0.75, 4.0) + bowl_need_boost + wk_need_boost
    p_xi_live = np.clip(0.10 + 0.85 / (1.0 + np.exp(-z_hurdle)) * np.maximum(p_app, 0.35), 0.04, 0.96)

    xi_upgrade = p_xi_live * np.maximum(0.0, uncond_rar - eff_hurdle) + vacancy_mult * np.maximum(0.0, best_gap_score) * 4.5
    depth_ins = 0.20 * np.maximum(0.0, uncond_rar + 3.0) * (1.0 - 0.5 * p_xi_live)
    scarcity_bonus = (6.0 * best_gap_score + 2.5 * np.minimum(sum_gap_score, 1.5)) * np.maximum(p_app, 0.20)
    dyn_mrar = xi_upgrade + depth_ins + scarcity_bonus - ovs_drag
    dyn_msd = np.sqrt((p_xi_live * uncond_sd) ** 2 + 12.0)

    # Enforce hard squad/overseas slot feasibility -> ineligible signings get exact 0.0 marginal RAR
    eligible_slot = (rem_slots >= 1) & (~is_ovs | (rem_ovs >= 1))
    dyn_mrar = np.where(eligible_slot, dyn_mrar, 0.0)
    dyn_msd = np.where(eligible_slot, dyn_msd, 0.0)

    # If at pre-auction state and Engine C row exists, use Engine C directly for maximum consistency
    if use_static_ec_when_unchanged and ec_pre_auction_map:
        mrar_out = np.empty(len(df), dtype=float)
        msd_out = np.empty(len(df), dtype=float)
        xi_out = np.empty(len(df), dtype=float)
        ins_out = np.empty(len(df), dtype=float)
        sc_out = np.empty(len(df), dtype=float)
        drag_out = np.empty(len(df), dtype=float)
        gap_out = np.empty(len(df), dtype=float)
        role_out: list[str] = []
        source_out: list[str] = []

        for idx, r in enumerate(df.itertuples()):
            ec_r = ec_pre_auction_map.get(str(r.candidate_key))
            if ec_r is not None:
                mrar_out[idx] = float(ec_r["marginal_rar_mean"]) if eligible_slot[idx] else 0.0
                msd_out[idx] = float(ec_r["marginal_rar_sd"]) if eligible_slot[idx] else 0.0
                xi_out[idx] = float(ec_r["xi_upgrade_rar_mean"]) if eligible_slot[idx] else 0.0
                ins_out[idx] = float(ec_r["depth_insurance_rar_mean"]) if eligible_slot[idx] else 0.0
                sc_out[idx] = float(ec_r["scarcity_mitigation_rar_mean"]) if eligible_slot[idx] else 0.0
                drag_out[idx] = float(ec_r["overseas_crowding_drag_rar"]) if eligible_slot[idx] else 0.0
                gap_out[idx] = float(ec_r["role_gap_score"]) if pd.notna(ec_r.get("role_gap_score")) else float(best_gap_score[idx])
                role_out.append(str(ec_r.get("best_role_for_franchise") or best_role[idx]))
                source_out.append("engine_c_pre_auction")
            else:
                mrar_out[idx] = float(dyn_mrar[idx])
                msd_out[idx] = float(dyn_msd[idx])
                xi_out[idx] = float(xi_upgrade[idx]) if eligible_slot[idx] else 0.0
                ins_out[idx] = float(depth_ins[idx]) if eligible_slot[idx] else 0.0
                sc_out[idx] = float(scarcity_bonus[idx]) if eligible_slot[idx] else 0.0
                drag_out[idx] = float(ovs_drag[idx]) if eligible_slot[idx] else 0.0
                gap_out[idx] = float(best_gap_score[idx])
                role_out.append(best_role[idx])
                source_out.append("dynamic_state_fallback")
    else:
        mrar_out = dyn_mrar
        msd_out = dyn_msd
        xi_out = np.where(eligible_slot, xi_upgrade, 0.0)
        ins_out = np.where(eligible_slot, depth_ins, 0.0)
        sc_out = np.where(eligible_slot, scarcity_bonus, 0.0)
        drag_out = np.where(eligible_slot, ovs_drag, 0.0)
        gap_out = best_gap_score
        role_out = best_role
        source_out = ["dynamic_state_updated"] * len(df)

    out = pd.DataFrame(
        {
            "candidate_key": df["candidate_key"].values,
            "eligible_slot": eligible_slot,
            "marginal_rar_mean": np.round(mrar_out, 3),
            "marginal_rar_sd": np.round(msd_out, 3),
            "marginal_rar_p25": np.round(mrar_out - 0.6745 * msd_out, 3),
            "marginal_rar_p75": np.round(mrar_out + 0.6745 * msd_out, 3),
            "xi_upgrade_rar": np.round(xi_out, 3),
            "depth_insurance_rar": np.round(ins_out, 3),
            "scarcity_mitigation_rar": np.round(sc_out, 3),
            "overseas_crowding_drag_rar": np.round(drag_out, 3),
            "best_gap_role": role_out,
            "role_gap_score": np.round(gap_out, 4),
            "marginal_value_source": source_out,
        }
    )
    return out


@dataclass
class WTPBundle:
    """Chronologically calibrated WTP predictions, anchor comparisons, and validation metrics."""

    wtp_df: pd.DataFrame
    wtp_validation_df: pd.DataFrame
    season_calibrators: dict[int, dict[str, Any]]


def _anchor_valuations_2024(
    mrar: np.ndarray,
    rpw: np.ndarray,
    lpw_d: np.ndarray,
    lpw_e: np.ndarray,
    base_price_2024: np.ndarray,
    purse_per_need_2024: np.ndarray,
    league_mean_purse_per_need_2024: float,
    role_gap_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute distinct B3.1 Model D and Model E economic anchor WTPs in 2024 INR lakhs.

    - Model D Anchor: Full-roster average shadow value (marginal_rar / RPW * lpw_d) modulated by
      franchise liquidity ratio (capped cleanly in [0.55, 1.35]) so cash-poor vs deep-purse teams
      differ meaningfully without altering intrinsic cricketing WAR.
    - Model E Anchor: Marginal clearing-price slope (base_price_2024 + (lpw_e / RPW) * max(mrar, 0) * gap_mult).
    """
    mwar_pos = np.maximum(mrar, 0.0) / np.maximum(rpw, 1.0)
    liq_ratio = np.clip(
        purse_per_need_2024 / max(league_mean_purse_per_need_2024, 50.0),
        0.55,
        1.35,
    )
    scarcity_mult = 1.0 + 0.25 * np.clip(role_gap_score, 0.0, 1.2)
    anchor_d_2024 = base_price_2024 + (mwar_pos * lpw_d * liq_ratio * scarcity_mult)
    anchor_e_2024 = base_price_2024 + (mwar_pos * lpw_e * (1.0 + 0.20 * np.clip(role_gap_score, 0.0, 1.2)))
    return np.maximum(anchor_d_2024, base_price_2024), np.maximum(anchor_e_2024, base_price_2024)


def _apply_calibrator_to_rows(
    df_eval: pd.DataFrame,
    cal: dict[str, Any],
    budget_cap_nominal: np.ndarray,
) -> pd.DataFrame:
    """Apply a fitted < t calibrator cleanly to produce real 2024 & nominal INR WTP intervals."""
    mrar = df_eval["marginal_rar_mean"].to_numpy(dtype=float)
    msd = df_eval["marginal_rar_sd"].to_numpy(dtype=float)
    rpw = df_eval["runs_per_win"].to_numpy(dtype=float)
    lpw_d = df_eval["lpw_2024_model_d"].to_numpy(dtype=float)
    lpw_e = df_eval["lpw_2024_model_e"].to_numpy(dtype=float)
    cpi_f = np.maximum(df_eval["cpi_inflation_factor_2024"].to_numpy(dtype=float), 0.1)
    bp_nom = df_eval["base_price_lakh"].to_numpy(dtype=float)
    bp_2024 = bp_nom * cpi_f
    elig = df_eval["eligible_slot"].astype(bool).to_numpy()
    gap = df_eval["role_gap_score"].to_numpy(dtype=float)
    p_need_2024 = df_eval["team_purse_per_need_2024"].to_numpy(dtype=float)
    lg_mean_2024 = float(cal.get("league_mean_purse_per_need_2024") or np.nanmedian(p_need_2024) or 250.0)

    anch_d_2024, anch_e_2024 = _anchor_valuations_2024(
        mrar, rpw, lpw_d, lpw_e, bp_2024, p_need_2024, lg_mean_2024, gap
    )
    anch_d_nom = anch_d_2024 / cpi_f
    anch_e_nom = anch_e_2024 / cpi_f

    if cal["model"] is None:
        # Strict cold-year fallback (2021 has no prior < t BFF franchise buys): pure Model E marginal slope
        central_2024 = anch_e_2024.copy()
        cons_2024 = np.maximum(bp_2024, central_2024 * 0.50)
        aggr_2024 = np.maximum(central_2024, central_2024 * 2.00)
        sd_mult = 0.60
    else:
        X = np.column_stack(
            [
                np.log1p(np.maximum(anch_d_2024, 1.0)),
                np.log1p(np.maximum(anch_e_2024, 1.0)),
                np.log1p(np.maximum(bp_2024, 1.0)),
                np.log1p(np.maximum(p_need_2024, 10.0)),
                np.clip(gap, 0.0, 1.5),
                df_eval["is_mega_num"].to_numpy(dtype=float),
                df_eval["is_overseas"].astype(float).to_numpy(),
                df_eval["is_rankable_cricketing"].astype(float).to_numpy(),
            ]
        )
        Xs = cal["scaler"].transform(X)
        pred_log = np.clip(cal["model"].predict(Xs), np.log1p(bp_2024), np.log1p(2800.0))
        central_2024 = np.maximum(bp_2024, np.expm1(pred_log))

        # Calibrated empirical OOS quantile interval combined with skill downside (p25 RAR)
        mrar_p25 = df_eval["marginal_rar_p25"].to_numpy(dtype=float)
        anch_d_p25, anch_e_p25 = _anchor_valuations_2024(
            mrar_p25, rpw, lpw_d, lpw_e, bp_2024, p_need_2024, lg_mean_2024, gap
        )
        X_p25 = np.column_stack(
            [
                np.log1p(np.maximum(anch_d_p25, 1.0)),
                np.log1p(np.maximum(anch_e_p25, 1.0)),
                np.log1p(np.maximum(bp_2024, 1.0)),
                np.log1p(np.maximum(p_need_2024, 10.0)),
                np.clip(gap, 0.0, 1.5),
                df_eval["is_mega_num"].to_numpy(dtype=float),
                df_eval["is_overseas"].astype(float).to_numpy(),
                df_eval["is_rankable_cricketing"].astype(float).to_numpy(),
            ]
        )
        log_cons = np.clip(cal["model"].predict(cal["scaler"].transform(X_p25)), np.log1p(bp_2024), pred_log)
        z_lo = float(cal.get("q_lo10_abs", 0.70))
        z_hi = float(cal.get("q_hi90_pos", 0.65))
        cons_2024 = np.maximum(bp_2024, np.expm1(np.maximum(np.log1p(bp_2024), np.minimum(log_cons, pred_log) - 0.50 * z_lo)))
        aggr_2024 = np.maximum(central_2024, np.expm1(np.minimum(np.log1p(3000.0), pred_log + z_hi)))
        sd_mult = float(np.clip(np.exp(0.5 * (z_lo + z_hi)) - 1.0, 0.25, 1.50))

    central_nom = central_2024 / cpi_f
    cons_nom = cons_2024 / cpi_f
    aggr_nom = aggr_2024 / cpi_f

    # Hard budget feasibility ceiling & valid IPL bid-increment rounding
    # If budget_max < base_price or ineligible slot -> rational bid ceiling is 0.0
    can_meet_bp = elig & (budget_cap_nominal >= bp_nom)
    raw_cap_nom = np.minimum(central_nom, budget_cap_nominal)
    max_bid_nom = np.array(
        [
            floor_to_ipl_bid_increment(v, min_floor_lakh=bp) if ok else 0.0
            for v, bp, ok in zip(raw_cap_nom, bp_nom, can_meet_bp)
        ],
        dtype=float,
    )
    max_bid_2024 = np.round(max_bid_nom * cpi_f, 2)

    out = pd.DataFrame(
        {
            "wtp_anchor_model_d_2024_lakh": np.where(elig, np.round(anch_d_2024, 2), 0.0),
            "wtp_anchor_model_d_nominal_lakh": np.where(elig, np.round(anch_d_nom, 2), 0.0),
            "wtp_anchor_model_e_2024_lakh": np.where(elig, np.round(anch_e_2024, 2), 0.0),
            "wtp_anchor_model_e_nominal_lakh": np.where(elig, np.round(anch_e_nom, 2), 0.0),
            "wtp_calibrated_central_2024_lakh": np.where(elig, np.round(central_2024, 2), 0.0),
            "wtp_calibrated_central_nominal_lakh": np.where(elig, np.round(central_nom, 2), 0.0),
            "wtp_conservative_2024_lakh": np.where(elig, np.round(cons_2024, 2), 0.0),
            "wtp_conservative_nominal_lakh": np.where(elig, np.round(cons_nom, 2), 0.0),
            "wtp_aggressive_2024_lakh": np.where(elig, np.round(aggr_2024, 2), 0.0),
            "wtp_aggressive_nominal_lakh": np.where(elig, np.round(aggr_nom, 2), 0.0),
            "wtp_ci_lower_80_nominal_lakh": np.where(elig, np.round(cons_nom, 2), 0.0),
            "wtp_ci_upper_80_nominal_lakh": np.where(elig, np.round(aggr_nom, 2), 0.0),
            "budget_max_bid_nominal_lakh": np.round(budget_cap_nominal, 2),
            "max_rational_bid_nominal_lakh": max_bid_nom,
            "max_rational_bid_2024_lakh": max_bid_2024,
            "wtp_uncertainty_sd_pct": round(sd_mult, 3),
            "wtp_calibration_regime": str(cal["regime"]),
        }
    )
    return out


def score_dynamic_franchise_wtp(
    candidates_df: pd.DataFrame,
    live_state: dict[str, Any],
    calibrator: dict[str, Any],
    ec_pre_auction_map: dict[str, Any] | None = None,
    use_static_ec_when_unchanged: bool = False,
) -> pd.DataFrame:
    """Recompute dynamic franchise marginal RAR and calibrated WTP at current live auction state."""
    dyn = compute_dynamic_player_franchise_marginal_rar(
        candidates_df=candidates_df,
        live_state=live_state,
        ec_pre_auction_map=ec_pre_auction_map,
        use_static_ec_when_unchanged=use_static_ec_when_unchanged,
    )
    if dyn.empty:
        return pd.DataFrame()

    need_slots = max(int(live_state["remaining_min_required"]), int(live_state["remaining_slots"]) * 0.5, 1.0)
    merged = candidates_df[
        [
            "candidate_key",
            "player_id",
            "player_name",
            "playing_season",
            "auction_type",
            "pool_cohort",
            "is_rankable_cricketing",
            "is_overseas",
            "is_wicketkeeper",
            "base_price_lakh",
            "cpi_inflation_factor_2024",
            "runs_per_win",
            "lpw_2024_model_d",
            "lpw_2024_model_e",
        ]
    ].merge(dyn, on="candidate_key", how="inner")
    merged["is_mega_num"] = (merged["auction_type"] == "mega").astype(float)
    cpi = np.maximum(merged["cpi_inflation_factor_2024"].to_numpy(dtype=float), 0.1)
    merged["team_purse_per_need_2024"] = float(live_state["remaining_purse_lakh"]) * cpi / float(need_slots)
    bcap = np.full(len(merged), float(live_state["budget_max_bid_lakh"]), dtype=float)
    wtp_cols = _apply_calibrator_to_rows(merged, calibrator, bcap)
    return pd.concat([merged.reset_index(drop=True), wtp_cols.reset_index(drop=True)], axis=1)


_ROLE_NAMES_ORDER = list(SQUAD_BALANCE_TARGETS.keys())
_ROLE_COLS_ORDER = [SQUAD_BALANCE_TARGETS[r][0] for r in _ROLE_NAMES_ORDER]


def score_single_candidate_dynamic(
    lot_row: pd.Series | dict[str, Any],
    live_state: dict[str, Any],
    calibrator: dict[str, Any],
) -> dict[str, Any]:
    """Fast scalar/NumPy equivalent of `score_dynamic_franchise_wtp` for 1 lot (exact formula parity)."""
    rem_slots = int(live_state["remaining_slots"])
    rem_ovs = int(live_state["remaining_overseas_slots"])
    h_xi = float(live_state["h_xi_11"])
    h_ovs4 = float(live_state["h_ovs_4"])
    role_gaps: dict[str, float] = live_state["role_gaps"]

    uncond_rar = float(lot_row.get("uncond_total_rar_mean", -3.0) if lot_row.get("uncond_total_rar_mean") is not None else -3.0)
    if not np.isfinite(uncond_rar):
        uncond_rar = -3.0
    uncond_sd = float(lot_row.get("uncond_total_rar_sd", 8.0) if lot_row.get("uncond_total_rar_sd") is not None else 8.0)
    if not np.isfinite(uncond_sd):
        uncond_sd = 8.0
    p_app_raw = float(lot_row.get("prob_appear_mean", 0.15) if lot_row.get("prob_appear_mean") is not None else 0.15)
    p_app = float(np.clip(p_app_raw if np.isfinite(p_app_raw) else 0.15, 0.02, 0.99))
    is_ovs = bool(lot_row.get("is_overseas", False))
    is_wk = bool(lot_row.get("is_wicketkeeper", False))
    cond_ovs = float(lot_row.get("cond_overs_mean", 0.0) if lot_row.get("cond_overs_mean") is not None else 0.0)
    if not np.isfinite(cond_ovs):
        cond_ovs = 0.0

    best_gap_score = -1.0
    best_role = _ROLE_NAMES_ORDER[0]
    sum_gap_score = 0.0
    for r_name, col in zip(_ROLE_NAMES_ORDER, _ROLE_COLS_ORDER):
        w_val = 1.0 if (col == "is_wicketkeeper" and is_wk) else (0.0 if col == "is_wicketkeeper" else float(lot_row.get(col, 0.0) or 0.0))
        if not np.isfinite(w_val):
            w_val = 0.0
        wg = w_val * float(role_gaps.get(r_name, 0.0))
        sum_gap_score += wg
        if wg > best_gap_score:
            best_gap_score = wg
            best_role = r_name

    sq_size = int(live_state["squad_size"])
    n_ovs = int(live_state["overseas_count"])
    vacancy_mult = 0.85 if sq_size < 11 else float(np.clip(0.35 + 0.55 * best_gap_score, 0.25, 0.90))
    eff_hurdle = max(h_xi, h_ovs4) if (is_ovs and n_ovs >= 4) else h_xi
    ovs_drag = max(0.0, h_ovs4 - h_xi) * 0.45 * p_app if (is_ovs and n_ovs >= 4) else 0.0

    bowl_boost = 0.25 if (cond_ovs >= 10.0 and int(live_state["viable_bowlers_count"]) < 6) else 0.0
    wk_boost = 0.35 if (is_wk and role_gaps.get("wicketkeeper", 0.0) >= 0.4) else 0.0
    z_hurdle = (uncond_rar - eff_hurdle) / max(uncond_sd * 0.75, 4.0) + bowl_boost + wk_boost
    p_xi_live = float(np.clip(0.10 + 0.85 / (1.0 + np.exp(-z_hurdle)) * max(p_app, 0.35), 0.04, 0.96))

    xi_upgrade = p_xi_live * max(0.0, uncond_rar - eff_hurdle) + vacancy_mult * max(0.0, best_gap_score) * 4.5
    depth_ins = 0.20 * max(0.0, uncond_rar + 3.0) * (1.0 - 0.5 * p_xi_live)
    scarcity_bonus = (6.0 * best_gap_score + 2.5 * min(sum_gap_score, 1.5)) * max(p_app, 0.20)
    eligible_slot = (rem_slots >= 1) and ((not is_ovs) or (rem_ovs >= 1))

    mrar = round(float(xi_upgrade + depth_ins + scarcity_bonus - ovs_drag), 3) if eligible_slot else 0.0
    msd = round(float(np.sqrt((p_xi_live * uncond_sd) ** 2 + 12.0)), 3) if eligible_slot else 0.0
    mrar_p25 = round(mrar - 0.6745 * msd, 3)

    cpi_f = max(float(lot_row.get("cpi_inflation_factor_2024", 1.0) or 1.0), 0.1)
    bp_nom = float(lot_row.get("base_price_lakh", 30.0) or 30.0)
    bp_2024 = bp_nom * cpi_f
    rpw = max(float(lot_row.get("runs_per_win", 75.0) or 75.0), 1.0)
    lpw_d = float(lot_row.get("lpw_2024_model_d", 2200.0) or 2200.0)
    lpw_e = float(lot_row.get("lpw_2024_model_e", 500.0) or 500.0)
    need_slots = max(int(live_state["remaining_min_required"]), int(live_state["remaining_slots"]) * 0.5, 1.0)
    p_need_2024 = float(live_state["remaining_purse_lakh"]) * cpi_f / float(need_slots)
    lg_mean_2024 = float(calibrator.get("league_mean_purse_per_need_2024") or p_need_2024 or 250.0)
    gap_r = round(float(best_gap_score), 4)
    scarcity_m = 1.0 + 0.25 * float(np.clip(gap_r, 0.0, 1.2))
    liq_r = float(np.clip(p_need_2024 / max(lg_mean_2024, 50.0), 0.55, 1.35))

    mwar_pos = max(mrar, 0.0) / rpw
    anch_d_24 = max(bp_2024, bp_2024 + mwar_pos * lpw_d * liq_r * scarcity_m)
    anch_e_24 = max(bp_2024, bp_2024 + mwar_pos * lpw_e * (1.0 + 0.20 * float(np.clip(gap_r, 0.0, 1.2))))

    is_mega_num = 1.0 if str(lot_row.get("auction_type", "mini")) == "mega" else 0.0
    is_proj_num = 1.0 if bool(lot_row.get("is_rankable_cricketing", True)) else 0.0
    bcap = float(live_state["budget_max_bid_lakh"])

    if calibrator["model"] is None:
        central_24 = anch_e_24
        cons_24 = max(bp_2024, central_24 * 0.50)
        aggr_24 = max(central_24, central_24 * 2.00)
        sd_mult = 0.60
    else:
        mwar_p25 = max(mrar_p25, 0.0) / rpw
        anch_d_p25 = max(bp_2024, bp_2024 + mwar_p25 * lpw_d * liq_r * scarcity_m)
        anch_e_p25 = max(bp_2024, bp_2024 + mwar_p25 * lpw_e * (1.0 + 0.20 * float(np.clip(gap_r, 0.0, 1.2))))
        X_pair = np.array(
            [
                [
                    np.log1p(max(anch_d_24, 1.0)),
                    np.log1p(max(anch_e_24, 1.0)),
                    np.log1p(max(bp_2024, 1.0)),
                    np.log1p(max(p_need_2024, 10.0)),
                    float(np.clip(gap_r, 0.0, 1.5)),
                    is_mega_num,
                    float(is_ovs),
                    is_proj_num,
                ],
                [
                    np.log1p(max(anch_d_p25, 1.0)),
                    np.log1p(max(anch_e_p25, 1.0)),
                    np.log1p(max(bp_2024, 1.0)),
                    np.log1p(max(p_need_2024, 10.0)),
                    float(np.clip(gap_r, 0.0, 1.5)),
                    is_mega_num,
                    float(is_ovs),
                    is_proj_num,
                ],
            ],
            dtype=float,
        )
        preds = calibrator["model"].predict(calibrator["scaler"].transform(X_pair))
        pred_log = float(np.clip(preds[0], np.log1p(bp_2024), np.log1p(2800.0)))
        log_cons = float(np.clip(preds[1], np.log1p(bp_2024), pred_log))
        central_24 = max(bp_2024, float(np.expm1(pred_log)))
        z_lo = float(calibrator.get("q_lo10_abs", 0.70))
        z_hi = float(calibrator.get("q_hi90_pos", 0.65))
        cons_24 = max(bp_2024, float(np.expm1(max(np.log1p(bp_2024), min(log_cons, pred_log) - 0.50 * z_lo))))
        aggr_24 = max(central_24, float(np.expm1(min(np.log1p(3000.0), pred_log + z_hi))))
        sd_mult = float(np.clip(np.exp(0.5 * (z_lo + z_hi)) - 1.0, 0.25, 1.50))

    central_nom = central_24 / cpi_f if eligible_slot else 0.0
    cons_nom = cons_24 / cpi_f if eligible_slot else 0.0
    aggr_nom = aggr_24 / cpi_f if eligible_slot else 0.0
    anch_d_nom = anch_d_24 / cpi_f if eligible_slot else 0.0
    anch_e_nom = anch_e_24 / cpi_f if eligible_slot else 0.0
    max_bid_nom = (
        floor_to_ipl_bid_increment(min(central_nom, bcap), min_floor_lakh=bp_nom)
        if (eligible_slot and bcap >= bp_nom)
        else 0.0
    )

    return {
        "eligible_slot": eligible_slot,
        "best_gap_role": best_role,
        "role_gap_score": gap_r,
        "marginal_rar_mean": mrar,
        "marginal_rar_sd": msd,
        "marginal_rar_p25": mrar_p25,
        "xi_upgrade_rar": round(float(xi_upgrade), 3) if eligible_slot else 0.0,
        "depth_insurance_rar": round(float(depth_ins), 3) if eligible_slot else 0.0,
        "scarcity_mitigation_rar": round(float(scarcity_bonus), 3) if eligible_slot else 0.0,
        "overseas_crowding_drag_rar": round(float(ovs_drag), 3) if eligible_slot else 0.0,
        "wtp_anchor_model_d_nominal_lakh": round(anch_d_nom, 2),
        "wtp_anchor_model_e_nominal_lakh": round(anch_e_nom, 2),
        "wtp_calibrated_central_nominal_lakh": round(central_nom, 2),
        "wtp_conservative_nominal_lakh": round(cons_nom, 2),
        "wtp_aggressive_nominal_lakh": round(aggr_nom, 2),
        "budget_max_bid_nominal_lakh": round(bcap, 2),
        "max_rational_bid_nominal_lakh": max_bid_nom,
        "wtp_uncertainty_sd_pct": round(sd_mult, 3),
    }


def calibrate_and_score_wtp_oos(bundle: EngineEPreAuctionBundle) -> WTPBundle:
    """Chronologically calibrate (< auction_year) and score pre-auction WTP across all franchise-seasons."""
    seasons = sorted(bundle.seasons)
    cfg_by_season: dict[int, list[SeasonFranchiseRuleConfig]] = {}
    for cfg in bundle.rule_configs:
        if cfg.eligible_for_optimisation:
            cfg_by_season.setdefault(int(cfg.playing_season), []).append(cfg)

    # Pre-index Engine C pre-auction marginal dict by (season, franchise, player_id)
    ec_idx: dict[tuple[int, str, str], dict[str, Any]] = {}
    if not bundle.ec_marginal_df.empty:
        for r in bundle.ec_marginal_df.itertuples():
            ec_idx[(int(r.playing_season), str(r.franchise_id), str(r.player_id))] = {
                "marginal_rar_mean": r.marginal_rar_mean,
                "marginal_rar_sd": r.marginal_rar_sd,
                "xi_upgrade_rar_mean": r.xi_upgrade_rar_mean,
                "depth_insurance_rar_mean": r.depth_insurance_rar_mean,
                "scarcity_mitigation_rar_mean": r.scarcity_mitigation_rar_mean,
                "overseas_crowding_drag_rar": r.overseas_crowding_drag_rar,
                "best_role_for_franchise": r.best_role_for_franchise,
                "role_gap_score": r.role_gap_score,
            }

    # Build strictly pre-auction (season, franchise, candidate) base state table BEFORE chronological OOS fitting
    base_frames: list[pd.DataFrame] = []
    for yr in seasons:
        cfgs = cfg_by_season.get(yr, [])
        c_yr = bundle.candidates_df[bundle.candidates_df["playing_season"] == yr].copy()
        if not cfgs or c_yr.empty:
            continue
        min_bp = float(REGIME_MIN_BASE_PRICE_LAKH.get(yr, 30.0))
        sq_yr = bundle.pre_auction_squads_df[bundle.pre_auction_squads_df["playing_season"] == yr]

        # League-wide pre-auction liquidity per needed slot
        need_ratios_2024: list[float] = []
        live_states_yr: dict[str, dict[str, Any]] = {}
        for cfg in cfgs:
            sq_tm = sq_yr[sq_yr["franchise_id"] == cfg.franchise_id]
            ls = compute_franchise_live_state_summary(
                sq_tm,
                remaining_purse_lakh=float(cfg.opening_auction_purse_lakh),
                max_squad_size=int(cfg.max_squad_size),
                min_squad_size=int(cfg.min_squad_size),
                max_overseas_squad=int(cfg.max_overseas_squad),
                min_base_price_lakh=min_bp,
            )
            live_states_yr[cfg.franchise_id] = ls
            cpi_yr = float(c_yr["cpi_inflation_factor_2024"].iloc[0])
            n_need = max(ls["remaining_min_required"], ls["remaining_slots"] * 0.5, 1.0)
            need_ratios_2024.append(float(cfg.opening_auction_purse_lakh) * cpi_yr / n_need)
        lg_mean_2024 = float(np.mean(need_ratios_2024)) if need_ratios_2024 else 250.0

        for cfg in cfgs:
            ls = live_states_yr[cfg.franchise_id]
            ec_tm = {
                pid: v for (sy, fm, pid), v in ec_idx.items() if sy == yr and fm == cfg.franchise_id
            }
            dyn = compute_dynamic_player_franchise_marginal_rar(
                c_yr, ls, ec_pre_auction_map=ec_tm, use_static_ec_when_unchanged=True
            )
            m = c_yr[
                [
                    "playing_season",
                    "cutoff_date",
                    "auction_type",
                    "cpi_inflation_factor_2024",
                    "candidate_key",
                    "player_id",
                    "iplt20_player_id",
                    "player_name",
                    "pool_cohort",
                    "projection_status",
                    "is_rankable_cricketing",
                    "is_overseas",
                    "is_wicketkeeper",
                    "base_price_lakh",
                    "base_price_2024_lakh",
                    "runs_per_win",
                    "lpw_2024_model_d",
                    "lpw_2024_model_e",
                    "prior_season_team",
                    "capped_status",
                    "auction_role",
                    "prob_appear_mean",
                ]
            ].merge(dyn, on="candidate_key", how="inner")
            m["franchise_id"] = cfg.franchise_id
            m["opening_auction_purse_lakh"] = float(cfg.opening_auction_purse_lakh)
            m["remaining_slots_pre"] = int(ls["remaining_slots"])
            m["remaining_overseas_slots_pre"] = int(ls["remaining_overseas_slots"])
            m["budget_max_bid_nominal_lakh"] = float(ls["budget_max_bid_lakh"])
            n_need = max(ls["remaining_min_required"], ls["remaining_slots"] * 0.5, 1.0)
            cpi_yr = float(c_yr["cpi_inflation_factor_2024"].iloc[0])
            m["team_purse_per_need_2024"] = float(cfg.opening_auction_purse_lakh) * cpi_yr / n_need
            m["league_mean_purse_per_need_2024"] = lg_mean_2024
            m["is_mega_num"] = float(cfg.auction_type == "mega")
            base_frames.append(m)

    all_base = pd.concat(base_frames, ignore_index=True) if base_frames else pd.DataFrame()
    if all_base.empty:
        return WTPBundle(pd.DataFrame(), pd.DataFrame(), {})

    # Attach held-out SOLD buyer indicator & price strictly for < t training and >= t post-hoc evaluation
    outcomes_sold = bundle.heldout_outcomes_df[
        bundle.heldout_outcomes_df["actual_is_sold"] == 1
    ][
        [
            "playing_season",
            "candidate_key",
            "actual_buyer_team",
            "actual_nominal_price_lakh",
            "actual_real_price_2024_lakh",
            "actual_log_real_price",
        ]
    ].copy()

    all_with_out = all_base.merge(outcomes_sold, on=["playing_season", "candidate_key"], how="left")
    is_actual_buyer = (
        all_with_out["actual_buyer_team"].notna()
        & (all_with_out["franchise_id"] == all_with_out["actual_buyer_team"])
        & all_with_out["actual_real_price_2024_lakh"].notna()
    )
    all_with_out["is_actual_buyer_pair"] = is_actual_buyer

    # Chronological < t training & scoring
    season_calibrators: dict[int, dict[str, Any]] = {}
    scored_frames: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    for yr in seasons:
        te = all_with_out[all_with_out["playing_season"] == yr].copy()
        tr = all_with_out[(all_with_out["playing_season"] < yr) & all_with_out["is_actual_buyer_pair"]].copy()
        lg_mean_yr = float(te["league_mean_purse_per_need_2024"].iloc[0])

        if len(tr) < 25:
            cal: dict[str, Any] = {
                "model": None,
                "scaler": None,
                "q80_log": 0.60,
                "league_mean_purse_per_need_2024": lg_mean_yr,
                "regime": "cold_year_no_prior_bff_buys",
                "n_train": int(len(tr)),
            }
        else:
            ad_tr, ae_tr = _anchor_valuations_2024(
                tr["marginal_rar_mean"].to_numpy(dtype=float),
                tr["runs_per_win"].to_numpy(dtype=float),
                tr["lpw_2024_model_d"].to_numpy(dtype=float),
                tr["lpw_2024_model_e"].to_numpy(dtype=float),
                tr["base_price_2024_lakh"].to_numpy(dtype=float),
                tr["team_purse_per_need_2024"].to_numpy(dtype=float),
                lg_mean_yr,
                tr["role_gap_score"].to_numpy(dtype=float),
            )
            X_tr = np.column_stack(
                [
                    np.log1p(np.maximum(ad_tr, 1.0)),
                    np.log1p(np.maximum(ae_tr, 1.0)),
                    np.log1p(np.maximum(tr["base_price_2024_lakh"].to_numpy(dtype=float), 1.0)),
                    np.log1p(np.maximum(tr["team_purse_per_need_2024"].to_numpy(dtype=float), 10.0)),
                    np.clip(tr["role_gap_score"].to_numpy(dtype=float), 0.0, 1.5),
                    tr["is_mega_num"].to_numpy(dtype=float),
                    tr["is_overseas"].astype(float).to_numpy(),
                    tr["is_rankable_cricketing"].astype(float).to_numpy(),
                ]
            )
            y_tr = tr["actual_log_real_price"].to_numpy(dtype=float)
            scaler = StandardScaler()
            X_trs = scaler.fit_transform(X_tr)
            reg = RidgeCV(alphas=np.array([5.0, 15.0, 40.0, 100.0, 250.0]))
            reg.fit(X_trs, y_tr)
            signed_res = y_tr - reg.predict(X_trs)
            q_lo10 = float(max(-np.quantile(signed_res, 0.12), 0.35))
            q_hi90 = float(np.clip(np.quantile(signed_res, 0.88), 0.45, 0.85))
            cal = {
                "model": reg,
                "scaler": scaler,
                "q_lo10_abs": round(q_lo10, 4),
                "q_hi90_pos": round(q_hi90, 4),
                "league_mean_purse_per_need_2024": lg_mean_yr,
                "regime": "chronological_oos_ridge_calibrated",
                "n_train": int(len(tr)),
            }

        season_calibrators[yr] = cal
        wtp_yr = _apply_calibrator_to_rows(
            te, cal, te["budget_max_bid_nominal_lakh"].to_numpy(dtype=float)
        )
        te_out = pd.concat(
            [te.drop(columns=["budget_max_bid_nominal_lakh"], errors="ignore").reset_index(drop=True), wtp_yr.reset_index(drop=True)],
            axis=1,
        )
        # Drop target outcomes before storing operational WTP frame
        eval_sub = te_out[te_out["is_actual_buyer_pair"]].copy()
        te_clean = te_out.drop(
            columns=["actual_buyer_team", "actual_nominal_price_lakh", "actual_real_price_2024_lakh", "actual_log_real_price", "is_actual_buyer_pair"],
            errors="ignore",
        )
        te_clean["model_version"] = MODEL_VERSION_ENGINE_E
        scored_frames.append(te_clean)

        # Evaluate WTP calibration strictly on realized buyer acquisitions across Model D, Model E, and Calibrated
        if not eval_sub.empty:
            y_real = eval_sub["actual_real_price_2024_lakh"].to_numpy(dtype=float)
            y_nom = eval_sub["actual_nominal_price_lakh"].to_numpy(dtype=float)
            y_log = np.log1p(y_real)
            for tag, c24, cnom in [
                ("anchor_model_d", "wtp_anchor_model_d_2024_lakh", "wtp_anchor_model_d_nominal_lakh"),
                ("anchor_model_e", "wtp_anchor_model_e_2024_lakh", "wtp_anchor_model_e_nominal_lakh"),
                ("calibrated_central_wtp", "wtp_calibrated_central_2024_lakh", "wtp_calibrated_central_nominal_lakh"),
                ("calibrated_conservative_wtp", "wtp_conservative_2024_lakh", "wtp_conservative_nominal_lakh"),
                ("calibrated_aggressive_wtp", "wtp_aggressive_2024_lakh", "wtp_aggressive_nominal_lakh"),
            ]:
                p24 = eval_sub[c24].to_numpy(dtype=float)
                pnom = eval_sub[cnom].to_numpy(dtype=float)
                plog = np.log1p(np.maximum(p24, 0.0))
                rho = float(spearmanr(p24, y_real).statistic) if np.std(p24) > 0 and np.std(y_real) > 0 else np.nan
                pct_below_ceil = float(np.mean(y_nom <= pnom))
                cov80 = float(
                    np.mean(
                        (y_nom >= eval_sub["wtp_ci_lower_80_nominal_lakh"].to_numpy(dtype=float))
                        & (y_nom <= eval_sub["wtp_ci_upper_80_nominal_lakh"].to_numpy(dtype=float))
                    )
                )
                val_rows.append(
                    {
                        "playing_season": yr,
                        "auction_type": str(eval_sub["auction_type"].iloc[0]),
                        "wtp_track": tag,
                        "calibration_regime": cal["regime"],
                        "n_buyer_buys": int(len(eval_sub)),
                        "mae_log_2024": round(float(np.mean(np.abs(y_log - plog))), 4),
                        "mae_real_2024_lakh": round(float(np.mean(np.abs(y_real - p24))), 2),
                        "mae_nominal_lakh": round(float(np.mean(np.abs(y_nom - pnom))), 2),
                        "median_ratio_pred_to_actual": round(float(np.median(p24 / np.maximum(y_real, 1.0))), 3),
                        "spearman_rho": round(rho, 4) if np.isfinite(rho) else np.nan,
                        "pct_actual_within_wtp": round(pct_below_ceil, 4),
                        "interval_coverage_80": round(cov80, 4),
                        "model_version": MODEL_VERSION_ENGINE_E,
                    }
                )

    wtp_df = pd.concat(scored_frames, ignore_index=True) if scored_frames else pd.DataFrame()
    val_df = pd.DataFrame(val_rows)
    return WTPBundle(wtp_df=wtp_df, wtp_validation_df=val_df, season_calibrators=season_calibrators)
