"""B3.1 Comparative Intrinsic Monetary Valuation Models (Models A through E).

Strictly decouples:
- Cricketing Value: expected RAR / WAR / Contribution Index (completely unchanged from Layer A/B).
- Monetary Value: economic valuation per WAR under competing regime assumptions.

No player's own auction price in season t ever enters their intrinsic monetary valuation in season t.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_b3.financial_regimes import MODEL_VERSION_B3_FINANCE

MODEL_LABELS: dict[str, str] = {
    "model_a_b3_baseline": "Model A: Existing B3 Uniform Shadow Price",
    "model_b_cpi_anchored": "Model B: CPI-Only Constant Purchasing Power",
    "model_c_league_spend": "Model C: Uncapped Prior League Expenditure / WAR",
    "model_d_regime_purse": "Model D: Purse-Regime Scaled Shadow Price",
    "model_e_marginal_mkt": "Model E: Empirical Marginal Market Slope (OOS)",
}


def _compute_monetary_conversion_schedule(
    valuations_df: pd.DataFrame,
    auction_df: pd.DataFrame,
    regimes_df: pd.DataFrame,
) -> pd.DataFrame:
    """Derive strictly chronological 2019-2026 Lakh/WAR conversion factors for Models A-E."""
    seasons = sorted(valuations_df["target_season"].astype(str).unique().tolist())
    rpw_by_s = (
        valuations_df.groupby("target_season")["runs_per_win"]
        .first()
        .to_dict()
    )
    model_a_lpw_by_s = (
        valuations_df.groupby("target_season")["implied_2024_lakh_per_war"]
        .first()
        .to_dict()
    )

    reg_by_yr = regimes_df.set_index("auction_year").to_dict(orient="index") if not regimes_df.empty else {}

    # Historical active-pool spend + WAR per season for Model C / D / E (strictly < eval_year)
    season_spend_ratio: dict[int, float] = {}
    for s in seasons:
        yr = int(s)
        c_sub = valuations_df[valuations_df["target_season"].astype(str) == s][
            ["player_id", "uncond_total_rar_mean", "uncond_war_mean", "eligibility_cohort"]
        ].copy()
        a_sub = auction_df[
            (auction_df["auction_year"] == yr)
            & auction_df["record_category"].isin(["SOLD", "RETAINED_EXPLICIT"])
            & auction_df["real_price_2024_lakh"].notna()
            & (auction_df["real_price_2024_lakh"] > 0)
            & auction_df["player_id"].notna()
        ][["player_id", "real_price_2024_lakh"]].drop_duplicates(subset=["player_id"])
        joined = c_sub.merge(a_sub, on="player_id", how="inner")
        if len(joined) >= 15:
            pos_war = float(np.sum(np.maximum(_safe_col(joined, "uncond_war_mean", 0.0), 0.05)))
            tot_spend = float(joined["real_price_2024_lakh"].sum())
            if pos_war > 1.0:
                season_spend_ratio[yr] = tot_spend / pos_war

    # Linked SOLD rows joined with purely ex-ante player WAR/nationality for chronological Model E slope
    sold_exante = auction_df[
        auction_df["is_valid_sold_price"]
        & auction_df["player_id"].notna()
        & auction_df["real_price_2024_lakh"].notna()
    ][["player_id", "auction_year", "real_price_2024_lakh", "nationality"]].drop_duplicates(
        subset=["player_id", "auction_year"]
    )
    sold_joined = sold_exante.merge(
        valuations_df[["player_id", "target_season", "uncond_war_mean", "pre_cutoff_discipline"]].assign(
            auction_year=lambda d: d["target_season"].astype(int)
        ),
        on=["player_id", "auction_year"],
        how="inner",
    )

    # Anchor for Model B (pure CPI-only baseline derived strictly before 2019 eval period)
    cpi_anchor_2024_lpw = float(model_a_lpw_by_s.get("2019", 1000.0))

    sched_rows: list[dict[str, Any]] = []
    for s in seasons:
        yr = int(s)
        reg = reg_by_yr.get(yr, {})
        infl = float(reg.get("cpi_inflation_factor_2024", 1.0))
        rpw = float(rpw_by_s.get(s, 83.0))
        purse_real_t = float(reg.get("official_purse_per_team_2024_lakh", 10000.0))
        auc_type_t = str(reg.get("auction_type", "mini"))

        lpw_a = float(model_a_lpw_by_s.get(s, 1200.0))
        lpw_b = cpi_anchor_2024_lpw  # strictly constant in real 2024 INR

        # Strictly prior (< yr) uncapped expenditure ratios
        prior_yrs = sorted(y for y in season_spend_ratio if y < yr)
        prior_ratios = [season_spend_ratio[y] for y in prior_yrs]
        if prior_ratios:
            lpw_c = float(np.median(prior_ratios))
            prior_purses_real = [
                float(reg_by_yr[y].get("official_purse_per_team_2024_lakh", purse_real_t))
                for y in prior_yrs
                if y in reg_by_yr
            ]
            avg_prior_purse_real = float(np.mean(prior_purses_real)) if prior_purses_real else purse_real_t
            purse_ratio = purse_real_t / max(avg_prior_purse_real, 1000.0)
            # Budget-constrained purse scaling (damped elasticity = 1.0 full proportional vs historical mean purse)
            lpw_d = float(lpw_c * purse_ratio)
        else:
            # 2019 seed: compute pre-2019 baseline from 2014-2018 sold spend without clip
            pre19 = auction_df[
                (auction_df["auction_year"] >= 2014)
                & (auction_df["auction_year"] < yr)
                & auction_df["record_category"].isin(["SOLD", "RETAINED_EXPLICIT"])
                & auction_df["real_price_2024_lakh"].notna()
            ].groupby("auction_year")["real_price_2024_lakh"].sum()
            seed_c = float(pre19.mean() / 35.0) if not pre19.empty else lpw_a
            lpw_c = seed_c
            # Real 2019 purse (8200 * 1.317 = 10,801 L) vs 2018 purse (8000 * 1.358 = 10,864 L) -> ratio ~0.994
            lpw_d = seed_c * (purse_real_t / 10864.0) if purse_real_t > 0 else seed_c
            purse_ratio = purse_real_t / 10864.0

        # Model E: Strictly chronological (< yr) empirical marginal $/WAR slope
        sj_tr = sold_joined[sold_joined["auction_year"] < yr].copy()
        if len(sj_tr) >= 35:
            sj_tr["is_overseas"] = (sj_tr["nationality"] == "Overseas").astype(float)
            sj_tr["is_mega"] = sj_tr["auction_year"].isin({2018, 2022, 2025}).astype(float)
            sj_tr["purse_real"] = [
                float(reg_by_yr.get(int(y), {}).get("official_purse_per_team_2024_lakh", 10000.0))
                for y in sj_tr["auction_year"]
            ]
            # Control for overseas premium, baseline purse level, and discipline fixed effects
            # so beta_war estimates purely incremental market INR paid per +1 expected WAR.
            X_cols = [
                _safe_col(sj_tr, "uncond_war_mean", 0.0),
                sj_tr["is_overseas"].to_numpy(dtype=float),
                sj_tr["is_mega"].to_numpy(dtype=float),
                (sj_tr["purse_real"].to_numpy(dtype=float) - 10000.0) / 1000.0,
            ]
            for d_nm in ("batter", "bowler", "all_rounder", "batting_all_rounder", "bowling_all_rounder"):
                X_cols.append((sj_tr["pre_cutoff_discipline"].fillna("unknown") == d_nm).to_numpy(dtype=float))
            X_e = np.column_stack(X_cols)
            y_e = sj_tr["real_price_2024_lakh"].to_numpy(dtype=float)
            reg_e = Ridge(alpha=5.0)
            reg_e.fit(X_e, y_e)
            raw_marginal_slope = float(reg_e.coef_[0])
            tr_mean_purse = float(sj_tr["purse_real"].mean())
            lpw_e = float(np.clip(raw_marginal_slope * (purse_real_t / max(tr_mean_purse, 1000.0)), 250.0, 2000.0))
            intercept_e = float(reg_e.intercept_)
        else:
            # 2019 fallback: prior 2014-2018 cannot observe pre-season WAR; anchor conservatively to Model B/C * 0.70 marginal share
            lpw_e = round(lpw_b * 0.70, 2)
            raw_marginal_slope = lpw_e
            intercept_e = 120.0

        sched_rows.append(
            {
                "target_season": s,
                "auction_year": yr,
                "auction_type": auc_type_t,
                "cpi_inflation_factor_2024": round(infl, 6),
                "runs_per_win": round(rpw, 2),
                "official_purse_per_team_2024_lakh": round(purse_real_t, 2),
                "purse_regime_ratio": round(float(purse_ratio), 4),
                "lpw_2024_model_a": round(lpw_a, 2),
                "lpw_2024_model_b": round(lpw_b, 2),
                "lpw_2024_model_c": round(lpw_c, 2),
                "lpw_2024_model_d": round(lpw_d, 2),
                "lpw_2024_model_e": round(lpw_e, 2),
                "lpw_nom_model_a": round(lpw_a / infl, 2),
                "lpw_nom_model_b": round(lpw_b / infl, 2),
                "lpw_nom_model_c": round(lpw_c / infl, 2),
                "lpw_nom_model_d": round(lpw_d / infl, 2),
                "lpw_nom_model_e": round(lpw_e / infl, 2),
                "raw_marginal_slope_e": round(raw_marginal_slope, 2),
                "intercept_e_2024_lakh": round(intercept_e, 2),
                "n_prior_sold_obs_e": int(len(sj_tr)),
            }
        )

    return pd.DataFrame(sched_rows)


def build_comparative_monetary_valuations(
    valuations_df: pd.DataFrame,
    auction_df: pd.DataFrame,
    regimes_df: pd.DataFrame,
    price_preds_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Generate Models A-E monetary valuations side-by-side while keeping RAR/WAR unchanged."""
    if valuations_df.empty:
        return {
            "monetary_regime_valuations": pd.DataFrame(),
            "monetary_model_comparison": pd.DataFrame(),
        }

    sched = _compute_monetary_conversion_schedule(valuations_df, auction_df, regimes_df)
    s_map = sched.set_index("target_season").to_dict(orient="index")

    out = valuations_df[
        [
            "player_id",
            "player_name",
            "target_season",
            "cutoff_date",
            "eligibility_cohort",
            "pre_cutoff_discipline",
            "pre_cutoff_bat_role",
            "pre_cutoff_bowl_role",
            "prob_appear_mean",
            "uncond_total_rar_mean",
            "uncond_total_rar_sd",
            "uncond_total_rar_p25_bench",
            "uncond_total_rar_zero_bench",
            "runs_per_win",
            "uncond_war_mean",
            "uncond_war_sd",
            "uncond_war_p10",
            "uncond_war_p90",
            "intrinsic_contribution_index",
            "actual_total_rar",
            "actual_total_war",
            "contribution_reliability",
        ]
    ].copy()

    out["auction_year"] = out["target_season"].astype(int)
    out["cpi_inflation_factor_2024"] = out["target_season"].map(lambda s: s_map[str(s)]["cpi_inflation_factor_2024"])
    out["official_purse_per_team_2024_lakh"] = out["target_season"].map(
        lambda s: s_map[str(s)]["official_purse_per_team_2024_lakh"]
    )
    out["auction_type"] = out["target_season"].map(lambda s: s_map[str(s)]["auction_type"])

    war = _safe_col(out, "uncond_war_mean", 0.0)
    war_sd = _safe_col(out, "uncond_war_sd", 0.0)
    infl = _safe_col(out, "cpi_inflation_factor_2024", 1.0)

    suffix_map = {
        "model_a": "lpw_2024_model_a",
        "model_b": "lpw_2024_model_b",
        "model_c": "lpw_2024_model_c",
        "model_d": "lpw_2024_model_d",
        "model_e": "lpw_2024_model_e",
    }
    for m_key, lpw_col in suffix_map.items():
        lpw_vec = out["target_season"].map(lambda s: s_map[str(s)][lpw_col]).to_numpy(dtype=float)
        out[f"lpw_2024_{m_key}"] = np.round(lpw_vec, 2)
        out[f"val_2024_lakh_{m_key}"] = np.round(war * lpw_vec, 2)
        out[f"val_2024_sd_{m_key}"] = np.round(war_sd * lpw_vec, 2)
        out[f"val_nominal_lakh_{m_key}"] = np.round((war * lpw_vec) / np.maximum(infl, 0.1), 2)
    out["model_version"] = MODEL_VERSION_B3_FINANCE

    # --- Comparative Validation & Sensitivity Ledger ---
    comp_rows: list[dict[str, Any]] = []

    # 1. Schedule & Macro Pool Stability Metrics by Model x Season
    for r in sched.itertuples():
        s_str = str(r.target_season)
        act_sub = out[(out["target_season"] == s_str) & (out["eligibility_cohort"] == "active_ipl_pool")]
        for m_key, m_label in MODEL_LABELS.items():
            short_k = m_key[:7]  # model_a .. model_e
            lpw_24 = float(getattr(r, f"lpw_2024_{short_k}"))
            lpw_nom = float(getattr(r, f"lpw_nom_{short_k}"))
            v_vec = _safe_col(act_sub, f"val_2024_lakh_{short_k}", 0.0)
            comp_rows.append(
                {
                    "comparison_scope": "seasonal_schedule",
                    "auction_year": int(r.auction_year),
                    "auction_type": str(r.auction_type),
                    "model_key": m_key,
                    "model_label": m_label,
                    "lpw_2024_lakh": lpw_24,
                    "lpw_nominal_lakh": lpw_nom,
                    "active_pool_mean_val_2024_lakh": round(float(np.mean(v_vec)), 2) if len(v_vec) else np.nan,
                    "active_pool_p90_val_2024_lakh": round(float(np.quantile(v_vec, 0.90)), 2) if len(v_vec) else np.nan,
                    "active_pool_pos_sum_cr": round(float(np.sum(np.maximum(v_vec, 0.0)) / 100.0), 2),
                    "spearman_vs_model_a": np.nan,
                    "top20_jaccard_vs_model_a": np.nan,
                    "spearman_vs_actual_sold": np.nan,
                    "ht_k10_precision_pos_rar": np.nan,
                    "ht_k10_rar_per_crore": np.nan,
                    "model_version": MODEL_VERSION_B3_FINANCE,
                }
            )

    # 2. Overall Stability, Realized Price Alignment & Hidden-Talent Top-10 Comparison across Models A-E
    p_gbr = (
        price_preds_df[price_preds_df["model_name"] == "model_price_gbr"]
        .drop_duplicates(subset=["player_id", "target_season"])[
            ["player_id", "target_season", "record_category", "actual_real_price_2024_lakh", "predicted_price_2024_lakh"]
        ]
        if not price_preds_df.empty
        else pd.DataFrame()
    )
    eval_df = out.merge(p_gbr, on=["player_id", "target_season"], how="left") if not p_gbr.empty else out.copy()
    cand = out[
        (out["eligibility_cohort"] == "active_ipl_pool") | (_safe_col(out, "prob_appear_mean", 0.0) >= 0.02)
    ].copy()
    sold_sub = eval_df[
        (eval_df.get("record_category", "") == "SOLD")
        & eval_df.get("actual_real_price_2024_lakh", pd.Series(np.nan)).notna()
    ].copy()

    base_top20 = {
        (str(s), str(pid))
        for s, grp in cand.groupby("target_season")
        for pid in grp.sort_values("val_2024_lakh_model_a", ascending=False).head(20)["player_id"]
    }

    for m_key, m_label in MODEL_LABELS.items():
        short_k = m_key[:7]
        v_col = f"val_2024_lakh_{short_k}"
        lpw_series = sched[f"lpw_2024_{short_k}"].to_numpy(dtype=float)
        lpw_mean = float(np.mean(lpw_series))
        lpw_sd = float(np.std(lpw_series))

        rho_a = float(spearmanr(cand["val_2024_lakh_model_a"], cand[v_col]).statistic)
        alt_top20 = {
            (str(s), str(pid))
            for s, grp in cand.groupby("target_season")
            for pid in grp.sort_values(v_col, ascending=False).head(20)["player_id"]
        }
        jacc_a = len(base_top20 & alt_top20) / max(len(base_top20 | alt_top20), 1)

        if not sold_sub.empty:
            rho_paid = float(spearmanr(sold_sub[v_col], sold_sub["actual_real_price_2024_lakh"]).statistic)
            # Hidden Talent Top-10 picks using surplus = val_model - predicted_price_2024_lakh
            sold_sub["tmp_surplus"] = sold_sub[v_col] - _safe_col(sold_sub, "predicted_price_2024_lakh", 50.0)
            picks = pd.concat(
                [g.sort_values("tmp_surplus", ascending=False).head(10) for _, g in sold_sub.groupby("auction_year")],
                ignore_index=True,
            )
            ht_prec = float((picks["actual_total_rar"] > 0).mean())
            ht_eff = float(picks["actual_total_rar"].sum() / max(picks["actual_real_price_2024_lakh"].sum() / 100.0, 0.01))
        else:
            rho_paid, ht_prec, ht_eff = np.nan, np.nan, np.nan

        comp_rows.append(
            {
                "comparison_scope": "overall_model_comparison",
                "auction_year": 0,
                "auction_type": "all_2019_2026",
                "model_key": m_key,
                "model_label": m_label,
                "lpw_2024_lakh": round(lpw_mean, 2),
                "lpw_nominal_lakh": round(lpw_sd, 2),  # stored as SD across 2019-2026 in overall row
                "active_pool_mean_val_2024_lakh": round(float(cand.loc[cand["eligibility_cohort"] == "active_ipl_pool", v_col].mean()), 2),
                "active_pool_p90_val_2024_lakh": round(float(cand.loc[cand["eligibility_cohort"] == "active_ipl_pool", v_col].quantile(0.90)), 2),
                "active_pool_pos_sum_cr": round(lpw_sd / max(lpw_mean, 1.0), 4),  # CV across seasons
                "spearman_vs_model_a": round(rho_a, 4),
                "top20_jaccard_vs_model_a": round(jacc_a, 4),
                "spearman_vs_actual_sold": round(rho_paid, 4) if np.isfinite(rho_paid) else np.nan,
                "ht_k10_precision_pos_rar": round(ht_prec, 4) if np.isfinite(ht_prec) else np.nan,
                "ht_k10_rar_per_crore": round(ht_eff, 2) if np.isfinite(ht_eff) else np.nan,
                "model_version": MODEL_VERSION_B3_FINANCE,
            }
        )

    # 3. Regime-Aware Sensitivity Tests (Model D under RPW / replacement / regime assumptions)
    rpw = _safe_col(cand, "runs_per_win", 83.0)
    lpw_d_cand = _safe_col(cand, "lpw_2024_model_d", 1200.0)
    base_d = _safe_col(cand, "val_2024_lakh_model_d", 0.0)
    d_top20 = {
        (str(s), str(pid))
        for s, grp in cand.groupby("target_season")
        for pid in grp.sort_values("val_2024_lakh_model_d", ascending=False).head(20)["player_id"]
    }
    sens_cases = [
        ("model_d_baseline", base_d),
        ("model_d_rpw_65", (_safe_col(cand, "uncond_total_rar_mean", 0.0) / 65.0) * lpw_d_cand),
        ("model_d_rpw_95", (_safe_col(cand, "uncond_total_rar_mean", 0.0) / 95.0) * lpw_d_cand),
        ("model_d_repl_p25", (_safe_col(cand, "uncond_total_rar_p25_bench", 0.0) / np.maximum(rpw, 1.0)) * lpw_d_cand),
        ("model_d_repl_zero", (_safe_col(cand, "uncond_total_rar_zero_bench", 0.0) / np.maximum(rpw, 1.0)) * lpw_d_cand),
        ("model_d_purse_elasticity_0.5", _safe_col(cand, "val_2024_lakh_model_c", 0.0) * 0.5 + base_d * 0.5),
    ]
    for sc_key, alt_v in sens_cases:
        cand["alt_v_tmp"] = alt_v
        alt_20 = {
            (str(s), str(pid))
            for s, grp in cand.groupby("target_season")
            for pid in grp.sort_values("alt_v_tmp", ascending=False).head(20)["player_id"]
        }
        rho_d = float(spearmanr(base_d, alt_v).statistic) if np.std(alt_v) > 0 else 0.0
        jacc_d = len(d_top20 & alt_20) / max(len(d_top20 | alt_20), 1)
        comp_rows.append(
            {
                "comparison_scope": "regime_sensitivity",
                "auction_year": 0,
                "auction_type": "all_2019_2026",
                "model_key": sc_key,
                "model_label": sc_key,
                "lpw_2024_lakh": round(float(np.mean(lpw_d_cand)), 2),
                "lpw_nominal_lakh": round(float(np.mean(np.abs(alt_v - base_d))), 2),
                "active_pool_mean_val_2024_lakh": round(float(np.mean(alt_v)), 2),
                "active_pool_p90_val_2024_lakh": round(float(np.quantile(alt_v, 0.90)), 2),
                "active_pool_pos_sum_cr": np.nan,
                "spearman_vs_model_a": round(rho_d, 4),  # vs model_d_baseline for sensitivity rows
                "top20_jaccard_vs_model_a": round(jacc_d, 4),
                "spearman_vs_actual_sold": np.nan,
                "ht_k10_precision_pos_rar": np.nan,
                "ht_k10_rar_per_crore": np.nan,
                "model_version": MODEL_VERSION_B3_FINANCE,
            }
        )

    return {
        "monetary_regime_valuations": out,
        "monetary_model_comparison": pd.DataFrame(comp_rows),
    }
