"""Layer D: Market mispricing, hidden-talent retrospective backtest, and Engine B3 orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from scout11.config import PROCESSED_DIR, RAW_DIR
from scout11.engine_b2.dataset import build_forecast_features
from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_b3.audit import MODEL_VERSION_ENGINE_B3, build_auction_training_data
from scout11.engine_b3.contribution import build_ex_ante_contributions
from scout11.engine_b3.financial_regimes import build_franchise_and_league_finances
from scout11.engine_b3.market_model import run_auction_price_backtest
from scout11.engine_b3.monetary_models import build_comparative_monetary_valuations
from scout11.engine_b3.valuation import build_intrinsic_valuations, run_valuation_sensitivity

Z_80 = 1.2815515655446004


def build_mispricing_and_backtest(
    valuations_df: pd.DataFrame,
    price_preds_df: pd.DataFrame,
    auction_val_df: pd.DataFrame,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Compare independent intrinsic values vs market price predictions and evaluate hidden-talent discovery."""
    if valuations_df.empty or price_preds_df.empty:
        return {"player_market_mispricing": pd.DataFrame(), "hidden_talent_validation": pd.DataFrame()}

    # Select best out-of-sample price model strictly by overall log MAE
    price_ov = auction_val_df[
        (auction_val_df["layer"] == "layer_c_market_price") & (auction_val_df["slice_type"] == "overall")
    ]
    best_price_model = (
        str(price_ov.sort_values("mae_log", ascending=True).iloc[0]["model_name"])
        if not price_ov.empty
        else "model_price_ridge"
    )

    p_best = price_preds_df[price_preds_df["model_name"] == best_price_model].drop_duplicates(
        subset=["player_id", "target_season"]
    )

    merged = valuations_df.merge(
        p_best[
            [
                "player_id",
                "target_season",
                "auction_year",
                "record_category",
                "model_name",
                "actual_real_price_2024_lakh",
                "actual_log_real_price",
                "predicted_log_real_price",
                "predicted_price_2024_lakh",
                "pred_price_ci_lower_80",
                "pred_price_ci_upper_80",
            ]
        ].rename(columns={"model_name": "price_model_selected"}),
        on=["player_id", "target_season"],
        how="inner",
    )

    # Propagate Monte Carlo uncertainty: intrinsic value vs predicted log-price
    rng = np.random.default_rng(seed)
    int_mu = _safe_col(merged, "intrinsic_value_2024_lakh_mean", 0.0)
    int_sd = np.maximum(_safe_col(merged, "intrinsic_value_2024_lakh_sd", 100.0), 10.0)
    log_p_mu = _safe_col(merged, "predicted_log_real_price", 4.5)
    # Approximate log SD from 80% price bounds
    lo_l = np.log1p(np.maximum(_safe_col(merged, "pred_price_ci_lower_80", 20.0), 1.0))
    hi_l = np.log1p(np.maximum(_safe_col(merged, "pred_price_ci_upper_80", 100.0), 2.0))
    log_p_sd = np.maximum((hi_l - lo_l) / (2.0 * Z_80), 0.15)

    int_draws = rng.normal(int_mu[:, None], int_sd[:, None], size=(len(merged), n_draws))
    price_draws = np.expm1(np.clip(rng.normal(log_p_mu[:, None], log_p_sd[:, None], size=(len(merged), n_draws)), 2.5, 8.1))
    surplus_draws = int_draws - price_draws

    merged["predicted_value_surplus_lakh"] = np.round(int_mu - _safe_col(merged, "predicted_price_2024_lakh", 50.0), 2)
    merged["surplus_p10"] = np.round(np.quantile(surplus_draws, 0.10, axis=1), 2)
    merged["surplus_p50"] = np.round(np.quantile(surplus_draws, 0.50, axis=1), 2)
    merged["surplus_p90"] = np.round(np.quantile(surplus_draws, 0.90, axis=1), 2)
    merged["prob_undervalued_vs_pred"] = np.round(np.mean(int_draws > price_draws, axis=1), 4)
    merged["value_to_pred_price_ratio"] = np.round(
        int_mu / np.maximum(_safe_col(merged, "predicted_price_2024_lakh", 20.0), 20.0), 3
    )

    act_p = pd.to_numeric(merged["actual_real_price_2024_lakh"], errors="coerce")
    merged["realized_price_surplus_lakh"] = np.where(
        act_p.notna(), np.round(int_mu - act_p, 2), np.nan
    )
    merged["value_to_actual_price_ratio"] = np.where(
        act_p.notna(), np.round(int_mu / np.maximum(act_p, 20.0), 3), np.nan
    )
    merged["prob_undervalued_vs_actual"] = np.where(
        act_p.notna(),
        np.round(np.mean(int_draws > act_p.fillna(0.0).to_numpy()[:, None], axis=1), 4),
        np.nan,
    )
    merged["comparison_reliability"] = np.where(
        (merged["contribution_reliability"] == "high") & (_safe_col(merged, "prob_appear_mean", 0.0) >= 0.25),
        "high",
        np.where(merged["contribution_reliability"].isin(["high", "moderate"]), "moderate", "low"),
    )
    merged["model_version"] = MODEL_VERSION_ENGINE_B3

    # Retrospective Hidden-Talent Backtest among realized SOLD auction players (observed prices & outcomes)
    sold_m = merged[merged["record_category"] == "SOLD"].copy()
    bt_rows: list[dict[str, Any]] = []
    if not sold_m.empty:
        # Define top-quartile realized RAR cutoff per auction year
        q75_map = sold_m.groupby("auction_year")["actual_total_rar"].quantile(0.75).to_dict()
        sold_m["is_top_quartile_rar"] = [
            int(float(r.actual_total_rar) >= float(q75_map.get(r.auction_year, 0.0)) and float(r.actual_total_rar) > 0)
            for r in sold_m.itertuples()
        ]
        sold_m["is_positive_rar"] = (sold_m["actual_total_rar"] > 0).astype(int)

        strategies = [
            ("b3_value_surplus_ex_ante", "predicted_value_surplus_lakh", False),
            ("b3_value_to_pred_ratio", "value_to_pred_price_ratio", False),
            ("b3_prob_undervalued", "prob_undervalued_vs_pred", False),
            ("b3_realized_price_surplus", "realized_price_surplus_lakh", False),
            ("baseline_intrinsic_only", "intrinsic_value_2024_lakh_mean", False),
            ("baseline_lowest_pred_price", "predicted_price_2024_lakh", True),
            ("baseline_highest_pred_price", "predicted_price_2024_lakh", False),
        ]

        for k in (5, 10, 20):
            for strat_name, sort_col, asc in strategies:
                picks_yr = []
                for yr, grp in sold_m.groupby("auction_year"):
                    # Restrict B3 value strategies away from ultra-low uncalibrated zero-sample rows when high/moderate exist
                    sub_pool = grp
                    picks = sub_pool.sort_values(sort_col, ascending=asc).head(k)
                    picks_yr.append(picks)
                    bt_rows.append(
                        {
                            "layer": "layer_d_hidden_talent",
                            "strategy": strat_name,
                            "k": k,
                            "slice_type": "auction_year",
                            "slice_value": str(yr),
                            "n_picks": int(len(picks)),
                            "precision_pos_rar": round(float(picks["is_positive_rar"].mean()), 4),
                            "precision_top25_rar": round(float(picks["is_top_quartile_rar"].mean()), 4),
                            "mean_subsequent_rar": round(float(picks["actual_total_rar"].mean()), 2),
                            "mean_subsequent_war": round(float(picks["actual_total_war"].mean()), 3),
                            "mean_actual_price_2024_lakh": round(float(picks["actual_real_price_2024_lakh"].mean()), 2),
                            "rar_per_crore_paid": round(
                                float(picks["actual_total_rar"].sum() / max(picks["actual_real_price_2024_lakh"].sum() / 100.0, 0.01)),
                                2,
                            ),
                            "model_version": MODEL_VERSION_ENGINE_B3,
                        }
                    )
                all_picks = pd.concat(picks_yr, ignore_index=True)
                bt_rows.append(
                    {
                        "layer": "layer_d_hidden_talent",
                        "strategy": strat_name,
                        "k": k,
                        "slice_type": "overall",
                        "slice_value": "all",
                        "n_picks": int(len(all_picks)),
                        "precision_pos_rar": round(float(all_picks["is_positive_rar"].mean()), 4),
                        "precision_top25_rar": round(float(all_picks["is_top_quartile_rar"].mean()), 4),
                        "mean_subsequent_rar": round(float(all_picks["actual_total_rar"].mean()), 2),
                        "mean_subsequent_war": round(float(all_picks["actual_total_war"].mean()), 3),
                        "mean_actual_price_2024_lakh": round(float(all_picks["actual_real_price_2024_lakh"].mean()), 2),
                        "rar_per_crore_paid": round(
                            float(all_picks["actual_total_rar"].sum() / max(all_picks["actual_real_price_2024_lakh"].sum() / 100.0, 0.01)),
                            2,
                        ),
                        "model_version": MODEL_VERSION_ENGINE_B3,
                    }
                )

    return {
        "player_market_mispricing": merged,
        "hidden_talent_validation": pd.DataFrame(bt_rows),
    }


def _build_contribution_validation(valuations_df: pd.DataFrame) -> pd.DataFrame:
    """Validate Layer A/B ex-ante RAR/WAR forecasts against subsequent realized RAR/WAR."""
    if valuations_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    scopes = [
        ("all_candidates", valuations_df),
        ("active_ipl_pool", valuations_df[valuations_df["eligibility_cohort"] == "active_ipl_pool"]),
        ("appeared_in_season", valuations_df[valuations_df["actual_xi_matches"].fillna(0) > 0]),
    ]

    for sc_name, df_s in scopes:
        if len(df_s) < 10:
            continue
        is_cond = sc_name == "appeared_in_season"
        p_col = "cond_total_rar_mean" if is_cond else "uncond_total_rar_mean"
        p10_col = "cond_total_rar_p10" if is_cond else "uncond_total_rar_p10"
        p90_col = "cond_total_rar_p90" if is_cond else "uncond_total_rar_p90"
        a_col = "actual_total_rar"

        y = _safe_col(df_s, a_col, 0.0)
        yh = _safe_col(df_s, p_col, 0.0)
        lo = _safe_col(df_s, p10_col, 0.0)
        hi = _safe_col(df_s, p90_col, 0.0)
        cov80 = float(np.mean((y >= lo) & (y <= hi)))
        rho = float(spearmanr(yh, y).statistic) if np.std(yh) > 0 and np.std(y) > 0 else np.nan
        r_p = float(pearsonr(yh, y).statistic) if np.std(yh) > 0 and np.std(y) > 0 else np.nan

        rows.append(
            {
                "layer": "layer_ab_contribution",
                "target_name": "total_rar",
                "slice_type": "cohort_scope",
                "slice_value": sc_name,
                "model_name": "engine_b3_ex_ante",
                "n_eval": int(len(df_s)),
                "mae_rar": round(float(np.mean(np.abs(y - yh))), 3),
                "rmse_rar": round(float(np.sqrt(np.mean((y - yh) ** 2))), 3),
                "spearman_rho": round(rho, 4) if np.isfinite(rho) else np.nan,
                "pearson_r": round(r_p, 4) if np.isfinite(r_p) else np.nan,
                "coverage_80": round(cov80, 4),
                "mean_pred_rar": round(float(np.mean(yh)), 3),
                "mean_actual_rar": round(float(np.mean(y)), 3),
                "model_version": MODEL_VERSION_ENGINE_B3,
            }
        )

    return pd.DataFrame(rows)


def run_engine_b3(
    eval_seasons: list[str] | None = None,
    raw_dir: Path | None = None,
    db_path: Path | None = None,
    n_draws: int = 1000,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run complete Engine B3: audit, Layer A contribution, Layer B valuation, Layer C prices, Layer D backtest."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    r_dir = raw_dir or RAW_DIR

    # Check if forecast_features table already exists cleanly in DuckDB or build fresh
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "player_season_forecast_features" in tables:
            forecast_features = con.execute("SELECT * FROM player_season_forecast_features").fetchdf()
        else:
            forecast_features = pd.DataFrame()
    finally:
        con.close()

    if forecast_features.empty:
        forecast_features = build_forecast_features(db_path=target_db)

    all_seasons = sorted(forecast_features["target_season"].astype(str).unique().tolist())
    if eval_seasons is None:
        eval_seasons = [s for s in all_seasons if s > all_seasons[0]]

    # 1. Standardize historical auction & retention records + CPI/linkage audit
    auction_df = build_auction_training_data(raw_dir=r_dir, db_path=target_db)

    # 1b. B3.1 Financial regimes & franchise purse accounting (2019-2026)
    fin_res = build_franchise_and_league_finances(auction_df=auction_df, raw_dir=r_dir)
    regimes_df = fin_res["auction_financial_regimes"]
    franchise_df = fin_res["franchise_purse_accounting"]

    # 2. Layer A: Ex-ante expected contributions & replacement benchmarks (zero future leakage)
    contrib_res = build_ex_ante_contributions(
        forecast_features=forecast_features,
        eval_seasons=eval_seasons,
        db_path=target_db,
        n_draws=n_draws,
        seed=seed,
    )
    repl_df = contrib_res["replacement_level_estimates"]
    contrib_df = contrib_res["player_contribution_valuations"]

    # 3. Layer B: Intrinsic economic valuation (Model A baseline) & mandatory sensitivity sweep
    valuations_df = build_intrinsic_valuations(
        contributions_df=contrib_df,
        auction_df=auction_df,
        db_path=target_db,
    )
    sensitivity_df = run_valuation_sensitivity(valuations_df, auction_df)

    # 4. Layer C: Independent auction market price model (baseline + B3.1 regime-aware + franchise WTP diagnostic)
    eval_yrs_int = [int(y) for y in eval_seasons if int(y) in set(auction_df.loc[auction_df["is_valid_sold_price"], "auction_year"].unique())]
    mkt_res = run_auction_price_backtest(
        auction_df=auction_df,
        forecast_features=forecast_features,
        eval_years=eval_yrs_int or None,
        regimes_df=regimes_df,
        franchise_df=franchise_df,
        contrib_df=valuations_df,
    )

    # 5. Layer D: Mispricing analysis & retrospective hidden-talent backtest (preserves baseline B3 selection)
    d_res = build_mispricing_and_backtest(
        valuations_df=valuations_df,
        price_preds_df=mkt_res["auction_price_predictions"],
        auction_val_df=mkt_res["auction_validation"],
        n_draws=n_draws,
        seed=seed,
    )

    # 5b. B3.1 Comparative Intrinsic Monetary Valuation Models (Models A-E)
    mon_res = build_comparative_monetary_valuations(
        valuations_df=valuations_df,
        auction_df=auction_df,
        regimes_df=regimes_df,
        price_preds_df=mkt_res["auction_price_predictions"],
    )

    # Combine unified valuation_validation ledger (tagging metrics consistently across Layers A/B, C, D, Sensitivity)
    c_val = _build_contribution_validation(valuations_df)
    a_val = mkt_res["auction_validation"]
    h_val = d_res["hidden_talent_validation"]

    val_parts = []
    if not c_val.empty:
        c_val["metric_group"] = "contribution_forecast"
        val_parts.append(c_val)
    if not a_val.empty:
        a_val["metric_group"] = "market_price_and_selection"
        val_parts.append(a_val)
    if not h_val.empty:
        h_val["metric_group"] = "hidden_talent_topk"
        val_parts.append(h_val)
    if not sensitivity_df.empty:
        s_val = sensitivity_df.rename(columns={"scenario": "slice_value"}).copy()
        s_val["layer"] = "layer_b_sensitivity"
        s_val["target_name"] = "intrinsic_value_2024_lakh"
        s_val["slice_type"] = "assumption_sensitivity"
        s_val["model_name"] = "engine_b3_sensitivity"
        s_val["metric_group"] = "sensitivity"
        val_parts.append(s_val)

    validation_df = pd.concat(val_parts, ignore_index=True, sort=False) if val_parts else pd.DataFrame()

    return {
        "replacement_level_estimates": repl_df,
        "player_contribution_valuations": contrib_df,
        "player_intrinsic_valuations": valuations_df,
        "auction_price_training_data": mkt_res["auction_price_training_data"],
        "auction_price_predictions": mkt_res["auction_price_predictions"],
        "player_market_mispricing": d_res["player_market_mispricing"],
        "valuation_validation": validation_df,
        "auction_financial_regimes": regimes_df,
        "franchise_purse_accounting": franchise_df,
        "monetary_regime_valuations": mon_res["monetary_regime_valuations"],
        "monetary_model_comparison": mon_res["monetary_model_comparison"],
        "franchise_wtp_diagnostic": mkt_res.get("franchise_wtp_diagnostic", pd.DataFrame()),
    }
