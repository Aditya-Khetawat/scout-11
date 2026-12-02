"""Layer B: Two-Stage Chronological Auction Sale-Selection & Clearing-Price Model.

Strictly separates:
1. Sale selection probability P(Sold_i) trained OOS < auction_year on full official
   auction_official_records (including cold-start entrants without B2 projections).
2. Conditional clearing price F(P_i | Sold_i) trained OOS < auction_year with quantile
   intervals (P10, P50, P80, P90) anchored on pre-cutoff regime/competition/base-price
   features and floored strictly at declared base_price_lakh.

Preserves both CPI-adjusted 2024 INR and nominal auction-year INR lakhs. Never uses
target-season winning bids as predictors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle
from scout11.engine_e.competitor_demand import CompetitorDemandBundle

Z_80 = 1.2815515655446004
Z_90 = 1.6448536269514722


@dataclass
class ClearingPriceBundle:
    """Two-stage OOS sale-selection & clearing-price predictions + chronological calibration ledgers."""

    clearing_df: pd.DataFrame
    sale_validation_df: pd.DataFrame
    price_validation_df: pd.DataFrame
    calibration_bins_df: pd.DataFrame
    season_clearing_models: dict[int, dict[str, Any]]


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    """Compute ECE and equal-count bin calibration curve."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    rows: list[dict[str, Any]] = []
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if b_idx == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(np.mean(y_prob[mask]))
            obs_r = float(np.mean(y_true[mask]))
            ece += (cnt / n) * abs(obs_r - mean_p)
            rows.append(
                {
                    "bin_idx": b_idx + 1,
                    "bin_range": f"[{lo:.1f}, {hi:.1f}]",
                    "n_samples": cnt,
                    "mean_pred_prob": round(mean_p, 4),
                    "observed_sold_rate": round(obs_r, 4),
                    "abs_gap": round(abs(obs_r - mean_p), 4),
                }
            )
    return round(float(ece), 4), rows


def _build_sale_features(df: pd.DataFrame) -> np.ndarray:
    """Strictly pre-auction features predicting whether a lot receives a winning bid >= base price."""
    ar = df["auction_role"].fillna("Unknown").astype(str).str.lower()
    capped = (df["capped_status"].fillna("unknown").astype(str).str.lower() == "capped").astype(float)
    has_prior = df["prior_real_price_2024_lakh"].notna().astype(float)
    prior_log = np.log1p(np.maximum(pd.to_numeric(df["prior_real_price_2024_lakh"], errors="coerce").fillna(0.0).to_numpy(dtype=float), 0.0))
    return np.column_stack(
        [
            df["is_rankable_cricketing"].astype(float).to_numpy(),
            np.log1p(np.maximum(df["base_price_2024_lakh"].to_numpy(dtype=float), 1.0)),
            df["is_overseas"].astype(float).to_numpy(),
            capped.to_numpy(dtype=float),
            ar.str.contains("batter|batsman").astype(float).to_numpy(),
            ar.str.contains("bowler").astype(float).to_numpy(),
            ar.str.contains("all").astype(float).to_numpy(),
            ar.str.contains("keeper").astype(float).to_numpy(),
            (df["auction_type"] == "mega").astype(float).to_numpy(),
            np.clip(df["prob_appear_mean"].to_numpy(dtype=float), 0.0, 1.0),
            np.clip(df["uncond_total_rar_mean"].to_numpy(dtype=float), -15.0, 60.0),
            np.clip(df["cond_total_rar_mean"].to_numpy(dtype=float), -15.0, 60.0),
            np.log1p(np.maximum(df["ipl_xi_matches"].to_numpy(dtype=float), 0.0)),
            np.log1p(np.maximum(df["sma_xi_24m"].to_numpy(dtype=float) + df["t20i_xi_24m"].to_numpy(dtype=float), 0.0)),
            np.clip(df["n_franchises_affordable"].to_numpy(dtype=float), 0.0, 10.0),
            np.clip(df["n_franchises_needing_role"].to_numpy(dtype=float), 0.0, 10.0),
            np.clip(df["expected_competing_bidders"].to_numpy(dtype=float), 0.0, 10.0),
            np.clip(df["league_open_slots_pre"].to_numpy(dtype=float), 0.0, 220.0) / 100.0,
            prior_log,
            has_prior.to_numpy(dtype=float),
            np.log1p(np.maximum(df["highest_franchise_wtp_nominal_lakh"].to_numpy(dtype=float) * df["cpi_inflation_factor_2024"].to_numpy(dtype=float), 0.0)),
        ]
    )


def _build_price_features(df: pd.DataFrame) -> np.ndarray:
    """Strictly pre-auction features predicting conditional SOLD log(1 + real_price_2024_lakh)."""
    ar = df["auction_role"].fillna("Unknown").astype(str).str.lower()
    capped = (df["capped_status"].fillna("unknown").astype(str).str.lower() == "capped").astype(float)
    cpi = np.maximum(df["cpi_inflation_factor_2024"].to_numpy(dtype=float), 0.1)
    bp24 = np.maximum(df["base_price_2024_lakh"].to_numpy(dtype=float), 1.0)
    b3_pr = pd.to_numeric(df["b3_pred_price_2024_lakh"], errors="coerce").to_numpy(dtype=float)
    has_b3 = np.isfinite(b3_pr).astype(float)
    b3_log = np.where(has_b3 > 0, np.log1p(np.maximum(b3_pr, 1.0)), np.log1p(bp24 * 1.4))
    hi_wtp_24 = np.maximum(df["highest_franchise_wtp_nominal_lakh"].to_numpy(dtype=float) * cpi, bp24)
    sec_wtp_24 = np.maximum(df["second_highest_franchise_wtp_nominal_lakh"].to_numpy(dtype=float) * cpi, bp24)
    prior_p = pd.to_numeric(df["prior_real_price_2024_lakh"], errors="coerce").to_numpy(dtype=float)
    has_prior = np.isfinite(prior_p).astype(float)
    prior_log = np.where(has_prior > 0, np.log1p(np.maximum(prior_p, 1.0)), b3_log)
    return np.column_stack(
        [
            df["is_rankable_cricketing"].astype(float).to_numpy(),
            b3_log,
            has_b3,
            np.log1p(bp24),
            np.log1p(hi_wtp_24),
            np.log1p(sec_wtp_24),
            np.clip(df["expected_competing_bidders"].to_numpy(dtype=float), 0.0, 10.0),
            np.clip(df["n_franchises_needing_role"].to_numpy(dtype=float), 0.0, 10.0),
            df["is_overseas"].astype(float).to_numpy(),
            capped.to_numpy(dtype=float),
            (df["auction_type"] == "mega").astype(float).to_numpy(),
            ar.str.contains("all").astype(float).to_numpy(),
            ar.str.contains("keeper").astype(float).to_numpy(),
            np.clip(df["prob_appear_mean"].to_numpy(dtype=float), 0.0, 1.0),
            np.clip(df["uncond_total_rar_mean"].to_numpy(dtype=float), -15.0, 60.0),
            np.clip(df["cond_total_rar_mean"].to_numpy(dtype=float), -15.0, 60.0),
            prior_log,
            has_prior,
            np.log1p(np.maximum(df["official_purse_per_team_lakh"].to_numpy(dtype=float) * cpi, 100.0)),
            np.clip(df["league_open_slots_pre"].to_numpy(dtype=float), 0.0, 220.0) / 100.0,
        ]
    )


def fit_and_predict_clearing_models(
    bundle: EngineEPreAuctionBundle,
    comp_bundle: CompetitorDemandBundle,
) -> ClearingPriceBundle:
    """Train strictly chronological (< auction_year) two-stage clearing models & validate OOS."""
    cands = bundle.candidates_df.copy()
    if cands.empty:
        return ClearingPriceBundle(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})

    # Merge league-wide pre-auction open slots & competitor demand aggregates
    reg_slots = (
        bundle.regimes_df[
            ["auction_year", "opening_league_open_slots", "opening_league_open_overseas_slots"]
        ]
        .rename(columns={"auction_year": "playing_season"})
        .copy()
    )
    reg_slots["league_open_slots_pre"] = reg_slots["opening_league_open_slots"].fillna(100.0)
    reg_slots["league_open_ovs_slots_pre"] = reg_slots["opening_league_open_overseas_slots"].fillna(35.0)

    cands = cands.merge(
        reg_slots[["playing_season", "league_open_slots_pre", "league_open_ovs_slots_pre"]],
        on="playing_season",
        how="left",
    )
    if not comp_bundle.market_demand_summary_df.empty:
        cands = cands.merge(
            comp_bundle.market_demand_summary_df,
            on=["playing_season", "candidate_key"],
            how="left",
        )
    for col, fillv in [
        ("n_franchises_affordable", 6.0),
        ("n_franchises_needing_role", 2.0),
        ("expected_competing_bidders", 1.5),
        ("p_any_competitor", 0.5),
        ("p_two_plus_competitors", 0.25),
        ("highest_franchise_wtp_nominal_lakh", 60.0),
        ("second_highest_franchise_wtp_nominal_lakh", 40.0),
    ]:
        if col not in cands.columns:
            cands[col] = fillv
        else:
            cands[col] = cands[col].fillna(fillv)

    # Attach quarantined outcomes ONLY for < t historical training and >= t post-hoc validation
    held = bundle.heldout_outcomes_df[
        ["playing_season", "candidate_key", "actual_is_sold", "actual_nominal_price_lakh", "actual_real_price_2024_lakh", "actual_log_real_price"]
    ].copy()
    full = cands.merge(held, on=["playing_season", "candidate_key"], how="inner")

    seasons = sorted(bundle.seasons)
    scored_frames: list[pd.DataFrame] = []
    sale_val_rows: list[dict[str, Any]] = []
    price_val_rows: list[dict[str, Any]] = []
    cal_bin_frames: list[pd.DataFrame] = []
    season_models: dict[int, dict[str, Any]] = {}

    # Historical SOLD rows before min_season (2008-2020) so 2021 clearing price has 13 seasons (< t) of data!
    hist_pre = bundle.historical_sold_df[bundle.historical_sold_df["auction_year"] < min(seasons)].copy()

    oof_price_resids: list[float] = []

    for yr in seasons:
        te = full[full["playing_season"] == yr].copy()
        tr_all = full[full["playing_season"] < yr].copy()

        # ---------------- Stage 2a: Sale Selection P(Sold) ----------------
        X_sale_te = _build_sale_features(te)
        if len(tr_all) < 50:
            # Cold-year 2021 heuristic prior using strictly known open slots, base price & B2 projection availability
            open_ratio = float(te["league_open_slots_pre"].iloc[0]) / max(float(len(te)), 1.0)
            logit_p = (
                np.log(max(open_ratio / max(1.0 - open_ratio, 0.05), 0.05))
                + 0.75 * te["is_rankable_cricketing"].to_numpy(dtype=float)
                + 0.25 * np.clip(te["expected_competing_bidders"].to_numpy(dtype=float) - 1.5, -1.5, 3.0)
                + 0.015 * np.clip(te["uncond_total_rar_mean"].to_numpy(dtype=float), -10.0, 30.0)
            )
            p_sold_te = np.clip(1.0 / (1.0 + np.exp(-logit_p)), 0.03, 0.90)
            sale_regime = "cold_year_no_pre2021_unsold_history"
            sale_clf = None
        else:
            X_sale_tr = _build_sale_features(tr_all)
            y_sale_tr = tr_all["actual_is_sold"].to_numpy(dtype=int)
            sc_s = StandardScaler()
            X_tr_s = sc_s.fit_transform(X_sale_tr)
            X_te_s = sc_s.transform(X_sale_te)
            lr_s = LogisticRegression(C=0.40, max_iter=1000, random_state=42)
            lr_s.fit(X_tr_s, y_sale_tr)
            gbc_s = HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=70, min_samples_leaf=20, l2_regularization=4.0, random_state=42
            )
            gbc_s.fit(X_sale_tr, y_sale_tr)
            p_lr = lr_s.predict_proba(X_te_s)[:, 1]
            p_gb = gbc_s.predict_proba(X_sale_te)[:, 1]
            p_sold_te = np.clip(0.45 * p_lr + 0.55 * p_gb, 0.02, 0.96)
            sale_regime = "chronological_oos_ensemble_sale_clf"
            sale_clf = {"lr": lr_s, "scaler": sc_s, "gbc": gbc_s}

        # ---------------- Stage 2b: Conditional Clearing Price F(P | Sold) ----------------
        tr_sold = tr_all[tr_all["actual_is_sold"] == 1].copy()
        X_pr_te = _build_price_features(te)
        lo_log = np.log1p(np.maximum(te["base_price_2024_lakh"].to_numpy(dtype=float), 15.0))
        hi_log = np.log1p(3000.0)

        if len(tr_sold) < 40:
            # Cold-year 2021 fallback: use B3 OOS model_price_regime_baseprice_gbr when linked,
            # or pre-2021 (< 2021) base empirical cold-start markup trained on historical_sold_df
            b3_p = pd.to_numeric(te["b3_pred_price_2024_lakh"], errors="coerce").to_numpy(dtype=float)
            bp24 = te["base_price_2024_lakh"].to_numpy(dtype=float)
            cpi_yr = float(te["cpi_inflation_factor_2024"].iloc[0])
            # Strictly pre-2021 historical median price ratio / reserve fallback for unlinked rookies
            pre21_med = float(hist_pre["real_price_2024_lakh"].median()) if not hist_pre.empty else 50.0
            cold_fallback_24 = np.maximum(bp24, np.minimum(bp24 * 1.45, pre21_med))
            p50_log = np.where(
                np.isfinite(b3_p) & (b3_p > 0),
                np.log1p(np.maximum(b3_p, bp24)),
                np.log1p(cold_fallback_24),
            )
            p10_log = np.maximum(lo_log, p50_log - 0.85)
            p80_log = np.minimum(hi_log, p50_log + 0.72)
            p90_log = np.minimum(hi_log, p50_log + 1.05)
            sd_log = np.full(len(te), 0.78)
            price_regime = "cold_year_b3_oos_plus_pre2021_prior"
            price_model = None
        else:
            X_pr_tr = _build_price_features(tr_sold)
            y_pr_tr = tr_sold["actual_log_real_price"].to_numpy(dtype=float)
            lo_tr_log = np.log1p(np.maximum(tr_sold["base_price_2024_lakh"].to_numpy(dtype=float), 15.0))

            gbr_pt = HistGradientBoostingRegressor(
                max_depth=3, learning_rate=0.05, max_iter=85, min_samples_leaf=18, l2_regularization=5.0, random_state=42
            )
            gbr_pt.fit(X_pr_tr, y_pr_tr)
            gbr_q10 = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.10, max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=18, random_state=42
            )
            gbr_q10.fit(X_pr_tr, y_pr_tr)
            gbr_q80 = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.80, max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=18, random_state=42
            )
            gbr_q80.fit(X_pr_tr, y_pr_tr)
            gbr_q90 = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.90, max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=18, random_state=42
            )
            gbr_q90.fit(X_pr_tr, y_pr_tr)

            yhat_tr = np.clip(gbr_pt.predict(X_pr_tr), lo_tr_log, hi_log)
            res_abs = oof_price_resids if len(oof_price_resids) >= 30 else np.abs(y_pr_tr - yhat_tr).tolist()
            q80_conf = float(np.quantile(res_abs, 0.80))
            q90_conf = float(np.quantile(res_abs, 0.90))

            p50_log = np.clip(gbr_pt.predict(X_pr_te), lo_log, hi_log)
            raw_q10 = np.clip(gbr_q10.predict(X_pr_te), lo_log, p50_log)
            raw_q80 = np.clip(gbr_q80.predict(X_pr_te), p50_log, hi_log)
            raw_q90 = np.clip(gbr_q90.predict(X_pr_te), p50_log, hi_log)
            # Blend symmetric conformal guard with asymmetric quantile model
            p10_log = np.maximum(lo_log, np.minimum(raw_q10, p50_log - 0.70 * q90_conf))
            p80_log = np.minimum(hi_log, np.maximum(raw_q80, p50_log + 0.70 * q80_conf))
            p90_log = np.minimum(hi_log, np.maximum(raw_q90, p50_log + 0.85 * q90_conf))
            sd_log = np.clip((p90_log - p10_log) / (2.0 * Z_90), 0.25, 1.35)
            price_regime = "chronological_oos_quantile_gbr"
            price_model = {"pt": gbr_pt, "q10": gbr_q10, "q80": gbr_q80, "q90": gbr_q90}

        season_models[yr] = {
            "sale_regime": sale_regime,
            "price_regime": price_regime,
            "sale_model": sale_clf,
            "price_model": price_model,
        }

        # Convert back to real 2024 INR and nominal season INR cleanly
        cpi_vec = np.maximum(te["cpi_inflation_factor_2024"].to_numpy(dtype=float), 0.1)
        bp_nom = te["base_price_lakh"].to_numpy(dtype=float)
        bp_24 = te["base_price_2024_lakh"].to_numpy(dtype=float)

        pred_if_sold_24 = np.maximum(bp_24, np.expm1(p50_log))
        pred_if_sold_nom = np.maximum(bp_nom, pred_if_sold_24 / cpi_vec)
        p10_24 = np.maximum(bp_24, np.expm1(p10_log))
        p80_24 = np.maximum(pred_if_sold_24, np.expm1(p80_log))
        p90_24 = np.maximum(p80_24, np.expm1(p90_log))
        p10_nom = np.maximum(bp_nom, p10_24 / cpi_vec)
        p80_nom = np.maximum(pred_if_sold_nom, p80_24 / cpi_vec)
        p90_nom = np.maximum(p80_nom, p90_24 / cpi_vec)

        exp_uncond_24 = p_sold_te * pred_if_sold_24
        exp_uncond_nom = p_sold_te * pred_if_sold_nom

        # Update out-of-sample conformal residuals strictly AFTER predicting year yr
        obs_sold_mask = te["actual_is_sold"].to_numpy(dtype=int) == 1
        if np.any(obs_sold_mask):
            y_obs_log = te.loc[obs_sold_mask, "actual_log_real_price"].to_numpy(dtype=float)
            oof_price_resids.extend(np.abs(y_obs_log - p50_log[obs_sold_mask]).tolist())

        # Record predictions cleanly without target leakage
        out_yr = te[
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
                "capped_status",
                "auction_role",
                "base_price_lakh",
                "base_price_2024_lakh",
                "n_franchises_affordable",
                "n_franchises_needing_role",
                "expected_competing_bidders",
                "p_any_competitor",
                "p_two_plus_competitors",
                "highest_franchise_wtp_nominal_lakh",
                "second_highest_franchise_wtp_nominal_lakh",
                "b3_pred_price_2024_lakh",
            ]
        ].copy()
        out_yr["p_sold"] = np.round(p_sold_te, 4)
        out_yr["p_unsold"] = np.round(1.0 - p_sold_te, 4)
        out_yr["pred_clear_price_if_sold_2024_lakh"] = np.round(pred_if_sold_24, 2)
        out_yr["pred_clear_price_if_sold_nominal_lakh"] = np.round(pred_if_sold_nom, 2)
        out_yr["expected_clear_price_uncond_2024_lakh"] = np.round(exp_uncond_24, 2)
        out_yr["expected_clear_price_uncond_nominal_lakh"] = np.round(exp_uncond_nom, 2)
        out_yr["clear_price_p10_2024_lakh"] = np.round(p10_24, 2)
        out_yr["clear_price_p80_2024_lakh"] = np.round(p80_24, 2)
        out_yr["clear_price_p90_2024_lakh"] = np.round(p90_24, 2)
        out_yr["clear_price_p10_nominal_lakh"] = np.round(p10_nom, 2)
        out_yr["clear_price_p80_nominal_lakh"] = np.round(p80_nom, 2)
        out_yr["clear_price_p90_nominal_lakh"] = np.round(p90_nom, 2)
        out_yr["clearing_price_sd_log"] = np.round(sd_log, 4)
        out_yr["sale_model_regime"] = sale_regime
        out_yr["price_model_regime"] = price_regime
        out_yr["model_version"] = MODEL_VERSION_ENGINE_E
        scored_frames.append(out_yr)

        # ---- Post-hoc calibration validation for Season yr ----
        eval_yr = out_yr.merge(held, on=["playing_season", "candidate_key"], how="inner")
        for slice_name, sub_df in [
            ("all", eval_yr),
            ("projected_b2_pool", eval_yr[eval_yr["pool_cohort"] == "projected_b2_pool"]),
            ("cold_start_official_pool", eval_yr[eval_yr["pool_cohort"] == "cold_start_official_pool"]),
        ]:
            if len(sub_df) < 5:
                continue
            ys = sub_df["actual_is_sold"].to_numpy(dtype=int)
            ps = sub_df["p_sold"].to_numpy(dtype=float)
            ece_v, bin_rows = _expected_calibration_error(ys, ps, n_bins=5)
            sale_val_rows.append(
                {
                    "playing_season": yr,
                    "auction_type": str(eval_yr["auction_type"].iloc[0]),
                    "pool_slice": slice_name,
                    "sale_model_regime": sale_regime,
                    "n_entrants": int(len(sub_df)),
                    "n_sold": int(ys.sum()),
                    "observed_sold_rate": round(float(ys.mean()), 4),
                    "mean_pred_prob": round(float(ps.mean()), 4),
                    "roc_auc": round(float(roc_auc_score(ys, ps)), 4) if len(np.unique(ys)) > 1 else np.nan,
                    "brier_score": round(float(brier_score_loss(ys, ps)), 4),
                    "log_loss": round(float(log_loss(ys, np.clip(ps, 1e-4, 1.0 - 1e-4))), 4),
                    "ece": ece_v,
                    "model_version": MODEL_VERSION_ENGINE_E,
                }
            )
            if slice_name == "all" and yr >= 2022:
                bdf = pd.DataFrame(bin_rows)
                bdf["playing_season"] = yr
                cal_bin_frames.append(bdf)

            sold_sub = sub_df[sub_df["actual_is_sold"] == 1].copy()
            if len(sold_sub) >= 3:
                y24 = sold_sub["actual_real_price_2024_lakh"].to_numpy(dtype=float)
                ynom = sold_sub["actual_nominal_price_lakh"].to_numpy(dtype=float)
                ylog = sold_sub["actual_log_real_price"].to_numpy(dtype=float)
                p24 = sold_sub["pred_clear_price_if_sold_2024_lakh"].to_numpy(dtype=float)
                pnom = sold_sub["pred_clear_price_if_sold_nominal_lakh"].to_numpy(dtype=float)
                plog = np.log1p(p24)
                ape = np.abs(y24 - p24) / np.maximum(y24, 1.0)
                cov80 = float(np.mean((y24 >= sold_sub["clear_price_p10_2024_lakh"]) & (y24 <= sold_sub["clear_price_p90_2024_lakh"])))
                # Asymmetric check [p10, p90] covers 80% central-ish tail; compute explicit 80% quantile interval too
                q80_up = sold_sub["clear_price_p80_2024_lakh"].to_numpy(dtype=float)
                p_below_p80 = float(np.mean(y24 <= q80_up))
                rho_p = float(spearmanr(p24, y24).statistic) if np.std(p24) > 0 and np.std(y24) > 0 else np.nan
                price_val_rows.append(
                    {
                        "playing_season": yr,
                        "auction_type": str(eval_yr["auction_type"].iloc[0]),
                        "pool_slice": slice_name,
                        "price_model_regime": price_regime,
                        "n_sold": int(len(sold_sub)),
                        "mae_log": round(float(np.mean(np.abs(ylog - plog))), 4),
                        "mae_real_2024_lakh": round(float(np.mean(np.abs(y24 - p24))), 2),
                        "mae_nominal_lakh": round(float(np.mean(np.abs(ynom - pnom))), 2),
                        "mdape": round(float(np.median(ape)), 4),
                        "spearman_rho": round(rho_p, 4) if np.isfinite(rho_p) else np.nan,
                        "coverage_p10_p90": round(cov80, 4),
                        "empirical_below_p80": round(p_below_p80, 4),
                        "model_version": MODEL_VERSION_ENGINE_E,
                    }
                )

    clearing_df = pd.concat(scored_frames, ignore_index=True) if scored_frames else pd.DataFrame()
    sale_val_df = pd.DataFrame(sale_val_rows)
    price_val_df = pd.DataFrame(price_val_rows)

    # Compute pooled OOS 2022-2026 calibration curve & summary rows across slices
    cal_eval = clearing_df.merge(held, on=["playing_season", "candidate_key"], how="inner")
    cal_oos = cal_eval[cal_eval["playing_season"] >= 2022]
    if not cal_oos.empty:
        ece_pool, pool_bins = _expected_calibration_error(
            cal_oos["actual_is_sold"].to_numpy(dtype=int),
            cal_oos["p_sold"].to_numpy(dtype=float),
            n_bins=10,
        )
        p_bdf = pd.DataFrame(pool_bins)
        p_bdf["playing_season"] = 0  # Pooled 2022-2026 OOS 10-bin reliability curve
        cal_bin_frames.append(p_bdf)

        for slice_name, sub_df in [
            ("all", cal_oos),
            ("projected_b2_pool", cal_oos[cal_oos["pool_cohort"] == "projected_b2_pool"]),
            ("cold_start_official_pool", cal_oos[cal_oos["pool_cohort"] == "cold_start_official_pool"]),
        ]:
            ys = sub_df["actual_is_sold"].to_numpy(dtype=int)
            ps = sub_df["p_sold"].to_numpy(dtype=float)
            ece_s, _ = _expected_calibration_error(ys, ps, n_bins=10)
            sale_val_rows.append(
                {
                    "playing_season": 0,
                    "auction_type": "pooled_oos_2022_2026",
                    "pool_slice": slice_name,
                    "sale_model_regime": "chronological_oos_ensemble_sale_clf",
                    "n_entrants": int(len(sub_df)),
                    "n_sold": int(ys.sum()),
                    "observed_sold_rate": round(float(ys.mean()), 4),
                    "mean_pred_prob": round(float(ps.mean()), 4),
                    "roc_auc": round(float(roc_auc_score(ys, ps)), 4) if len(np.unique(ys)) > 1 else np.nan,
                    "brier_score": round(float(brier_score_loss(ys, ps)), 4),
                    "log_loss": round(float(log_loss(ys, np.clip(ps, 1e-4, 1.0 - 1e-4))), 4),
                    "ece": ece_s,
                    "model_version": MODEL_VERSION_ENGINE_E,
                }
            )
            sold_s = sub_df[sub_df["actual_is_sold"] == 1]
            if not sold_s.empty:
                y24 = sold_s["actual_real_price_2024_lakh"].to_numpy(dtype=float)
                ynom = sold_s["actual_nominal_price_lakh"].to_numpy(dtype=float)
                ylog = sold_s["actual_log_real_price"].to_numpy(dtype=float)
                p24 = sold_s["pred_clear_price_if_sold_2024_lakh"].to_numpy(dtype=float)
                pnom = sold_s["pred_clear_price_if_sold_nominal_lakh"].to_numpy(dtype=float)
                plog = np.log1p(p24)
                ape = np.abs(y24 - p24) / np.maximum(y24, 1.0)
                price_val_rows.append(
                    {
                        "playing_season": 0,
                        "auction_type": "pooled_oos_2022_2026",
                        "pool_slice": slice_name,
                        "price_model_regime": "chronological_oos_quantile_gbr",
                        "n_sold": int(len(sold_s)),
                        "mae_log": round(float(np.mean(np.abs(ylog - plog))), 4),
                        "mae_real_2024_lakh": round(float(np.mean(np.abs(y24 - p24))), 2),
                        "mae_nominal_lakh": round(float(np.mean(np.abs(ynom - pnom))), 2),
                        "mdape": round(float(np.median(ape)), 4),
                        "spearman_rho": round(float(spearmanr(p24, y24).statistic), 4),
                        "coverage_p10_p90": round(float(np.mean((y24 >= sold_s["clear_price_p10_2024_lakh"]) & (y24 <= sold_s["clear_price_p90_2024_lakh"]))), 4),
                        "empirical_below_p80": round(float(np.mean(y24 <= sold_s["clear_price_p80_2024_lakh"])), 4),
                        "model_version": MODEL_VERSION_ENGINE_E,
                    }
                )
        sale_val_df = pd.DataFrame(sale_val_rows)
        price_val_df = pd.DataFrame(price_val_rows)

    cal_bins_df = pd.concat(cal_bin_frames, ignore_index=True) if cal_bin_frames else pd.DataFrame()
    return ClearingPriceBundle(
        clearing_df=clearing_df,
        sale_validation_df=sale_val_df,
        price_validation_df=price_val_df,
        calibration_bins_df=cal_bins_df,
        season_clearing_models=season_models,
    )
