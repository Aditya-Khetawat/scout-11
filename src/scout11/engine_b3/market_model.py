"""Layer C: Independent auction market price model & censored/unsold analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_b3.audit import MODEL_VERSION_ENGINE_B3

Z_80 = 1.2815515655446004
Z_90 = 1.6448536269514722

AUCTION_ROLES = ("Batsman", "Bowler", "All-Rounder", "Wicket-Keeper")
DISCIPLINES = ("batter", "bowler", "all_rounder", "batting_all_rounder", "bowling_all_rounder")


def _attach_prior_auction_history(auction_df: pd.DataFrame) -> pd.DataFrame:
    """For every auction record in year t, attach strictly earlier (< t) inflation-adjusted sold/retained price."""
    valid_hist = auction_df[
        auction_df["player_id"].notna()
        & auction_df["record_category"].isin(["SOLD", "RETAINED_EXPLICIT", "RETAINED_INFERRED"])
        & auction_df["real_price_2024_lakh"].notna()
        & (auction_df["real_price_2024_lakh"] > 0)
    ].sort_values(["player_id", "auction_year"])

    hist_by_pid: dict[str, list[tuple[int, float, str]]] = {}
    for r in valid_hist.itertuples():
        hist_by_pid.setdefault(str(r.player_id), []).append(
            (int(r.auction_year), float(r.real_price_2024_lakh), str(r.record_category))
        )

    prior_prices: list[float] = []
    prior_sold_flags: list[int] = []
    prior_ret_flags: list[int] = []
    for r in auction_df.itertuples():
        pid = str(r.player_id) if pd.notna(r.player_id) else None
        yr = int(r.auction_year)
        if not pid or pid not in hist_by_pid:
            prior_prices.append(np.nan)
            prior_sold_flags.append(0)
            prior_ret_flags.append(0)
            continue
        prevs = [h for h in hist_by_pid[pid] if h[0] < yr]
        if not prevs:
            prior_prices.append(np.nan)
            prior_sold_flags.append(0)
            prior_ret_flags.append(0)
            continue
        last_yr, last_p, last_cat = prevs[-1]
        prior_prices.append(last_p)
        prior_sold_flags.append(1)
        prior_ret_flags.append(1 if "RETAINED" in last_cat else 0)

    out = auction_df.copy()
    out["prior_real_price_2024_lakh"] = prior_prices
    out["has_prior_real_price"] = prior_sold_flags
    out["was_previously_retained"] = prior_ret_flags
    return out


def _build_price_features(df: pd.DataFrame, default_log_prior: float) -> np.ndarray:
    """Pure pre-auction feature matrix for market price prediction (never uses B3 intrinsic value)."""
    has_ipl = (_safe_col(df, "ipl_xi_matches", 0.0) > 0).astype(float)
    ipl_xi = _safe_col(df, "ipl_xi_matches", 0.0)
    last_xi = _safe_col(df, "last_season_ipl_xi", 0.0)
    xi_24m = _safe_col(df, "ipl_xi_24m", 0.0)
    ipl_bat_b = _safe_col(df, "ipl_balls_faced", 0.0)
    ipl_bowl_b = _safe_col(df, "ipl_legal_balls_bowled", 0.0)
    sma_b = _safe_col(df, "sma_balls_faced", 0.0) + _safe_col(df, "sma_legal_balls_bowled", 0.0)
    t20i_xi_24 = _safe_col(df, "t20i_xi_24m", 0.0)
    t20i_b = _safe_col(df, "t20i_balls_faced", 0.0) + _safe_col(df, "t20i_legal_balls_bowled", 0.0)

    ea_bat_sr = np.where(ipl_bat_b >= 20, _safe_col(df, "ipl_ea_bat_sr_diff", 0.0), _safe_col(df, "sma_ea_bat_sr_diff", 0.0))
    ea_bowl_ec = np.where(ipl_bowl_b >= 24, _safe_col(df, "ipl_ea_bowl_econ_saved_per_over", 0.0), _safe_col(df, "sma_ea_bowl_econ_saved_per_over", 0.0))
    ea_bowl_wk = np.where(ipl_bowl_b >= 24, _safe_col(df, "ipl_ea_bowl_wicket_rate", 0.045), 0.045)

    p_prior_raw = pd.to_numeric(df.get("prior_real_price_2024_lakh"), errors="coerce").to_numpy(dtype=float)
    has_prior = (np.isfinite(p_prior_raw) & (p_prior_raw > 0)).astype(float)
    log_prior = np.where(has_prior > 0, np.log1p(np.maximum(p_prior_raw, 0.0)) - default_log_prior, 0.0)

    is_overseas = (df.get("nationality", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str) == "Overseas").astype(float).to_numpy()
    is_indian = (df.get("nationality", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str) == "Indian").astype(float).to_numpy()
    is_mega = _safe_col(df, "is_mega_auction_cycle", 0.0)
    was_ret = _safe_col(df, "was_previously_retained", 0.0)

    cols = [
        has_ipl,
        np.log1p(ipl_xi),
        np.log1p(last_xi),
        np.log1p(xi_24m),
        np.log1p(ipl_bat_b),
        np.log1p(ipl_bowl_b),
        np.log1p(sma_b),
        (t20i_xi_24 > 0).astype(float),
        np.log1p(t20i_b),
        ea_bat_sr,
        ea_bowl_ec,
        ea_bowl_wk,
        has_prior,
        log_prior,
        was_ret,
        is_overseas,
        is_indian,
        is_mega,
    ]
    disc = df.get("pre_cutoff_discipline", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    for d_nm in DISCIPLINES:
        cols.append((disc == d_nm).to_numpy(dtype=float))
    arole = df.get("auction_role", pd.Series("Unknown", index=df.index)).fillna("Unknown").astype(str)
    for r_nm in AUCTION_ROLES:
        cols.append((arole == r_nm).to_numpy(dtype=float))

    return np.nan_to_num(np.column_stack(cols), nan=0.0)


def run_auction_price_backtest(
    auction_df: pd.DataFrame,
    forecast_features: pd.DataFrame,
    eval_years: list[int] | None = None,
) -> dict[str, pd.DataFrame]:
    """Chronological auction-price backtest trained strictly on valid linked SOLD rows (< eval_year)."""
    if auction_df.empty or forecast_features.empty:
        return {
            "auction_price_training_data": pd.DataFrame(),
            "auction_price_predictions": pd.DataFrame(),
            "auction_validation": pd.DataFrame(),
        }

    auc_hist = _attach_prior_auction_history(auction_df)

    # Pre-auction feature columns from forecast_features (strictly matched by player_id + target_season == auction_year)
    f_cols = [
        "player_id",
        "target_season",
        "cutoff_date",
        "eligibility_cohort",
        "bat_experience_group",
        "bowl_experience_group",
        "pre_cutoff_discipline",
        "pre_cutoff_bat_role",
        "pre_cutoff_bowl_role",
        "ipl_xi_matches",
        "last_season_ipl_xi",
        "ipl_xi_24m",
        "ipl_balls_faced",
        "ipl_legal_balls_bowled",
        "sma_balls_faced",
        "sma_legal_balls_bowled",
        "t20i_xi_24m",
        "t20i_balls_faced",
        "t20i_legal_balls_bowled",
        "ipl_ea_bat_sr_diff",
        "sma_ea_bat_sr_diff",
        "t20i_ea_bat_sr_diff",
        "ipl_ea_bowl_econ_saved_per_over",
        "sma_ea_bowl_econ_saved_per_over",
        "ipl_ea_bowl_wicket_rate",
    ]
    ff = forecast_features[[c for c in f_cols if c in forecast_features.columns]].copy()
    ff["auction_year"] = ff["target_season"].astype(int)

    # Join auction records to pre-auction features
    auc_linked = auc_hist[auc_hist["player_id"].notna()].merge(
        ff, on=["player_id", "auction_year"], how="left"
    )
    # Build complete candidate-year inference table (for ALL candidates in eval_years, plus realized auction tags)
    sold_linked = auc_linked[
        auc_linked["is_valid_sold_price"]
        & auc_linked["ipl_xi_matches"].notna()  # verified presence in pre-season feature universe (>= 2018)
    ].copy()

    if eval_years is None:
        avail_sold_yrs = sorted(sold_linked["auction_year"].unique().tolist())
        # Keep 2018 as chronological training seed; evaluate 2019+
        eval_years = [y for y in avail_sold_yrs if y >= 2019]

    pred_frames: list[pd.DataFrame] = []
    oof_log_resids: dict[str, list[float]] = {}

    # Also build player-level historical nationality/auction_role lookup (strictly <= yr) for un-auctioned candidates
    nat_hist = (
        auc_hist[auc_hist["player_id"].notna() & auc_hist["nationality"].isin(["Indian", "Overseas"])]
        .sort_values("auction_year")
        .groupby("player_id")
        .first()[["nationality", "auction_role"]]
        .to_dict(orient="index")
    )
    # Attach prior auction price onto ff candidates for full-universe scoring in Layer D
    ff_with_prior = ff.merge(
        auc_linked[auc_linked["is_valid_sold_price"]][
            ["player_id", "auction_year", "real_price_2024_lakh", "log_real_price", "record_category", "nationality", "auction_role"]
        ].drop_duplicates(subset=["player_id", "auction_year"]),
        on=["player_id", "auction_year"],
        how="left",
    )
    # Attach strictly prior (< t) real price onto ff candidates
    valid_real_h = auc_hist[
        auc_hist["player_id"].notna()
        & auc_hist["record_category"].isin(["SOLD", "RETAINED_EXPLICIT", "RETAINED_INFERRED"])
        & auc_hist["real_price_2024_lakh"].notna()
        & (auc_hist["real_price_2024_lakh"] > 0)
    ].sort_values(["player_id", "auction_year"])
    h_map: dict[str, list[tuple[int, float, str]]] = {}
    for r in valid_real_h.itertuples():
        h_map.setdefault(str(r.player_id), []).append(
            (int(r.auction_year), float(r.real_price_2024_lakh), str(r.record_category))
        )

    prior_p_ff, was_ret_ff, nat_ff, arole_ff = [], [], [], []
    for r in ff_with_prior.itertuples():
        pid = str(r.player_id)
        yr = int(r.auction_year)
        prevs = [x for x in h_map.get(pid, []) if x[0] < yr]
        prior_p_ff.append(prevs[-1][1] if prevs else np.nan)
        was_ret_ff.append(1 if prevs and "RETAINED" in prevs[-1][2] else 0)
        if pd.notna(getattr(r, "nationality", None)) and getattr(r, "nationality") in ("Indian", "Overseas"):
            nat_ff.append(r.nationality)
        elif pid in nat_hist:
            nat_ff.append(nat_hist[pid]["nationality"])
        else:
            nat_ff.append("Unknown")
        if pd.notna(getattr(r, "auction_role", None)) and getattr(r, "auction_role") != "Unknown":
            arole_ff.append(r.auction_role)
        elif pid in nat_hist:
            arole_ff.append(nat_hist[pid]["auction_role"])
        else:
            arole_ff.append("Unknown")

    ff_with_prior["prior_real_price_2024_lakh"] = prior_p_ff
    ff_with_prior["was_previously_retained"] = was_ret_ff
    ff_with_prior["nationality"] = nat_ff
    ff_with_prior["auction_role"] = arole_ff
    ff_with_prior["is_mega_auction_cycle"] = ff_with_prior["auction_year"].isin({2018, 2022, 2025}).astype(int)

    for yr in eval_years:
        tr = sold_linked[sold_linked["auction_year"] < yr].copy()
        te_all = ff_with_prior[ff_with_prior["auction_year"] == yr].copy()
        if len(tr) < 30 or te_all.empty:
            continue

        y_tr_log = tr["log_real_price"].to_numpy(dtype=float)
        glob_log_mean = float(np.mean(y_tr_log))
        glob_log_med = float(np.median(y_tr_log))

        # Model 1: Historical role x IPL-experience median
        tr["is_exp"] = (_safe_col(tr, "ipl_xi_matches", 0.0) > 0).astype(int)
        te_all["is_exp"] = (_safe_col(te_all, "ipl_xi_matches", 0.0) > 0).astype(int)
        grp_med = tr.groupby(["pre_cutoff_discipline", "is_exp"])["log_real_price"].median().to_dict()
        pred_med_tr = np.array(
            [grp_med.get((d, e), glob_log_med) for d, e in zip(tr["pre_cutoff_discipline"].fillna("unknown"), tr["is_exp"])]
        )
        pred_med_te = np.array(
            [grp_med.get((d, e), glob_log_med) for d, e in zip(te_all["pre_cutoff_discipline"].fillna("unknown"), te_all["is_exp"])]
        )

        # Model 2: Inflation-adjusted historical player price shrunk 50% toward role median (fallback to role median)
        def _prior_price_pred(d: pd.DataFrame, base_med: np.ndarray) -> np.ndarray:
            p_prev = pd.to_numeric(d.get("prior_real_price_2024_lakh"), errors="coerce").to_numpy(dtype=float)
            has_p = np.isfinite(p_prev) & (p_prev > 0)
            return np.where(has_p, 0.55 * np.log1p(np.maximum(p_prev, 0.0)) + 0.45 * base_med, base_med)

        pred_prior_tr = _prior_price_pred(tr, pred_med_tr)
        pred_prior_te = _prior_price_pred(te_all, pred_med_te)

        # Model 3: RidgeCV on log real price
        X_tr = _build_price_features(tr, glob_log_mean)
        X_te = _build_price_features(te_all, glob_log_mean)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)
        ridge = RidgeCV(alphas=np.array([2.0, 10.0, 30.0, 80.0, 200.0]))
        ridge.fit(X_tr_s, y_tr_log)
        lo_log, hi_log = np.log1p(15.0), np.log1p(2800.0)
        pred_ridge_tr = np.clip(ridge.predict(X_tr_s), lo_log, hi_log)
        pred_ridge_te = np.clip(ridge.predict(X_te_s), lo_log, hi_log)

        # Model 4: Regularized HistGradientBoosting (shallow depth to curb small-N overfitting)
        gbr = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=20, l2_regularization=5.0, random_state=42)
        gbr.fit(X_tr, y_tr_log)
        pred_gbr_tr = np.clip(gbr.predict(X_tr), lo_log, hi_log)
        pred_gbr_te = np.clip(gbr.predict(X_te), lo_log, hi_log)

        models_map = {
            "baseline_role_exp_median": (pred_med_tr, pred_med_te),
            "baseline_prior_price": (pred_prior_tr, pred_prior_te),
            "model_price_ridge": (pred_ridge_tr, pred_ridge_te),
            "model_price_gbr": (pred_gbr_tr, pred_gbr_te),
        }

        obs_mask = te_all["log_real_price"].notna().to_numpy()
        y_te_obs = te_all.loc[obs_mask, "log_real_price"].to_numpy(dtype=float)

        for m_name, (yhat_tr, yhat_te) in models_map.items():
            hist_e = oof_log_resids.get(m_name, [])
            if len(hist_e) >= 25:
                q80 = float(np.quantile(hist_e, 0.80))
                q90 = float(np.quantile(hist_e, 0.90))
            else:
                tr_e = np.abs(y_tr_log - yhat_tr)
                q80 = float(np.quantile(tr_e, 0.80)) * 1.10
                q90 = float(np.quantile(tr_e, 0.90)) * 1.15

            if np.any(obs_mask):
                oof_log_resids.setdefault(m_name, []).extend(np.abs(y_te_obs - yhat_te[obs_mask]).tolist())

            pred_real = np.expm1(yhat_te)
            lo80 = np.expm1(np.clip(yhat_te - q80, lo_log, hi_log))
            hi80 = np.expm1(np.clip(yhat_te + q80, lo_log, hi_log))
            lo90 = np.expm1(np.clip(yhat_te - q90, lo_log, hi_log))
            hi90 = np.expm1(np.clip(yhat_te + q90, lo_log, hi_log))

            pred_frames.append(
                pd.DataFrame(
                    {
                        "player_id": te_all["player_id"].values,
                        "target_season": str(yr),
                        "auction_year": yr,
                        "cutoff_date": te_all["cutoff_date"].values,
                        "eligibility_cohort": te_all["eligibility_cohort"].values,
                        "pre_cutoff_discipline": te_all["pre_cutoff_discipline"].values,
                        "record_category": te_all["record_category"].fillna("NOT_IN_AUCTION_SOLD").values,
                        "model_name": m_name,
                        "actual_real_price_2024_lakh": te_all["real_price_2024_lakh"].values,
                        "actual_log_real_price": te_all["log_real_price"].values,
                        "predicted_log_real_price": np.round(yhat_te, 4),
                        "predicted_price_2024_lakh": np.round(pred_real, 2),
                        "pred_price_ci_lower_80": np.round(lo80, 2),
                        "pred_price_ci_upper_80": np.round(hi80, 2),
                        "pred_price_ci_lower_90": np.round(lo90, 2),
                        "pred_price_ci_upper_90": np.round(hi90, 2),
                        "model_version": MODEL_VERSION_ENGINE_B3,
                    }
                )
            )

    preds_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()

    # Evaluate market price accuracy strictly on observed valid SOLD records
    val_rows: list[dict[str, Any]] = []
    if not preds_df.empty:
        sold_eval = preds_df[preds_df["actual_log_real_price"].notna()].copy()
        for slice_type, grp_col in [("overall", None), ("auction_year", "auction_year"), ("discipline", "pre_cutoff_discipline")]:
            groups = [("all", sold_eval)] if grp_col is None else [(str(k), g) for k, g in sold_eval.groupby(grp_col)]
            for s_val, g_df in groups:
                for m_name, m_df in g_df.groupby("model_name"):
                    if len(m_df) < 3:
                        continue
                    yl = m_df["actual_log_real_price"].to_numpy(dtype=float)
                    pl = m_df["predicted_log_real_price"].to_numpy(dtype=float)
                    yr_p = m_df["actual_real_price_2024_lakh"].to_numpy(dtype=float)
                    pr_p = m_df["predicted_price_2024_lakh"].to_numpy(dtype=float)
                    ape = np.abs(yr_p - pr_p) / np.maximum(yr_p, 1.0)
                    cov80 = float(np.mean((yr_p >= m_df["pred_price_ci_lower_80"]) & (yr_p <= m_df["pred_price_ci_upper_80"])))
                    cov90 = float(np.mean((yr_p >= m_df["pred_price_ci_lower_90"]) & (yr_p <= m_df["pred_price_ci_upper_90"])))
                    rho = float(spearmanr(pr_p, yr_p).statistic) if np.std(pr_p) > 0 and np.std(yr_p) > 0 else np.nan
                    r_p = float(pearsonr(pl, yl).statistic) if np.std(pl) > 0 and np.std(yl) > 0 else np.nan
                    val_rows.append(
                        {
                            "layer": "layer_c_market_price",
                            "target_name": "real_price_2024_lakh",
                            "slice_type": slice_type,
                            "slice_value": s_val,
                            "model_name": str(m_name),
                            "n_eval": int(len(m_df)),
                            "mae_log": round(float(np.mean(np.abs(yl - pl))), 4),
                            "rmse_log": round(float(np.sqrt(np.mean((yl - pl) ** 2))), 4),
                            "mae_price_lakh": round(float(np.mean(np.abs(yr_p - pr_p))), 2),
                            "rmse_price_lakh": round(float(np.sqrt(np.mean((yr_p - pr_p) ** 2))), 2),
                            "mdape": round(float(np.median(ape)), 4),
                            "spearman_rho": round(rho, 4) if np.isfinite(rho) else np.nan,
                            "pearson_r_log": round(r_p, 4) if np.isfinite(r_p) else np.nan,
                            "coverage_80": round(cov80, 4),
                            "coverage_90": round(cov90, 4),
                            "model_version": MODEL_VERSION_ENGINE_B3,
                        }
                    )

    # Diagnostic: SOLD vs UNSOLD censored selection check across every auction year observing both classes (e.g., 2021, 2024, 2025, 2026)
    from sklearn.model_selection import StratifiedKFold

    su_all = auc_linked[
        auc_linked["record_category"].isin(["SOLD", "UNSOLD"]) & auc_linked["ipl_xi_matches"].notna()
    ].copy()
    su_subsets: list[tuple[str, str, pd.DataFrame]] = []
    for yr in sorted(su_all["auction_year"].dropna().unique().tolist()):
        yr_int = int(yr)
        sub_yr = su_all[su_all["auction_year"] == yr_int].copy()
        su_subsets.append((f"sold_vs_unsold_{yr_int}", str(yr_int), sub_yr))
    if len(su_all) >= 20 and su_all["auction_year"].nunique() > 1:
        su_subsets.append(("sold_vs_unsold_all", "all", su_all))
    su_rec = su_all[su_all["auction_year"].isin([2024, 2025, 2026])].copy()
    if len(su_rec) >= 20 and su_rec["auction_year"].nunique() > 1:
        su_subsets.append(("sold_vs_unsold_2024_2026", "2024_2026", su_rec))

    for target_name, slice_val, sub_df in su_subsets:
        if len(sub_df) < 20 or sub_df["record_category"].nunique() != 2:
            continue
        y_bin = (sub_df["record_category"] == "SOLD").astype(int).to_numpy()
        min_cls = int(min(np.sum(y_bin == 1), np.sum(y_bin == 0)))
        if min_cls < 2:
            continue
        n_splits = min(5, min_cls)
        X_su = _build_price_features(sub_df, 5.0)
        sc_su = StandardScaler()
        X_sus = sc_su.fit_transform(X_su)
        probs = np.zeros(len(sub_df), dtype=float)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for tr_i, te_i in skf.split(X_sus, y_bin):
            clf = LogisticRegression(C=0.25, max_iter=500)
            clf.fit(X_sus[tr_i], y_bin[tr_i])
            probs[te_i] = clf.predict_proba(X_sus[te_i])[:, 1]
        auc_su = float(roc_auc_score(y_bin, probs))
        brier_su = float(np.mean((y_bin - probs) ** 2))
        val_rows.append(
            {
                "layer": "layer_c_sale_selection",
                "target_name": target_name,
                "slice_type": "overall",
                "slice_value": slice_val,
                "model_name": f"cv{n_splits}_logistic",
                "n_eval": int(len(sub_df)),
                "mae_log": np.nan,
                "rmse_log": np.nan,
                "mae_price_lakh": round(brier_su, 4),
                "rmse_price_lakh": round(float(np.mean(y_bin)), 4),
                "mdape": np.nan,
                "spearman_rho": round(auc_su, 4),
                "pearson_r_log": np.nan,
                "coverage_80": np.nan,
                "coverage_90": np.nan,
                "model_version": MODEL_VERSION_ENGINE_B3,
            }
        )

    return {
        "auction_price_training_data": auc_hist,
        "auction_price_predictions": preds_df,
        "auction_validation": pd.DataFrame(val_rows),
    }
