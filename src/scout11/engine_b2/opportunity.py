"""Layer A: Two-stage opportunity forecasting (appearance probability + conditional workload)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import nbinom, pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, PoissonRegressor, RidgeCV
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scout11.engine_b2.dataset import MODEL_VERSION_ENGINE_B2

DISCIPLINES = ("batter", "bowler", "all_rounder", "batting_all_rounder", "bowling_all_rounder")


def _safe_col(df: pd.DataFrame, col: str, fill: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), fill, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(fill).to_numpy(dtype=float)


def _nan_safe_mean(df: pd.DataFrame, col: str, default: float) -> float:
    if col not in df.columns or df.empty:
        return default
    vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(vals)
    return float(np.mean(vals[ok])) if np.any(ok) else default


def _fit_predict_appearance_prob(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fit separate calibrated logistic models for active_ipl_pool vs cross_league_prospect_pool."""
    p_base = np.zeros(len(test_df), dtype=float)
    p_logit = np.zeros(len(test_df), dtype=float)

    for cohort in ("active_ipl_pool", "cross_league_prospect_pool"):
        tr_m = (train_df["eligibility_cohort"] == cohort).to_numpy()
        te_m = (test_df["eligibility_cohort"] == cohort).to_numpy()
        if not np.any(te_m):
            continue

        tr_c = train_df[tr_m]
        te_c = test_df[te_m]
        base_rate = float(tr_c["appeared_in_ipl"].mean()) if len(tr_c) > 0 else 0.05
        p_base[te_m] = base_rate

        if len(tr_c) < 30 or tr_c["appeared_in_ipl"].nunique() < 2:
            p_logit[te_m] = base_rate
            continue

        if cohort == "active_ipl_pool":
            def build_x(d: pd.DataFrame) -> np.ndarray:
                last_xi = _safe_col(d, "last_season_ipl_xi", 0.0)
                xi_24m = _safe_col(d, "ipl_xi_24m", 0.0)
                xi_12m = _safe_col(d, "ipl_xi_12m", 0.0)
                rec = np.clip(_safe_col(d, "days_since_last_ipl", 730.0), 0.0, 900.0)
                seas = _safe_col(d, "ipl_seasons_played", 0.0)
                t20i_24 = (_safe_col(d, "t20i_xi_24m", 0.0) > 0).astype(float)
                sma_24 = (_safe_col(d, "sma_xi_24m", 0.0) > 0).astype(float)
                return np.column_stack(
                    [
                        (last_xi > 0).astype(float),
                        np.log1p(last_xi),
                        np.log1p(xi_24m),
                        np.log1p(xi_12m),
                        rec / 365.0,
                        np.log1p(seas),
                        t20i_24,
                        sma_24,
                    ]
                )
        else:
            sma_sr_mu = _nan_safe_mean(tr_c, "sma_ea_bat_sr_diff", 0.0)
            sma_ec_mu = _nan_safe_mean(tr_c, "sma_ea_bowl_econ_saved_per_over", 0.0)

            def build_x(d: pd.DataFrame) -> np.ndarray:
                sma_b = _safe_col(d, "sma_bat_balls_24m", 0.0) + _safe_col(d, "sma_bowl_balls_24m", 0.0)
                t20i_b = _safe_col(d, "t20i_bat_balls_24m", 0.0) + _safe_col(d, "t20i_bowl_balls_24m", 0.0)
                has_past_ipl = (_safe_col(d, "ipl_xi_matches", 0.0) > 0).astype(float)
                sma_sr = np.where(sma_b > 0, _safe_col(d, "sma_ea_bat_sr_diff", sma_sr_mu) - sma_sr_mu, 0.0)
                sma_ec = np.where(sma_b > 0, _safe_col(d, "sma_ea_bowl_econ_saved_per_over", sma_ec_mu) - sma_ec_mu, 0.0)
                return np.nan_to_num(
                    np.column_stack(
                        [
                            (_safe_col(d, "sma_xi_24m", 0.0) > 0).astype(float),
                            np.log1p(sma_b),
                            (_safe_col(d, "t20i_xi_24m", 0.0) > 0).astype(float),
                            np.log1p(t20i_b),
                            has_past_ipl,
                            sma_sr,
                            sma_ec,
                        ]
                    ),
                    nan=0.0,
                )

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(np.nan_to_num(build_x(tr_c), nan=0.0))
        X_te = scaler.transform(np.nan_to_num(build_x(te_c), nan=0.0))
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(X_tr, tr_c["appeared_in_ipl"].to_numpy(dtype=int))
        p_logit[te_m] = np.clip(clf.predict_proba(X_te)[:, 1], 0.002, 0.995)

    return {"baseline_cohort_rate": p_base, "model_opp_logistic": p_logit}


def _build_cond_opp_features(df: pd.DataFrame, train_means: dict[str, float]) -> np.ndarray:
    last_xi = _safe_col(df, "last_season_ipl_xi", 0.0)
    xi_24m = _safe_col(df, "ipl_xi_24m", 0.0)
    xi_per_s = _safe_col(df, "ipl_xi_per_season", 0.0)
    has_ipl = (_safe_col(df, "ipl_xi_matches", 0.0) > 0).astype(float)
    bat_per_xi = _safe_col(df, "ipl_bat_balls_per_xi", 0.0)
    bowl_per_xi = _safe_col(df, "ipl_bowl_balls_per_xi", 0.0)
    last_bat = _safe_col(df, "last_season_ipl_bat_balls", 0.0)
    last_bowl = _safe_col(df, "last_season_ipl_bowl_balls", 0.0)
    sma_bat_24 = _safe_col(df, "sma_bat_balls_24m", 0.0)
    sma_bowl_24 = _safe_col(df, "sma_bowl_balls_24m", 0.0)
    t20i_bat_24 = _safe_col(df, "t20i_bat_balls_24m", 0.0)
    t20i_bowl_24 = _safe_col(df, "t20i_bowl_balls_24m", 0.0)

    entry_pos = np.where(has_ipl > 0, _safe_col(df, "ipl_avg_entry_pos", train_means["entry_pos"]), train_means["entry_pos"])
    ea_sr = np.where(has_ipl > 0, _safe_col(df, "ipl_ea_bat_sr_diff", 0.0), _safe_col(df, "sma_ea_bat_sr_diff", 0.0))
    ea_ec = np.where(has_ipl > 0, _safe_col(df, "ipl_ea_bowl_econ_saved_per_over", 0.0), _safe_col(df, "sma_ea_bowl_econ_saved_per_over", 0.0))

    cols = [
        has_ipl,
        (last_xi > 0).astype(float),
        last_xi,
        np.log1p(xi_24m),
        xi_per_s,
        bat_per_xi,
        bowl_per_xi,
        np.log1p(last_bat),
        np.log1p(last_bowl),
        np.log1p(sma_bat_24),
        np.log1p(sma_bowl_24),
        np.log1p(t20i_bat_24),
        np.log1p(t20i_bowl_24),
        entry_pos,
        ea_sr,
        ea_ec,
    ]
    disc = df["pre_cutoff_discipline"].fillna("unknown").astype(str)
    for d_name in DISCIPLINES:
        cols.append((disc == d_name).to_numpy(dtype=float))
    return np.column_stack(cols)


def _fit_nb_dispersion(y_true: np.ndarray, mu_hat: np.ndarray) -> float:
    """Method-of-moments Negative Binomial overdispersion alpha (Var = mu + alpha * mu^2)."""
    mu = np.maximum(mu_hat, 0.25)
    resid_sq = (y_true - mu) ** 2 - mu
    denom = np.sum(mu**2)
    if denom <= 0:
        return 0.25
    alpha = float(np.sum(resid_sq) / denom)
    return float(np.clip(alpha, 0.02, 2.5))


def _nb_quantiles(mu_hat: np.ndarray, alpha: float, q: float) -> np.ndarray:
    mu = np.maximum(mu_hat, 0.05)
    n_param = 1.0 / max(alpha, 1e-4)
    p_param = n_param / (n_param + mu)
    return nbinom.ppf(q, n_param, p_param).astype(float)


def run_opportunity_backtest(
    panel: pd.DataFrame,
    eval_seasons: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding-window Layer A forecasts for appearance probability and conditional opportunity."""
    pred_frames: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    # 1. Stage A1: Binary appearance probability on eligible universe
    a1_preds: list[pd.DataFrame] = []
    for s in sorted(eval_seasons):
        tr = panel[panel["target_season"] < s]
        te = panel[panel["target_season"] == s]
        if len(tr) < 50 or te.empty:
            continue
        p_dict = _fit_predict_appearance_prob(tr, te)
        for m_name, p_hat in p_dict.items():
            a1_preds.append(
                pd.DataFrame(
                    {
                        "player_id": te["player_id"].values,
                        "player_name": te["player_name"].values,
                        "target_season": te["target_season"].values,
                        "cutoff_date": te["cutoff_date"].values,
                        "eligibility_cohort": te["eligibility_cohort"].values,
                        "bat_experience_group": te["bat_experience_group"].values,
                        "pre_cutoff_discipline": te["pre_cutoff_discipline"].values,
                        "target_name": "appeared_in_ipl",
                        "conditioning_scope": "eligible_universe",
                        "model_name": m_name,
                        "actual": te["appeared_in_ipl"].to_numpy(dtype=float),
                        "predicted": np.round(p_hat, 5),
                        "pred_ci_lower_80": np.nan,
                        "pred_ci_upper_80": np.nan,
                        "pred_ci_lower_90": np.nan,
                        "pred_ci_upper_90": np.nan,
                        "prior_ipl_xi": _safe_col(te, "ipl_xi_matches", 0.0),
                        "model_version": MODEL_VERSION_ENGINE_B2,
                    }
                )
            )

    if a1_preds:
        a1_all = pd.concat(a1_preds, ignore_index=True)
        pred_frames.append(a1_all)
        for slice_type, grp_key in [("overall", None), ("eligibility_cohort", "eligibility_cohort"), ("season", "target_season")]:
            if grp_key is None:
                groups = [("all", a1_all)]
            else:
                groups = [(str(k), g) for k, g in a1_all.groupby(grp_key)]
            for s_val, g_df in groups:
                for m_name, m_df in g_df.groupby("model_name"):
                    y = m_df["actual"].to_numpy(dtype=float)
                    p = np.clip(m_df["predicted"].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5)
                    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None
                    val_rows.append(
                        {
                            "layer": "layer_a_opportunity",
                            "target_name": "appeared_in_ipl",
                            "conditioning_scope": "eligible_universe",
                            "slice_type": slice_type,
                            "slice_value": s_val,
                            "model_name": m_name,
                            "n_predictions": int(len(m_df)),
                            "mae": round(float(np.mean(np.abs(y - p))), 4),
                            "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 4),
                            "brier_score": round(float(brier_score_loss(y, p)), 5),
                            "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 5),
                            "roc_auc": round(auc, 4) if auc is not None else None,
                            "spearman_rho": None,
                            "pearson_r": None,
                            "coverage_80": None,
                            "coverage_90": None,
                            "model_version": MODEL_VERSION_ENGINE_B2,
                        }
                    )

    # 2. Stage A2: Conditional opportunity given appeared_in_ipl == 1
    cond_specs = [
        ("xi_matches", "appeared_in_ipl == 1", "actual_xi_matches", "last_season_ipl_xi", 1.0, 17.0, True),
        ("balls_faced", "appeared_in_ipl == 1", "actual_balls_faced", "last_season_ipl_bat_balls", 0.0, 750.0, True),
        ("overs_bowled", "appeared_in_ipl == 1", "actual_overs_bowled", "last_season_ipl_bowl_balls", 0.0, 70.0, True),
        ("overs_bowled_if_bowler", "used_as_bowler == 1", "actual_overs_bowled", "last_season_ipl_bowl_balls", 0.5, 70.0, True),
        ("avg_entry_pos", "actual_innings_batted >= 1", "actual_avg_entry_pos", "ipl_avg_entry_pos", 1.5, 11.0, False),
    ]

    for t_name, cond_expr, actual_col, prev_col, lo_clip, hi_clip, is_count in cond_specs:
        oof_resids: dict[str, list[float]] = {}
        t_preds: list[pd.DataFrame] = []

        for s in sorted(eval_seasons):
            tr_raw = panel[(panel["target_season"] < s)].query(cond_expr).copy()
            te = panel[(panel["target_season"] == s)].query(cond_expr).copy()
            tr_raw = tr_raw[np.isfinite(tr_raw[actual_col])]
            te = te[np.isfinite(te[actual_col])]
            if len(tr_raw) < 25 or te.empty:
                continue

            entry_mu = _nan_safe_mean(tr_raw, "ipl_avg_entry_pos", 4.5)
            means = {"entry_pos": entry_mu}
            X_tr = np.nan_to_num(_build_cond_opp_features(tr_raw, means), nan=0.0)
            X_te = np.nan_to_num(_build_cond_opp_features(te, means), nan=0.0)
            y_tr = tr_raw[actual_col].to_numpy(dtype=float)

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            # Model 1: Discipline / historical mean baseline
            disc_means = tr_raw.groupby("pre_cutoff_discipline")[actual_col].mean().to_dict()
            glob_mean = float(np.mean(y_tr))
            pred_mean_tr = tr_raw["pre_cutoff_discipline"].map(lambda d: disc_means.get(d, glob_mean)).to_numpy(dtype=float)
            pred_mean_te = te["pre_cutoff_discipline"].map(lambda d: disc_means.get(d, glob_mean)).to_numpy(dtype=float)

            # Model 2: Previous IPL season workload (fallback to discipline mean if rookie/zero)
            def _prev_pred(d: pd.DataFrame, fallbacks: np.ndarray) -> np.ndarray:
                pv = _safe_col(d, prev_col, 0.0)
                if prev_col == "last_season_ipl_bowl_balls":
                    pv = pv / 6.0
                if prev_col == "ipl_avg_entry_pos":
                    has_p = _safe_col(d, "ipl_balls_faced", 0.0) >= 20
                else:
                    has_p = _safe_col(d, "last_season_ipl_xi", 0.0) > 0
                return np.where(has_p, np.clip(pv, lo_clip, hi_clip), fallbacks)

            pred_prev_tr = _prev_pred(tr_raw, pred_mean_tr)
            pred_prev_te = _prev_pred(te, pred_mean_te)

            # Model 3: RidgeCV
            ridge = RidgeCV(alphas=np.array([1.0, 5.0, 20.0, 60.0, 150.0]))
            ridge.fit(X_tr_s, y_tr)
            pred_ridge_tr = np.clip(ridge.predict(X_tr_s), lo_clip, hi_clip)
            pred_ridge_te = np.clip(ridge.predict(X_te_s), lo_clip, hi_clip)

            models_map: dict[str, tuple[np.ndarray, np.ndarray, float | None]] = {
                "baseline_discipline_mean": (pred_mean_tr, pred_mean_te, None),
                "baseline_prev_season": (pred_prev_tr, pred_prev_te, None),
                "model_opp_ridge": (pred_ridge_tr, pred_ridge_te, None),
            }

            if is_count:
                pois = PoissonRegressor(alpha=5.0, max_iter=500)
                pois.fit(X_tr_s, np.maximum(y_tr, 0.0))
                pred_pois_tr = np.clip(pois.predict(X_tr_s), lo_clip, hi_clip)
                pred_pois_te = np.clip(pois.predict(X_te_s), lo_clip, hi_clip)
                alpha_nb = _fit_nb_dispersion(y_tr, pred_pois_tr)
                models_map["model_opp_poisson_nb"] = (pred_pois_tr, pred_pois_te, alpha_nb)

            y_te = te[actual_col].to_numpy(dtype=float)
            for m_name, (y_hat_tr, y_hat_te, alpha_nb) in models_map.items():
                if alpha_nb is not None:
                    lo80 = np.clip(_nb_quantiles(y_hat_te, alpha_nb, 0.10), lo_clip, hi_clip)
                    hi80 = np.clip(_nb_quantiles(y_hat_te, alpha_nb, 0.90), lo_clip, hi_clip)
                    lo90 = np.clip(_nb_quantiles(y_hat_te, alpha_nb, 0.05), lo_clip, hi_clip)
                    hi90 = np.clip(_nb_quantiles(y_hat_te, alpha_nb, 0.95), lo_clip, hi_clip)
                else:
                    hist_e = oof_resids.get(m_name, [])
                    if len(hist_e) >= 20:
                        q80 = float(np.quantile(hist_e, 0.80))
                        q90 = float(np.quantile(hist_e, 0.90))
                    else:
                        tr_e = np.abs(y_tr - y_hat_tr)
                        q80 = float(np.quantile(tr_e, 0.80)) * 1.10
                        q90 = float(np.quantile(tr_e, 0.90)) * 1.15
                    lo80 = np.clip(y_hat_te - q80, lo_clip, hi_clip)
                    hi80 = np.clip(y_hat_te + q80, lo_clip, hi_clip)
                    lo90 = np.clip(y_hat_te - q90, lo_clip, hi_clip)
                    hi90 = np.clip(y_hat_te + q90, lo_clip, hi_clip)

                oof_resids.setdefault(m_name, []).extend(np.abs(y_te - y_hat_te).tolist())

                t_preds.append(
                    pd.DataFrame(
                        {
                            "player_id": te["player_id"].values,
                            "player_name": te["player_name"].values,
                            "target_season": te["target_season"].values,
                            "cutoff_date": te["cutoff_date"].values,
                            "eligibility_cohort": te["eligibility_cohort"].values,
                            "bat_experience_group": te["bat_experience_group"].values,
                            "pre_cutoff_discipline": te["pre_cutoff_discipline"].values,
                            "target_name": t_name,
                            "conditioning_scope": cond_expr,
                            "model_name": m_name,
                            "actual": y_te,
                            "predicted": np.round(y_hat_te, 3),
                            "pred_ci_lower_80": np.round(lo80, 3),
                            "pred_ci_upper_80": np.round(hi80, 3),
                            "pred_ci_lower_90": np.round(lo90, 3),
                            "pred_ci_upper_90": np.round(hi90, 3),
                            "prior_ipl_xi": _safe_col(te, "ipl_xi_matches", 0.0),
                            "model_version": MODEL_VERSION_ENGINE_B2,
                        }
                    )
                )

        if t_preds:
            t_all = pd.concat(t_preds, ignore_index=True)
            pred_frames.append(t_all)
            for slice_type, grp_key in [("overall", None), ("bat_experience_group", "bat_experience_group"), ("discipline", "pre_cutoff_discipline"), ("season", "target_season")]:
                groups = [("all", t_all)] if grp_key is None else [(str(k), g) for k, g in t_all.groupby(grp_key)]
                for s_val, g_df in groups:
                    for m_name, m_df in g_df.groupby("model_name"):
                        if len(m_df) < 5:
                            continue
                        y = m_df["actual"].to_numpy(dtype=float)
                        yhat = m_df["predicted"].to_numpy(dtype=float)
                        pr = float(pearsonr(y, yhat)[0]) if np.std(y) > 1e-12 and np.std(yhat) > 1e-12 else None
                        sr = float(spearmanr(y, yhat)[0]) if np.std(y) > 1e-12 and np.std(yhat) > 1e-12 else None
                        cov80 = float(np.mean((y >= m_df["pred_ci_lower_80"]) & (y <= m_df["pred_ci_upper_80"])))
                        cov90 = float(np.mean((y >= m_df["pred_ci_lower_90"]) & (y <= m_df["pred_ci_upper_90"])))
                        val_rows.append(
                            {
                                "layer": "layer_a_opportunity",
                                "target_name": t_name,
                                "conditioning_scope": cond_expr,
                                "slice_type": slice_type,
                                "slice_value": s_val,
                                "model_name": m_name,
                                "n_predictions": int(len(m_df)),
                                "mae": round(float(np.mean(np.abs(y - yhat))), 4),
                                "rmse": round(float(np.sqrt(np.mean((y - yhat) ** 2))), 4),
                                "brier_score": None,
                                "log_loss": None,
                                "roc_auc": None,
                                "spearman_rho": round(sr, 4) if sr is not None and np.isfinite(sr) else None,
                                "pearson_r": round(pr, 4) if pr is not None and np.isfinite(pr) else None,
                                "coverage_80": round(cov80, 4),
                                "coverage_90": round(cov90, 4),
                                "model_version": MODEL_VERSION_ENGINE_B2,
                            }
                        )

    return (
        pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame(),
        pd.DataFrame(val_rows),
    )
