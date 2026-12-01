"""Layer A: Ex-ante expected cricketing contribution and role-specific replacement benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from scout11.config import PROCESSED_DIR
from scout11.engine_a.features import _estimate_marginal_wicket_runs
from scout11.engine_b2.dataset import extract_season_target_actuals
from scout11.engine_b2.opportunity import (
    _build_cond_opp_features,
    _fit_predict_appearance_prob,
    _nan_safe_mean,
    _safe_col,
)
from scout11.engine_b2.skill_models import SKILL_SPECS, fit_predict_skill_models
from scout11.engine_b3.audit import MODEL_VERSION_ENGINE_B3

Z_80 = 1.2815515655446004


def _fit_predict_cond_workload_all(
    panel: pd.DataFrame,
    eval_seasons: list[str],
) -> pd.DataFrame:
    """Fit Stage A1 + A2 strictly on seasons < s and score ALL eligible candidates in season s."""
    targets = [
        ("xi_matches", "actual_xi_matches", "actual_xi_matches > 0", 0.0, 18.0),
        ("balls_faced", "actual_balls_faced", "actual_xi_matches > 0", 0.0, 750.0),
        ("overs_bowled", "actual_overs_bowled", "actual_xi_matches > 0", 0.0, 72.0),
    ]

    season_frames: list[pd.DataFrame] = []
    oof_resids: dict[str, list[float]] = {t[0]: [] for t in targets}

    for s in sorted(eval_seasons):
        tr_all = panel[panel["target_season"] < s].copy()
        te_all = panel[panel["target_season"] == s].copy()
        if tr_all.empty or te_all.empty:
            continue

        # Stage A1: Binary appearance probability across ALL candidates
        app_res = _fit_predict_appearance_prob(tr_all, te_all)
        p_app = np.clip(app_res["model_opp_logistic"], 0.0, 1.0)
        # Heuristic epistemic spread on p_app scaled by cohort sparsity
        p_sd = np.clip(np.sqrt(p_app * (1.0 - p_app)) * 0.28, 0.005, 0.14)

        out_s = pd.DataFrame(
            {
                "player_id": te_all["player_id"].values,
                "target_season": te_all["target_season"].values,
                "cutoff_date": te_all["cutoff_date"].values,
                "prob_appear_mean": np.round(p_app, 4),
                "prob_appear_p10": np.round(np.clip(p_app - Z_80 * p_sd, 0.0, 1.0), 4),
                "prob_appear_p90": np.round(np.clip(p_app + Z_80 * p_sd, 0.0, 1.0), 4),
            }
        )

        # Stage A2: Conditional workloads fit on tr_all[appeared == 1], predicted for ALL te_all
        for t_name, actual_col, cond_expr, lo_clip, hi_clip in targets:
            tr_w = tr_all.query(cond_expr).copy()
            tr_w = tr_w[np.isfinite(tr_w[actual_col])]
            if len(tr_w) < 25:
                out_s[f"cond_{t_name}_mean"] = np.nan
                out_s[f"cond_{t_name}_sd"] = np.nan
                continue

            entry_mu = _nan_safe_mean(tr_w, "ipl_avg_entry_pos", 4.5)
            means = {"entry_pos": entry_mu}
            X_tr = np.nan_to_num(_build_cond_opp_features(tr_w, means), nan=0.0)
            X_te = np.nan_to_num(_build_cond_opp_features(te_all, means), nan=0.0)
            y_tr = tr_w[actual_col].to_numpy(dtype=float)

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr)
            X_te_s = sc.transform(X_te)
            reg = RidgeCV(alphas=np.array([1.0, 5.0, 20.0, 60.0, 150.0]))
            reg.fit(X_tr_s, y_tr)

            pred_tr = np.clip(reg.predict(X_tr_s), lo_clip, hi_clip)
            pred_te = np.clip(reg.predict(X_te_s), lo_clip, hi_clip)

            # Respect pure non-bowlers (< 6 prior legal T20 balls bowled -> 0 overs)
            if t_name == "overs_bowled":
                prior_bowl = (
                    _safe_col(te_all, "ipl_legal_balls_bowled", 0.0)
                    + _safe_col(te_all, "sma_legal_balls_bowled", 0.0)
                    + _safe_col(te_all, "t20i_legal_balls_bowled", 0.0)
                )
                pred_te = np.where(prior_bowl < 6.0, 0.0, pred_te)

            hist_e = oof_resids[t_name]
            if len(hist_e) >= 25:
                q80 = float(np.quantile(hist_e, 0.80))
            else:
                q80 = float(np.quantile(np.abs(y_tr - pred_tr), 0.80)) * 1.10

            # Append strictly OOS residuals for future seasons (only where actual_xi_matches > 0)
            te_mask = (te_all["actual_xi_matches"].fillna(0.0) > 0).to_numpy()
            if np.any(te_mask):
                y_te_obs = te_all.loc[te_mask, actual_col].to_numpy(dtype=float)
                ok_obs = np.isfinite(y_te_obs)
                if np.any(ok_obs):
                    oof_resids[t_name].extend(np.abs(y_te_obs[ok_obs] - pred_te[te_mask][ok_obs]).tolist())

            sd_est = max(q80 / Z_80, 1e-3)
            if t_name == "overs_bowled":
                prior_bowl = (
                    _safe_col(te_all, "ipl_legal_balls_bowled", 0.0)
                    + _safe_col(te_all, "sma_legal_balls_bowled", 0.0)
                    + _safe_col(te_all, "t20i_legal_balls_bowled", 0.0)
                )
                sd_vec = np.where(prior_bowl < 6.0, 0.0, sd_est)
            else:
                sd_vec = np.full(len(te_all), sd_est, dtype=float)

            out_s[f"cond_{t_name}_mean"] = np.round(pred_te, 3)
            out_s[f"cond_{t_name}_sd"] = np.round(sd_vec, 3)

        season_frames.append(out_s)

    return pd.concat(season_frames, ignore_index=True) if season_frames else pd.DataFrame()


def _fit_predict_cond_skills_all(
    panel: pd.DataFrame,
    eval_seasons: list[str],
) -> pd.DataFrame:
    """Fit Layer B skill models strictly on non-zero-ball training rows (< s) and score ALL candidates in s."""
    target_choices = [
        ("bat_sr_diff", "model_b2_parsimonious"),
        ("bat_dismissal_rate", "model_b2_parsimonious"),
        ("bowl_econ_saved", "model_b2_parsimonious"),
        ("bowl_wicket_rate", "model_engine_a_eb"),
    ]

    oof_errs: dict[tuple[str, str], list[float]] = {}
    all_rows: dict[tuple[str, str], dict[str, Any]] = {}

    for t_key, model_choice in target_choices:
        spec = SKILL_SPECS[t_key]
        prior_ipl_col = "ipl_balls_faced" if spec.discipline == "batting" else "ipl_legal_balls_bowled"
        valid_train = panel[
            np.isfinite(panel[spec.actual_col])
            & (panel[spec.actual_balls_col].fillna(0.0) >= spec.min_train_balls)
        ].copy()

        for s in sorted(eval_seasons):
            tr = valid_train[valid_train["target_season"] < s].copy()
            te_all = panel[panel["target_season"] == s].copy()
            if len(tr) < 25 or te_all.empty:
                continue

            outputs = fit_predict_skill_models(tr, te_all, spec)
            yhat_tr, yhat_te = outputs[model_choice]
            y_tr = pd.to_numeric(tr[spec.actual_col], errors="coerce").to_numpy(dtype=float)
            tr_abs_e = np.abs(y_tr - yhat_tr)

            prior_ipl = _safe_col(te_all, prior_ipl_col, 0.0)
            q80_rookie = (
                float(np.quantile(oof_errs[(t_key, "rookie")], 0.80))
                if len(oof_errs.get((t_key, "rookie"), [])) >= 20
                else float(np.quantile(tr_abs_e, 0.80)) * 1.12
            )
            q80_est = (
                float(np.quantile(oof_errs[(t_key, "established")], 0.80))
                if len(oof_errs.get((t_key, "established"), [])) >= 20
                else float(np.quantile(tr_abs_e, 0.80)) * 1.12
            )
            sd_te = np.where(prior_ipl < 120.0, q80_rookie, q80_est) / Z_80

            # Accumulate OOS errors ONLY on realized qualifying rows for future seasons' conformal intervals
            qual_mask = (
                np.isfinite(te_all[spec.actual_col])
                & (te_all[spec.actual_balls_col].fillna(0.0) >= spec.min_eval_balls)
            ).to_numpy()
            if np.any(qual_mask):
                y_te_q = te_all.loc[qual_mask, spec.actual_col].to_numpy(dtype=float)
                p_te_q = yhat_te[qual_mask]
                b_te_q = prior_ipl[qual_mask]
                for err_val, pb_val in zip(np.abs(y_te_q - p_te_q), b_te_q):
                    tier = "rookie" if pb_val < 120.0 else "established"
                    oof_errs.setdefault((t_key, tier), []).append(float(err_val))

            for pid, mu_v, sd_v in zip(te_all["player_id"], yhat_te, sd_te):
                rec = all_rows.setdefault((str(pid), str(s)), {"player_id": str(pid), "target_season": str(s)})
                rec[f"skill_{t_key}_mean"] = round(float(mu_v), 5)
                rec[f"skill_{t_key}_sd"] = round(float(max(sd_v, 1e-5)), 5)

    return pd.DataFrame(list(all_rows.values()))


def compute_replacement_levels(
    scored_panel: pd.DataFrame,
    marginal_wkt_by_season: dict[str, float],
) -> pd.DataFrame:
    """Estimate role-specific and competition-wide replacement benchmarks under 3 definitions."""
    rows: list[dict[str, Any]] = []

    for season, s_df in scored_panel.groupby("target_season"):
        v_wkt = marginal_wkt_by_season.get(str(season), 5.05)

        for discipline, role_col, metrics in [
            (
                "batting",
                "pre_cutoff_bat_role",
                [
                    ("bat_sr_diff", "skill_bat_sr_diff_mean", 0.0, False),
                    ("bat_dismissal_rate", "skill_bat_dismissal_rate_mean", 0.055, True),
                ],
            ),
            (
                "bowling",
                "pre_cutoff_bowl_role",
                [
                    ("bowl_econ_saved", "skill_bowl_econ_saved_mean", 0.0, False),
                    ("bowl_wicket_rate", "skill_bowl_wicket_rate_mean", 0.042, False),
                ],
            ),
        ]:
            xi_col = "ipl_xi_24m"
            active_mask = (s_df["eligibility_cohort"] == "active_ipl_pool").to_numpy()
            # Fringe/bench replacement pool: marginal active players (1..6 XI in 24m) or top prospects (p_app >= 0.015)
            fringe_mask = (
                ((s_df["eligibility_cohort"] == "active_ipl_pool") & (_safe_col(s_df, xi_col, 0.0) <= 8.0))
                | ((s_df["eligibility_cohort"] == "cross_league_prospect_pool") & (_safe_col(s_df, "prob_appear_mean", 0.0) >= 0.015))
            ).to_numpy()
            p25_pool_mask = (active_mask | fringe_mask)

            roles = sorted(set(s_df[role_col].fillna("unknown").astype(str).unique()) | {"all"})
            for metric_name, pred_col, zero_ctx_default, higher_is_worse in metrics:
                if pred_col not in s_df.columns:
                    continue
                # Global competition fringe weighted baseline for shrinking thin roles
                g_vals = pd.to_numeric(s_df.loc[fringe_mask, pred_col], errors="coerce").to_numpy(dtype=float)
                g_w = np.clip(_safe_col(s_df.loc[fringe_mask], "prob_appear_mean", 0.01), 0.01, 1.0)
                ok_g = np.isfinite(g_vals)
                glob_fringe = float(np.average(g_vals[ok_g], weights=g_w[ok_g])) if np.any(ok_g) else zero_ctx_default

                p_vals_all = pd.to_numeric(s_df.loc[p25_pool_mask, pred_col], errors="coerce").dropna().to_numpy(dtype=float)
                glob_p25 = (
                    float(np.quantile(p_vals_all, 0.75 if higher_is_worse else 0.25))
                    if len(p_vals_all) > 0
                    else zero_ctx_default
                )

                # League-average zero context for rate metrics (mean of active starters for dismissal/wicket rates)
                act_vals = pd.to_numeric(s_df.loc[active_mask, pred_col], errors="coerce").dropna().to_numpy(dtype=float)
                if metric_name in ("bat_sr_diff", "bowl_econ_saved"):
                    league_avg = 0.0
                else:
                    league_avg = float(np.mean(act_vals)) if len(act_vals) > 0 else zero_ctx_default

                for role_val in roles:
                    if role_val == "all":
                        r_fringe = glob_fringe
                        r_p25 = glob_p25
                        n_pool = int(np.sum(fringe_mask))
                    else:
                        rm_f = fringe_mask & (s_df[role_col].fillna("unknown").astype(str) == role_val).to_numpy()
                        rm_p = p25_pool_mask & (s_df[role_col].fillna("unknown").astype(str) == role_val).to_numpy()
                        rv_f = pd.to_numeric(s_df.loc[rm_f, pred_col], errors="coerce").to_numpy(dtype=float)
                        rw_f = np.clip(_safe_col(s_df.loc[rm_f], "prob_appear_mean", 0.01), 0.01, 1.0)
                        ok_rf = np.isfinite(rv_f)
                        n_pool = int(np.sum(ok_rf))
                        if n_pool >= 12:
                            raw_rf = float(np.average(rv_f[ok_rf], weights=rw_f[ok_rf]))
                            # Smooth Empirical shrinkage toward competition fringe pool when role pool is moderate
                            shrink = n_pool / (n_pool + 15.0)
                            r_fringe = shrink * raw_rf + (1.0 - shrink) * glob_fringe
                        else:
                            r_fringe = glob_fringe

                        rv_p = pd.to_numeric(s_df.loc[rm_p, pred_col], errors="coerce").dropna().to_numpy(dtype=float)
                        if len(rv_p) >= 12:
                            raw_p25 = float(np.quantile(rv_p, 0.75 if higher_is_worse else 0.25))
                            shrink = len(rv_p) / (len(rv_p) + 15.0)
                            r_p25 = shrink * raw_p25 + (1.0 - shrink) * glob_p25
                        else:
                            r_p25 = glob_p25

                    for method_name, val in [
                        ("fringe_weighted_mean", r_fringe),
                        ("role_p25", r_p25),
                        ("context_zero_avg", league_avg),
                    ]:
                        rows.append(
                            {
                                "target_season": str(season),
                                "discipline": discipline,
                                "role_group": role_val,
                                "metric_name": metric_name,
                                "replacement_method": method_name,
                                "replacement_value": round(float(val), 5),
                                "n_pool_players": n_pool,
                                "marginal_wicket_runs": round(float(v_wkt), 3),
                                "model_version": MODEL_VERSION_ENGINE_B3,
                            }
                        )

    return pd.DataFrame(rows)


def build_ex_ante_contributions(
    forecast_features: pd.DataFrame,
    eval_seasons: list[str] | None = None,
    db_path: Path | None = None,
    n_draws: int = 1000,
    seed: int = 42,
    bowl_wkt_weight: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """Build leak-free ex-ante expected contributions and replacement benchmarks across eval_seasons."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    all_seasons = sorted(forecast_features["target_season"].astype(str).unique().tolist())
    if eval_seasons is None:
        eval_seasons = [s for s in all_seasons if s > all_seasons[0]]

    actuals = extract_season_target_actuals(target_seasons=all_seasons, db_path=target_db)
    panel = forecast_features.merge(actuals, on=["player_id", "target_season"], how="left")

    opp_all = _fit_predict_cond_workload_all(panel, eval_seasons)
    skill_all = _fit_predict_cond_skills_all(panel, eval_seasons)

    base_cols = [
        "player_id",
        "player_name",
        "target_season",
        "cutoff_date",
        "eligibility_cohort",
        "bat_experience_group",
        "bowl_experience_group",
        "pre_cutoff_discipline",
        "pre_cutoff_bat_role",
        "pre_cutoff_bowl_role",
        "ipl_xi_matches",
        "ipl_balls_faced",
        "ipl_legal_balls_bowled",
        "sma_balls_faced",
        "sma_legal_balls_bowled",
        "t20i_balls_faced",
        "t20i_legal_balls_bowled",
    ]
    eval_panel = panel[panel["target_season"].isin(eval_seasons)].copy()
    scored = eval_panel[base_cols].merge(
        opp_all, on=["player_id", "target_season", "cutoff_date"], how="inner"
    ).merge(
        skill_all, on=["player_id", "target_season"], how="left"
    )

    # Estimate marginal wicket runs strictly <= cutoff_date per target_season
    marginal_wkt_by_season: dict[str, float] = {}
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        for s, grp in scored.groupby("target_season"):
            c_date = str(grp["cutoff_date"].iloc[0])
            marginal_wkt_by_season[str(s)] = _estimate_marginal_wicket_runs(
                con,
                "NOT d.is_super_over AND d.competition = 'ipl' AND d.match_date <= ?",
                [c_date],
            )
    finally:
        con.close()

    repl_df = compute_replacement_levels(scored, marginal_wkt_by_season)

    # Map primary replacement benchmark ("fringe_weighted_mean") and alternative ("role_p25") to each row
    def _lookup_map(method: str, metric: str) -> dict[tuple[str, str], float]:
        sub = repl_df[(repl_df["replacement_method"] == method) & (repl_df["metric_name"] == metric)]
        return {(str(r.target_season), str(r.role_group)): float(r.replacement_value) for r in sub.itertuples()}

    for method_tag, m_key in [("fringe", "fringe_weighted_mean"), ("p25", "role_p25"), ("zero", "context_zero_avg")]:
        sr_m = _lookup_map(m_key, "bat_sr_diff")
        out_m = _lookup_map(m_key, "bat_dismissal_rate")
        ec_m = _lookup_map(m_key, "bowl_econ_saved")
        wk_m = _lookup_map(m_key, "bowl_wicket_rate")

        scored[f"repl_{method_tag}_bat_sr"] = [
            sr_m.get((str(r.target_season), str(r.pre_cutoff_bat_role)), sr_m.get((str(r.target_season), "all"), -5.0))
            for r in scored.itertuples()
        ]
        scored[f"repl_{method_tag}_bat_out"] = [
            out_m.get((str(r.target_season), str(r.pre_cutoff_bat_role)), out_m.get((str(r.target_season), "all"), 0.055))
            for r in scored.itertuples()
        ]
        scored[f"repl_{method_tag}_bowl_econ"] = [
            ec_m.get((str(r.target_season), str(r.pre_cutoff_bowl_role)), ec_m.get((str(r.target_season), "all"), -0.35))
            for r in scored.itertuples()
        ]
        scored[f"repl_{method_tag}_bowl_wkt"] = [
            wk_m.get((str(r.target_season), str(r.pre_cutoff_bowl_role)), wk_m.get((str(r.target_season), "all"), 0.042))
            for r in scored.itertuples()
        ]

    scored["marginal_wicket_runs"] = scored["target_season"].astype(str).map(marginal_wkt_by_season)

    # Monte Carlo uncertainty propagation across (appeared) x (balls/overs) x (rate skills)
    rng = np.random.default_rng(seed)
    n = len(scored)
    p_app = np.clip(_safe_col(scored, "prob_appear_mean", 0.0), 0.0, 1.0)
    b_mu = np.clip(_safe_col(scored, "cond_balls_faced_mean", 0.0), 0.0, 750.0)
    b_sd = np.maximum(_safe_col(scored, "cond_balls_faced_sd", 40.0), 1.0)
    o_mu = np.clip(_safe_col(scored, "cond_overs_bowled_mean", 0.0), 0.0, 72.0)
    o_sd = np.maximum(_safe_col(scored, "cond_overs_bowled_sd", 0.0), 0.0)

    sr_mu = _safe_col(scored, "skill_bat_sr_diff_mean", 0.0)
    sr_sd = np.maximum(_safe_col(scored, "skill_bat_sr_diff_sd", 15.0), 1.0)
    out_mu = _safe_col(scored, "skill_bat_dismissal_rate_mean", 0.055)
    out_sd = np.maximum(_safe_col(scored, "skill_bat_dismissal_rate_sd", 0.015), 1e-4)

    ec_mu = _safe_col(scored, "skill_bowl_econ_saved_mean", 0.0)
    ec_sd = np.maximum(_safe_col(scored, "skill_bowl_econ_saved_sd", 0.9), 0.05)
    wk_mu = _safe_col(scored, "skill_bowl_wicket_rate_mean", 0.045)
    wk_sd = np.maximum(_safe_col(scored, "skill_bowl_wicket_rate_sd", 0.014), 1e-4)

    r_sr = _safe_col(scored, "repl_fringe_bat_sr", -5.0)[:, None]
    r_out = _safe_col(scored, "repl_fringe_bat_out", 0.055)[:, None]
    r_ec = _safe_col(scored, "repl_fringe_bowl_econ", -0.35)[:, None]
    r_wk = _safe_col(scored, "repl_fringe_bowl_wkt", 0.042)[:, None]
    v_wkt = _safe_col(scored, "marginal_wicket_runs", 5.05)[:, None]

    app_draws = rng.binomial(1, p_app[:, None], size=(n, n_draws))
    balls_draws = np.clip(rng.normal(b_mu[:, None], b_sd[:, None], size=(n, n_draws)), 0.0, 750.0)
    overs_draws = np.where(
        o_mu[:, None] <= 0.0,
        0.0,
        np.clip(rng.normal(o_mu[:, None], o_sd[:, None], size=(n, n_draws)), 0.0, 72.0),
    )
    sr_draws = rng.normal(sr_mu[:, None], sr_sd[:, None], size=(n, n_draws))
    out_draws = np.clip(rng.normal(out_mu[:, None], out_sd[:, None], size=(n, n_draws)), 0.005, 0.25)
    ec_draws = rng.normal(ec_mu[:, None], ec_sd[:, None], size=(n, n_draws))
    wk_draws = np.clip(rng.normal(wk_mu[:, None], wk_sd[:, None], size=(n, n_draws)), 0.0, 0.20)

    cond_bat_scoring_draws = balls_draws * ((sr_draws - r_sr) / 100.0)
    cond_bat_survival_draws = balls_draws * (r_out - out_draws) * v_wkt
    cond_bat_total_draws = cond_bat_scoring_draws + cond_bat_survival_draws

    cond_bowl_econ_draws = overs_draws * (ec_draws - r_ec)
    cond_bowl_wkt_draws = (overs_draws * 6.0) * (wk_draws - r_wk) * v_wkt
    cond_bowl_total_draws = cond_bowl_econ_draws + bowl_wkt_weight * cond_bowl_wkt_draws

    cond_total_draws = cond_bat_total_draws + cond_bowl_total_draws
    uncond_bat_draws = app_draws * cond_bat_total_draws
    uncond_bowl_draws = app_draws * cond_bowl_total_draws
    uncond_total_draws = app_draws * cond_total_draws

    def _summarize(prefix: str, arr: np.ndarray) -> None:
        scored[f"{prefix}_mean"] = np.round(np.mean(arr, axis=1), 3)
        scored[f"{prefix}_sd"] = np.round(np.std(arr, axis=1), 3)
        scored[f"{prefix}_p10"] = np.round(np.quantile(arr, 0.10, axis=1), 3)
        scored[f"{prefix}_p50"] = np.round(np.quantile(arr, 0.50, axis=1), 3)
        scored[f"{prefix}_p90"] = np.round(np.quantile(arr, 0.90, axis=1), 3)

    _summarize("cond_bat_scoring_rar", cond_bat_scoring_draws)
    _summarize("cond_bat_survival_rar", cond_bat_survival_draws)
    _summarize("cond_bat_rar", cond_bat_total_draws)
    _summarize("cond_bowl_econ_rar", cond_bowl_econ_draws)
    _summarize("cond_bowl_wkt_rar", cond_bowl_wkt_draws)
    _summarize("cond_bowl_rar", cond_bowl_total_draws)
    _summarize("cond_total_rar", cond_total_draws)

    _summarize("uncond_bat_rar", uncond_bat_draws)
    _summarize("uncond_bowl_rar", uncond_bowl_draws)
    _summarize("uncond_total_rar", uncond_total_draws)

    # Also summarize alternative benchmark specs directly using point/mean formulas for sensitivity matrix
    scored["uncond_total_rar_p25_bench"] = np.round(
        p_app * (
            b_mu * ((sr_mu - _safe_col(scored, "repl_p25_bat_sr", -5.0)) / 100.0 + (_safe_col(scored, "repl_p25_bat_out", 0.055) - out_mu) * _safe_col(scored, "marginal_wicket_runs", 5.05))
            + o_mu * ((ec_mu - _safe_col(scored, "repl_p25_bowl_econ", -0.35)) + bowl_wkt_weight * 6.0 * (wk_mu - _safe_col(scored, "repl_p25_bowl_wkt", 0.042)) * _safe_col(scored, "marginal_wicket_runs", 5.05))
        ),
        3,
    )
    scored["uncond_total_rar_zero_bench"] = np.round(
        p_app * (
            b_mu * ((sr_mu - _safe_col(scored, "repl_zero_bat_sr", 0.0)) / 100.0 + (_safe_col(scored, "repl_zero_bat_out", 0.055) - out_mu) * _safe_col(scored, "marginal_wicket_runs", 5.05))
            + o_mu * ((ec_mu - _safe_col(scored, "repl_zero_bowl_econ", 0.0)) + bowl_wkt_weight * 6.0 * (wk_mu - _safe_col(scored, "repl_zero_bowl_wkt", 0.042)) * _safe_col(scored, "marginal_wicket_runs", 5.05))
        ),
        3,
    )
    scored["uncond_total_rar_wkt0"] = np.round(
        np.mean(app_draws * (cond_bat_total_draws + cond_bowl_econ_draws), axis=1), 3
    )
    scored["uncond_total_rar_wkt1"] = np.round(
        np.mean(app_draws * (cond_bat_total_draws + cond_bowl_econ_draws + cond_bowl_wkt_draws), axis=1), 3
    )
    scored["fielding_rar"] = 0.0
    scored["fielding_note"] = "excluded_unavailable_in_source"

    # Merge realized season outcomes strictly AFTER ex-ante projections are computed (evaluation only)
    act_cols = eval_panel[
        [
            "player_id",
            "target_season",
            "actual_xi_matches",
            "actual_balls_faced",
            "actual_runs",
            "actual_bat_sr_diff",
            "actual_bat_dismissal_rate",
            "actual_overs_bowled",
            "actual_bowler_wickets",
            "actual_bowl_econ_saved",
            "actual_bowl_wicket_rate",
        ]
    ].copy()
    scored = scored.merge(act_cols, on=["player_id", "target_season"], how="left")
    act_bf = _safe_col(scored, "actual_balls_faced", 0.0)
    act_ov = _safe_col(scored, "actual_overs_bowled", 0.0)
    act_sr = _safe_col(scored, "actual_bat_sr_diff", 0.0)
    act_out = _safe_col(scored, "actual_bat_dismissal_rate", 0.0)
    act_ec = _safe_col(scored, "actual_bowl_econ_saved", 0.0)
    act_wk = _safe_col(scored, "actual_bowl_wicket_rate", 0.0)
    v_wkt_vec = _safe_col(scored, "marginal_wicket_runs", 5.05)

    act_bat_rar = np.where(
        act_bf > 0,
        act_bf * ((act_sr - _safe_col(scored, "repl_fringe_bat_sr", -5.0)) / 100.0 + (_safe_col(scored, "repl_fringe_bat_out", 0.055) - act_out) * v_wkt_vec),
        0.0,
    )
    act_bowl_rar = np.where(
        act_ov > 0,
        act_ov * ((act_ec - _safe_col(scored, "repl_fringe_bowl_econ", -0.35)) + bowl_wkt_weight * 6.0 * (act_wk - _safe_col(scored, "repl_fringe_bowl_wkt", 0.042)) * v_wkt_vec),
        0.0,
    )
    scored["actual_bat_rar"] = np.round(act_bat_rar, 3)
    scored["actual_bowl_rar"] = np.round(act_bowl_rar, 3)
    scored["actual_total_rar"] = np.round(act_bat_rar + act_bowl_rar, 3)

    # Reliability tier based purely on pre-cutoff sample volume
    prior_total_b = (
        _safe_col(scored, "ipl_balls_faced", 0.0)
        + _safe_col(scored, "ipl_legal_balls_bowled", 0.0)
        + 0.4 * (_safe_col(scored, "sma_balls_faced", 0.0) + _safe_col(scored, "sma_legal_balls_bowled", 0.0))
        + 0.6 * (_safe_col(scored, "t20i_balls_faced", 0.0) + _safe_col(scored, "t20i_legal_balls_bowled", 0.0))
    )
    scored["contribution_reliability"] = np.where(
        (_safe_col(scored, "ipl_balls_faced", 0.0) + _safe_col(scored, "ipl_legal_balls_bowled", 0.0)) >= 180.0,
        "high",
        np.where(prior_total_b >= 60.0, "moderate", "low"),
    )
    scored["model_version"] = MODEL_VERSION_ENGINE_B3

    return {
        "replacement_level_estimates": repl_df,
        "player_contribution_valuations": scored,
    }
