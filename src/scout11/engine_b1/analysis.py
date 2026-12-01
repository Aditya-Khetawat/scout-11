"""Descriptive cross-league translation analysis and selection-bias investigation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from scout11.engine_a.ratings import compute_player_intelligence
from scout11.engine_b1.overlap import MODEL_VERSION_ENGINE_B1, build_player_competition_overlap


@dataclass
class SelectionBiasResult:
    batting_comparison: pd.DataFrame
    bowling_comparison: pd.DataFrame
    cohort_rates: pd.DataFrame
    batting_logit_summary: pd.DataFrame
    bowling_logit_summary: pd.DataFrame
    batting_logit_metrics: dict[str, Any]
    bowling_logit_metrics: dict[str, Any]
    ipw_sensitivity: pd.DataFrame


def _fit_translation_row(
    df: pd.DataFrame,
    src_col: str,
    tgt_col: str,
    src_n_col: str,
    tgt_n_col: str,
    source_comp: str,
    discipline: str,
    metric_name: str,
    stratum_type: str,
    stratum_value: str,
    ipw_col: str | None = None,
) -> dict[str, Any] | None:
    valid = df[np.isfinite(df[src_col]) & np.isfinite(df[tgt_col])].copy()
    n = len(valid)
    if n < 8:
        return None

    x = valid[src_col].to_numpy(dtype=float)
    y = valid[tgt_col].to_numpy(dtype=float)
    w_raw = np.sqrt(
        np.maximum(valid[src_n_col].to_numpy(dtype=float), 1.0)
        * np.maximum(valid[tgt_n_col].to_numpy(dtype=float), 1.0)
    )
    w_raw = w_raw / np.mean(w_raw)

    pr, pp = pearsonr(x, y) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else (np.nan, np.nan)
    sr, sp = spearmanr(x, y) if np.std(x) > 1e-12 and np.std(y) > 1e-12 else (np.nan, np.nan)

    X = sm.add_constant(x, has_constant="add")
    ols = sm.OLS(y, X).fit()
    wls = sm.WLS(y, X, weights=w_raw).fit()
    ci = wls.conf_int(alpha=0.05)

    ipw_slope = np.nan
    ipw_intercept = np.nan
    if ipw_col is not None and ipw_col in valid.columns:
        ipw_sub = valid[np.isfinite(valid[ipw_col])]
        if len(ipw_sub) >= 10:
            X_ipw = sm.add_constant(ipw_sub[src_col].to_numpy(dtype=float), has_constant="add")
            w_ipw = ipw_sub[ipw_col].to_numpy(dtype=float)
            ipw_fit = sm.WLS(ipw_sub[tgt_col].to_numpy(dtype=float), X_ipw, weights=w_ipw).fit()
            ipw_intercept = float(ipw_fit.params[0])
            ipw_slope = float(ipw_fit.params[1])

    return {
        "source_competition": source_comp,
        "target_competition": "ipl",
        "discipline": discipline,
        "metric_name": metric_name,
        "stratum_type": stratum_type,
        "stratum_value": stratum_value,
        "n_players": int(n),
        "source_mean": round(float(np.mean(x)), 4),
        "target_mean": round(float(np.mean(y)), 4),
        "mean_diff_ipl_minus_src": round(float(np.mean(y - x)), 4),
        "median_diff_ipl_minus_src": round(float(np.median(y - x)), 4),
        "pearson_r": round(float(pr), 4) if np.isfinite(pr) else None,
        "pearson_p": round(float(pp), 6) if np.isfinite(pp) else None,
        "spearman_rho": round(float(sr), 4) if np.isfinite(sr) else None,
        "spearman_p": round(float(sp), 6) if np.isfinite(sp) else None,
        "ols_intercept": round(float(ols.params[0]), 4),
        "ols_slope": round(float(ols.params[1]), 4),
        "ols_slope_se": round(float(ols.bse[1]), 4),
        "ols_r2": round(float(ols.rsquared), 4),
        "wls_intercept": round(float(wls.params[0]), 4),
        "wls_slope": round(float(wls.params[1]), 4),
        "wls_slope_se": round(float(wls.bse[1]), 4),
        "wls_slope_ci_low": round(float(ci[1][0]), 4),
        "wls_slope_ci_high": round(float(ci[1][1]), 4),
        "ipw_intercept": round(ipw_intercept, 4) if np.isfinite(ipw_intercept) else None,
        "ipw_slope": round(ipw_slope, 4) if np.isfinite(ipw_slope) else None,
        "model_version": MODEL_VERSION_ENGINE_B1,
    }


def _build_comp_wide_skills(competition: str, db_path: Path | None = None) -> pd.DataFrame:
    """Extract Engine A shrunk skills + raw rates + roles for one competition."""
    res = compute_player_intelligence(competition=competition, db_path=db_path)
    if res.skill_estimates.empty:
        return pd.DataFrame()

    sk_post = res.skill_estimates.pivot_table(
        index="player_id", columns="metric_name", values="posterior_mean", aggfunc="first"
    )
    sk_raw = res.skill_estimates.pivot_table(
        index="player_id", columns="metric_name", values="raw_estimate", aggfunc="first"
    )
    sk_n = res.skill_estimates.pivot_table(
        index="player_id", columns="metric_name", values="sample_size", aggfunc="first"
    )
    sk_post.columns = [f"post_{c}" for c in sk_post.columns]
    sk_raw.columns = [f"raw_{c}" for c in sk_raw.columns]
    sk_n.columns = [f"n_{c}" for c in sk_n.columns]

    roles = res.roles[
        [
            "player_id",
            "player_name",
            "seasons_played",
            "xi_matches",
            "balls_faced",
            "legal_balls_bowled",
            "primary_batting_role",
            "primary_bowling_role",
            "discipline_profile",
        ]
    ].set_index("player_id")

    wide = roles.join(sk_post, how="left").join(sk_raw, how="left").join(sk_n, how="left").reset_index()
    return wide


def compute_cross_league_translation(
    overlap_df: pd.DataFrame | None = None,
    selection_res: SelectionBiasResult | None = None,
    ipw_weights_bat: pd.Series | None = None,
    ipw_weights_bowl: pd.Series | None = None,
    db_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Quantify SMAT->IPL and T20I->IPL translation across metrics, roles, and sample sizes."""
    ov = overlap_df if overlap_df is not None else build_player_competition_overlap(db_path=db_path)
    ipl_w = _build_comp_wide_skills("ipl", db_path=db_path)
    sma_w = _build_comp_wide_skills("sma", db_path=db_path)
    t20i_w = _build_comp_wide_skills("t20s_male", db_path=db_path)

    rows: list[dict[str, Any]] = []
    pair_frames: dict[str, pd.DataFrame] = {}

    bat_metrics = [
        ("post_bat_sr_diff", "n_bat_sr_diff", "bat_sr_diff", 40),
        ("raw_bat_sr_diff", "n_bat_sr_diff", "raw_bat_sr_diff", 40),
        ("post_bat_net_value_per_100b", "n_bat_net_value_per_100b", "bat_net_value_per_100b", 40),
        ("post_bat_boundary_rate", "n_bat_boundary_rate", "bat_boundary_rate", 40),
        ("post_bat_dot_rate", "n_bat_dot_rate", "bat_dot_rate", 40),
        ("post_bat_pp_sr_diff", "n_bat_pp_sr_diff", "bat_pp_sr_diff", 25),
        ("post_bat_mid_sr_diff", "n_bat_mid_sr_diff", "bat_mid_sr_diff", 25),
        ("post_bat_death_sr_diff", "n_bat_death_sr_diff", "bat_death_sr_diff", 25),
    ]
    bowl_metrics = [
        ("post_bowl_econ_saved_per_over", "n_bowl_econ_saved_per_over", "bowl_econ_saved_per_over", 48),
        ("raw_bowl_econ_saved_per_over", "n_bowl_econ_saved_per_over", "raw_bowl_econ_saved_per_over", 48),
        ("post_bowl_net_value_per_4ov", "n_bowl_net_value_per_4ov", "bowl_net_value_per_4ov", 48),
        ("post_bowl_wicket_rate", "n_bowl_wicket_rate", "bowl_wicket_rate", 48),
        ("post_bowl_dot_rate", "n_bowl_dot_rate", "bowl_dot_rate", 48),
        ("post_bowl_pp_econ_saved", "n_bowl_pp_econ_saved", "bowl_pp_econ_saved", 24),
        ("post_bowl_mid_econ_saved", "n_bowl_mid_econ_saved", "bowl_mid_econ_saved", 24),
        ("post_bowl_death_econ_saved", "n_bowl_death_econ_saved", "bowl_death_econ_saved", 24),
    ]

    for src_code, src_df in [("sma", sma_w), ("t20s_male", t20i_w)]:
        merged = src_df.merge(ipl_w, on="player_id", suffixes=("_src", "_ipl"))
        merged = merged.merge(
            ov[
                [
                    "player_id",
                    "sma_before_ipl",
                    "t20i_before_ipl",
                    "t20i_full_member_flag",
                    "pre_ipl_sma_bat_balls",
                    "pre_ipl_sma_bowl_balls",
                    "pre_ipl_t20i_bat_balls",
                    "pre_ipl_t20i_bowl_balls",
                ]
            ],
            on="player_id",
            how="left",
        )
        if src_code == "sma" and ipw_weights_bat is not None:
            merged["ipw_bat"] = merged["player_id"].map(ipw_weights_bat.to_dict())
        else:
            merged["ipw_bat"] = np.nan
        if src_code == "sma" and ipw_weights_bowl is not None:
            merged["ipw_bowl"] = merged["player_id"].map(ipw_weights_bowl.to_dict())
        else:
            merged["ipw_bowl"] = np.nan

        pair_frames[f"{src_code}_to_ipl"] = merged

        # Batting strata
        for col, n_col, m_label, min_b in bat_metrics:
            s_c, t_c = f"{col}_src", f"{col}_ipl"
            sn_c, tn_c = f"{n_col}_src", f"{n_col}_ipl"
            sub = merged[(merged[sn_c] >= min_b) & (merged[tn_c] >= min_b)].copy()
            r_all = _fit_translation_row(
                sub, s_c, t_c, sn_c, tn_c, src_code, "batting", m_label, "all", "all",
                ipw_col="ipw_bat" if (src_code == "sma" and m_label == "bat_sr_diff") else None,
            )
            if r_all:
                rows.append(r_all)

            # T20I Full Member filter check
            if src_code == "t20s_male" and m_label in ("bat_sr_diff", "bat_boundary_rate"):
                fm_sub = sub[sub["t20i_full_member_flag"].fillna(False)]
                r_fm = _fit_translation_row(
                    fm_sub, s_c, t_c, sn_c, tn_c, src_code, "batting", m_label, "opponent_tier", "full_member"
                )
                if r_fm:
                    rows.append(r_fm)

            # Role & sample size breakdowns on primary metrics
            if m_label in ("bat_sr_diff", "bat_boundary_rate"):
                for role_val in ("opener", "top_order", "middle_order", "finisher"):
                    r_role = sub[sub["primary_batting_role_ipl"] == role_val]
                    rr = _fit_translation_row(
                        r_role, s_c, t_c, sn_c, tn_c, src_code, "batting", m_label, "ipl_role", role_val
                    )
                    if rr:
                        rows.append(rr)

                for bin_label, lo, hi in [("small_40_99", 40, 99), ("medium_100_299", 100, 299), ("large_300_plus", 300, 10**6)]:
                    b_sub = sub[(sub[sn_c] >= lo) & (sub[sn_c] <= hi)]
                    rb = _fit_translation_row(
                        b_sub, s_c, t_c, sn_c, tn_c, src_code, "batting", m_label, "source_sample_bin", bin_label
                    )
                    if rb:
                        rows.append(rb)

                # Pre-IPL debut subset
                prior_col = "pre_ipl_sma_bat_balls" if src_code == "sma" else "pre_ipl_t20i_bat_balls"
                p_sub = sub[sub[prior_col].fillna(0) >= min_b]
                rp = _fit_translation_row(
                    p_sub, s_c, t_c, sn_c, tn_c, src_code, "batting", m_label, "transition_order", "prior_to_ipl_debut"
                )
                if rp:
                    rows.append(rp)

        # Bowling strata
        for col, n_col, m_label, min_b in bowl_metrics:
            s_c, t_c = f"{col}_src", f"{col}_ipl"
            sn_c, tn_c = f"{n_col}_src", f"{n_col}_ipl"
            sub = merged[(merged[sn_c] >= min_b) & (merged[tn_c] >= min_b)].copy()
            r_all = _fit_translation_row(
                sub, s_c, t_c, sn_c, tn_c, src_code, "bowling", m_label, "all", "all",
                ipw_col="ipw_bowl" if (src_code == "sma" and m_label == "bowl_econ_saved_per_over") else None,
            )
            if r_all:
                rows.append(r_all)

            if src_code == "t20s_male" and m_label in ("bowl_econ_saved_per_over", "bowl_wicket_rate"):
                fm_sub = sub[sub["t20i_full_member_flag"].fillna(False)]
                r_fm = _fit_translation_row(
                    fm_sub, s_c, t_c, sn_c, tn_c, src_code, "bowling", m_label, "opponent_tier", "full_member"
                )
                if r_fm:
                    rows.append(r_fm)

            if m_label in ("bowl_econ_saved_per_over", "bowl_wicket_rate"):
                for role_val in ("powerplay_specialist", "middle_overs_specialist", "death_specialist", "general_purpose_bowler"):
                    r_role = sub[sub["primary_bowling_role_ipl"] == role_val]
                    rr = _fit_translation_row(
                        r_role, s_c, t_c, sn_c, tn_c, src_code, "bowling", m_label, "ipl_role", role_val
                    )
                    if rr:
                        rows.append(rr)

                for bin_label, lo, hi in [("small_48_119", 48, 119), ("medium_120_299", 120, 299), ("large_300_plus", 300, 10**6)]:
                    b_sub = sub[(sub[sn_c] >= lo) & (sub[sn_c] <= hi)]
                    rb = _fit_translation_row(
                        b_sub, s_c, t_c, sn_c, tn_c, src_code, "bowling", m_label, "source_sample_bin", bin_label
                    )
                    if rb:
                        rows.append(rb)

                prior_col = "pre_ipl_sma_bowl_balls" if src_code == "sma" else "pre_ipl_t20i_bowl_balls"
                p_sub = sub[sub[prior_col].fillna(0) >= min_b]
                rp = _fit_translation_row(
                    p_sub, s_c, t_c, sn_c, tn_c, src_code, "bowling", m_label, "transition_order", "prior_to_ipl_debut"
                )
                if rp:
                    rows.append(rp)

    return pd.DataFrame(rows), pair_frames


def analyze_selection_bias(
    overlap_df: pd.DataFrame | None = None,
    db_path: Path | None = None,
) -> tuple[SelectionBiasResult, pd.Series, pd.Series]:
    """Compare SMAT->IPL vs non-IPL SMAT players, fit logistic selection models, and run IPW sensitivity."""
    ov = overlap_df if overlap_df is not None else build_player_competition_overlap(db_path=db_path)
    sma_w = _build_comp_wide_skills("sma", db_path=db_path)
    ipl_w = _build_comp_wide_skills("ipl", db_path=db_path)

    df = sma_w.merge(
        ov[
            [
                "player_id",
                "has_ipl",
                "has_t20i",
                "sma_first_date",
                "ipl_first_date",
                "t20i_first_date",
                "sma_before_ipl",
                "t20i_full_member_flag",
            ]
        ],
        on="player_id",
        how="left",
    )
    df["selected_ever_ipl"] = df["has_ipl"].fillna(False).astype(int)
    df["has_t20i_flag"] = df["has_t20i"].fillna(False).astype(int)
    df["sma_debut_year"] = pd.to_datetime(df["sma_first_date"], errors="coerce").dt.year
    df["sma_cohort"] = pd.cut(
        df["sma_debut_year"],
        bins=[2015, 2019, 2022, 2027],
        labels=["2016_2019", "2020_2022", "2023_2026"],
    )

    # 1. Descriptive comparison tables (Batting >= 40 SMAT balls, Bowling >= 48 SMAT balls)
    bat_pool = df[df["balls_faced"] >= 40].copy()
    bat_comp = (
        bat_pool.groupby("selected_ever_ipl")
        .agg(
            n_players=("player_id", "count"),
            median_sma_balls=("balls_faced", "median"),
            mean_sma_balls=("balls_faced", "mean"),
            mean_sma_seasons=("seasons_played", "mean"),
            pct_has_t20i=("has_t20i_flag", "mean"),
            mean_raw_sr_diff=("raw_bat_sr_diff", "mean"),
            mean_eb_sr_diff=("post_bat_sr_diff", "mean"),
            mean_eb_boundary_rate=("post_bat_boundary_rate", "mean"),
            mean_eb_dot_rate=("post_bat_dot_rate", "mean"),
        )
        .reset_index()
    )
    bat_comp["group_label"] = bat_comp["selected_ever_ipl"].map({0: "SMAT_non_IPL (IPL unobserved)", 1: "SMAT_and_IPL"})

    bowl_pool = df[df["legal_balls_bowled"] >= 48].copy()
    bowl_comp = (
        bowl_pool.groupby("selected_ever_ipl")
        .agg(
            n_players=("player_id", "count"),
            median_sma_balls=("legal_balls_bowled", "median"),
            mean_sma_balls=("legal_balls_bowled", "mean"),
            mean_sma_seasons=("seasons_played", "mean"),
            pct_has_t20i=("has_t20i_flag", "mean"),
            mean_raw_econ_saved=("raw_bowl_econ_saved_per_over", "mean"),
            mean_eb_econ_saved=("post_bowl_econ_saved_per_over", "mean"),
            mean_eb_wicket_rate=("post_bowl_wicket_rate", "mean"),
            mean_eb_dot_rate=("post_bowl_dot_rate", "mean"),
        )
        .reset_index()
    )
    bowl_comp["group_label"] = bowl_comp["selected_ever_ipl"].map({0: "SMAT_non_IPL (IPL unobserved)", 1: "SMAT_and_IPL"})

    cohort_rates = (
        df.groupby("sma_cohort", observed=True)
        .agg(
            sma_players=("player_id", "count"),
            ipl_players=("selected_ever_ipl", "sum"),
            selection_rate=("selected_ever_ipl", "mean"),
        )
        .reset_index()
    )

    # 2. Logistic selection probability models + stabilized IPW weights
    def _fit_logit(pool: pd.DataFrame, skill_col: str, vol_col: str, role_col: str, extra_col: str) -> tuple[pd.DataFrame, dict[str, Any], pd.Series]:
        sub = pool[np.isfinite(pool[skill_col]) & np.isfinite(pool[vol_col]) & np.isfinite(pool[extra_col])].copy()
        sub["log_balls"] = np.log1p(sub[vol_col].astype(float))
        sub["is_top_or_open"] = sub[role_col].isin(["opener", "top_order", "powerplay_specialist"]).astype(float)
        feat_cols = [skill_col, extra_col, "log_balls", "seasons_played", "has_t20i_flag", "is_top_or_open"]
        X = sm.add_constant(sub[feat_cols].astype(float), has_constant="add")
        y = sub["selected_ever_ipl"].astype(float)
        fit = sm.Logit(y, X).fit(disp=False, maxiter=200)
        probs = np.clip(fit.predict(X).to_numpy(dtype=float), 0.02, 0.98)
        p_marg = float(y.mean())
        # Stabilized IPW for selected (y==1) observations
        stab_w = np.clip(p_marg / probs, 0.2, 5.0)
        weights_series = pd.Series(stab_w, index=sub["player_id"].values)

        summary_df = pd.DataFrame(
            {
                "feature": fit.params.index,
                "coef": np.round(fit.params.values, 4),
                "std_err": np.round(fit.bse.values, 4),
                "odds_ratio": np.round(np.exp(fit.params.values), 4),
                "p_value": np.round(fit.pvalues.values, 6),
            }
        )
        metrics = {
            "n_obs": int(len(sub)),
            "n_selected": int(y.sum()),
            "base_selection_rate": round(p_marg, 4),
            "pseudo_r2": round(float(fit.prsquared), 4),
            "roc_auc": round(float(roc_auc_score(y, probs)), 4),
        }
        return summary_df, metrics, weights_series

    bat_logit_df, bat_logit_m, bat_ipw = _fit_logit(
        bat_pool, "post_bat_sr_diff", "balls_faced", "primary_batting_role", "post_bat_boundary_rate"
    )
    bowl_logit_df, bowl_logit_m, bowl_ipw = _fit_logit(
        bowl_pool, "post_bowl_econ_saved_per_over", "legal_balls_bowled", "primary_bowling_role", "post_bowl_wicket_rate"
    )

    # 3. IPW sensitivity on overlapping SMAT->IPL translation
    bat_ov = bat_pool.merge(ipl_w[["player_id", "post_bat_sr_diff", "balls_faced"]], on="player_id", suffixes=("_sma", "_ipl"))
    bat_ov = bat_ov[(bat_ov["balls_faced_sma"] >= 40) & (bat_ov["balls_faced_ipl"] >= 40)].copy()
    bat_ov["ipw"] = bat_ov["player_id"].map(bat_ipw.to_dict())

    bowl_ov = bowl_pool.merge(ipl_w[["player_id", "post_bowl_econ_saved_per_over", "legal_balls_bowled"]], on="player_id", suffixes=("_sma", "_ipl"))
    bowl_ov = bowl_ov[(bowl_ov["legal_balls_bowled_sma"] >= 48) & (bowl_ov["legal_balls_bowled_ipl"] >= 48)].copy()
    bowl_ov["ipw"] = bowl_ov["player_id"].map(bowl_ipw.to_dict())

    sens_rows: list[dict[str, Any]] = []
    for label, d_ov, x_c, y_c in [
        ("bat_sr_diff (SMAT->IPL)", bat_ov, "post_bat_sr_diff_sma", "post_bat_sr_diff_ipl"),
        ("bowl_econ_saved (SMAT->IPL)", bowl_ov, "post_bowl_econ_saved_per_over_sma", "post_bowl_econ_saved_per_over_ipl"),
    ]:
        sub = d_ov[np.isfinite(d_ov[x_c]) & np.isfinite(d_ov[y_c]) & np.isfinite(d_ov["ipw"])]
        if len(sub) >= 10:
            X = sm.add_constant(sub[x_c].to_numpy(dtype=float), has_constant="add")
            y = sub[y_c].to_numpy(dtype=float)
            ols_f = sm.OLS(y, X).fit()
            ipw_f = sm.WLS(y, X, weights=sub["ipw"].to_numpy(dtype=float)).fit()
            sens_rows.append(
                {
                    "pair_metric": label,
                    "n_overlap": int(len(sub)),
                    "ols_intercept": round(float(ols_f.params[0]), 4),
                    "ols_slope": round(float(ols_f.params[1]), 4),
                    "ipw_intercept": round(float(ipw_f.params[0]), 4),
                    "ipw_slope": round(float(ipw_f.params[1]), 4),
                    "intercept_shift": round(float(ipw_f.params[0] - ols_f.params[0]), 4),
                    "slope_shift": round(float(ipw_f.params[1] - ols_f.params[1]), 4),
                }
            )

    res = SelectionBiasResult(
        batting_comparison=bat_comp,
        bowling_comparison=bowl_comp,
        cohort_rates=cohort_rates,
        batting_logit_summary=bat_logit_df,
        bowling_logit_summary=bowl_logit_df,
        batting_logit_metrics=bat_logit_m,
        bowling_logit_metrics=bowl_logit_m,
        ipw_sensitivity=pd.DataFrame(sens_rows),
    )
    return res, bat_ipw, bowl_ipw
