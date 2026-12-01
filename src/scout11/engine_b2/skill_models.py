"""Layer B: Conditional batting & bowling skill forecasting models with conformal intervals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from scout11.engine_b2.dataset import MODEL_VERSION_ENGINE_B2

BAT_ROLES = ("opener", "top_order", "middle_order", "finisher", "lower_order")
BOWL_ROLES = ("powerplay_specialist", "middle_overs_specialist", "death_specialist", "general_purpose_bowler")


@dataclass(frozen=True)
class SkillTargetSpec:
    target_name: str
    discipline: str
    actual_col: str
    actual_balls_col: str
    min_train_balls: int
    min_eval_balls: int
    ipl_ea_col: str
    sma_ea_col: str
    t20i_ea_col: str
    aux_sma_col: str
    aux_t20i_col: str
    prev_season_col: str | None
    lo_clip: float
    hi_clip: float


SKILL_SPECS: dict[str, SkillTargetSpec] = {
    "bat_sr_diff": SkillTargetSpec(
        "bat_sr_diff", "batting", "actual_bat_sr_diff", "actual_balls_faced", 20, 40,
        "ipl_ea_bat_sr_diff", "sma_ea_bat_sr_diff", "t20i_ea_bat_sr_diff",
        "sma_ea_bat_boundary_rate", "t20i_ea_bat_boundary_rate", "last_season_ipl_bat_sr", -75.0, 100.0,
    ),
    "bat_boundary_rate": SkillTargetSpec(
        "bat_boundary_rate", "batting", "actual_bat_boundary_rate", "actual_balls_faced", 20, 40,
        "ipl_ea_bat_boundary_rate", "sma_ea_bat_boundary_rate", "t20i_ea_bat_boundary_rate",
        "sma_ea_bat_sr_diff", "t20i_ea_bat_sr_diff", None, 0.0, 0.55,
    ),
    "bat_dot_rate": SkillTargetSpec(
        "bat_dot_rate", "batting", "actual_bat_dot_rate", "actual_balls_faced", 20, 40,
        "ipl_ea_bat_dot_rate", "sma_ea_bat_dot_rate", "t20i_ea_bat_dot_rate",
        "sma_ea_bat_sr_diff", "t20i_ea_bat_sr_diff", None, 0.05, 0.75,
    ),
    "bat_dismissal_rate": SkillTargetSpec(
        "bat_dismissal_rate", "batting", "actual_bat_dismissal_rate", "actual_balls_faced", 20, 40,
        "ipl_ea_bat_dismissal_rate", "sma_ea_bat_dismissal_rate", "t20i_ea_bat_dismissal_rate",
        "sma_ea_bat_dot_rate", "t20i_ea_bat_dot_rate", None, 0.0, 0.25,
    ),
    "bat_pp_sr_diff": SkillTargetSpec(
        "bat_pp_sr_diff", "batting", "actual_bat_pp_sr_diff", "actual_bat_pp_balls", 15, 25,
        "ipl_ea_bat_pp_sr_diff", "sma_ea_bat_pp_sr_diff", "t20i_ea_bat_pp_sr_diff",
        "sma_ea_bat_boundary_rate", "t20i_ea_bat_boundary_rate", None, -80.0, 120.0,
    ),
    "bat_mid_sr_diff": SkillTargetSpec(
        "bat_mid_sr_diff", "batting", "actual_bat_mid_sr_diff", "actual_bat_mid_balls", 15, 25,
        "ipl_ea_bat_mid_sr_diff", "sma_ea_bat_mid_sr_diff", "t20i_ea_bat_mid_sr_diff",
        "sma_ea_bat_boundary_rate", "t20i_ea_bat_boundary_rate", None, -80.0, 120.0,
    ),
    "bat_death_sr_diff": SkillTargetSpec(
        "bat_death_sr_diff", "batting", "actual_bat_death_sr_diff", "actual_bat_death_balls", 15, 25,
        "ipl_ea_bat_death_sr_diff", "sma_ea_bat_death_sr_diff", "t20i_ea_bat_death_sr_diff",
        "sma_ea_bat_boundary_rate", "t20i_ea_bat_boundary_rate", None, -80.0, 140.0,
    ),
    "bowl_econ_saved": SkillTargetSpec(
        "bowl_econ_saved", "bowling", "actual_bowl_econ_saved", "actual_legal_balls_bowled", 24, 48,
        "ipl_ea_bowl_econ_saved_per_over", "sma_ea_bowl_econ_saved_per_over", "t20i_ea_bowl_econ_saved_per_over",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", "last_season_ipl_bowl_econ", -5.0, 5.0,
    ),
    "bowl_wicket_rate": SkillTargetSpec(
        "bowl_wicket_rate", "bowling", "actual_bowl_wicket_rate", "actual_legal_balls_bowled", 24, 48,
        "ipl_ea_bowl_wicket_rate", "sma_ea_bowl_wicket_rate", "t20i_ea_bowl_wicket_rate",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", None, 0.0, 0.20,
    ),
    "bowl_dot_rate": SkillTargetSpec(
        "bowl_dot_rate", "bowling", "actual_bowl_dot_rate", "actual_legal_balls_bowled", 24, 48,
        "ipl_ea_bowl_dot_rate", "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate",
        "sma_ea_bowl_econ_saved_per_over", "t20i_ea_bowl_econ_saved_per_over", None, 0.10, 0.70,
    ),
    "bowl_boundary_conceded_rate": SkillTargetSpec(
        "bowl_boundary_conceded_rate", "bowling", "actual_bowl_boundary_conceded_rate", "actual_legal_balls_bowled", 24, 48,
        "ipl_ea_bowl_boundary_conceded_rate", "sma_ea_bowl_boundary_conceded_rate", "t20i_ea_bowl_boundary_conceded_rate",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", None, 0.02, 0.40,
    ),
    "bowl_pp_econ_saved": SkillTargetSpec(
        "bowl_pp_econ_saved", "bowling", "actual_bowl_pp_econ_saved", "actual_bowl_pp_balls", 12, 24,
        "ipl_ea_bowl_pp_econ_saved", "sma_ea_bowl_pp_econ_saved", "t20i_ea_bowl_pp_econ_saved",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", None, -6.0, 6.0,
    ),
    "bowl_mid_econ_saved": SkillTargetSpec(
        "bowl_mid_econ_saved", "bowling", "actual_bowl_mid_econ_saved", "actual_bowl_mid_balls", 12, 24,
        "ipl_ea_bowl_mid_econ_saved", "sma_ea_bowl_mid_econ_saved", "t20i_ea_bowl_mid_econ_saved",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", None, -6.0, 6.0,
    ),
    "bowl_death_econ_saved": SkillTargetSpec(
        "bowl_death_econ_saved", "bowling", "actual_bowl_death_econ_saved", "actual_bowl_death_balls", 12, 24,
        "ipl_ea_bowl_death_econ_saved", "sma_ea_bowl_death_econ_saved", "t20i_ea_bowl_death_econ_saved",
        "sma_ea_bowl_dot_rate", "t20i_ea_bowl_dot_rate", None, -7.0, 7.0,
    ),
}


def _col_num(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), fill, dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    if np.isnan(fill):
        return s.to_numpy(dtype=float)
    return s.fillna(fill).to_numpy(dtype=float)


def _train_means(tr: pd.DataFrame, spec: SkillTargetSpec) -> dict[str, float]:
    balls_col = "ipl_balls_faced" if spec.discipline == "batting" else "ipl_legal_balls_bowled"
    sma_b = "sma_balls_faced" if spec.discipline == "batting" else "sma_legal_balls_bowled"
    t20i_b = "t20i_balls_faced" if spec.discipline == "batting" else "t20i_legal_balls_bowled"
    exp_col = "bat_experience_group" if spec.discipline == "batting" else "bowl_experience_group"

    def wmean(mask: pd.Series, val_col: str, fallback: float) -> float:
        vals = _col_num(tr[mask], val_col)
        ok = np.isfinite(vals)
        return float(np.mean(vals[ok])) if np.any(ok) else fallback

    y_all = _col_num(tr, spec.actual_col)
    glob_y = float(np.nanmean(y_all))
    rookie_mask = _col_num(tr, balls_col, 0.0) == 0
    low_mask = (_col_num(tr, balls_col, 0.0) > 0) & (_col_num(tr, balls_col, 0.0) < 120)
    est_mask = _col_num(tr, balls_col, 0.0) >= 120

    return {
        "glob_y": glob_y,
        "rookie_y": float(np.nanmean(y_all[rookie_mask])) if np.any(rookie_mask) else glob_y,
        "low_y": float(np.nanmean(y_all[low_mask])) if np.any(low_mask) else glob_y,
        "est_y": float(np.nanmean(y_all[est_mask])) if np.any(est_mask) else glob_y,
        "ipl_ea": wmean(_col_num(tr, balls_col, 0.0) > 0, spec.ipl_ea_col, glob_y),
        "sma_ea": wmean(_col_num(tr, sma_b, 0.0) > 0, spec.sma_ea_col, glob_y),
        "t20i_ea": wmean(_col_num(tr, t20i_b, 0.0) > 0, spec.t20i_ea_col, glob_y),
        "sma_aux": wmean(_col_num(tr, sma_b, 0.0) > 0, spec.aux_sma_col, 0.0),
        "t20i_aux": wmean(_col_num(tr, t20i_b, 0.0) > 0, spec.aux_t20i_col, 0.0),
        "prev_sr_mean": wmean(_col_num(tr, "last_season_ipl_bat_balls", 0.0) >= 20, "last_season_ipl_bat_sr", 130.0),
        "prev_ec_mean": wmean(_col_num(tr, "last_season_ipl_bowl_balls", 0.0) >= 24, "last_season_ipl_bowl_econ", 8.2),
        "exp_col": exp_col,  # type: ignore[dict-item]
    }


def _build_b2_design(
    df: pd.DataFrame,
    spec: SkillTargetSpec,
    means: dict[str, float],
    include_role_interactions: bool = False,
) -> np.ndarray:
    is_bat = spec.discipline == "batting"
    ipl_b_col = "ipl_balls_faced" if is_bat else "ipl_legal_balls_bowled"
    sma_b_col = "sma_balls_faced" if is_bat else "sma_legal_balls_bowled"
    t20i_b_col = "t20i_balls_faced" if is_bat else "t20i_legal_balls_bowled"
    last_b_col = "last_season_ipl_bat_balls" if is_bat else "last_season_ipl_bowl_balls"
    role_col = "pre_cutoff_bat_role" if is_bat else "pre_cutoff_bowl_role"
    roles = BAT_ROLES if is_bat else BOWL_ROLES

    ipl_b = _col_num(df, ipl_b_col, 0.0)
    sma_b = _col_num(df, sma_b_col, 0.0)
    t20i_b = _col_num(df, t20i_b_col, 0.0)
    last_b = _col_num(df, last_b_col, 0.0)

    has_ipl = (ipl_b > 0).astype(float)
    is_rookie = (ipl_b == 0).astype(float)
    has_sma = (sma_b >= spec.min_eval_balls).astype(float)
    has_t20i = (t20i_b >= spec.min_eval_balls).astype(float)

    ipl_ea = np.where(has_ipl > 0, np.nan_to_num(_col_num(df, spec.ipl_ea_col), nan=means["ipl_ea"]) - means["ipl_ea"], 0.0)
    sma_ea = np.where(has_sma > 0, np.nan_to_num(_col_num(df, spec.sma_ea_col), nan=means["sma_ea"]) - means["sma_ea"], 0.0)
    t20i_ea = np.where(has_t20i > 0, np.nan_to_num(_col_num(df, spec.t20i_ea_col), nan=means["t20i_ea"]) - means["t20i_ea"], 0.0)
    sma_aux = np.where(has_sma > 0, np.nan_to_num(_col_num(df, spec.aux_sma_col), nan=means["sma_aux"]) - means["sma_aux"], 0.0)
    t20i_aux = np.where(has_t20i > 0, np.nan_to_num(_col_num(df, spec.aux_t20i_col), nan=means["t20i_aux"]) - means["t20i_aux"], 0.0)

    # Recent form proxy from last season's IPL volume & raw delta (if available)
    last_share = np.where(ipl_b > 0, np.clip(last_b / np.maximum(ipl_b, 1.0), 0.0, 1.0), 0.0)

    cols = [
        is_rookie,
        has_ipl,
        ipl_ea,
        np.log1p(ipl_b),
        last_share,
        has_sma,
        sma_ea,
        sma_aux,
        np.log1p(sma_b),
        has_t20i,
        t20i_ea,
        t20i_aux,
        np.log1p(t20i_b),
    ]

    r_series = df[role_col].fillna("unknown").astype(str)
    for role in roles:
        r_ind = (r_series == role).to_numpy(dtype=float)
        cols.append(r_ind)
        if include_role_interactions:
            cols.append(r_ind * sma_ea)
            cols.append(r_ind * t20i_ea)

    return np.column_stack(cols)


def _fit_predict_parsimonious(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    spec: SkillTargetSpec,
    means: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Experience-stratified low-variance Ridge preventing rookie noise inflation (esp. bowling)."""
    is_bat = spec.discipline == "batting"
    ipl_b_col = "ipl_balls_faced" if is_bat else "ipl_legal_balls_bowled"
    sma_b_col = "sma_balls_faced" if is_bat else "sma_legal_balls_bowled"
    t20i_b_col = "t20i_balls_faced" if is_bat else "t20i_legal_balls_bowled"
    min_src = 40 if is_bat else 48

    def predict_subset(d_tr: pd.DataFrame, d_te: pd.DataFrame, split_is_rookie: bool) -> np.ndarray:
        if d_te.empty:
            return np.array([], dtype=float)
        if len(d_tr) < 15:
            return np.full(len(d_te), means["rookie_y"] if split_is_rookie else means["est_y"], dtype=float)

        y_tr_sub = _col_num(d_tr, spec.actual_col)
        w_tr_sub = np.sqrt(np.maximum(_col_num(d_tr, spec.actual_balls_col, 1.0), 1.0))

        def feats_1d_or_3d(d: pd.DataFrame) -> np.ndarray:
            sma_b = _col_num(d, sma_b_col, 0.0)
            t20i_b = _col_num(d, t20i_b_col, 0.0)
            sma_s = np.where(sma_b >= min_src, np.nan_to_num(_col_num(d, spec.sma_ea_col), nan=means["sma_ea"]) - means["sma_ea"], 0.0)
            t20i_s = np.where(t20i_b >= min_src, np.nan_to_num(_col_num(d, spec.t20i_ea_col), nan=means["t20i_ea"]) - means["t20i_ea"], 0.0)
            if split_is_rookie:
                # Strictly 2 centered cross-league skill signals (0 when no SMAT/T20I data -> predicts rookie mean!)
                return np.column_stack([sma_s, t20i_s])
            ipl_s = np.nan_to_num(_col_num(d, spec.ipl_ea_col), nan=means["ipl_ea"]) - means["ipl_ea"]
            return np.column_stack([ipl_s, sma_s, t20i_s])

        X_tr_s = feats_1d_or_3d(d_tr)
        X_te_s = feats_1d_or_3d(d_te)
        # Scale by training SD safely (no centering of zero-masked columns)
        col_sd = np.maximum(np.std(X_tr_s, axis=0), 1e-4)
        reg = RidgeCV(alphas=np.array([2.0, 10.0, 30.0, 100.0, 300.0]))
        reg.fit(X_tr_s / col_sd, y_tr_sub, sample_weight=w_tr_sub)
        return reg.predict(X_te_s / col_sd)

    tr_rook = _col_num(tr, ipl_b_col, 0.0) == 0
    te_rook = _col_num(te, ipl_b_col, 0.0) == 0

    pred_tr = np.empty(len(tr), dtype=float)
    pred_te = np.empty(len(te), dtype=float)

    pred_tr[tr_rook] = predict_subset(tr[tr_rook], tr[tr_rook], True)
    pred_tr[~tr_rook] = predict_subset(tr[~tr_rook], tr[~tr_rook], False)
    pred_te[te_rook] = predict_subset(tr[tr_rook], te[te_rook], True)
    pred_te[~te_rook] = predict_subset(tr[~tr_rook], te[~te_rook], False)
    return np.clip(pred_tr, spec.lo_clip, spec.hi_clip), np.clip(pred_te, spec.lo_clip, spec.hi_clip)


def fit_predict_skill_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: SkillTargetSpec,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Fit the 6-model Layer B ladder strictly on observed non-zero-ball training rows."""
    means = _train_means(train_df, spec)
    is_bat = spec.discipline == "batting"
    ipl_b_col = "ipl_balls_faced" if is_bat else "ipl_legal_balls_bowled"
    sma_b_col = "sma_balls_faced" if is_bat else "sma_legal_balls_bowled"
    t20i_b_col = "t20i_balls_faced" if is_bat else "t20i_legal_balls_bowled"
    y_tr = _col_num(train_df, spec.actual_col)
    w_tr = np.sqrt(np.maximum(_col_num(train_df, spec.actual_balls_col, 1.0), 1.0))

    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Baseline: Engine A career EB IPL (experience-group mean fallback for 0-ball IPL rookies)
    def pred_ea_eb(d: pd.DataFrame) -> np.ndarray:
        ipl_b = _col_num(d, ipl_b_col, 0.0)
        ea_v = _col_num(d, spec.ipl_ea_col)
        fallback = np.where(ipl_b == 0, means["rookie_y"], means["low_y"])
        return np.clip(np.where((ipl_b > 0) & np.isfinite(ea_v), ea_v, fallback), spec.lo_clip, spec.hi_clip)

    results["model_engine_a_eb"] = (pred_ea_eb(train_df), pred_ea_eb(test_df))

    # 2. Baseline: Previous IPL raw (or population mean for rookies)
    def pred_prev_raw(d: pd.DataFrame) -> np.ndarray:
        if spec.target_name == "bat_sr_diff":
            b = _col_num(d, "last_season_ipl_bat_balls", 0.0)
            r = _col_num(d, "last_season_ipl_bat_sr") - means["prev_sr_mean"]
            raw_c = _col_num(d, "ipl_raw_bat_sr") - means["prev_sr_mean"]
            v = np.where(b >= 20, r, np.where(_col_num(d, ipl_b_col, 0.0) > 0, raw_c, means["rookie_y"]))
            return np.clip(np.nan_to_num(v, nan=means["rookie_y"]), spec.lo_clip, spec.hi_clip)
        if spec.target_name == "bowl_econ_saved":
            b = _col_num(d, "last_season_ipl_bowl_balls", 0.0)
            r = means["prev_ec_mean"] - _col_num(d, "last_season_ipl_bowl_econ")
            raw_c = means["prev_ec_mean"] - _col_num(d, "ipl_raw_bowl_econ")
            v = np.where(b >= 24, r, np.where(_col_num(d, ipl_b_col, 0.0) > 0, raw_c, means["rookie_y"]))
            return np.clip(np.nan_to_num(v, nan=means["rookie_y"]), spec.lo_clip, spec.hi_clip)
        raw_col = f"ipl_raw_{spec.target_name}"
        if raw_col in d.columns:
            v = np.where(_col_num(d, ipl_b_col, 0.0) > 0, _col_num(d, raw_col), means["rookie_y"])
            return np.clip(np.nan_to_num(v, nan=means["rookie_y"]), spec.lo_clip, spec.hi_clip)
        return pred_ea_eb(d)

    results["baseline_prev_ipl_raw"] = (pred_prev_raw(train_df), pred_prev_raw(test_df))

    # 3. Engine B1 cross-league Ridge (non-IPL + IPL skills without rookie separation)
    def build_b1_mat(d: pd.DataFrame) -> np.ndarray:
        ipl_b = _col_num(d, ipl_b_col, 0.0)
        sma_b = _col_num(d, sma_b_col, 0.0)
        t20i_b = _col_num(d, t20i_b_col, 0.0)
        return np.column_stack(
            [
                (ipl_b > 0).astype(float),
                np.where(ipl_b > 0, np.nan_to_num(_col_num(d, spec.ipl_ea_col), nan=means["ipl_ea"]) - means["ipl_ea"], 0.0),
                (sma_b > 0).astype(float),
                np.where(sma_b > 0, np.nan_to_num(_col_num(d, spec.sma_ea_col), nan=means["sma_ea"]) - means["sma_ea"], 0.0),
                np.log1p(sma_b),
                (t20i_b > 0).astype(float),
                np.where(t20i_b > 0, np.nan_to_num(_col_num(d, spec.t20i_ea_col), nan=means["t20i_ea"]) - means["t20i_ea"], 0.0),
                np.log1p(t20i_b),
            ]
        )

    sc_b1 = StandardScaler()
    X_b1_tr = sc_b1.fit_transform(build_b1_mat(train_df))
    X_b1_te = sc_b1.transform(build_b1_mat(test_df))
    reg_b1 = RidgeCV(alphas=np.array([1.0, 5.0, 20.0, 60.0, 150.0]))
    reg_b1.fit(X_b1_tr, y_tr, sample_weight=w_tr)
    results["model_b1_cross_league"] = (
        np.clip(reg_b1.predict(X_b1_tr), spec.lo_clip, spec.hi_clip),
        np.clip(reg_b1.predict(X_b1_te), spec.lo_clip, spec.hi_clip),
    )

    # 4 & 5. B2 Ridge and B2 Role-Calibrated Ridge
    for m_name, inc_int in [("model_b2_ridge", False), ("model_b2_role_cal", True)]:
        sc = StandardScaler()
        X_tr = sc.fit_transform(_build_b2_design(train_df, spec, means, include_role_interactions=inc_int))
        X_te = sc.transform(_build_b2_design(test_df, spec, means, include_role_interactions=inc_int))
        reg = RidgeCV(alphas=np.array([2.0, 10.0, 30.0, 100.0, 300.0]))
        reg.fit(X_tr, y_tr, sample_weight=w_tr)
        results[m_name] = (
            np.clip(reg.predict(X_tr), spec.lo_clip, spec.hi_clip),
            np.clip(reg.predict(X_te), spec.lo_clip, spec.hi_clip),
        )

    # 6. B2 Parsimonious (experience-split low-variance shrinkage)
    results["model_b2_parsimonious"] = _fit_predict_parsimonious(train_df, test_df, spec, means)

    return results


def run_skill_backtest(
    panel: pd.DataFrame,
    eval_seasons: list[str],
    targets: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding-window Layer B conditional skill backtest (strictly on balls > 0)."""
    if targets is None:
        targets = list(SKILL_SPECS.keys())

    pred_frames: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    for t_key in targets:
        spec = SKILL_SPECS[t_key]
        exp_col = "bat_experience_group" if spec.discipline == "batting" else "bowl_experience_group"
        role_col = "pre_cutoff_bat_role" if spec.discipline == "batting" else "pre_cutoff_bowl_role"
        prior_ipl_col = "ipl_balls_faced" if spec.discipline == "batting" else "ipl_legal_balls_bowled"
        sma_b_col = "sma_balls_faced" if spec.discipline == "batting" else "sma_legal_balls_bowled"
        t20i_b_col = "t20i_balls_faced" if spec.discipline == "batting" else "t20i_legal_balls_bowled"

        # Strict invariant: never train or evaluate conditional skill models on 0-ball players
        valid_panel = panel[
            np.isfinite(panel[spec.actual_col])
            & (panel[spec.actual_balls_col].fillna(0.0) >= spec.min_train_balls)
        ].copy()
        if valid_panel.empty:
            continue

        oof_errs: dict[tuple[str, str], list[float]] = {}
        t_preds: list[pd.DataFrame] = []

        for s in sorted(eval_seasons):
            tr = valid_panel[valid_panel["target_season"] < s].copy()
            te = valid_panel[
                (valid_panel["target_season"] == s)
                & (valid_panel[spec.actual_balls_col].fillna(0.0) >= spec.min_eval_balls)
            ].copy()
            if len(tr) < 25 or te.empty:
                continue

            model_outputs = fit_predict_skill_models(tr, te, spec)
            y_tr = _col_num(tr, spec.actual_col)
            y_te = _col_num(te, spec.actual_col)

            for m_name, (yhat_tr, yhat_te) in model_outputs.items():
                tr_abs_e = np.abs(y_tr - yhat_tr)
                lo80 = np.empty(len(te), dtype=float)
                hi80 = np.empty(len(te), dtype=float)
                lo90 = np.empty(len(te), dtype=float)
                hi90 = np.empty(len(te), dtype=float)

                for i, (_, r_te) in enumerate(te.iterrows()):
                    tier = "rookie" if float(r_te[prior_ipl_col]) < 120 else "established"
                    hist_e = oof_errs.get((m_name, tier), [])
                    if len(hist_e) >= 20:
                        q80 = float(np.quantile(hist_e, 0.80))
                        q90 = float(np.quantile(hist_e, 0.90))
                    else:
                        q80 = float(np.quantile(tr_abs_e, 0.80)) * 1.12
                        q90 = float(np.quantile(tr_abs_e, 0.90)) * 1.18
                    lo80[i] = np.clip(yhat_te[i] - q80, spec.lo_clip, spec.hi_clip)
                    hi80[i] = np.clip(yhat_te[i] + q80, spec.lo_clip, spec.hi_clip)
                    lo90[i] = np.clip(yhat_te[i] - q90, spec.lo_clip, spec.hi_clip)
                    hi90[i] = np.clip(yhat_te[i] + q90, spec.lo_clip, spec.hi_clip)

                # Update OOF residuals strictly after season s evaluation
                for i, (_, r_te) in enumerate(te.iterrows()):
                    tier = "rookie" if float(r_te[prior_ipl_col]) < 120 else "established"
                    oof_errs.setdefault((m_name, tier), []).append(float(abs(y_te[i] - yhat_te[i])))

                t_preds.append(
                    pd.DataFrame(
                        {
                            "player_id": te["player_id"].values,
                            "player_name": te["player_name"].values,
                            "target_season": te["target_season"].values,
                            "cutoff_date": te["cutoff_date"].values,
                            "discipline": spec.discipline,
                            "target_name": t_key,
                            "model_name": m_name,
                            "experience_group": te[exp_col].values,
                            "pre_cutoff_role": te[role_col].values,
                            "pre_cutoff_discipline": te["pre_cutoff_discipline"].values,
                            "prior_ipl_balls": te[prior_ipl_col].values,
                            "prior_sma_balls": te[sma_b_col].values,
                            "prior_t20i_balls": te[t20i_b_col].values,
                            "actual_target_balls": te[spec.actual_balls_col].values,
                            "actual": y_te,
                            "predicted": np.round(yhat_te, 4),
                            "pred_ci_lower_80": np.round(lo80, 4),
                            "pred_ci_upper_80": np.round(hi80, 4),
                            "pred_ci_lower_90": np.round(lo90, 4),
                            "pred_ci_upper_90": np.round(hi90, 4),
                            "model_version": MODEL_VERSION_ENGINE_B2,
                        }
                    )
                )

        if not t_preds:
            continue
        t_all = pd.concat(t_preds, ignore_index=True)
        pred_frames.append(t_all)

        # Validation slices
        slices: list[tuple[str, str, pd.DataFrame]] = [("overall", "all", t_all)]
        for ev, g in t_all.groupby("experience_group"):
            slices.append(("experience_group", str(ev), g))
        # Aggregate no_ipl_prior_all for clean comparison
        no_ipl = t_all[t_all["prior_ipl_balls"] == 0]
        if not no_ipl.empty:
            slices.append(("experience_group", "no_ipl_prior_all", no_ipl))
        for rv, g in t_all.groupby("pre_cutoff_role"):
            slices.append(("role", str(rv), g))
        all_r = t_all[t_all["pre_cutoff_discipline"].isin(["all_rounder", "batting_all_rounder", "bowling_all_rounder"])]
        if not all_r.empty:
            slices.append(("role", "all_rounder_any", all_r))
        for sv, g in t_all.groupby("target_season"):
            slices.append(("season", str(sv), g))

        for s_type, s_val, g_df in slices:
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
                        "layer": "layer_b_conditional_skill",
                        "target_name": t_key,
                        "conditioning_scope": f"balls>={spec.min_eval_balls}",
                        "slice_type": s_type,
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
