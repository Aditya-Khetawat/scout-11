"""Chronological expanding-window backtesting for Engine B1 cross-league translation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from scout11.engine_b1.models import TARGET_SPECS, TargetSpec, fit_and_predict_models
from scout11.engine_b1.overlap import MODEL_VERSION_ENGINE_B1
from scout11.engine_b1.snapshots import (
    build_temporal_snapshots,
    extract_target_ipl_season_outcomes,
)


def _assemble_panel_for_target(
    snapshots: pd.DataFrame,
    outcomes: pd.DataFrame,
    spec: TargetSpec,
) -> pd.DataFrame:
    """Join strictly pre-season snapshots (<= cutoff_date) to IPL season-t targets."""
    if snapshots.empty or outcomes.empty:
        return pd.DataFrame()

    # Keep only rows meeting target evaluation sample threshold
    valid_out = outcomes[
        np.isfinite(outcomes[spec.target_col])
        & (outcomes[spec.target_balls_col].fillna(0.0) >= spec.min_target_balls)
    ][["player_id", "target_season", spec.target_col, spec.target_balls_col]].rename(
        columns={spec.target_col: "target_y", spec.target_balls_col: "target_balls"}
    )
    if valid_out.empty:
        return pd.DataFrame()

    role_col = "primary_batting_role" if spec.discipline == "batting" else "primary_bowling_role"
    balls_col = "balls_faced" if spec.discipline == "batting" else "legal_balls_bowled"
    raw_prefix = "raw_bat_" if spec.discipline == "batting" else "raw_bowl_"

    # Compute raw context-adjusted rate from snapshots if not stored directly
    def prep_comp(comp_name: str, prefix: str, ea_col: str, raw_col: str, aux_col: str | None) -> pd.DataFrame:
        skill_prefix = "ipl" if prefix == "ipl_prior" else prefix
        req_cols = ["player_id", "target_season", f"{prefix}_balls", f"{prefix}_role", f"{skill_prefix}_ea_skill", f"{skill_prefix}_raw_skill"]
        if aux_col is not None and aux_col != ea_col:
            req_cols.append(f"{skill_prefix}_aux")
        sub = snapshots[snapshots["competition"] == comp_name].copy()
        if sub.empty:
            return pd.DataFrame(columns=req_cols)
        if raw_col not in sub.columns:
            # Compute raw_bat_sr_diff / raw_bowl_econ_saved from runs_above_context_avg & balls
            if spec.target_metric == "bat_sr_diff" and "runs_above_context_avg" in sub.columns:
                sub[raw_col] = np.where(sub["balls_faced"] > 0, sub["runs_above_context_avg"] * 100.0 / sub["balls_faced"], np.nan)
            elif spec.target_metric == "bowl_econ_saved" and "runs_saved_above_context_avg" in sub.columns:
                sub[raw_col] = np.where(sub["legal_balls_bowled"] > 0, sub["runs_saved_above_context_avg"] * 6.0 / sub["legal_balls_bowled"], np.nan)
            else:
                sub[raw_col] = np.nan

        keep = ["player_id", "target_season", "player_name", "cutoff_date", balls_col, role_col, ea_col, raw_col]
        if aux_col is not None and aux_col != ea_col:
            keep.append(aux_col)
        avail = [c for c in keep if c in sub.columns]
        out_df = sub[avail].copy()
        skill_prefix = "ipl" if prefix == "ipl_prior" else prefix
        rename_map = {
            balls_col: f"{prefix}_balls",
            role_col: f"{prefix}_role",
            ea_col: f"{skill_prefix}_ea_skill",
            raw_col: f"{skill_prefix}_raw_skill",
        }
        if aux_col is not None and aux_col != ea_col:
            rename_map[aux_col] = f"{skill_prefix}_aux"
        out_df = out_df.rename(columns=rename_map)
        for req_col in (f"{prefix}_balls", f"{prefix}_role", f"{skill_prefix}_ea_skill", f"{skill_prefix}_raw_skill"):
            if req_col not in out_df.columns:
                out_df[req_col] = np.nan
        if aux_col is not None and f"{skill_prefix}_aux" not in out_df.columns:
            out_df[f"{skill_prefix}_aux"] = np.nan
        return out_df

    ipl_s = prep_comp("ipl", "ipl_prior", spec.ipl_ea_col, spec.ipl_raw_col, None)
    sma_s = prep_comp("sma", "sma", spec.sma_ea_col, spec.sma_raw_col, spec.aux_sma_col)
    t20i_s = prep_comp("t20s_male", "t20i", spec.t20i_ea_col, spec.t20i_raw_col, spec.aux_t20i_col)

    panel = valid_out.merge(
        ipl_s[["player_id", "target_season", "ipl_prior_balls", "ipl_prior_role", "ipl_ea_skill", "ipl_raw_skill"]],
        on=["player_id", "target_season"],
        how="left",
    )
    panel = panel.merge(
        sma_s[["player_id", "target_season", "sma_balls", "sma_role", "sma_ea_skill", "sma_raw_skill", "sma_aux"]],
        on=["player_id", "target_season"],
        how="left",
    )
    panel = panel.merge(
        t20i_s[["player_id", "target_season", "t20i_balls", "t20i_role", "t20i_ea_skill", "t20i_raw_skill", "t20i_aux"]],
        on=["player_id", "target_season"],
        how="left",
    )

    # Attach player_name and cutoff_date from snapshots
    meta = (
        snapshots[["player_id", "target_season", "player_name", "cutoff_date"]]
        .drop_duplicates(subset=["player_id", "target_season"])
    )
    panel = panel.merge(meta, on=["player_id", "target_season"], how="left")

    for col in ("ipl_prior_balls", "sma_balls", "t20i_balls"):
        panel[col] = pd.to_numeric(panel[col], errors="coerce").fillna(0.0)

    # Strictly pre-cutoff role resolution (IPL prior if sufficient -> SMAT -> T20I -> unknown)
    def pick_role(row: pd.Series) -> str:
        min_b = 40 if spec.discipline == "batting" else 48
        if row["ipl_prior_balls"] >= min_b and pd.notna(row.get("ipl_prior_role")) and row["ipl_prior_role"] not in ("insufficient_sample", "non_batter", "non_bowler"):
            return str(row["ipl_prior_role"])
        if row["sma_balls"] >= min_b and pd.notna(row.get("sma_role")) and row["sma_role"] not in ("insufficient_sample", "non_batter", "non_bowler"):
            return str(row["sma_role"])
        if row["t20i_balls"] >= min_b and pd.notna(row.get("t20i_role")) and row["t20i_role"] not in ("insufficient_sample", "non_batter", "non_bowler"):
            return str(row["t20i_role"])
        return "unknown"

    panel["pre_cutoff_role"] = panel.apply(pick_role, axis=1)
    panel["ipl_experience_group"] = np.where(
        panel["ipl_prior_balls"] == 0,
        "no_ipl_prior",
        np.where(panel["ipl_prior_balls"] < 120, "low_ipl_prior", "established_ipl"),
    )
    panel["has_non_ipl_prior"] = (panel["sma_balls"] >= spec.min_target_balls) | (panel["t20i_balls"] >= spec.min_target_balls)
    panel["max_non_ipl_balls"] = np.maximum(panel["sma_balls"], panel["t20i_balls"])
    panel["source_sample_bin"] = np.where(
        panel["max_non_ipl_balls"] == 0,
        "none",
        np.where(
            panel["max_non_ipl_balls"] < 60,
            "small_1_59",
            np.where(panel["max_non_ipl_balls"] < 150, "medium_60_149", "large_150_plus"),
        ),
    )
    return panel


def _compute_validation_metrics(df: pd.DataFrame, target_metric: str, discipline: str, slice_type: str, slice_value: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m_name, grp in df.groupby("model_name"):
        y = grp["actual"].to_numpy(dtype=float)
        yhat = grp["predicted"].to_numpy(dtype=float)
        n = len(grp)
        if n < 3:
            continue
        err = y - yhat
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        pr = float(pearsonr(y, yhat)[0]) if np.std(y) > 1e-12 and np.std(yhat) > 1e-12 else None
        sr = float(spearmanr(y, yhat)[0]) if np.std(y) > 1e-12 and np.std(yhat) > 1e-12 else None
        cov80 = float(np.mean((y >= grp["pred_ci_lower_80"]) & (y <= grp["pred_ci_upper_80"])))
        cov90 = float(np.mean((y >= grp["pred_ci_lower_90"]) & (y <= grp["pred_ci_upper_90"])))
        out.append(
            {
                "target_metric": target_metric,
                "discipline": discipline,
                "model_name": m_name,
                "slice_type": slice_type,
                "slice_value": slice_value,
                "n_predictions": int(n),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "pearson_r": round(pr, 4) if pr is not None and np.isfinite(pr) else None,
                "spearman_rho": round(sr, 4) if sr is not None and np.isfinite(sr) else None,
                "coverage_80": round(cov80, 4),
                "coverage_90": round(cov90, 4),
                "model_version": MODEL_VERSION_ENGINE_B1,
            }
        )
    return out


def run_chronological_backtest(
    snapshots: pd.DataFrame | None = None,
    outcomes: pd.DataFrame | None = None,
    eval_seasons: list[str] | None = None,
    target_metrics: list[str] | None = None,
    db_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run expanding-window backtest across IPL seasons (train on < t, evaluate on t)."""
    all_seasons = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    if eval_seasons is None:
        eval_seasons = ["2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    if target_metrics is None:
        target_metrics = list(TARGET_SPECS.keys())

    snaps = snapshots if snapshots is not None else build_temporal_snapshots(target_seasons=all_seasons, db_path=db_path)
    outs = outcomes if outcomes is not None else extract_target_ipl_season_outcomes(target_seasons=all_seasons, db_path=db_path)

    pred_rows: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    for m_key in target_metrics:
        spec = TARGET_SPECS[m_key]
        panel = _assemble_panel_for_target(snaps, outs, spec)
        if panel.empty:
            continue

        # Store OOF residuals by model & experience tier for conformal intervals
        oof_abs_err: dict[tuple[str, str], list[float]] = {}
        metric_preds: list[pd.DataFrame] = []

        for t_season in sorted(eval_seasons):
            train_df = panel[panel["target_season"] < t_season].copy()
            test_df = panel[panel["target_season"] == t_season].copy()
            if len(train_df) < 25 or test_df.empty:
                continue

            preds_dict = fit_and_predict_models(train_df, test_df, spec)
            # In-sample train predictions for cold-start residual quantile fallback
            train_preds_dict = fit_and_predict_models(train_df, train_df, spec)

            for m_name, yhat_test in preds_dict.items():
                yhat_train = train_preds_dict[m_name]
                tr_err = np.abs(train_df["target_y"].to_numpy(dtype=float) - yhat_train)

                ci_low_80 = np.empty(len(test_df), dtype=float)
                ci_high_80 = np.empty(len(test_df), dtype=float)
                ci_low_90 = np.empty(len(test_df), dtype=float)
                ci_high_90 = np.empty(len(test_df), dtype=float)

                for idx, (_, r_te) in enumerate(test_df.iterrows()):
                    tier_key = "rookie" if r_te["ipl_prior_balls"] < 120 else "established"
                    hist_errs = oof_abs_err.get((m_name, tier_key), [])
                    if len(hist_errs) >= 15:
                        q80 = float(np.quantile(hist_errs, 0.80))
                        q90 = float(np.quantile(hist_errs, 0.90))
                    else:
                        # Slightly inflate training residual quantile for finite-sample protection
                        q80 = float(np.quantile(tr_err, 0.80)) * 1.10
                        q90 = float(np.quantile(tr_err, 0.90)) * 1.15
                    ci_low_80[idx] = yhat_test[idx] - q80
                    ci_high_80[idx] = yhat_test[idx] + q80
                    ci_low_90[idx] = yhat_test[idx] - q90
                    ci_high_90[idx] = yhat_test[idx] + q90

                # Update OOF residuals strictly AFTER predicting season t
                actual_test = test_df["target_y"].to_numpy(dtype=float)
                for idx, (_, r_te) in enumerate(test_df.iterrows()):
                    tier_key = "rookie" if r_te["ipl_prior_balls"] < 120 else "established"
                    oof_abs_err.setdefault((m_name, tier_key), []).append(float(abs(actual_test[idx] - yhat_test[idx])))

                df_pred = pd.DataFrame(
                    {
                        "player_id": test_df["player_id"].values,
                        "player_name": test_df["player_name"].values,
                        "target_season": test_df["target_season"].values,
                        "cutoff_date": test_df["cutoff_date"].values,
                        "discipline": spec.discipline,
                        "target_metric": m_key,
                        "model_name": m_name,
                        "pre_cutoff_role": test_df["pre_cutoff_role"].values,
                        "ipl_experience_group": test_df["ipl_experience_group"].values,
                        "source_sample_bin": test_df["source_sample_bin"].values,
                        "ipl_prior_balls": test_df["ipl_prior_balls"].values,
                        "sma_balls": test_df["sma_balls"].values,
                        "t20i_balls": test_df["t20i_balls"].values,
                        "target_balls": test_df["target_balls"].values,
                        "ipl_ea_skill": test_df["ipl_ea_skill"].values,
                        "sma_ea_skill": test_df["sma_ea_skill"].values,
                        "t20i_ea_skill": test_df["t20i_ea_skill"].values,
                        "actual": actual_test,
                        "predicted": np.round(yhat_test, 4),
                        "pred_ci_lower_80": np.round(ci_low_80, 4),
                        "pred_ci_upper_80": np.round(ci_high_80, 4),
                        "pred_ci_lower_90": np.round(ci_low_90, 4),
                        "pred_ci_upper_90": np.round(ci_high_90, 4),
                        "model_version": MODEL_VERSION_ENGINE_B1,
                    }
                )
                metric_preds.append(df_pred)

        if not metric_preds:
            continue

        m_pred_all = pd.concat(metric_preds, ignore_index=True)
        pred_rows.append(m_pred_all)

        # Aggregate validation slices
        val_rows.extend(_compute_validation_metrics(m_pred_all, m_key, spec.discipline, "overall", "all"))

        for exp_val, grp in m_pred_all.groupby("ipl_experience_group"):
            val_rows.extend(_compute_validation_metrics(grp, m_key, spec.discipline, "ipl_experience_group", str(exp_val)))

        # Key scouting slice: rookie/low-IPL players (<120 IPL prior balls) who DO have SMAT/T20I data
        rookies_with_src = m_pred_all[
            (m_pred_all["ipl_prior_balls"] < 120) & ((m_pred_all["sma_balls"] >= 40) | (m_pred_all["t20i_balls"] >= 40))
        ]
        if not rookies_with_src.empty:
            val_rows.extend(_compute_validation_metrics(rookies_with_src, m_key, spec.discipline, "scouting_focus", "low_or_no_ipl_with_other_t20"))

        # Zero-IPL-prior players WITH non-IPL T20 history
        zero_ipl_with_src = m_pred_all[
            (m_pred_all["ipl_prior_balls"] == 0) & ((m_pred_all["sma_balls"] >= 40) | (m_pred_all["t20i_balls"] >= 40))
        ]
        if not zero_ipl_with_src.empty:
            val_rows.extend(_compute_validation_metrics(zero_ipl_with_src, m_key, spec.discipline, "scouting_focus", "zero_ipl_with_other_t20"))

        for role_val, grp in m_pred_all.groupby("pre_cutoff_role"):
            val_rows.extend(_compute_validation_metrics(grp, m_key, spec.discipline, "role", str(role_val)))

        for sbin, grp in m_pred_all.groupby("source_sample_bin"):
            val_rows.extend(_compute_validation_metrics(grp, m_key, spec.discipline, "source_sample_bin", str(sbin)))

        for s_val, grp in m_pred_all.groupby("target_season"):
            val_rows.extend(_compute_validation_metrics(grp, m_key, spec.discipline, "season", str(s_val)))

    preds_df = pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()
    val_df = pd.DataFrame(val_rows)
    return preds_df, val_df
