"""Layer C: Probabilistic Competitor Demand Structural Proxy Model (No Bidder Logs).

Strictly preserves the distinction between:
- Observed actual buyers (used ONLY for < t OOS fitting and >= t post-hoc buyer evaluation), vs.
- Unobserved runner-up / live bidder paddles (unavailable_in_source).

Uses parsimonious within-lot relative demand, liquidity, crowding drag, and prior-franchise
ownership signals; every pursuit probability and conditional competitor WTP is explicitly flagged
as `structural_proxy_model_no_bidder_logs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle
from scout11.engine_e.willingness_to_pay import WTPBundle

COMPETITOR_PROXY_PROVENANCE = "structural_proxy_model_no_bidder_logs"


@dataclass
class CompetitorDemandBundle:
    """Per-(season, candidate, franchise) pursuit proxy, market demand aggregates, and buyer validation."""

    competitor_demand_df: pd.DataFrame
    market_demand_summary_df: pd.DataFrame
    buyer_validation_df: pd.DataFrame
    season_buyer_models: dict[int, dict[str, Any]]


def _attach_within_lot_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute within-lot relative competition features across feasible teams for each candidate."""
    out = df.copy()
    out["is_prior_team_num"] = (
        out["prior_season_team"].notna() & (out["franchise_id"] == out["prior_season_team"])
    ).astype(float)
    out["ability_to_afford_flag"] = (
        out["eligible_slot"].astype(bool)
        & (out["budget_max_bid_nominal_lakh"].to_numpy(dtype=float) >= out["base_price_lakh"].to_numpy(dtype=float))
    )
    feas = out[out["ability_to_afford_flag"]].copy()
    for col in ("marginal_rar_mean", "role_gap_score", "team_purse_per_need_2024", "overseas_crowding_drag_rar"):
        grp = feas.groupby(["playing_season", "candidate_key"])[col]
        mu = grp.transform("mean")
        sd = grp.transform("std").fillna(1.0).clip(lower=1e-3)
        feas[f"{col}_rel"] = feas[col] - mu
        feas[f"{col}_z"] = (feas[col] - mu) / sd

    rel_cols = [
        "playing_season",
        "candidate_key",
        "franchise_id",
        "marginal_rar_mean_rel",
        "role_gap_score_rel",
        "team_purse_per_need_2024_z",
        "overseas_crowding_drag_rar_rel",
    ]
    out = out.merge(feas[rel_cols], on=["playing_season", "candidate_key", "franchise_id"], how="left")
    for c in ("marginal_rar_mean_rel", "role_gap_score_rel", "team_purse_per_need_2024_z", "overseas_crowding_drag_rar_rel"):
        out[c] = out[c].fillna(0.0)
    return out


_BUYER_FEAT_COLS = [
    "marginal_rar_mean_rel",
    "role_gap_score_rel",
    "team_purse_per_need_2024_z",
    "overseas_crowding_drag_rar_rel",
    "is_prior_team_num",
]


def estimate_competitor_demand_oos(
    bundle: EngineEPreAuctionBundle,
    wtp_bundle: WTPBundle,
) -> CompetitorDemandBundle:
    """Chronologically (< auction_year) fit parsimonious buyer-pursuit proxy & validate against observed buyers."""
    wtp_df = wtp_bundle.wtp_df.copy()
    if wtp_df.empty:
        return CompetitorDemandBundle(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})

    sold_out = bundle.heldout_outcomes_df[
        bundle.heldout_outcomes_df["actual_is_sold"] == 1
    ][["playing_season", "candidate_key", "actual_buyer_team"]].copy()

    full = wtp_df.merge(sold_out, on=["playing_season", "candidate_key"], how="left")
    full = _attach_within_lot_relative_features(full)
    full["is_observed_buyer"] = (
        full["actual_buyer_team"].notna() & (full["franchise_id"] == full["actual_buyer_team"])
    ).astype(int)

    seasons = sorted(bundle.seasons)
    season_models: dict[int, dict[str, Any]] = {}
    scored_frames: list[pd.DataFrame] = []
    val_rows: list[dict[str, Any]] = []

    for yr in seasons:
        te = full[full["playing_season"] == yr].copy()
        tr = full[
            (full["playing_season"] < yr)
            & full["actual_buyer_team"].notna()
            & full["ability_to_afford_flag"]
        ].copy()

        X_te = te[_BUYER_FEAT_COLS].to_numpy(dtype=float)
        te_feas = te["ability_to_afford_flag"].to_numpy()

        if len(tr) < 50 or tr["is_observed_buyer"].sum() < 15:
            raw_score = (
                1.4 * te["role_gap_score_rel"].to_numpy(dtype=float)
                + 0.04 * np.clip(te["marginal_rar_mean_rel"].to_numpy(dtype=float), -15.0, 25.0)
                + 0.35 * np.clip(te["team_purse_per_need_2024_z"].to_numpy(dtype=float), -2.5, 2.5)
                + 0.60 * te["is_prior_team_num"].to_numpy(dtype=float)
                - 2.1
            )
            p_raw = 1.0 / (1.0 + np.exp(-np.clip(raw_score, -10.0, 10.0)))
            p_buyer_pair = np.where(te_feas, p_raw, 0.0)
            model_meta = {"model": None, "scaler": None, "regime": "structural_prior_no_prior_bff", "n_train": 0}
        else:
            X_tr = tr[_BUYER_FEAT_COLS].to_numpy(dtype=float)
            y_tr = tr["is_observed_buyer"].to_numpy(dtype=int)
            scaler = StandardScaler()
            X_trs = scaler.fit_transform(X_tr)
            clf = LogisticRegression(C=0.05, max_iter=1000, random_state=42)
            clf.fit(X_trs, y_tr)
            p_pred = clf.predict_proba(scaler.transform(X_te))[:, 1]
            p_buyer_pair = np.where(te_feas, np.clip(p_pred, 1e-4, 0.99), 0.0)
            model_meta = {
                "model": clf,
                "scaler": scaler,
                "regime": "chronological_oos_parsimonious_relative_logit",
                "n_train": int(len(tr)),
            }

        season_models[yr] = model_meta

        # Within-lot normalized buyer probability shares (for buyer validation & ranking)
        te["p_buyer_raw_score"] = np.round(p_buyer_pair, 5)
        sum_scores = te.groupby("candidate_key")["p_buyer_raw_score"].transform("sum").to_numpy(dtype=float)
        te["p_buyer_given_sold"] = np.where(
            sum_scores > 1e-9, np.round(te["p_buyer_raw_score"].to_numpy(dtype=float) / sum_scores, 5), 0.0
        )

        # Scaled bidder-entry proxy incorporating quality & need (explicitly structural proxy, not bidder logs)
        q_sig = np.clip(
            1.0 / (1.0 + np.exp(-0.08 * (te["marginal_rar_mean"].to_numpy(dtype=float) - 6.0))),
            0.15,
            0.95,
        )
        p_comp = np.clip(0.10 + 1.80 * te["p_buyer_raw_score"].to_numpy(dtype=float) * (0.55 + 0.70 * q_sig), 0.02, 0.90)
        te["p_compete_proxy"] = np.where(te_feas, np.round(p_comp, 4), 0.0)
        te["need_score"] = np.round(np.clip(te["role_gap_score"].to_numpy(dtype=float), 0.0, 1.5), 4)
        te["cond_wtp_central_nominal_lakh"] = te["wtp_calibrated_central_nominal_lakh"]
        te["cond_wtp_p25_nominal_lakh"] = te["wtp_conservative_nominal_lakh"]
        te["cond_wtp_p75_nominal_lakh"] = te["wtp_aggressive_nominal_lakh"]
        te["competitor_model_provenance"] = COMPETITOR_PROXY_PROVENANCE
        te["competitor_fit_regime"] = model_meta["regime"]

        # Evaluate strictly on observed SOLD lots (distinguishing buyer prediction from bidder prediction)
        sold_te = te[te["actual_buyer_team"].notna()].copy()
        n_teams_yr = max(int(te["franchise_id"].nunique()), 8)
        if not sold_te.empty:
            feas_sold = sold_te[sold_te["ability_to_afford_flag"]].copy()
            y_b = feas_sold["is_observed_buyer"].to_numpy(dtype=int)
            p_b = np.clip(feas_sold["p_buyer_given_sold"].to_numpy(dtype=float), 1e-5, 1.0 - 1e-5)
            auc = float(roc_auc_score(y_b, p_b)) if len(np.unique(y_b)) > 1 else np.nan
            brier = float(brier_score_loss(y_b, p_b))
            ll = float(log_loss(y_b, p_b))

            top1_hits, top3_hits, ranks = [], [], []
            for _ck, grp in sold_te.groupby("candidate_key"):
                grp_s = grp.sort_values("p_buyer_given_sold", ascending=False).reset_index(drop=True)
                b_rows = grp_s.index[grp_s["is_observed_buyer"] == 1].tolist()
                if b_rows:
                    rk = int(b_rows[0]) + 1
                    ranks.append(rk)
                    top1_hits.append(1.0 if rk == 1 else 0.0)
                    top3_hits.append(1.0 if rk <= 3 else 0.0)

            val_rows.append(
                {
                    "playing_season": yr,
                    "auction_type": str(sold_te["auction_type"].iloc[0]),
                    "evaluation_target": "observed_buyer_prediction_only_no_bidder_logs",
                    "competitor_fit_regime": model_meta["regime"],
                    "n_sold_lots": int(len(ranks)),
                    "n_feasible_team_pairs": int(len(feas_sold)),
                    "n_franchises": int(n_teams_yr),
                    "buyer_roc_auc": round(auc, 4) if np.isfinite(auc) else np.nan,
                    "buyer_brier_score": round(brier, 4),
                    "buyer_log_loss": round(ll, 4),
                    "top1_buyer_accuracy": round(float(np.mean(top1_hits)), 4) if top1_hits else np.nan,
                    "top3_buyer_hit_rate": round(float(np.mean(top3_hits)), 4) if top3_hits else np.nan,
                    "random_top3_baseline": round(min(3.0 / max(n_teams_yr, 1), 1.0), 4),
                    "mean_actual_buyer_rank": round(float(np.mean(ranks)), 2) if ranks else np.nan,
                    "model_version": MODEL_VERSION_ENGINE_E,
                }
            )

        clean_cols = [
            "playing_season",
            "cutoff_date",
            "auction_type",
            "candidate_key",
            "player_id",
            "player_name",
            "franchise_id",
            "pool_cohort",
            "is_rankable_cricketing",
            "best_gap_role",
            "need_score",
            "ability_to_afford_flag",
            "p_buyer_given_sold",
            "p_compete_proxy",
            "marginal_rar_mean",
            "cond_wtp_central_nominal_lakh",
            "cond_wtp_p25_nominal_lakh",
            "cond_wtp_p75_nominal_lakh",
            "max_rational_bid_nominal_lakh",
            "competitor_model_provenance",
            "competitor_fit_regime",
            "model_version",
        ]
        scored_frames.append(te[clean_cols].copy())

    comp_df = pd.concat(scored_frames, ignore_index=True) if scored_frames else pd.DataFrame()

    # Aggregate candidate-level market competition metrics
    mkt_rows: list[dict[str, Any]] = []
    if not comp_df.empty:
        for (yr, ck), grp in comp_df.groupby(["playing_season", "candidate_key"]):
            aff = grp[grp["ability_to_afford_flag"]]
            need_035 = int((aff["need_score"] >= 0.35).sum())
            p_vec = aff["p_compete_proxy"].to_numpy(dtype=float)
            exp_bidders = float(np.sum(p_vec))
            p_zero = float(np.prod(1.0 - p_vec)) if len(p_vec) > 0 else 1.0
            p_any = 1.0 - p_zero
            p_one = float(np.sum(p_vec / np.maximum(1.0 - p_vec, 1e-6) * p_zero)) if len(p_vec) > 0 else 0.0
            p_two_plus = max(0.0, 1.0 - p_zero - p_one)
            wtps_sorted = np.sort(aff["max_rational_bid_nominal_lakh"].to_numpy(dtype=float))[::-1]
            top_wtp = float(wtps_sorted[0]) if len(wtps_sorted) >= 1 else 0.0
            second_wtp = float(wtps_sorted[1]) if len(wtps_sorted) >= 2 else 0.0
            mkt_rows.append(
                {
                    "playing_season": int(yr),
                    "candidate_key": str(ck),
                    "n_franchises_affordable": int(len(aff)),
                    "n_franchises_needing_role": need_035,
                    "expected_competing_bidders": round(exp_bidders, 3),
                    "p_any_competitor": round(p_any, 4),
                    "p_two_plus_competitors": round(p_two_plus, 4),
                    "highest_franchise_wtp_nominal_lakh": round(top_wtp, 2),
                    "second_highest_franchise_wtp_nominal_lakh": round(second_wtp, 2),
                    "competitor_model_provenance": COMPETITOR_PROXY_PROVENANCE,
                }
            )
    mkt_df = pd.DataFrame(mkt_rows)

    val_df = pd.DataFrame(val_rows)
    if not val_df.empty and (val_df["playing_season"] >= 2022).any():
        oos_sub = val_df[val_df["playing_season"] >= 2022]
        w = oos_sub["n_sold_lots"].to_numpy(dtype=float)
        val_df = pd.concat(
            [
                val_df,
                pd.DataFrame(
                    [
                        {
                            "playing_season": 0,
                            "auction_type": "pooled_oos_2022_2026",
                            "evaluation_target": "observed_buyer_prediction_only_no_bidder_logs",
                            "competitor_fit_regime": "chronological_oos_parsimonious_relative_logit",
                            "n_sold_lots": int(oos_sub["n_sold_lots"].sum()),
                            "n_feasible_team_pairs": int(oos_sub["n_feasible_team_pairs"].sum()),
                            "n_franchises": 10,
                            "buyer_roc_auc": round(float(np.average(oos_sub["buyer_roc_auc"], weights=w)), 4),
                            "buyer_brier_score": round(float(np.average(oos_sub["buyer_brier_score"], weights=w)), 4),
                            "buyer_log_loss": round(float(np.average(oos_sub["buyer_log_loss"], weights=w)), 4),
                            "top1_buyer_accuracy": round(float(np.average(oos_sub["top1_buyer_accuracy"], weights=w)), 4),
                            "top3_buyer_hit_rate": round(float(np.average(oos_sub["top3_buyer_hit_rate"], weights=w)), 4),
                            "random_top3_baseline": 0.30,
                            "mean_actual_buyer_rank": round(float(np.average(oos_sub["mean_actual_buyer_rank"], weights=w)), 2),
                            "model_version": MODEL_VERSION_ENGINE_E,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    return CompetitorDemandBundle(
        competitor_demand_df=comp_df,
        market_demand_summary_df=mkt_df,
        buyer_validation_df=val_df,
        season_buyer_models=season_models,
    )
