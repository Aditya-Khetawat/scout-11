"""Layer B: Economic valuation (WAR, contribution index, uniform shadow price) & sensitivity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scout11.config import PROCESSED_DIR
from scout11.engine_b2.opportunity import _safe_col
from scout11.engine_b3.audit import MODEL_VERSION_ENGINE_B3, compute_empirical_runs_per_win


def _compute_season_shadow_price(
    contrib_df: pd.DataFrame,
    auction_df: pd.DataFrame,
    rpw_by_season: dict[str, float],
    default_lakh_per_war: float = 550.0,
) -> dict[str, dict[str, float]]:
    """Compute a strictly uniform per-season league shadow price (2024 Lakh/WAR) from prior auctions only.

    Crucially, this scalar depends only on macro historical spend-to-surplus in seasons < target_season,
    never on the individual player's own realized auction price.
    """
    out: dict[str, dict[str, float]] = {}
    seasons = sorted(contrib_df["target_season"].astype(str).unique().tolist())

    # Precompute linked valid SOLD + RETAINED_EXPLICIT spend per historical auction year
    valid_spend = (
        auction_df[
            auction_df["record_category"].isin(["SOLD", "RETAINED_EXPLICIT"])
            & auction_df["real_price_2024_lakh"].notna()
            & (auction_df["real_price_2024_lakh"] > 0)
        ]
        .groupby("auction_year")
        .agg(
            total_real_spend=("real_price_2024_lakh", "sum"),
            n_paid=("real_price_2024_lakh", "size"),
            mean_real_spend=("real_price_2024_lakh", "mean"),
        )
        .to_dict(orient="index")
    )

    for s in seasons:
        yr_int = int(s)
        rpw = rpw_by_season.get(s, 80.0)

        # Estimate macro implied Lakh / positive-RAR across strictly prior seasons (< yr_int)
        # where both ex-ante/realized RAR and auction spend exist
        prior_ratios_war: list[float] = []
        for prev_s in seasons:
            if int(prev_s) >= yr_int:
                continue
            sp_info = valid_spend.get(int(prev_s))
            if not sp_info or sp_info["n_paid"] < 20:
                continue
            c_prev = contrib_df[contrib_df["target_season"] == prev_s]
            a_prev = auction_df[
                (auction_df["auction_year"] == int(prev_s))
                & auction_df["record_category"].isin(["SOLD", "RETAINED_EXPLICIT"])
                & auction_df["real_price_2024_lakh"].notna()
                & auction_df["player_id"].notna()
            ][["player_id", "real_price_2024_lakh"]].drop_duplicates(subset=["player_id"])
            joined = c_prev.merge(a_prev, on="player_id", how="inner")
            if len(joined) < 15:
                continue
            pos_war = np.sum(np.maximum(_safe_col(joined, "uncond_total_rar_mean", 0.0) / rpw_by_season.get(prev_s, rpw), 0.05))
            tot_spend = float(joined["real_price_2024_lakh"].sum())
            if pos_war > 1.0:
                prior_ratios_war.append(tot_spend / pos_war)

        if prior_ratios_war:
            lakh_per_war = float(np.clip(np.median(prior_ratios_war), 250.0, 1200.0))
            source_note = f"macro_prior_auctions_median_n={len(prior_ratios_war)}"
        else:
            # 2019 seed: scale from average prior 2014-2018 sold spend per active starter (~120 active positive WAR pool across 8 squads)
            hist_sp = [v["total_real_spend"] for y, v in valid_spend.items() if 2014 <= y < yr_int and v["n_paid"] >= 40]
            if hist_sp:
                # Across an 8-team IPL auction cycle (~180 sold+retained), roughly ~40 league-wide positive WAR above fringe replacement
                lakh_per_war = float(np.clip(np.mean(hist_sp) / 35.0, 250.0, 1000.0))
                source_note = "seed_2014_2018_macro_spend_pool"
            else:
                lakh_per_war = default_lakh_per_war
                source_note = "default_prior"

        out[s] = {
            "runs_per_win": round(float(rpw), 2),
            "implied_2024_lakh_per_war": round(float(lakh_per_war), 2),
            "implied_2024_lakh_per_run": round(float(lakh_per_war / max(rpw, 1.0)), 4),
            "conversion_source": source_note,
        }

    return out


def build_intrinsic_valuations(
    contributions_df: pd.DataFrame,
    auction_df: pd.DataFrame,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Convert Layer A RAR distributions into WAR, Contribution Index, and uniform intrinsic values."""
    if contributions_df.empty:
        return pd.DataFrame()

    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    seasons = sorted(contributions_df["target_season"].astype(str).unique().tolist())

    rpw_stats: dict[str, dict[str, float]] = {}
    for s in seasons:
        rpw_stats[s] = compute_empirical_runs_per_win(cutoff_season=s, db_path=target_db)
    rpw_map = {s: v["runs_per_win"] for s, v in rpw_stats.items()}

    macro_conv = _compute_season_shadow_price(contributions_df, auction_df, rpw_map)

    out = contributions_df.copy()
    out["runs_per_win"] = out["target_season"].astype(str).map(lambda s: macro_conv[s]["runs_per_win"])
    out["implied_2024_lakh_per_war"] = out["target_season"].astype(str).map(lambda s: macro_conv[s]["implied_2024_lakh_per_war"])
    out["implied_2024_lakh_per_run"] = out["target_season"].astype(str).map(lambda s: macro_conv[s]["implied_2024_lakh_per_run"])
    out["conversion_source"] = out["target_season"].astype(str).map(lambda s: macro_conv[s]["conversion_source"])

    rpw_vec = out["runs_per_win"].to_numpy(dtype=float)
    lpw_vec = out["implied_2024_lakh_per_war"].to_numpy(dtype=float)

    for prefix in ("cond", "uncond"):
        for stat in ("mean", "sd", "p10", "p50", "p90"):
            rar_col = f"{prefix}_total_rar_{stat}"
            war_vals = _safe_col(out, rar_col, 0.0) / np.maximum(rpw_vec, 1.0)
            out[f"{prefix}_war_{stat}"] = np.round(war_vals, 4)

    # Signed economic value (in constant 2024 INR Lakhs) preserves negative replacement surpluses cleanly
    for stat in ("mean", "sd", "p10", "p50", "p90"):
        out[f"intrinsic_value_2024_lakh_{stat}"] = np.round(
            _safe_col(out, f"uncond_war_{stat}", 0.0) * lpw_vec, 2
        )
    out["cond_intrinsic_value_2024_lakh_mean"] = np.round(
        _safe_col(out, "cond_war_mean", 0.0) * lpw_vec, 2
    )

    # Price-free Normalized Contribution Index per season (50 = active_ipl_pool mean, +15 = +1 SD)
    idx_vals = np.full(len(out), 50.0, dtype=float)
    for s, grp in out.groupby("target_season"):
        act = grp[grp["eligibility_cohort"] == "active_ipl_pool"]["uncond_total_rar_mean"]
        mu = float(act.mean()) if not act.empty else float(grp["uncond_total_rar_mean"].mean())
        sd = max(float(act.std(ddof=0)) if len(act) > 1 else float(grp["uncond_total_rar_mean"].std(ddof=0)), 1.0)
        idx_vals[grp.index] = np.clip(50.0 + 15.0 * ((grp["uncond_total_rar_mean"] - mu) / sd), 0.0, 100.0)
    out["intrinsic_contribution_index"] = np.round(idx_vals, 2)

    # Also store realized WAR for retrospective evaluation (strictly NEVER used as predictor)
    out["actual_total_war"] = np.round(_safe_col(out, "actual_total_rar", 0.0) / np.maximum(rpw_vec, 1.0), 4)
    out["model_version"] = MODEL_VERSION_ENGINE_B3
    return out


def run_valuation_sensitivity(
    valuations_df: pd.DataFrame,
    auction_df: pd.DataFrame,
) -> pd.DataFrame:
    """Test ranking stability across replacement definitions, RPW, wicket weight, and inflation."""
    if valuations_df.empty:
        return pd.DataFrame()

    # Evaluate stability on active/serious candidates (active_ipl_pool or linked auction pool, prob_appear >= 0.02)
    cand = valuations_df[
        (valuations_df["eligibility_cohort"] == "active_ipl_pool")
        | (_safe_col(valuations_df, "prob_appear_mean", 0.0) >= 0.02)
    ].copy()
    if cand.empty:
        cand = valuations_df.copy()

    base_val = _safe_col(cand, "intrinsic_value_2024_lakh_mean", 0.0)
    lpw = _safe_col(cand, "implied_2024_lakh_per_war", 550.0)
    rpw = _safe_col(cand, "runs_per_win", 80.0)
    rar_base = _safe_col(cand, "uncond_total_rar_mean", 0.0)

    # Market index adjustment ratio per year (sensitivity to IPL auction spend inflation vs CPI)
    mkt_map = (
        auction_df[auction_df["is_valid_sold_price"]][["auction_year", "market_index_to_2023", "inflation_factor_2024"]]
        .drop_duplicates(subset=["auction_year"])
        .set_index("auction_year")
        .to_dict(orient="index")
    )
    mkt_scale = np.array(
        [
            (
                mkt_map[int(y)]["inflation_factor_2024"] / max(mkt_map[int(y)]["market_index_to_2023"], 0.1)
                if int(y) in mkt_map and mkt_map[int(y)]["market_index_to_2023"] > 0
                else 1.0
            )
            for y in cand["target_season"]
        ],
        dtype=float,
    )

    scenarios: list[tuple[str, np.ndarray]] = [
        ("baseline_fringe_empirical_rpw_w0.5", base_val),
        ("repl_role_p25", (_safe_col(cand, "uncond_total_rar_p25_bench", 0.0) / np.maximum(rpw, 1.0)) * lpw),
        ("repl_zero_context_avg", (_safe_col(cand, "uncond_total_rar_zero_bench", 0.0) / np.maximum(rpw, 1.0)) * lpw),
        ("rpw_65_runs_per_win", (rar_base / 65.0) * lpw),
        ("rpw_95_runs_per_win", (rar_base / 95.0) * lpw),
        ("bowl_wicket_weight_0.0", (_safe_col(cand, "uncond_total_rar_wkt0", 0.0) / np.maximum(rpw, 1.0)) * lpw),
        ("bowl_wicket_weight_1.0", (_safe_col(cand, "uncond_total_rar_wkt1", 0.0) / np.maximum(rpw, 1.0)) * lpw),
        ("ipl_market_spend_index", base_val * np.clip(mkt_scale, 0.5, 2.0)),
    ]

    rows: list[dict[str, Any]] = []
    # Compare seasonal Top-20 stability + pooled Spearman rank correlation vs baseline
    cand["base_val"] = base_val
    base_top20 = set()
    for s, grp in cand.groupby("target_season"):
        top = grp.sort_values("base_val", ascending=False).head(20)
        for pid in top["player_id"]:
            base_top20.add((str(s), str(pid)))

    for scen_name, alt_vec in scenarios:
        cand["alt_val"] = alt_vec
        rho = float(spearmanr(cand["base_val"], cand["alt_val"]).statistic) if np.std(alt_vec) > 0 else 0.0
        mae_diff = float(np.mean(np.abs(cand["alt_val"] - cand["base_val"])))

        alt_top20 = set()
        for s, grp in cand.groupby("target_season"):
            top = grp.sort_values("alt_val", ascending=False).head(20)
            for pid in top["player_id"]:
                alt_top20.add((str(s), str(pid)))

        inter = len(base_top20 & alt_top20)
        union = len(base_top20 | alt_top20)
        jacc = float(inter / union) if union > 0 else 1.0

        rows.append(
            {
                "scenario": scen_name,
                "n_player_seasons": len(cand),
                "spearman_vs_baseline": round(rho, 4),
                "top20_seasonal_jaccard": round(jacc, 4),
                "mean_abs_val_shift_2024_lakh": round(mae_diff, 2),
                "median_val_2024_lakh": round(float(np.median(alt_vec)), 2),
                "p90_val_2024_lakh": round(float(np.quantile(alt_vec, 0.90)), 2),
                "model_version": MODEL_VERSION_ENGINE_B3,
            }
        )

    return pd.DataFrame(rows)
