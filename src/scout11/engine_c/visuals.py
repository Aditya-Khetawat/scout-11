"""Generate reproducible research figures for Engine C (Franchise Intelligence)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def generate_engine_c_figures(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
) -> dict[str, Path]:
    """Generate research plots covering role composition, strength, gaps, marginal spread, rankings, and validation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    rc_df = tables.get("franchise_role_composition", pd.DataFrame())
    st_df = tables.get("franchise_squad_strength", pd.DataFrame())
    gap_df = tables.get("franchise_squad_gaps", pd.DataFrame())
    mv_df = tables.get("franchise_player_marginal_value", pd.DataFrame())
    rk_df = tables.get("franchise_player_rankings", pd.DataFrame())
    val_df = tables.get("franchise_intelligence_validation", pd.DataFrame())

    # 1. Pre-Auction Franchise Role Composition Heatmap (Latest Mini Season 2026 & Mega 2025)
    if not rc_df.empty:
        piv_26 = rc_df[rc_df["playing_season"] == 2026].pivot_table(
            index="franchise_id", columns="role_name", values="availability_weighted_units", aggfunc="first"
        )
        piv_25 = rc_df[rc_df["playing_season"] == 2025].pivot_table(
            index="franchise_id", columns="role_name", values="availability_weighted_units", aggfunc="first"
        )
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
        if not piv_25.empty:
            sns.heatmap(piv_25.round(1), annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[0], cbar=False)
            axes[0].set_title("2025 Mega-Auction Pre-Auction Squad Units")
            plt.setp(axes[0].get_xticklabels(), rotation=40, ha="right")
        if not piv_26.empty:
            sns.heatmap(piv_26.round(1), annot=True, fmt=".1f", cmap="YlGnBu", ax=axes[1])
            axes[1].set_title("2026 Pre-Auction Retained+Traded Squad Units")
            plt.setp(axes[1].get_xticklabels(), rotation=40, ha="right")
        fig.tight_layout()
        p = output_dir / "c_franchise_role_composition.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["c_franchise_role_composition"] = p

    # 2. Pre-Auction Squad Strength & Bowler Phase Overs Coverage (2024 & 2026)
    if not st_df.empty:
        s_lat = st_df[st_df["playing_season"] == st_df["playing_season"].max()].sort_values(
            "projected_pre_auction_xi_rar", ascending=True
        )
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        axes[0].barh(s_lat["franchise_id"], s_lat["projected_pre_auction_xi_rar"], color="#1f77b4", label="Projected Pre-Auction XI RAR")
        axes[0].barh(s_lat["franchise_id"], s_lat["bench_depth_rar"], left=s_lat["projected_pre_auction_xi_rar"], color="#aec7e8", alpha=0.8, label="Bench Depth RAR")
        axes[0].set_title(f"Pre-Auction Retained Squad Strength ({int(s_lat['playing_season'].iloc[0])})")
        axes[0].set_xlabel("Ex-Ante Expected RAR (vs Replacement)")
        axes[0].legend(fontsize=8)

        cov_m = s_lat.melt(
            id_vars=["franchise_id"],
            value_vars=["expected_pp_overs_coverage", "expected_mid_overs_coverage", "expected_death_overs_coverage"],
            var_name="phase",
            value_name="overs_per_match",
        )
        cov_m["phase"] = cov_m["phase"].str.replace("expected_", "").str.replace("_overs_coverage", "")
        sns.barplot(data=cov_m, x="franchise_id", y="overs_per_match", hue="phase", ax=axes[1])
        axes[1].axhline(5.0, color="red", linestyle="--", linewidth=1, label="5-Over Death Benchmark")
        axes[1].set_title(f"Retained Phase Bowling Overs Coverage ({int(s_lat['playing_season'].iloc[0])})")
        axes[1].set_ylabel("Expected Overs / Match")
        fig.tight_layout()
        p = output_dir / "c_squad_strength_by_role.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["c_squad_strength_by_role"] = p

    # 3. Franchise Squad Gaps Heatmap (2025 vs 2026)
    if not gap_df.empty:
        g26 = gap_df[(gap_df["playing_season"] == 2026) & (gap_df["role_name"] != "lower_order")].pivot_table(
            index="franchise_id", columns="role_name", values="composite_shortage_score", aggfunc="first"
        )
        g25 = gap_df[(gap_df["playing_season"] == 2025) & (gap_df["role_name"] != "lower_order")].pivot_table(
            index="franchise_id", columns="role_name", values="composite_shortage_score", aggfunc="first"
        )
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
        if not g25.empty:
            sns.heatmap(g25.round(2), annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[0], cbar=False)
            axes[0].set_title("2025 Pre-Auction Composite Role Shortages")
            plt.setp(axes[0].get_xticklabels(), rotation=40, ha="right")
        if not g26.empty:
            sns.heatmap(g26.round(2), annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1])
            axes[1].set_title("2026 Pre-Auction Composite Role Shortages")
            plt.setp(axes[1].get_xticklabels(), rotation=40, ha="right")
        fig.tight_layout()
        p = output_dir / "c_squad_gap_comparisons.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["c_squad_gap_comparisons"] = p

    # 4. Player-to-Franchise Marginal Value Spread (Proving Context Sensitivity)
    if not mv_df.empty:
        feas = mv_df[mv_df["feasible_for_franchise"] & mv_df["in_season_auction_pool"]].copy()
        if not feas.empty:
            top_spread_pids = (
                feas.groupby(["playing_season", "player_id"], as_index=False)
                .agg(
                    player_name=("player_name", "first"),
                    spread=("cross_franchise_rar_spread", "first"),
                    hi=("marginal_rar_mean", "max"),
                    lo=("marginal_rar_mean", "min"),
                    std_b3=("standalone_b3_uncond_rar", "first"),
                )
                .sort_values("spread", ascending=False)
            )
            lat_yr = int(feas["playing_season"].max())
            lat_top = top_spread_pids[top_spread_pids["playing_season"] == lat_yr].head(12).copy()
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
            if not lat_top.empty:
                lat_top = lat_top.iloc[::-1]
                axes[0].hlines(y=lat_top["player_name"], xmin=lat_top["lo"], xmax=lat_top["hi"], color="#2c7bb6", linewidth=3)
                axes[0].scatter(lat_top["lo"], lat_top["player_name"], color="#d7191c", s=45, label="Most Crowded Franchise (Min)")
                axes[0].scatter(lat_top["hi"], lat_top["player_name"], color="#1a9641", s=45, label="Highest-Need Franchise (Max)")
                axes[0].scatter(lat_top["std_b3"], lat_top["player_name"], color="#444444", marker="x", s=45, label="Standalone B3 RAR")
                axes[0].set_title(f"Same Player Marginal RAR Range Across 10 Franchises ({lat_yr})")
                axes[0].set_xlabel("Expected Marginal RAR")
                axes[0].legend(fontsize=8)

            sns.histplot(top_spread_pids["spread"].dropna(), bins=25, kde=True, ax=axes[1], color="#6b4c9a")
            axes[1].axvline(float(top_spread_pids["spread"].median()), color="red", linestyle="--", label=f"Median Spread = {top_spread_pids['spread'].median():.1f} RAR")
            axes[1].set_title("Cross-Franchise Marginal RAR Spread Distribution (2021-2026)")
            axes[1].set_xlabel("Max Franchise RAR - Min Franchise RAR (same player)")
            axes[1].legend(fontsize=9)
            fig.tight_layout()
            p = output_dir / "c_player_to_franchise_marginal_value.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["c_player_to_franchise_marginal_value"] = p

    # 5. Franchise-Specific Top Surplus Targets Showcase (2026 Official Auction Pool Sample Franchises)
    if not rk_df.empty:
        auc_col = "rank_auction_pool_surplus_d" if "rank_auction_pool_surplus_d" in rk_df.columns else "rank_surplus_model_d"
        rk_26 = rk_df[
            (rk_df["playing_season"] == 2026)
            & rk_df[auc_col].notna()
            & (rk_df[auc_col] <= 5)
            & (rk_df["franchise_id"].isin(["CSK", "KKR", "MI", "RCB"]))
        ].copy()
        if not rk_26.empty:
            fig, ax = plt.subplots(figsize=(13, 6))
            rk_26["lbl"] = rk_26["franchise_id"] + ": " + rk_26["player_name"] + " (" + rk_26["best_role_for_franchise"] + ")"
            rk_26 = rk_26.sort_values(["franchise_id", "expected_value_surplus_model_d_lakh"], ascending=[True, True])
            sns.barplot(data=rk_26, y="lbl", x="expected_value_surplus_model_d_lakh", hue="franchise_id", dodge=False, ax=ax)
            ax.set_title("Top-5 Ex-Ante Auction-Pool Franchise Surplus Targets (2026 Sample Franchises)")
            ax.set_xlabel("Expected Franchise Marginal Surplus (Model D, 2024 INR Lakhs)")
            ax.set_ylabel("")
            fig.tight_layout()
            p = output_dir / "c_franchise_specific_rankings.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["c_franchise_specific_rankings"] = p

    # 6. Historical Validation: Squad-Gap Demand & Counterfactual Buyer Advantage
    if not val_df.empty:
        gd_yr = val_df[(val_df["validation_layer"] == "squad_gap_role_demand") & (val_df["slice_type"] == "season")].sort_values("slice_value")
        cf_yr = val_df[(val_df["validation_layer"] == "counterfactual_buyer_vs_others") & (val_df["slice_type"] == "season")].sort_values("slice_value")
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
        if not gd_yr.empty:
            x = np.arange(len(gd_yr))
            w = 0.36
            axes[0].bar(x - w / 2, gd_yr["group_a_value"], width=w, label="Shortage Role (Critical/Moderate)")
            axes[0].bar(x + w / 2, gd_yr["group_b_value"], width=w, label="Adequate/Surplus Role")
            axes[0].axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(gd_yr["slice_value"])
            axes[0].set_title("Post-Auction Excess Role Acquisitions vs Season-Role Mean")
            axes[0].set_ylabel("Excess Acquired Role Units (vs Peer Mean)")
            axes[0].legend(fontsize=8)
        if not cf_yr.empty:
            x2 = np.arange(len(cf_yr))
            w2 = 0.36
            axes[1].bar(x2 - w2 / 2, cf_yr["group_a_value"], width=w2, label="Actual Buying Franchise Marginal RAR")
            axes[1].bar(x2 + w2 / 2, cf_yr["group_b_value"], width=w2, label="Counterfactual Other Franchises Mean")
            axes[1].set_xticks(x2)
            axes[1].set_xticklabels(cf_yr["slice_value"])
            axes[1].set_title("Counterfactual Marginal Value: Buyer vs Non-Buying Teams")
            axes[1].set_ylabel("Mean Ex-Ante Marginal RAR")
            axes[1].legend(fontsize=8)
        fig.tight_layout()
        p = output_dir / "c_historical_validation_results.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["c_historical_validation_results"] = p

    return written
