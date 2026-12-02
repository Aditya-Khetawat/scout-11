"""Research charts for Engine D (Squad Construction, Alternatives, Backtest, and Sensitivity)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def generate_engine_d_figures(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
) -> dict[str, Path]:
    """Generate 5 publication-grade figures summarizing Engine D optimization & historical validation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    alt_df = tables.get("squad_alternative_comparison", pd.DataFrame())
    val_df = tables.get("squad_optimisation_validation", pd.DataFrame())
    sens_df = tables.get("squad_optimisation_sensitivity", pd.DataFrame())

    # 1. Risk-Return & Cost-Efficiency Pareto Frontier (Engine D Alternatives vs Historical Benchmark, 2025 Mega & 2026 Mini)
    if not val_df.empty:
        focus = val_df[
            val_df["playing_season"].isin([2025, 2026])
            & val_df["method_name"].isin(
                [
                    "engine_d_expected_value",
                    "engine_d_risk_adjusted",
                    "engine_d_balanced_depth",
                    "engine_d_cost_efficient",
                    "actual_historical",
                    "baseline_greedy_intrinsic",
                ]
            )
        ].copy()
        if not focus.empty:
            agg = (
                focus.groupby(["playing_season", "method_name"], as_index=False)
                .agg(
                    mean_ev=("expected_team_rar", "mean"),
                    mean_cvar=("cvar_20_rar", "mean"),
                    mean_spend=("auction_spend_lakh", "mean"),
                    mean_roles=("roles_covered_count", "mean"),
                )
            )
            agg["label"] = agg["method_name"].str.replace("engine_d_", "ED: ").str.replace("baseline_", "")
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

            for yr, ax, title in [
                (2025, axes[0], "2025 Mega-Auction: Expected Strength vs Cost (Franchise Mean)"),
                (2026, axes[1], "2026 Mini-Auction: Expected Strength vs Downside CVaR-20%"),
            ]:
                sub = agg[agg["playing_season"] == yr].sort_values("mean_ev")
                if sub.empty:
                    continue
                x_col = "mean_spend" if yr == 2025 else "mean_cvar"
                sns.scatterplot(
                    data=sub,
                    x=x_col,
                    y="mean_ev",
                    hue="label",
                    style="label",
                    s=150,
                    ax=ax,
                    legend=(yr == 2025),
                )
                offsets = [(6, -12), (6, 4), (-110, 6), (6, 12), (-115, -14), (6, -4)]
                for idx_pt, r in enumerate(sub.itertuples()):
                    xv = float(getattr(r, x_col))
                    dx, dy = offsets[idx_pt % len(offsets)]
                    ax.annotate(r.label, (xv, float(r.mean_ev)), textcoords="offset points", xytext=(dx, dy), fontsize=8.0)
                ax.set_title(title)
                ax.set_xlabel("Mean Auction Spend (INR Lakhs)" if yr == 2025 else "Mean Tail Downside CVaR-20% (Team RAR)")
                ax.set_ylabel("Mean Expected Team RAR (Scenario Simulator)")
            fig.tight_layout()
            p = output_dir / "d_alternatives_risk_return_cost.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["d_alternatives_risk_return_cost"] = p

    # 2. Historical Backtest: Engine D Alternatives vs Baselines Across 2021-2026
    if not val_df.empty:
        bt = val_df[val_df["is_feasible"]].copy()
        if not bt.empty:
            bt["method_short"] = (
                bt["method_name"]
                .str.replace("engine_d_", "ED: ")
                .str.replace("baseline_", "Base: ")
                .str.replace("actual_historical", "Actual Hist.")
            )
            order = (
                bt.groupby("method_short")["expected_team_rar"].mean().sort_values(ascending=False).index.tolist()
            )
            fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
            sns.barplot(
                data=bt,
                x="expected_team_rar",
                y="method_short",
                hue="auction_type",
                order=order,
                ax=axes[0],
                errorbar=("ci", 95),
            )
            axes[0].set_title("Ex-Ante Expected Team RAR Across 58 Franchise-Seasons (2021-2026)")
            axes[0].set_xlabel("Expected Team RAR (Mean +/- 95% CI)")
            axes[0].set_ylabel("")

            sns.barplot(
                data=bt,
                x="cvar_20_rar",
                y="method_short",
                hue="auction_type",
                order=order,
                ax=axes[1],
                errorbar=("ci", 95),
            )
            axes[1].set_title("Scenario Downside Protection: CVaR-20% Team RAR (2021-2026)")
            axes[1].set_xlabel("Mean Worst-20% Scenarios Team RAR")
            axes[1].set_ylabel("")
            fig.tight_layout()
            p = output_dir / "d_optimised_vs_baselines_backtest.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["d_optimised_vs_baselines_backtest"] = p

    # 3. Structural Role Coverage & Spend Efficiency Comparison
    if not val_df.empty:
        sel = val_df[
            val_df["method_name"].isin(
                [
                    "engine_d_expected_value",
                    "engine_d_risk_adjusted",
                    "engine_d_balanced_depth",
                    "engine_d_cost_efficient",
                    "actual_historical",
                    "baseline_greedy_intrinsic",
                    "baseline_greedy_marginal_c",
                ]
            )
        ].copy()
        if not sel.empty:
            sel["method_short"] = sel["method_name"].str.replace("engine_d_", "ED: ").str.replace("baseline_", "Base: ")
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
            sns.boxplot(data=sel, x="method_short", y="roles_covered_count", ax=axes[0], color="#4c72b0")
            axes[0].set_title("Functional Role Coverage Distribution (out of 8 Core Roles)")
            axes[0].set_ylabel("Roles Adequately Covered")
            axes[0].set_xlabel("")
            plt.setp(axes[0].get_xticklabels(), rotation=32, ha="right")

            sns.boxplot(data=sel, x="method_short", y="role_balance_penalty", ax=axes[1], color="#dd8452")
            axes[1].set_title("Structural Imbalance Penalty (Lower = More Complete Squad)")
            axes[1].set_ylabel("Composite Role Deficit Penalty (RAR)")
            axes[1].set_xlabel("")
            plt.setp(axes[1].get_xticklabels(), rotation=32, ha="right")
            fig.tight_layout()
            p = output_dir / "d_role_coverage_comparison.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["d_role_coverage_comparison"] = p

    # 4. Franchise-Specific 2026 Alternatives Showcase (KKR, CSK, LSG, MI)
    if not alt_df.empty:
        f26 = alt_df[(alt_df["playing_season"] == 2026) & (alt_df["franchise_id"].isin(["KKR", "CSK", "LSG", "MI"]))].copy()
        if not f26.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
            sns.barplot(data=f26, x="franchise_id", y="expected_team_rar", hue="strategy_name", ax=axes[0])
            axes[0].set_title("2026 Franchise Alternatives: Expected Team RAR")
            axes[0].set_ylabel("Expected Team RAR")
            axes[0].set_xlabel("Franchise")

            sns.barplot(data=f26, x="franchise_id", y="expected_auction_spend_lakh", hue="strategy_name", ax=axes[1])
            axes[1].set_title("2026 Franchise Alternatives: Expected Auction Expenditure")
            axes[1].set_ylabel("Expected Nominal Auction Spend (INR Lakhs)")
            axes[1].set_xlabel("Franchise")
            fig.tight_layout()
            p = output_dir / "d_franchise_alternatives_2026.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["d_franchise_alternatives_2026"] = p

    # 5. Sensitivity & Selection Stability Analysis
    if not sens_df.empty:
        s_sum = (
            sens_df.groupby("perturbation_name", as_index=False)
            .agg(
                feasibility_pct=("is_feasible", lambda s: 100.0 * float(np.mean(s))),
                mean_jaccard=("jaccard_buys_vs_baseline", "mean"),
                mean_ev_delta=("ev_rar_delta_vs_baseline", "mean"),
            )
            .sort_values("mean_jaccard", ascending=True)
        )
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
        sns.barplot(data=s_sum, y="perturbation_name", x="mean_jaccard", color="#55a868", ax=axes[0])
        axes[0].set_xlim(0.0, 1.05)
        axes[0].set_title("Selection Stability Under Assumption Perturbations")
        axes[0].set_xlabel("Mean Jaccard Overlap of New Signings vs Baseline EV")
        axes[0].set_ylabel("")

        sns.barplot(data=s_sum, y="perturbation_name", x="feasibility_pct", color="#c44e52", ax=axes[1])
        axes[1].set_xlim(0.0, 108.0)
        axes[1].set_title("Constraint Feasibility Rate Across Sampled Franchises (%)")
        axes[1].set_xlabel("Feasible Runs (%)")
        axes[1].set_ylabel("")
        fig.tight_layout()
        p = output_dir / "d_sensitivity_stability.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["d_sensitivity_stability"] = p

    return written
