"""Generate analytical visualisations for the Engine B1 cross-league research report."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scout11.config import PROJECT_ROOT
from scout11.engine_b1.analysis import SelectionBiasResult


def generate_engine_b1_figures(
    overlap_df: pd.DataFrame,
    translation_df: pd.DataFrame,
    pair_frames: dict[str, pd.DataFrame],
    selection_res: SelectionBiasResult,
    validation_df: pd.DataFrame,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Render 6 clean research visualisations from actual Engine B1 outputs."""
    fig_dir = output_dir or (PROJECT_ROOT / "docs" / "research" / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths: dict[str, Path] = {}

    # 1. Competition Overlap Matrix
    comps = ["has_ipl", "has_sma", "has_t20i"]
    labels = ["IPL", "SMAT", "Men's T20I"]
    mat = np.zeros((3, 3), dtype=int)
    for i, c1 in enumerate(comps):
        for j, c2 in enumerate(comps):
            mat[i, j] = int((overlap_df[c1] & overlap_df[c2]).sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0], cbar=False)
    axes[0].set_title("Canonical Player Overlap Matrix (All 6,583 Players)")

    trans_counts = pd.DataFrame(
        {
            "Cohort": [
                "SMAT & IPL\n(All)",
                "SMAT Before\nIPL Debut",
                "T20I & IPL\n(All)",
                "T20I Before\nIPL Debut",
                "All 3\nCompetitions",
            ],
            "Players": [
                int((overlap_df["has_ipl"] & overlap_df["has_sma"]).sum()),
                int(overlap_df["sma_before_ipl"].sum()),
                int((overlap_df["has_ipl"] & overlap_df["has_t20i"]).sum()),
                int(overlap_df["t20i_before_ipl"].sum()),
                int(overlap_df["in_all_three"].sum()),
            ],
        }
    )
    sns.barplot(data=trans_counts, x="Cohort", y="Players", color="#2b5c8f", ax=axes[1])
    for container in axes[1].containers:
        axes[1].bar_label(container, padding=3)
    axes[1].set_title("Cross-League & Pre-IPL Transition Counts")
    axes[1].set_ylabel("Unique Players (Cricsheet ID)")
    axes[1].set_xlabel("")
    fig.tight_layout()
    p1 = fig_dir / "competition_overlap_matrix.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["competition_overlap_matrix"] = p1

    # 2. SMAT vs IPL Scatterplots (Batting SR diff + Boundary rate + Bowling Econ saved)
    sma_pair = pair_frames.get("sma_to_ipl", pd.DataFrame())
    if not sma_pair.empty:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        bat_s = sma_pair[(sma_pair["n_bat_sr_diff_src"] >= 40) & (sma_pair["n_bat_sr_diff_ipl"] >= 40)]
        if not bat_s.empty:
            axes[0].scatter(
                bat_s["post_bat_sr_diff_src"],
                bat_s["post_bat_sr_diff_ipl"],
                s=np.clip(np.sqrt(bat_s["n_bat_sr_diff_ipl"]) * 2.5, 18, 120),
                alpha=0.65,
                color="#1f77b4",
                edgecolors="white",
            )
            sns.regplot(data=bat_s, x="post_bat_sr_diff_src", y="post_bat_sr_diff_ipl", scatter=False, color="#d62728", ax=axes[0])
            axes[0].axline((0, 0), slope=1.0, linestyle="--", color="gray", alpha=0.6, label="1:1 line")
            axes[0].set_title(f"SMAT vs IPL Batting SR Diff (n={len(bat_s)})")
            axes[0].set_xlabel("SMAT EB SR Diff (runs/100b)")
            axes[0].set_ylabel("IPL EB SR Diff (runs/100b)")

            axes[1].scatter(
                bat_s["post_bat_boundary_rate_src"] * 100.0,
                bat_s["post_bat_boundary_rate_ipl"] * 100.0,
                s=np.clip(np.sqrt(bat_s["n_bat_boundary_rate_ipl"]) * 2.5, 18, 120),
                alpha=0.65,
                color="#2ca02c",
                edgecolors="white",
            )
            sns.regplot(
                x=bat_s["post_bat_boundary_rate_src"] * 100.0,
                y=bat_s["post_bat_boundary_rate_ipl"] * 100.0,
                scatter=False,
                color="#d62728",
                ax=axes[1],
            )
            axes[1].axline((15, 15), slope=1.0, linestyle="--", color="gray", alpha=0.6)
            axes[1].set_title(f"SMAT vs IPL Boundary Rate % (n={len(bat_s)})")
            axes[1].set_xlabel("SMAT EB Boundary %")
            axes[1].set_ylabel("IPL EB Boundary %")

        bowl_s = sma_pair[(sma_pair["n_bowl_econ_saved_per_over_src"] >= 48) & (sma_pair["n_bowl_econ_saved_per_over_ipl"] >= 48)]
        if not bowl_s.empty:
            axes[2].scatter(
                bowl_s["post_bowl_econ_saved_per_over_src"],
                bowl_s["post_bowl_econ_saved_per_over_ipl"],
                s=np.clip(np.sqrt(bowl_s["n_bowl_econ_saved_per_over_ipl"]) * 2.5, 18, 120),
                alpha=0.65,
                color="#9467bd",
                edgecolors="white",
            )
            sns.regplot(
                data=bowl_s,
                x="post_bowl_econ_saved_per_over_src",
                y="post_bowl_econ_saved_per_over_ipl",
                scatter=False,
                color="#d62728",
                ax=axes[2],
            )
            axes[2].axline((0, 0), slope=1.0, linestyle="--", color="gray", alpha=0.6)
            axes[2].set_title(f"SMAT vs IPL Econ Saved/Over (n={len(bowl_s)})")
            axes[2].set_xlabel("SMAT EB Econ Saved (/over)")
            axes[2].set_ylabel("IPL EB Econ Saved (/over)")

        fig.tight_layout()
        p2 = fig_dir / "smat_vs_ipl_scatter.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        paths["smat_vs_ipl_scatter"] = p2

    # 3. Role-Specific Translation Slopes (with 95% CI)
    role_rows = translation_df[
        (translation_df["stratum_type"] == "ipl_role")
        & (translation_df["metric_name"].isin(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved_per_over"]))
    ].copy()
    if not role_rows.empty:
        fig, ax = plt.subplots(figsize=(11, 5.2))
        role_rows["label"] = role_rows["source_competition"].str.upper() + " | " + role_rows["metric_name"] + " | " + role_rows["stratum_value"]
        role_rows = role_rows.sort_values(["source_competition", "metric_name", "wls_slope"])
        y_pos = np.arange(len(role_rows))
        ax.errorbar(
            role_rows["wls_slope"],
            y_pos,
            xerr=[
                np.maximum(0.0, role_rows["wls_slope"] - role_rows["wls_slope_ci_low"]),
                np.maximum(0.0, role_rows["wls_slope_ci_high"] - role_rows["wls_slope"]),
            ],
            fmt="o",
            color="#1f4e78",
            ecolor="#7aa6d2",
            capsize=3,
        )
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(role_rows["label"], fontsize=8.5)
        ax.set_xlabel("WLS Translation Slope (95% CI)")
        ax.set_title("Role-Specific Cross-League Translation Slopes (Source -> IPL)")
        fig.tight_layout()
        p3 = fig_dir / "role_translation_effects.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        paths["role_translation_effects"] = p3

    # 4. Selection Bias Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    bc = selection_res.batting_comparison
    wc = selection_res.bowling_comparison
    if not bc.empty:
        sns.barplot(data=bc, x="group_label", y="mean_eb_sr_diff", palette=["#8c96a0", "#1f77b4"], hue="group_label", legend=False, ax=axes[0])
        axes[0].axhline(0.0, color="black", linewidth=0.8)
        axes[0].set_title("SMAT Batting Skill: IPL-Selected vs Unobserved Non-IPL")
        axes[0].set_ylabel("Mean SMAT EB SR Diff (runs/100b)")
        axes[0].set_xlabel("")
    if not wc.empty:
        sns.barplot(data=wc, x="group_label", y="mean_eb_econ_saved", palette=["#8c96a0", "#2ca02c"], hue="group_label", legend=False, ax=axes[1])
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_title("SMAT Bowling Skill: IPL-Selected vs Unobserved Non-IPL")
        axes[1].set_ylabel("Mean SMAT EB Econ Saved (/over)")
        axes[1].set_xlabel("")
    fig.tight_layout()
    p4 = fig_dir / "selection_bias_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    paths["selection_bias_comparison"] = p4

    # 5. Chronological Backtest Comparison: IPL-only vs Cross-League (Overall & Rookies)
    if not validation_df.empty:
        focus = validation_df[
            (validation_df["slice_type"].isin(["overall", "scouting_focus"]))
            & (validation_df["target_metric"].isin(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved"]))
            & (validation_df["model_name"].isin(["baseline_ipl_only", "baseline_naive_other_league", "model_cross_league_ridge", "model_cross_league_role_cal", "model_cross_league_no_ipl"]))
        ].copy()
        if not focus.empty:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
            for idx, m_key in enumerate(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved"]):
                sub = focus[focus["target_metric"] == m_key]
                if sub.empty:
                    continue
                sns.barplot(data=sub, x="slice_value", y="mae", hue="model_name", ax=axes[idx])
                axes[idx].set_title(f"Out-of-Sample MAE: {m_key}")
                axes[idx].set_xlabel("")
                axes[idx].tick_params(axis="x", rotation=15)
                if idx != 2:
                    axes[idx].get_legend().remove()
            axes[2].legend(title="Model", fontsize=7.5, loc="best")
            fig.tight_layout()
            p5 = fig_dir / "chronological_backtest_performance.png"
            fig.savefig(p5, dpi=150)
            plt.close(fig)
            paths["chronological_backtest_performance"] = p5

    return paths
