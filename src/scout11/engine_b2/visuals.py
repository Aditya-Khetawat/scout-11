"""Generate Engine B2 validation and calibration figures from actual backtest outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scout11.config import PROJECT_ROOT
from scout11.engine_b2.backtest import EngineB2Result


def generate_engine_b2_figures(
    res: EngineB2Result,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Render 5 research visualisations strictly from Engine B2 validation & calibration outputs."""
    fig_dir = output_dir or (PROJECT_ROOT / "docs" / "research" / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths: dict[str, Path] = {}

    # 1. Opportunity: Appearance Calibration + Conditional Balls Faced Predicted vs Actual
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    cal_app = res.calibration_buckets[res.calibration_buckets["target_name"].str.startswith("appeared_in_ipl")]
    if not cal_app.empty:
        for t_name, grp in cal_app.groupby("target_name"):
            axes[0].plot(grp["mean_predicted"], grp["mean_actual"], marker="o", linewidth=2, label=t_name)
        axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
        axes[0].set_title("Stage A1: IPL Appearance Probability Calibration")
        axes[0].set_xlabel("Mean Predicted Probability")
        axes[0].set_ylabel("Observed Appearance Rate")
        axes[0].legend(fontsize=8)

    balls_sub = res.opportunity_predictions[
        (res.opportunity_predictions["target_name"] == "balls_faced")
        & (res.opportunity_predictions["model_name"] == res.selected_models.get(("layer_a_opportunity", "balls_faced"), "model_opp_ridge"))
    ]
    if not balls_sub.empty:
        axes[1].scatter(balls_sub["predicted"], balls_sub["actual"], alpha=0.35, s=20, color="#1f77b4")
        lim = max(float(balls_sub["predicted"].max()), float(balls_sub["actual"].max()), 100.0)
        axes[1].plot([0, lim], [0, lim], "--", color="#d62728", linewidth=1.3, label="y = x")
        axes[1].set_title(f"Stage A2: Conditional Balls Faced (n={len(balls_sub)})")
        axes[1].set_xlabel("Predicted Balls Faced (given appearing)")
        axes[1].set_ylabel("Actual Balls Faced")
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    p1 = fig_dir / "b2_opportunity_calibration.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths["b2_opportunity_calibration"] = p1

    # 2. Skill Model Comparison (Overall vs Rookies)
    val = res.validation
    skill_v = val[
        (val["layer"] == "layer_b_conditional_skill")
        & (val["target_name"].isin(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved"]))
        & (
            ((val["slice_type"] == "overall") & (val["slice_value"] == "all"))
            | ((val["slice_type"] == "experience_group") & (val["slice_value"] == "no_ipl_with_other_t20"))
        )
    ].copy()
    if not skill_v.empty:
        skill_v["cohort_label"] = skill_v["slice_value"].map({"all": "All Qualified", "no_ipl_with_other_t20": "IPL Rookies (Other T20)"})
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        for i, t_name in enumerate(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved"]):
            sub = skill_v[skill_v["target_name"] == t_name]
            if sub.empty:
                continue
            sns.barplot(data=sub, x="cohort_label", y="mae", hue="model_name", ax=axes[i])
            axes[i].set_title(f"Layer B MAE: {t_name}")
            axes[i].set_xlabel("")
            if i != 2 and axes[i].get_legend() is not None:
                axes[i].get_legend().remove()
        if axes[2].get_legend() is not None:
            axes[2].legend(title="Model", fontsize=7.5, loc="best")
        fig.tight_layout()
        p2 = fig_dir / "b2_skill_model_comparison.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        paths["b2_skill_model_comparison"] = p2

    # 3. Error by Experience Group & Role
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    bat_exp = val[
        (val["target_name"] == "bat_sr_diff")
        & (val["slice_type"] == "experience_group")
        & (val["model_name"].isin(["model_engine_a_eb", "model_b2_ridge", "model_b2_parsimonious"]))
    ]
    if not bat_exp.empty:
        sns.barplot(data=bat_exp, x="slice_value", y="mae", hue="model_name", ax=axes[0])
        axes[0].set_title("bat_sr_diff MAE by Prior IPL Experience")
        axes[0].tick_params(axis="x", rotation=15)
        axes[0].set_xlabel("")

    role_v = val[
        (val["target_name"].isin(["bat_sr_diff", "bowl_econ_saved"]))
        & (val["slice_type"] == "role")
        & (val["model_name"].isin(["model_b2_ridge", "model_engine_a_eb"]))
    ]
    if not role_v.empty:
        sns.barplot(data=role_v, x="slice_value", y="spearman_rho", hue="model_name", ax=axes[1])
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_title("Out-of-Sample Spearman Rho by Pre-Cutoff Role")
        axes[1].tick_params(axis="x", rotation=25)
        axes[1].set_xlabel("")
    fig.tight_layout()
    p3 = fig_dir / "b2_experience_and_role_errors.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths["b2_experience_and_role_errors"] = p3

    # 4. Prediction Interval Coverage (80% and 90% nominal vs empirical)
    cov_v = val[
        (val["slice_type"] == "overall")
        & (val["target_name"].isin(["xi_matches", "balls_faced", "overs_bowled", "bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved", "bowl_wicket_rate"]))
    ].copy()
    if not cov_v.empty:
        # Pick selected best model per target
        keep_rows = []
        for _, r in cov_v.iterrows():
            if res.selected_models.get((r["layer"], r["target_name"])) == r["model_name"]:
                keep_rows.append(r)
        cov_sel = pd.DataFrame(keep_rows)
        if not cov_sel.empty:
            cov_melt = cov_sel.melt(id_vars=["target_name"], value_vars=["coverage_80", "coverage_90"], var_name="interval", value_name="empirical_coverage")
            fig, ax = plt.subplots(figsize=(10.5, 4.6))
            sns.barplot(data=cov_melt, x="target_name", y="empirical_coverage", hue="interval", ax=ax)
            ax.axhline(0.80, color="#1f77b4", linestyle="--", linewidth=1, label="80% nominal")
            ax.axhline(0.90, color="#ff7f0e", linestyle="--", linewidth=1, label="90% nominal")
            ax.set_ylim(0.5, 1.0)
            ax.set_title("Empirical Prediction Interval Coverage (Selected B2 Models)")
            ax.tick_params(axis="x", rotation=20)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p4 = fig_dir / "b2_interval_calibration.png"
            fig.savefig(p4, dpi=150)
            plt.close(fig)
            paths["b2_interval_calibration"] = p4

    # 5. Conditional Skill Calibration Quintiles
    cal_sk = res.calibration_buckets[~res.calibration_buckets["target_name"].str.startswith("appeared_in_ipl")].copy()
    if not cal_sk.empty:
        targets_sk = list(cal_sk["target_name"].unique())
        fig, axes = plt.subplots(1, len(targets_sk), figsize=(5.2 * len(targets_sk), 4.4))
        if len(targets_sk) == 1:
            axes = [axes]
        for ax, t_n in zip(axes, targets_sk):
            sub = cal_sk[cal_sk["target_name"] == t_n]
            ax.plot(sub["mean_predicted"], sub["mean_actual"], marker="o", linewidth=2, color="#2ca02c")
            lo = min(float(sub["mean_predicted"].min()), float(sub["mean_actual"].min()))
            hi = max(float(sub["mean_predicted"].max()), float(sub["mean_actual"].max()))
            ax.plot([lo, hi], [lo, hi], "--", color="gray")
            ax.set_title(f"Quintile Calibration: {t_n}")
            ax.set_xlabel("Mean Predicted")
            ax.set_ylabel("Mean Actual")
        fig.tight_layout()
        p5 = fig_dir / "b2_skill_calibration_quintiles.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        paths["b2_skill_calibration_quintiles"] = p5

    return paths
