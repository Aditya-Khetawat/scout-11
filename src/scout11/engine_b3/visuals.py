"""Generate reproducible matplotlib/seaborn figures for Engine B3 valuation research."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def generate_engine_b3_figures(
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
) -> dict[str, Path]:
    """Generate the 8 required research figures strictly from persisted Engine B3 tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    repl = tables.get("replacement_level_estimates", pd.DataFrame())
    val_df = tables.get("player_intrinsic_valuations", pd.DataFrame())
    price_preds = tables.get("auction_price_predictions", pd.DataFrame())
    mis = tables.get("player_market_mispricing", pd.DataFrame())
    val_tbl = tables.get("valuation_validation", pd.DataFrame())

    # 1. Replacement levels by role (Fringe vs P25 vs Zero Context)
    if not repl.empty:
        latest_s = str(repl["target_season"].max())
        r_lat = repl[(repl["target_season"] == latest_s) & (repl["role_group"] != "all")]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        bat_r = r_lat[r_lat["metric_name"] == "bat_sr_diff"]
        bowl_r = r_lat[r_lat["metric_name"] == "bowl_econ_saved"]
        if not bat_r.empty:
            sns.barplot(data=bat_r, x="role_group", y="replacement_value", hue="replacement_method", ax=axes[0])
            axes[0].set_title(f"Batting Replacement SR Diff by Role ({latest_s})")
            axes[0].set_ylabel("Context-Adjusted SR Diff (runs/100b)")
            axes[0].tick_params(axis="x", rotation=25)
        if not bowl_r.empty:
            sns.barplot(data=bowl_r, x="role_group", y="replacement_value", hue="replacement_method", ax=axes[1])
            axes[1].set_title(f"Bowling Replacement Econ Saved by Role ({latest_s})")
            axes[1].set_ylabel("Context-Adjusted Econ Saved (runs/over)")
            axes[1].tick_params(axis="x", rotation=25)
        fig.tight_layout()
        p = output_dir / "b3_replacement_levels_by_role.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["b3_replacement_levels_by_role"] = p

    # 2. Player contribution distributions (Batting vs Bowling vs Total RAR, active IPL pool)
    if not val_df.empty:
        act = val_df[val_df["eligibility_cohort"] == "active_ipl_pool"].copy()
        if not act.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            sns.histplot(act["uncond_bat_rar_mean"], bins=35, kde=True, color="#2563eb", ax=axes[0], label="Batting RAR")
            sns.histplot(act["uncond_bowl_rar_mean"], bins=35, kde=True, color="#dc2626", ax=axes[0], alpha=0.55, label="Bowling RAR")
            axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
            axes[0].set_title("Active IPL Pool: Batting & Bowling Unconditional RAR")
            axes[0].set_xlabel("Expected Unconditional Runs Above Replacement")
            axes[0].legend()

            sns.histplot(act["uncond_total_rar_mean"], bins=40, kde=True, color="#059669", ax=axes[1])
            axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
            axes[1].set_title("Active IPL Pool: Combined Total Unconditional RAR")
            axes[1].set_xlabel("Expected Total Runs Above Replacement")
            fig.tight_layout()
            p = output_dir / "b3_contribution_distributions.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_contribution_distributions"] = p

    # 3. Intrinsic valuation distributions (WAR & constant-2024 INR Lakhs)
    if not val_df.empty:
        act = val_df[val_df["eligibility_cohort"] == "active_ipl_pool"].copy()
        if not act.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            sns.histplot(act["uncond_war_mean"], bins=35, kde=True, color="#7c3aed", ax=axes[0])
            axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
            axes[0].set_title("Price-Free Intrinsic Value: Marginal Wins Above Replacement (WAR)")
            axes[0].set_xlabel("Expected Unconditional WAR")

            sns.histplot(act["intrinsic_value_2024_lakh_mean"], bins=35, kde=True, color="#d97706", ax=axes[1])
            axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
            axes[1].set_title("Macro-Scaled Intrinsic Value (Constant 2024 INR Lakhs)")
            axes[1].set_xlabel("Intrinsic Value (2024 INR Lakhs)")
            fig.tight_layout()
            p = output_dir / "b3_intrinsic_valuation_distributions.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_intrinsic_valuation_distributions"] = p

    # 4. Predicted vs actual auction prices (SOLD only, OOS 2019-2023 & 2026)
    if not price_preds.empty:
        ov_p = val_tbl[(val_tbl["layer"] == "layer_c_market_price") & (val_tbl["slice_type"] == "overall")] if not val_tbl.empty else pd.DataFrame()
        best_pm = str(ov_p.sort_values("mae_log").iloc[0]["model_name"]) if not ov_p.empty else "model_price_ridge"
        sp = price_preds[(price_preds["model_name"] == best_pm) & price_preds["actual_log_real_price"].notna()].copy()
        if not sp.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            axes[0].scatter(sp["predicted_log_real_price"], sp["actual_log_real_price"], alpha=0.45, s=22, color="#0284c7")
            lims = [min(sp["predicted_log_real_price"].min(), sp["actual_log_real_price"].min()) - 0.2,
                    max(sp["predicted_log_real_price"].max(), sp["actual_log_real_price"].max()) + 0.2]
            axes[0].plot(lims, lims, "r--", linewidth=1.2)
            axes[0].set_title(f"Market Model ({best_pm}): Log Real Price OOS (n={len(sp)})")
            axes[0].set_xlabel("Predicted log(1 + Real 2024 Price)")
            axes[0].set_ylabel("Actual log(1 + Real 2024 Price)")

            if not ov_p.empty:
                sns.barplot(data=ov_p.sort_values("mae_log"), x="model_name", y="mae_log", color="#0ea5e9", ax=axes[1])
                axes[1].set_title("Market Price Model Comparison (Log Real Price MAE)")
                axes[1].set_ylabel("Out-of-Sample MAE (log scale)")
                axes[1].tick_params(axis="x", rotation=20)
            fig.tight_layout()
            p = output_dir / "b3_predicted_vs_actual_prices.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_predicted_vs_actual_prices"] = p

    # 5. Intrinsic valuation vs market price (scatter on linked SOLD records)
    if not mis.empty:
        sold_m = mis[mis["record_category"] == "SOLD"].copy()
        if not sold_m.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            sc = ax.scatter(
                sold_m["actual_real_price_2024_lakh"],
                sold_m["intrinsic_value_2024_lakh_mean"],
                c=sold_m["actual_total_rar"],
                cmap="coolwarm",
                vmin=-40,
                vmax=100,
                alpha=0.72,
                s=34,
            )
            max_v = max(sold_m["actual_real_price_2024_lakh"].quantile(0.98), sold_m["intrinsic_value_2024_lakh_mean"].quantile(0.98))
            ax.plot([0, max_v], [0, max_v], "k--", linewidth=1.1, label="Intrinsic Value = Paid Price")
            fig.colorbar(sc, ax=ax, label="Realized Subsequent RAR")
            ax.set_title("Ex-Ante Intrinsic Value vs Realized Auction Price (SOLD Pool)")
            ax.set_xlabel("Actual Auction Price (Constant 2024 INR Lakhs)")
            ax.set_ylabel("Ex-Ante Intrinsic Value (Constant 2024 INR Lakhs)")
            ax.legend()
            fig.tight_layout()
            p = output_dir / "b3_valuation_vs_market_price.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_valuation_vs_market_price"] = p

    # 6. Historical hidden-talent rankings (Top-K RAR/Crore & Precision@K by Strategy)
    if not val_tbl.empty:
        ht = val_tbl[(val_tbl["layer"] == "layer_d_hidden_talent") & (val_tbl["slice_type"] == "overall") & (val_tbl["k"] == 10)].copy()
        if not ht.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            sns.barplot(data=ht.sort_values("rar_per_crore_paid", ascending=False), x="strategy", y="rar_per_crore_paid", color="#10b981", ax=axes[0])
            axes[0].set_title("Hidden-Talent Backtest (Top-10/Year): Realized RAR per Crore Paid")
            axes[0].set_ylabel("Realized RAR per 1 Cr (2024 INR)")
            axes[0].tick_params(axis="x", rotation=30)

            sns.barplot(data=ht.sort_values("precision_top25_rar", ascending=False), x="strategy", y="precision_top25_rar", color="#6366f1", ax=axes[1])
            axes[1].set_title("Hidden-Talent Backtest (Top-10/Year): Top-Quartile Contributor Precision")
            axes[1].set_ylabel("Precision@10 (Top 25% RAR)")
            axes[1].tick_params(axis="x", rotation=30)
            fig.tight_layout()
            p = output_dir / "b3_hidden_talent_rankings.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_hidden_talent_rankings"] = p

    # 7. Sensitivity analysis across replacement/RPW/wicket/inflation assumptions
    if not val_tbl.empty:
        sens = val_tbl[val_tbl["layer"] == "layer_b_sensitivity"].copy()
        if not sens.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            sns.barplot(data=sens, y="slice_value", x="spearman_vs_baseline", color="#8b5cf6", ax=axes[0])
            axes[0].set_xlim(0.5, 1.02)
            axes[0].set_title("Rank Stability (Spearman vs Baseline)")
            axes[0].set_xlabel("Spearman Rho")
            axes[0].set_ylabel("")

            sns.barplot(data=sens, y="slice_value", x="top20_seasonal_jaccard", color="#ec4899", ax=axes[1])
            axes[1].set_xlim(0.4, 1.02)
            axes[1].set_title("Seasonal Top-20 Overlap (Jaccard Index)")
            axes[1].set_xlabel("Jaccard Similarity")
            axes[1].set_ylabel("")
            fig.tight_layout()
            p = output_dir / "b3_sensitivity_analysis.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_sensitivity_analysis"] = p

    # 8. Backtest performance over auction years (Intrinsic vs Market Surplus & Price MAE)
    if not val_tbl.empty:
        ht_yr = val_tbl[(val_tbl["layer"] == "layer_d_hidden_talent") & (val_tbl["slice_type"] == "auction_year") & (val_tbl["k"] == 10) & (val_tbl["strategy"].isin(["b3_value_surplus_ex_ante", "baseline_highest_pred_price", "baseline_lowest_pred_price"]))].copy()
        mp_yr = val_tbl[(val_tbl["layer"] == "layer_c_market_price") & (val_tbl["slice_type"] == "auction_year") & (val_tbl["model_name"].isin(["baseline_role_exp_median", "model_price_ridge"]))].copy()
        if not ht_yr.empty or not mp_yr.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            if not ht_yr.empty:
                sns.lineplot(data=ht_yr, x="slice_value", y="rar_per_crore_paid", hue="strategy", marker="o", ax=axes[0])
                axes[0].set_title("Hidden-Talent Top-10 Efficiency Across Auction Years")
                axes[0].set_ylabel("Realized RAR / Cr (2024 INR)")
                axes[0].set_xlabel("Auction Year")
            if not mp_yr.empty:
                sns.lineplot(data=mp_yr, x="slice_value", y="mae_log", hue="model_name", marker="o", ax=axes[1])
                axes[1].set_title("Market Price Log MAE Across Auction Years")
                axes[1].set_ylabel("Out-of-Sample MAE (log real price)")
                axes[1].set_xlabel("Auction Year")
            fig.tight_layout()
            p = output_dir / "b3_backtest_over_time.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b3_backtest_over_time"] = p

    # 9. B3.1 Financial Regimes & Comparative Monetary Conversions (Models A-E)
    reg_df = tables.get("auction_financial_regimes", pd.DataFrame())
    mon_comp = tables.get("monetary_model_comparison", pd.DataFrame())
    if not reg_df.empty and not mon_comp.empty:
        sched = mon_comp[mon_comp["comparison_scope"] == "seasonal_schedule"].copy()
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
        if not sched.empty:
            sns.lineplot(data=sched, x="auction_year", y="lpw_2024_lakh", hue="model_key", marker="o", ax=axes[0])
            axes[0].set_title("Implied Monetary Value per WAR Across Regimes (Models A-E)")
            axes[0].set_ylabel("Constant 2024 INR Lakhs / +1.0 WAR")
            axes[0].set_xlabel("Auction Year")
        r_plot = reg_df.sort_values("auction_year").copy()
        axes[1].plot(r_plot["auction_year"], r_plot["official_purse_per_team_lakh"] / 100.0, marker="o", label="Official Auction Purse (Cr)")
        cap_mask = r_plot["applicable_salary_cap_per_team_lakh"].notna()
        if cap_mask.any():
            axes[1].plot(r_plot.loc[cap_mask, "auction_year"], r_plot.loc[cap_mask, "applicable_salary_cap_per_team_lakh"] / 100.0, marker="s", label="Total Salary Cap (Cr)")
        axes[1].bar(r_plot["auction_year"], r_plot["realized_auction_spend_nominal_lakh"] / (r_plot["n_franchises"] * 100.0), alpha=0.28, label="Mean Auction Spend / Team (Cr)")
        axes[1].set_title("IPL Auction Purse Ceiling vs Total Salary Cap (2019-2026)")
        axes[1].set_ylabel("INR Crore per Franchise")
        axes[1].set_xlabel("Auction Year")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        p = output_dir / "b31_monetary_regimes_comparison.png"
        fig.savefig(p, dpi=180)
        plt.close(fig)
        written["b31_monetary_regimes_comparison"] = p

    # 10. B3.1 Regime-Aware Market Price Comparison by Year & Slice
    if not val_tbl.empty:
        mp_comp = val_tbl[
            val_tbl["layer"].isin(["layer_c_market_price", "layer_c_market_price_b31"])
            & val_tbl["model_name"].isin(["model_price_gbr", "model_price_regime_gbr", "model_price_regime_baseprice_gbr"])
        ].copy()
        if not mp_comp.empty:
            yr_df = mp_comp[mp_comp["slice_type"] == "auction_year"].sort_values("slice_value")
            sl_df = mp_comp[
                ((mp_comp["slice_type"] == "auction_type") | (mp_comp["slice_type"] == "nationality") | ((mp_comp["slice_type"] == "auction_year") & (mp_comp["slice_value"] == "2025")))
            ].copy()
            sl_df["slice_lbl"] = np.where(sl_df["slice_value"] == "2025", "2025_mega", sl_df["slice_value"])
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
            if not yr_df.empty:
                sns.lineplot(data=yr_df, x="slice_value", y="mae_log", hue="model_name", marker="o", ax=axes[0])
                axes[0].set_title("Chronological Log-Price MAE: Baseline vs Regime Models")
                axes[0].set_ylabel("Out-of-Sample Log MAE")
                axes[0].set_xlabel("Auction Year")
            if not sl_df.empty:
                sns.barplot(data=sl_df, x="slice_lbl", y="spearman_rho", hue="model_name", ax=axes[1])
                axes[1].set_title("Rank Correlation Across Auction Types, 2025 Mega & Nationality")
                axes[1].set_ylabel("Out-of-Sample Spearman Rho")
                axes[1].set_xlabel("Evaluation Slice")
            fig.tight_layout()
            p = output_dir / "b31_market_model_regime_slices.png"
            fig.savefig(p, dpi=180)
            plt.close(fig)
            written["b31_market_model_regime_slices"] = p

    return written
