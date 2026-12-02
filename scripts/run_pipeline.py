"""CLI entrypoint for SCOUT//11 foundation ingestion and Engine A player intelligence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scout11.config import COMPETITIONS, PROCESSED_DIR, RAW_DIR
from scout11.engine_a import (
    build_rating_history,
    compute_player_intelligence,
    get_season_cutoff_dates,
)
from scout11.engine_b1 import (
    analyze_selection_bias,
    build_player_competition_overlap,
    build_temporal_snapshots,
    compute_cross_league_translation,
    extract_target_ipl_season_outcomes,
    generate_engine_b1_figures,
    run_chronological_backtest,
    summarize_overlap,
)
from scout11.engine_b2 import generate_engine_b2_figures, run_engine_b2
from scout11.engine_b3 import run_engine_b3
from scout11.engine_b3.visuals import generate_engine_b3_figures
from scout11.engine_c import generate_engine_c_figures, run_engine_c
from scout11.engine_d import generate_engine_d_figures, run_engine_d
from scout11.ingestion.auction_recovery import (
    download_official_auction_sources,
    normalize_official_auction_data,
)
from scout11.ingestion.cricsheet import download_all_sources, run_ingestion
from scout11.metrics.baselines import compute_batting_baselines, compute_bowling_baselines
from scout11.warehouse.duckdb_store import (
    build_duckdb_warehouse,
    run_data_quality_checks,
    write_auction_recovery_outputs,
    write_engine_a_outputs,
    write_engine_b1_outputs,
    write_engine_b2_outputs,
    write_engine_b3_outputs,
    write_engine_c_outputs,
    write_engine_d_outputs,
)


def _run_foundation(args: argparse.Namespace) -> Path:
    if args.download_only:
        print(f"[SCOUT//11] Downloading sources for: {', '.join(args.competitions)}")
        entries = download_all_sources(
            competitions=args.competitions,
            include_outside_edge=True,
            force=args.force_download,
        )
        for k, entry in entries.items():
            print(f"  cached {k}: {entry['bytes']} bytes (sha256={entry['sha256'][:12]}...)")
        return PROCESSED_DIR / "scout11.duckdb"

    print(f"[SCOUT//11] Running ingestion for: {', '.join(args.competitions)}")
    parquet_paths = run_ingestion(
        competitions=args.competitions,
        force_download=args.force_download,
        skip_download=args.skip_download,
    )
    for name, path in parquet_paths.items():
        print(f"  wrote {name}: {path}")

    db_path = build_duckdb_warehouse()
    print(f"[SCOUT//11] Built DuckDB warehouse: {db_path}")

    dq = run_data_quality_checks(db_path)
    print("\n[SCOUT//11] Data Quality & Coverage Report:")
    print(json.dumps(dq, indent=2, default=str))

    if "ipl" in args.competitions:
        print("\n[SCOUT//11] Top 10 IPL Batters (2023-2026, min 150 balls) by Phase-Adjusted Runs Above Avg:")
        bat = compute_batting_baselines("ipl", min_balls=150, season_from="2023", db_path=db_path)
        print(
            bat[
                [
                    "player_name",
                    "matches_batted",
                    "balls_faced",
                    "runs",
                    "strike_rate",
                    "runs_above_phase_avg",
                    "sr_plus_phase_diff",
                    "pp_sr",
                    "mid_sr",
                    "death_sr",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )

        print("\n[SCOUT//11] Top 10 IPL Bowlers (2023-2026, min 150 balls) by Runs Saved vs Phase Avg:")
        bowl = compute_bowling_baselines("ipl", min_balls=150, season_from="2023", db_path=db_path)
        print(
            bowl[
                [
                    "player_name",
                    "matches_bowled",
                    "overs",
                    "wickets",
                    "economy",
                    "runs_saved_vs_phase_avg",
                    "pp_econ",
                    "mid_econ",
                    "death_econ",
                ]
            ]
            .head(10)
            .to_string(index=False)
        )
    return db_path


def _run_player_intelligence(args: argparse.Namespace, db_path: Path) -> None:
    comp = args.competition
    season_from = args.season or args.season_from
    season_to = args.season or args.season_to
    cutoff_date = args.cutoff_date
    min_sample = args.min_sample

    print(
        f"\n[SCOUT//11] Running Engine A (Player Intelligence) | competition={comp} "
        f"| season_from={season_from} | season_to={season_to} | cutoff_date={cutoff_date}"
    )

    res = compute_player_intelligence(
        competition=comp,
        season_from=season_from,
        season_to=season_to,
        cutoff_date=cutoff_date,
        half_life_days=args.half_life_days if args.recency_weighted else None,
        window_label="recency_weighted" if args.recency_weighted else ("season_only" if args.season else "career"),
        db_path=db_path,
    )

    if args.history_seasons:
        hist_seasons = args.history_seasons
    else:
        all_pairs = get_season_cutoff_dates(competition=comp, db_path=db_path)
        hist_seasons = [s for s, _ in all_pairs[-6:]]

    history_df = build_rating_history(
        competition=comp,
        cutoff_date=cutoff_date,
        seasons=hist_seasons if not args.season else [args.season],
        half_life_days=args.half_life_days,
        include_windows_at_latest=True,
        db_path=db_path,
    )

    if not args.no_save:
        written = write_engine_a_outputs(
            tables={
                "player_roles": res.roles,
                "player_skill_estimates": res.skill_estimates,
                "player_ratings": res.ratings,
                "player_rating_history": history_df,
                "player_rating_uncertainty": res.uncertainty,
            },
            competition=comp,
            db_path=db_path,
        )
        for name, path in written.items():
            print(f"  wrote {name}: {path}")

    print(f"  empirical_marginal_wicket_runs={res.marginal_wicket_runs:.2f} | resolved_cutoff={res.cutoff_date}")

    if args.player_id:
        pid = args.player_id
        p_roles = res.roles[(res.roles["player_id"] == pid) | (res.roles["player_name"].str.contains(pid, case=False, na=False))]
        if p_roles.empty:
            print(f"\nNo player found matching '{pid}' in competition '{comp}'.")
            return
        matched_ids = p_roles["player_id"].tolist()
        print("\n[SCOUT//11] Matched Player Roles:")
        print(
            p_roles[
                [
                    "player_id",
                    "player_name",
                    "discipline_profile",
                    "primary_batting_role",
                    "secondary_batting_role",
                    "batting_role_confidence",
                    "primary_bowling_role",
                    "secondary_bowling_role",
                    "bowling_role_confidence",
                    "balls_faced",
                    "legal_balls_bowled",
                ]
            ].to_string(index=False)
        )
        p_rat = res.ratings[res.ratings["player_id"].isin(matched_ids)]
        print("\n[SCOUT//11] Player Ratings & Uncertainty:")
        print(
            p_rat[
                [
                    "player_name",
                    "rating_name",
                    "status",
                    "rating_0_100",
                    "rating_ci_lower_90",
                    "rating_ci_upper_90",
                    "role_percentile",
                    "raw_estimate",
                    "adjusted_estimate",
                    "sample_size",
                    "shrinkage_weight",
                    "reliability_tier",
                ]
            ].to_string(index=False)
        )
        return

    if not res.ratings.empty:
        bat_top = res.ratings[
            (res.ratings["rating_name"] == "batting_overall")
            & (res.ratings["status"] == "ok")
            & (res.ratings["sample_size"] >= min_sample)
        ].sort_values("rating_0_100", ascending=False)
        print(f"\n[SCOUT//11] Top 12 Batters ({comp}, min_balls={min_sample}) by Shrunk Overall Rating:")
        print(
            bat_top[
                [
                    "player_name",
                    "primary_role",
                    "rating_0_100",
                    "rating_ci_lower_90",
                    "rating_ci_upper_90",
                    "role_percentile",
                    "raw_estimate",
                    "adjusted_estimate",
                    "sample_size",
                    "shrinkage_weight",
                    "reliability_tier",
                ]
            ]
            .head(12)
            .to_string(index=False)
        )

        bowl_top = res.ratings[
            (res.ratings["rating_name"] == "bowling_overall")
            & (res.ratings["status"] == "ok")
            & (res.ratings["sample_size"] >= min_sample)
        ].sort_values("rating_0_100", ascending=False)
        print(f"\n[SCOUT//11] Top 12 Bowlers ({comp}, min_balls={min_sample}) by Shrunk Overall Rating:")
        print(
            bowl_top[
                [
                    "player_name",
                    "primary_role",
                    "rating_0_100",
                    "rating_ci_lower_90",
                    "rating_ci_upper_90",
                    "role_percentile",
                    "raw_estimate",
                    "adjusted_estimate",
                    "sample_size",
                    "shrinkage_weight",
                    "reliability_tier",
                ]
            ]
            .head(12)
            .to_string(index=False)
        )


def _run_cross_league(args: argparse.Namespace, db_path: Path) -> None:
    print("\n[SCOUT//11] Running Engine B1 (Cross-League Translation & Overlap Research)")
    overlap_df = build_player_competition_overlap(cutoff_date=args.cutoff_date, db_path=db_path)
    ov_summary = summarize_overlap(overlap_df)
    print("\n[SCOUT//11] Canonical Player Overlap Summary:")
    print(json.dumps(ov_summary, indent=2))

    print("\n[SCOUT//11] Building temporal pre-season snapshots...")
    all_seasons = args.backtest_seasons or ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    snapshots_df = build_temporal_snapshots(target_seasons=all_seasons, db_path=db_path)
    outcomes_df = extract_target_ipl_season_outcomes(target_seasons=all_seasons, db_path=db_path)

    print("[SCOUT//11] Running selection-bias and descriptive cross-league translation analysis...")
    sel_res, bat_ipw, bowl_ipw = analyze_selection_bias(overlap_df=overlap_df, db_path=db_path)
    trans_df, pair_frames = compute_cross_league_translation(
        overlap_df=overlap_df,
        selection_res=sel_res,
        ipw_weights_bat=bat_ipw,
        ipw_weights_bowl=bowl_ipw,
        db_path=db_path,
    )

    eval_seasons = [s for s in all_seasons if s > all_seasons[0]]
    print(f"[SCOUT//11] Running chronological expanding-window backtest across: {', '.join(eval_seasons)}")
    preds_df, val_df = run_chronological_backtest(
        snapshots=snapshots_df,
        outcomes=outcomes_df,
        eval_seasons=eval_seasons,
        db_path=db_path,
    )

    if not args.no_save:
        written = write_engine_b1_outputs(
            tables={
                "player_competition_overlap": overlap_df,
                "player_competition_snapshots": snapshots_df,
                "cross_league_translation": trans_df,
                "cross_league_predictions": preds_df,
                "cross_league_validation": val_df,
            },
            db_path=db_path,
        )
        for name, path in written.items():
            print(f"  wrote {name}: {path}")

        fig_paths = generate_engine_b1_figures(
            overlap_df=overlap_df,
            translation_df=trans_df,
            pair_frames=pair_frames,
            selection_res=sel_res,
            validation_df=val_df,
        )
        for name, path in fig_paths.items():
            print(f"  wrote figure {name}: {path}")

    if not val_df.empty:
        print("\n[SCOUT//11] Chronological Validation Summary (Overall & Rookie Scouting Focus):")
        sub = val_df[val_df["slice_type"].isin(["overall", "scouting_focus"])]
        print(
            sub[
                [
                    "target_metric",
                    "slice_value",
                    "model_name",
                    "n_predictions",
                    "mae",
                    "rmse",
                    "spearman_rho",
                    "pearson_r",
                    "coverage_80",
                    "coverage_90",
                ]
            ].to_string(index=False)
        )


def _run_future_projection(args: argparse.Namespace, db_path: Path) -> None:
    print("\n[SCOUT//11] Running Engine B2 (Future Performance Projection)")
    all_seasons = args.backtest_seasons or ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    eval_seasons = [s for s in all_seasons if s > all_seasons[0]]

    res = run_engine_b2(target_seasons=all_seasons, eval_seasons=eval_seasons, db_path=db_path)

    if not args.no_save:
        written = write_engine_b2_outputs(
            tables={
                "player_season_forecast_features": res.forecast_features,
                "opportunity_predictions": res.opportunity_predictions,
                "conditional_skill_predictions": res.skill_predictions,
                "player_season_projections": res.projections,
                "projection_validation": res.validation,
            },
            db_path=db_path,
        )
        for name, path in written.items():
            print(f"  wrote {name}: {path}")

        fig_paths = generate_engine_b2_figures(res)
        for name, path in fig_paths.items():
            print(f"  wrote figure {name}: {path}")

    print("\n[SCOUT//11] Selected Best Models (Overall Out-of-Sample):")
    for (layer, tgt), m_name in sorted(res.selected_models.items()):
        print(f"  {layer:28s} | {tgt:26s} -> {m_name}")

    if not res.validation.empty:
        print("\n[SCOUT//11] Layer A Opportunity Validation (Overall & Cohort):")
        va = res.validation[
            (res.validation["layer"] == "layer_a_opportunity")
            & (res.validation["slice_type"].isin(["overall", "eligibility_cohort"]))
        ]
        print(
            va[
                [
                    "target_name",
                    "slice_value",
                    "model_name",
                    "n_predictions",
                    "mae",
                    "brier_score",
                    "roc_auc",
                    "spearman_rho",
                    "coverage_80",
                    "coverage_90",
                ]
            ].to_string(index=False)
        )

        print("\n[SCOUT//11] Layer B Conditional Skill Validation (Overall & Rookies):")
        vb = res.validation[
            (res.validation["layer"] == "layer_b_conditional_skill")
            & (res.validation["target_name"].isin(["bat_sr_diff", "bat_boundary_rate", "bowl_econ_saved", "bowl_wicket_rate"]))
            & (
                ((res.validation["slice_type"] == "overall") & (res.validation["slice_value"] == "all"))
                | ((res.validation["slice_type"] == "experience_group") & (res.validation["slice_value"] == "no_ipl_with_other_t20"))
            )
        ]
        print(
            vb[
                [
                    "target_name",
                    "slice_value",
                    "model_name",
                    "n_predictions",
                    "mae",
                    "rmse",
                    "spearman_rho",
                    "coverage_80",
                    "coverage_90",
                ]
            ].to_string(index=False)
        )


def _run_recover_auctions(args: argparse.Namespace, db_path: Path) -> None:
    print("\n[SCOUT//11] Recovering & Normalizing Official IPL Auction Sources (2021-2027)")
    if not args.skip_download:
        # Cached files are reused automatically unless --force-download is specified
        download_official_auction_sources(
            seasons=(2021, 2022, 2023, 2024, 2025, 2026, 2027),
            include_squads_for=(2021, 2022, 2023, 2024, 2025, 2026, 2027),
            force=args.force_download,
        )
    if args.download_only:
        print("  download-only requested; exiting before normalization.")
        return

    rec_tables = normalize_official_auction_data(
        seasons=(2021, 2022, 2023, 2024, 2025, 2026, 2027),
        db_path=db_path if db_path.exists() else None,
    )
    if not args.no_save:
        written = write_auction_recovery_outputs(tables=rec_tables, db_path=db_path)
        for name, path in written.items():
            print(f"  wrote {name}: {path} ({len(rec_tables[name])} rows)")

    rec = rec_tables.get("auction_official_records", pd.DataFrame())
    purses = rec_tables.get("auction_official_team_purses", pd.DataFrame())
    if not rec.empty:
        summary = (
            rec.groupby(["auction_season", "record_category"], as_index=False)
            .agg(
                records=("player_name", "count"),
                linked=("player_id", lambda s: int(s.notna().sum())),
                sold_sum_lakh=("final_price_lakh", "sum"),
                ret_sum_lakh=("retention_price_lakh", "sum"),
                base_sum_lakh=("base_price_lakh", "sum"),
            )
            .sort_values(["auction_season", "record_category"])
        )
        print("\n[SCOUT//11] Official Recovered Records Summary:")
        print(summary.to_string(index=False))
    if not purses.empty:
        purse_summary = (
            purses.groupby("auction_season", as_index=False)
            .agg(
                teams=("canonical_team", "count"),
                purse_total_lakh=("purse_total_lakh", "sum"),
                purse_spent_lakh=("purse_spent_lakh", "sum"),
                purse_remaining_lakh=("purse_remaining_lakh", "sum"),
                total_players=("total_players", "sum"),
                players_bought=("players_bought", "sum"),
            )
        )
        print("\n[SCOUT//11] Official Team Purse Audit Summary:")
        print(purse_summary.to_string(index=False))


def _run_valuation(args: argparse.Namespace, db_path: Path) -> None:
    print("\n[SCOUT//11] Running Engine B3 (Player Valuation & Auction Economics)")
    if not args.no_save and (RAW_DIR / "iplt20" / "api").exists():
        rec_tables = normalize_official_auction_data(
            seasons=(2021, 2022, 2023, 2024, 2025, 2026, 2027),
            db_path=db_path if db_path.exists() else None,
        )
        written_rec = write_auction_recovery_outputs(tables=rec_tables, db_path=db_path)
        for name, path in written_rec.items():
            print(f"  synced {name}: {path} ({len(rec_tables[name])} rows)")

    eval_seasons = args.backtest_seasons or ["2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    tables = run_engine_b3(eval_seasons=eval_seasons, db_path=db_path)

    if not args.no_save:
        written = write_engine_b3_outputs(tables=tables, db_path=db_path)
        for name, path in written.items():
            print(f"  wrote {name}: {path} ({len(tables[name])} rows)")

        fig_dir = Path(__file__).resolve().parents[1] / "docs" / "research" / "figures"
        fig_paths = generate_engine_b3_figures(tables, output_dir=fig_dir)
        for name, path in fig_paths.items():
            print(f"  wrote figure {name}: {path}")

    val_tbl = tables.get("valuation_validation", pd.DataFrame())
    if not val_tbl.empty:
        print("\n[SCOUT//11] Engine B3 Market Price & Selection Validation:")
        mp = val_tbl[(val_tbl["layer"].isin(["layer_c_market_price", "layer_c_market_price_b31", "layer_c_sale_selection"])) & (val_tbl["slice_type"] == "overall")]
        if not mp.empty:
            print(mp[["layer", "target_name", "model_name", "n_eval", "mae_log", "mae_price_lakh", "mdape", "spearman_rho", "coverage_80", "coverage_90"]].to_string(index=False))

        print("\n[SCOUT//11] Hidden-Talent Top-10 Backtest Summary:")
        ht = val_tbl[(val_tbl["layer"] == "layer_d_hidden_talent") & (val_tbl["slice_type"] == "overall") & (val_tbl["k"] == 10)]
        if not ht.empty:
            print(ht[["strategy", "n_picks", "precision_pos_rar", "precision_top25_rar", "mean_subsequent_rar", "mean_actual_price_2024_lakh", "rar_per_crore_paid"]].to_string(index=False))

        print("\n[SCOUT//11] Assumption Sensitivity Summary:")
        sens = val_tbl[val_tbl["layer"] == "layer_b_sensitivity"]
        if not sens.empty:
            print(sens[["slice_value", "n_player_seasons", "spearman_vs_baseline", "top20_seasonal_jaccard", "mean_abs_val_shift_2024_lakh"]].to_string(index=False))

    mon_comp = tables.get("monetary_model_comparison", pd.DataFrame())
    if not mon_comp.empty:
        print("\n[SCOUT//11] B3.1 Monetary Valuation Models (A-E) Overall Comparison:")
        mc_ov = mon_comp[mon_comp["comparison_scope"] == "overall_model_comparison"]
        if not mc_ov.empty:
            print(mc_ov[["model_key", "lpw_2024_lakh", "lpw_nominal_lakh", "active_pool_mean_val_2024_lakh", "spearman_vs_model_a", "spearman_vs_actual_sold", "ht_k10_precision_pos_rar", "ht_k10_rar_per_crore"]].to_string(index=False))

    fr_wtp = tables.get("franchise_wtp_diagnostic", pd.DataFrame())
    if not fr_wtp.empty:
        print("\n[SCOUT//11] Preliminary Franchise Pre-Auction WTP Diagnostic (2022-2026 Overall):")
        print(fr_wtp[fr_wtp["auction_year"] == 0][["model_scope", "n_eval", "mae_log", "mae_price_lakh", "spearman_rho"]].to_string(index=False))


def _run_franchise_intelligence(args: argparse.Namespace, db_path: Path) -> None:
    """Execute Engine C (Franchise Intelligence), save tables/DuckDB views, and emit figures."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {db_path}. Run --engine foundation first."
        )

    seasons: list[int] | None = None
    if args.backtest_seasons:
        seasons = [int(s) for s in args.backtest_seasons]
    elif args.season_from or args.season_to:
        start_y = int(args.season_from) if args.season_from else 2019
        end_y = int(args.season_to) if args.season_to else 2027
        seasons = list(range(start_y, end_y + 1))

    print(f"[SCOUT//11] Running Engine C (Franchise Intelligence) on {db_path}...")
    tables = run_engine_c(seasons=seasons, db_path=db_path)

    if not args.no_save:
        saved = write_engine_c_outputs(tables, db_path=db_path)
        print(f"[SCOUT//11] Saved {len(saved)} Engine C Parquet tables and DuckDB tables.")

    fig_dir = Path("docs/research/figures")
    figs = generate_engine_c_figures(tables, fig_dir)
    print(f"[SCOUT//11] Saved {len(figs)} Engine C research figures to {fig_dir}.")

    comp = tables.get("franchise_data_completeness", pd.DataFrame())
    if not comp.empty:
        print("\n[SCOUT//11] Phase 1 Squad Reconstruction Completeness (by season):")
        comp_sum = (
            comp.groupby("playing_season", as_index=False)
            .agg(
                franchises=("franchise_id", "nunique"),
                completeness_status=("completeness_status", lambda s: s.iloc[0]),
                pre_squads=("pre_auction_count", "sum"),
                post_squads=("post_auction_count", "sum"),
                official_post=("official_post_auction_total", "sum"),
                pre_linked_pct=("pre_auction_linked_pct", lambda s: round(float(s.mean()), 1)),
                post_linked_pct=("post_auction_linked_pct", lambda s: round(float(s.mean()), 1)),
            )
            .sort_values("playing_season")
        )
        print(comp_sum.to_string(index=False))

    gaps = tables.get("franchise_squad_gaps", pd.DataFrame())
    if not gaps.empty:
        latest_season = int(gaps["playing_season"].max())
        top_gaps = (
            gaps[gaps["playing_season"] == latest_season]
            .sort_values("composite_shortage_score", ascending=False)
            .head(8)
        )
        print(f"\n[SCOUT//11] Top {latest_season} Pre-Auction Franchise Squad Gaps:")
        print(
            top_gaps[
                [
                    "franchise_id",
                    "role_name",
                    "target_units",
                    "availability_weighted_units",
                    "top1_incumbent_rar",
                    "league_starter_bar_rar",
                    "composite_shortage_score",
                    "gap_severity",
                ]
            ].to_string(index=False)
        )

    mv = tables.get("franchise_player_marginal_value", pd.DataFrame())
    if not mv.empty:
        latest_mv_season = int(mv["playing_season"].max())
        mv_latest = mv[(mv["playing_season"] == latest_mv_season) & mv["feasible_for_franchise"]].copy()
        if not mv_latest.empty:
            spread = (
                mv_latest.groupby(["player_id", "player_name"], as_index=False)
                .agg(
                    min_m_rar=("marginal_rar_mean", "min"),
                    max_m_rar=("marginal_rar_mean", "max"),
                    spread_rar=("marginal_rar_mean", lambda s: float(s.max() - s.min())),
                    best_team=("franchise_id", lambda s: s.loc[mv_latest.loc[s.index, "marginal_rar_mean"].idxmax()]),
                    worst_team=("franchise_id", lambda s: s.loc[mv_latest.loc[s.index, "marginal_rar_mean"].idxmin()]),
                )
                .sort_values("spread_rar", ascending=False)
                .head(8)
            )
            print(f"\n[SCOUT//11] {latest_mv_season} Top Cross-Franchise Marginal RAR Spread:")
            print(spread.to_string(index=False))

    val = tables.get("franchise_intelligence_validation", pd.DataFrame())
    if not val.empty:
        print("\n[SCOUT//11] Engine C Chronological Validation Highlights:")
        ov_val = val[val["slice_type"] == "overall"][
            [
                "validation_layer",
                "slice_value",
                "n_obs",
                "primary_metric_name",
                "primary_metric_value",
                "secondary_metric_value",
                "group_a_value",
                "group_b_value",
            ]
        ]
        print(ov_val.to_string(index=False))


def _run_squad_optimisation(args: argparse.Namespace, db_path: Path) -> None:
    """Execute Engine D (Squad Construction, Playing XI Optimisation, Backtest & Sensitivity)."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {db_path}. Run --engine foundation first."
        )

    seasons: list[int] | None = None
    if args.backtest_seasons:
        seasons = [int(s) for s in args.backtest_seasons]
    elif args.season_from or args.season_to:
        start_y = int(args.season_from) if args.season_from else 2019
        end_y = int(args.season_to) if args.season_to else 2027
        seasons = list(range(start_y, end_y + 1))

    print(f"[SCOUT//11] Running Engine D (Squad Construction & Optimisation) on {db_path}...")
    tables = run_engine_d(seasons=seasons, db_path=db_path)

    if not args.no_save:
        saved = write_engine_d_outputs(tables, db_path=db_path)
        print(f"[SCOUT//11] Saved {len(saved)} Engine D Parquet tables and DuckDB tables.")

    fig_dir = Path("docs/research/figures")
    figs = generate_engine_d_figures(tables, fig_dir)
    print(f"[SCOUT//11] Saved {len(figs)} Engine D research figures to {fig_dir}.")

    val_df = tables.get("squad_optimisation_validation", pd.DataFrame())
    if not val_df.empty:
        print("\n[SCOUT//11] Engine D Historical Validation Summary (2021-2026 Across 58 Franchise-Seasons):")
        ov = (
            val_df.groupby(["method_name", "method_category"], as_index=False)
            .agg(
                n_runs=("is_feasible", "count"),
                feasible_pct=("is_feasible", lambda s: round(100.0 * float(s.mean()), 1)),
                mean_sq_size=("squad_size", lambda s: round(float(s.mean()), 1)),
                mean_spend_lakh=("auction_spend_lakh", lambda s: round(float(s.mean()), 1)),
                mean_ev_rar=("expected_team_rar", lambda s: round(float(s.mean()), 2)),
                mean_cvar20=("cvar_20_rar", lambda s: round(float(s.mean()), 2)),
                mean_roles=("roles_covered_count", lambda s: round(float(s.mean()), 2)),
                mean_rar_per_100l=("rar_per_100l_spent", lambda s: round(float(s.mean()), 2)),
            )
            .sort_values("mean_ev_rar", ascending=False)
        )
        print(ov.to_string(index=False))

    sens_df = tables.get("squad_optimisation_sensitivity", pd.DataFrame())
    if not sens_df.empty:
        print("\n[SCOUT//11] Engine D Assumption Sensitivity Summary:")
        ss = (
            sens_df.groupby("perturbation_name", as_index=False)
            .agg(
                n_cases=("is_feasible", "count"),
                feas_pct=("is_feasible", lambda s: round(100.0 * float(s.mean()), 1)),
                mean_jaccard=("jaccard_buys_vs_baseline", lambda s: round(float(s.mean()), 3)),
                mean_ev_delta=("ev_rar_delta_vs_baseline", lambda s: round(float(s.mean()), 2)),
            )
            .sort_values("mean_jaccard")
        )
        print(ss.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCOUT//11 data pipeline and analytical engines.")
    parser.add_argument(
        "--engine",
        choices=[
            "foundation",
            "recover-auctions",
            "player-intelligence",
            "cross-league",
            "future-projection",
            "valuation",
            "franchise-intelligence",
            "squad-optimisation",
            "all",
        ],
        default="foundation",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--competitions",
        nargs="+",
        default=["ipl", "sma", "t20s_male"],
        choices=sorted(COMPETITIONS.keys()),
        help="Cricsheet competitions to download and ingest (foundation stage).",
    )
    parser.add_argument(
        "--competition",
        default="ipl",
        help="Target competition scope for Engine A (e.g., ipl, sma, t20s_male, domestic_t20, all).",
    )
    parser.add_argument("--season", default=None, help="Filter Engine A to a single season.")
    parser.add_argument("--season-from", default=None, help="Start season filter (inclusive).")
    parser.add_argument("--season-to", default=None, help="End season filter (inclusive).")
    parser.add_argument("--cutoff-date", default=None, help="Historical cutoff date (YYYY-MM-DD) to prevent future leakage.")
    parser.add_argument("--min-sample", type=int, default=120, help="Minimum balls threshold for leaderboard printout.")
    parser.add_argument("--player-id", default=None, help="Inspect a specific player_id or name substring.")
    parser.add_argument("--history-seasons", nargs="+", default=None, help="Seasons to include in player_rating_history.")
    parser.add_argument("--backtest-seasons", nargs="+", default=None, help="Ordered seasons for Engine B1 snapshots & backtesting.")
    parser.add_argument("--half-life-days", type=float, default=365.0, help="Half-life in days for recency-weighted form.")
    parser.add_argument("--recency-weighted", action="store_true", help="Use exponential recency weighting on main Engine A snapshot.")
    parser.add_argument("--no-save", action="store_true", help="Run Engine A without overwriting Parquet/DuckDB outputs.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw sources even if already cached.")
    parser.add_argument("--download-only", action="store_true", help="Only download raw data and exit.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and process cached local raw files.")
    args = parser.parse_args()

    db_path = PROCESSED_DIR / "scout11.duckdb"
    if args.engine in ("foundation", "all"):
        db_path = _run_foundation(args)
        if args.download_only and args.engine == "foundation":
            return
    if args.engine in ("recover-auctions", "all"):
        _run_recover_auctions(args, db_path)
        if args.download_only and args.engine == "recover-auctions":
            return
    if args.engine in ("player-intelligence", "all"):
        _run_player_intelligence(args, db_path)
    if args.engine in ("cross-league", "all"):
        _run_cross_league(args, db_path)
    if args.engine in ("future-projection", "all"):
        _run_future_projection(args, db_path)
    if args.engine in ("valuation", "all"):
        _run_valuation(args, db_path)
    if args.engine in ("franchise-intelligence", "all"):
        _run_franchise_intelligence(args, db_path)
    if args.engine in ("squad-optimisation", "all"):
        _run_squad_optimisation(args, db_path)


if __name__ == "__main__":
    main()
