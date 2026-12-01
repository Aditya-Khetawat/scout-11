"""Real-dataset statistical validation and chronological calibration check for Engine A."""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from scout11.config import PROCESSED_DIR
from scout11.engine_a import compute_player_intelligence


def main() -> None:
    db_path = PROCESSED_DIR / "scout11.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)

    print("=== 1. RATING DISTRIBUTIONS (IPL, status='ok') ===")
    dist = con.execute(
        """
        SELECT
            rating_name,
            COUNT(*) AS n_players,
            ROUND(AVG(rating_0_100), 2) AS mean_rating,
            ROUND(STDDEV_SAMP(rating_0_100), 2) AS sd_rating,
            ROUND(MIN(rating_0_100), 2) AS min_rating,
            ROUND(QUANTILE_CONT(rating_0_100, 0.50), 2) AS p50,
            ROUND(QUANTILE_CONT(rating_0_100, 0.90), 2) AS p90,
            ROUND(MAX(rating_0_100), 2) AS max_rating
        FROM player_ratings
        WHERE competition = 'ipl' AND status = 'ok'
        GROUP BY rating_name
        ORDER BY rating_name;
        """
    ).fetchdf()
    print(dist.to_string(index=False))

    print("\n=== 2. UNCERTAINTY VS SAMPLE SIZE MONOTONICITY (IPL) ===")
    unc_df = con.execute(
        """
        SELECT rating_name, sample_size, ci_width_90, shrinkage_weight
        FROM player_rating_uncertainty
        WHERE competition = 'ipl' AND status = 'ok'
          AND rating_name IN ('batting_overall', 'batting_scoring_efficiency', 'bowling_overall', 'bowling_economy_control');
        """
    ).fetchdf()
    for rname, grp in unc_df.groupby("rating_name"):
        rho_ci, _ = spearmanr(grp["sample_size"], grp["ci_width_90"])
        rho_sw, _ = spearmanr(grp["sample_size"], grp["shrinkage_weight"])
        print(f"  {rname:28s}: corr(n, ci_width)={rho_ci:+.4f} | corr(n, shrinkage_weight)={rho_sw:+.4f}")

    print("\n=== 3. SMALL-SAMPLE SHRINKAGE EFFECT (IPL Batters 40-100 balls vs 500+ balls) ===")
    small_movers = con.execute(
        """
        SELECT
            player_name,
            primary_role,
            sample_size AS balls,
            ROUND(raw_estimate, 2) AS raw_net_100b,
            ROUND(adjusted_estimate, 2) AS shrunk_net_100b,
            ROUND(rating_0_100, 2) AS rating,
            ROUND(shrinkage_weight, 3) AS shrink_w,
            reliability_tier
        FROM player_ratings
        WHERE competition = 'ipl' AND rating_name = 'batting_overall' AND status = 'ok'
          AND sample_size BETWEEN 40 AND 100
        ORDER BY raw_estimate DESC
        LIMIT 8;
        """
    ).fetchdf()
    print(small_movers.to_string(index=False))

    print("\n=== 4. RAW VS SHRUNK RANKINGS (IPL Batters >= 40 balls) ===")
    bat_cmp = con.execute(
        """
        SELECT player_id, player_name, sample_size, raw_estimate, adjusted_estimate, rating_0_100
        FROM player_ratings
        WHERE competition = 'ipl' AND rating_name = 'batting_scoring_efficiency' AND status = 'ok';
        """
    ).fetchdf()
    rho_raw_adj, _ = spearmanr(bat_cmp["raw_estimate"], bat_cmp["adjusted_estimate"])
    bat_cmp["raw_rank"] = bat_cmp["raw_estimate"].rank(ascending=False)
    bat_cmp["adj_rank"] = bat_cmp["adjusted_estimate"].rank(ascending=False)
    bat_cmp["rank_shift"] = bat_cmp["raw_rank"] - bat_cmp["adj_rank"]
    print(f"  Spearman(raw_sr_diff, shrunk_sr_diff) = {rho_raw_adj:.4f} (n={len(bat_cmp)})")
    print("  Top 5 raw-rate outliers most penalized for tiny sample:")
    print(
        bat_cmp.sort_values("rank_shift").head(5)[
            ["player_name", "sample_size", "raw_estimate", "adjusted_estimate", "raw_rank", "adj_rank"]
        ].to_string(index=False)
    )

    print("\n=== 5. CHRONOLOGICAL SEASON-TO-SEASON PREDICTIVE TEST (Does EB Shrinkage Beat Raw?) ===")
    # Predict season t+1 context-adjusted rate from career-to-date <= season t (unshrunk raw vs EB shrunk)
    season_cutoffs = con.execute(
        """
        SELECT season, MAX(match_date) AS max_d
        FROM matches
        WHERE competition = 'ipl' AND season IN ('2021', '2022', '2023', '2024', '2025', '2026')
        GROUP BY season ORDER BY season;
        """
    ).fetchdf()
    con.close()

    bat_raw_errs, bat_eb_errs = [], []
    bowl_raw_errs, bowl_eb_errs = [], []
    for idx in range(len(season_cutoffs) - 1):
        s_curr, d_curr = season_cutoffs.iloc[idx]["season"], season_cutoffs.iloc[idx]["max_d"]
        s_next, d_next = season_cutoffs.iloc[idx + 1]["season"], season_cutoffs.iloc[idx + 1]["max_d"]

        train_res = compute_player_intelligence(competition="ipl", cutoff_date=d_curr, db_path=db_path)
        next_res = compute_player_intelligence(
            competition="ipl", season_from=s_next, season_to=s_next, cutoff_date=d_next, db_path=db_path
        )

        # Batting SR diff: evaluate on players with >= 60 balls in next season & >= 20 balls prior
        tr_b = train_res.skill_estimates[train_res.skill_estimates["metric_name"] == "bat_sr_diff"][
            ["player_id", "raw_estimate", "posterior_mean", "sample_size"]
        ]
        nx_b = next_res.skill_estimates[next_res.skill_estimates["metric_name"] == "bat_sr_diff"][
            ["player_id", "raw_estimate", "sample_size"]
        ].rename(columns={"raw_estimate": "next_sr_diff", "sample_size": "next_balls"})
        mb = tr_b.merge(nx_b, on="player_id")
        mb = mb[(mb["sample_size"] >= 20) & (mb["next_balls"] >= 60)]
        bat_raw_errs.extend(np.abs(mb["raw_estimate"] - mb["next_sr_diff"]).tolist())
        bat_eb_errs.extend(np.abs(mb["posterior_mean"] - mb["next_sr_diff"]).tolist())

        # Bowling Econ saved: evaluate on bowlers with >= 60 balls in next season & >= 24 balls prior
        tr_w = train_res.skill_estimates[train_res.skill_estimates["metric_name"] == "bowl_econ_saved_per_over"][
            ["player_id", "raw_estimate", "posterior_mean", "sample_size"]
        ]
        nx_w = next_res.skill_estimates[next_res.skill_estimates["metric_name"] == "bowl_econ_saved_per_over"][
            ["player_id", "raw_estimate", "sample_size"]
        ].rename(columns={"raw_estimate": "next_econ_saved", "sample_size": "next_balls"})
        mw = tr_w.merge(nx_w, on="player_id")
        mw = mw[(mw["sample_size"] >= 24) & (mw["next_balls"] >= 60)]
        bowl_raw_errs.extend(np.abs(mw["raw_estimate"] - mw["next_econ_saved"]).tolist())
        bowl_eb_errs.extend(np.abs(mw["posterior_mean"] - mw["next_econ_saved"]).tolist())

    print(
        f"  Batting next-season SR diff MAE (n={len(bat_raw_errs)} player-seasons): "
        f"Raw={np.mean(bat_raw_errs):.2f} vs EB Shrunk={np.mean(bat_eb_errs):.2f}"
    )
    print(
        f"  Bowling next-season Econ Saved MAE (n={len(bowl_raw_errs)} player-seasons): "
        f"Raw={np.mean(bowl_raw_errs):.3f} vs EB Shrunk={np.mean(bowl_eb_errs):.3f}"
    )

    print("\n=== 6. EXAMPLE PLAYER PROFILES (IPL) ===")
    con = duckdb.connect(str(db_path), read_only=True)
    sample_players = con.execute(
        """
        SELECT
            r.player_name,
            ro.discipline_profile,
            ro.primary_batting_role,
            ro.primary_bowling_role,
            r.rating_name,
            r.rating_0_100,
            r.rating_ci_lower_90,
            r.rating_ci_upper_90,
            r.role_percentile,
            r.sample_size,
            r.shrinkage_weight,
            r.reliability_tier
        FROM player_ratings r
        JOIN player_roles ro ON r.player_id = ro.player_id AND r.competition = ro.competition
        WHERE r.competition = 'ipl'
          AND r.player_name IN ('V Kohli', 'RM Patidar', 'JJ Bumrah', 'HH Pandya', 'RA Jadeja', 'V Suryavanshi')
          AND r.rating_name IN ('batting_overall', 'batting_powerplay', 'batting_death', 'bowling_overall', 'bowling_death', 'batting_consistency')
        ORDER BY r.player_name, r.rating_name;
        """
    ).fetchdf()
    con.close()
    print(sample_players.to_string(index=False))


if __name__ == "__main__":
    main()
