"""Tests for Engine B2: leakage-safe forecast features, Layer A/B separation, intervals, and persistence."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from scout11.engine_b2 import (
    build_forecast_features,
    build_player_season_projections,
    extract_season_target_actuals,
    run_engine_b2,
)
from scout11.engine_b2.opportunity import run_opportunity_backtest
from scout11.engine_b2.skill_models import run_skill_backtest
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import (
    build_duckdb_warehouse,
    write_engine_a_outputs,
    write_engine_b1_outputs,
    write_engine_b2_outputs,
)


def _over(over_idx: int, batter: str, non_striker: str, bowler: str, runs_list: list[int]) -> dict:
    return {
        "over": over_idx,
        "deliveries": [
            {
                "batter": batter,
                "bowler": bowler,
                "non_striker": non_striker,
                "runs": {"batter": r, "extras": 0, "total": r},
            }
            for r in runs_list
        ],
    }


def _build_b2_test_warehouse(tmp_path: Path, include_future_2025: bool = True) -> Path:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    people_csv = raw_dir / "cricsheet" / "people.csv"
    people_lines = ["identifier,name,unique_name"]
    for i in range(1, 23):
        people_lines.append(f"p_{i:02d},Player {i},Player {i}")
    # Duplicate display name "A Khan" with two distinct canonical IDs
    people_lines.append("p_ak_sma,A Khan,A Khan SMAT")
    people_lines.append("p_ak_ipl,A Khan,A Khan IPL")
    people_csv.write_text("\n".join(people_lines) + "\n", encoding="utf-8")

    sma_zip = raw_dir / "cricsheet" / "sma_json.zip"
    with zipfile.ZipFile(sma_zip, "w") as zf:
        for m in range(6):
            doc = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": [f"2023-10-{10 + m:02d}"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "S1", "by": {"runs": 5}},
                    "overs": 20,
                    "players": {
                        "S1": ["A Khan", "Player 11", "Player 12", "Player 13"],
                        "S2": ["Player 14", "Player 9", "Player 10"],
                    },
                    "registry": {
                        "people": {
                            "A Khan": "p_ak_sma",
                            "Player 9": "p_09",
                            "Player 10": "p_10",
                            "Player 11": "p_11",
                            "Player 12": "p_12",
                            "Player 13": "p_13",
                            "Player 14": "p_14",
                        }
                    },
                    "season": "2023",
                    "teams": ["S1", "S2"],
                    "venue": "SMAT Ground",
                },
                "innings": [
                    {
                        "team": "S1",
                        "overs": [
                            _over(0, "Player 11", "A Khan", "Player 9", [4, 1, 4, 0, 2, 1]),
                            _over(1, "Player 11", "A Khan", "Player 10", [4, 0, 4, 1, 2, 0]),
                            _over(2, "A Khan", "Player 11", "Player 9", [1, 1, 0, 4, 1, 1]),
                        ],
                    },
                    {
                        "team": "S2",
                        "overs": [
                            _over(0, "Player 14", "Player 9", "Player 12", [1, 0, 4, 1, 0, 1]),
                            _over(1, "Player 9", "Player 14", "Player 13", [0, 1, 1, 0, 2, 1]),
                        ],
                    },
                ],
            }
            zf.writestr(f"s_{m}.json", json.dumps(doc))

    ipl_zip = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(ipl_zip, "w") as zf:
        for yr in ("2019", "2020", "2021", "2022", "2023", "2024"):
            for m in range(8):
                # Player 1..6 & 15..18 bat only (0 overs bowled); Player 7..10 & 19..22 bowl only (0 balls batted!)
                # In 2024, Player 11 (from SMAT) debuts in IPL with 0 prior IPL balls!
                team1 = ["Player 1", "Player 2", "Player 3", "Player 15", "Player 16", "A Khan", "Player 7", "Player 8", "Player 19", "Player 20"]
                if yr == "2024":
                    team1.append("Player 11")
                team2 = ["Player 4", "Player 5", "Player 6", "Player 17", "Player 18", "Player 9", "Player 10", "Player 21", "Player 22"]
                reg = {f"Player {i}": f"p_{i:02d}" for i in range(1, 23)}
                reg["A Khan"] = "p_ak_ipl"

                inn1_overs = [
                    _over(0, "Player 1", "Player 2", "Player 9", [4, 1, 0, 4, 1, 0]),
                    _over(1, "Player 2", "Player 1", "Player 10", [1, 4, 0, 1, 2, 1]),
                    _over(2, "Player 3", "Player 15", "Player 21", [0, 1, 2, 0, 4, 1]),
                    _over(3, "Player 15", "Player 16", "Player 22", [1, 2, 1, 4, 0, 1]),
                    _over(4, "Player 16", "Player 3", "Player 9", [2, 1, 4, 0, 1, 0]),
                ]
                if yr == "2024":
                    inn1_overs.append(_over(5, "Player 11", "Player 3", "Player 10", [4, 2, 1, 4, 0, 1]))

                doc = {
                    "meta": {"data_version": "1.1.0"},
                    "info": {
                        "balls_per_over": 6,
                        "dates": [f"{yr}-04-{10 + m:02d}"],
                        "gender": "male",
                        "match_type": "T20",
                        "outcome": {"winner": "F1", "by": {"runs": 5}},
                        "overs": 20,
                        "players": {"F1": team1, "F2": team2},
                        "registry": {"people": reg},
                        "season": yr,
                        "teams": ["F1", "F2"],
                        "venue": "IPL Ground",
                    },
                    "innings": [
                        {"team": "F1", "overs": inn1_overs},
                        {
                            "team": "F2",
                            "overs": [
                                _over(0, "Player 4", "Player 5", "Player 7", [1, 4, 0, 2, 1, 0]),
                                _over(1, "Player 5", "Player 4", "Player 8", [0, 1, 4, 1, 0, 2]),
                                _over(2, "Player 6", "Player 17", "Player 19", [1, 0, 1, 4, 1, 0]),
                                _over(3, "Player 17", "Player 18", "Player 20", [0, 4, 1, 1, 0, 2]),
                                _over(4, "Player 18", "Player 6", "Player 7", [1, 1, 0, 2, 4, 0]),
                            ],
                        },
                    ],
                }
                zf.writestr(f"i_{yr}_{m}.json", json.dumps(doc))

        if include_future_2025:
            doc25 = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": ["2025-04-01"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "F1", "by": {"runs": 20}},
                    "overs": 20,
                    "players": {"F1": ["Player 1", "Player 7"], "F2": ["Player 4", "Player 9"]},
                    "registry": {"people": {"Player 1": "p_01", "Player 7": "p_07", "Player 4": "p_04", "Player 9": "p_09"}},
                    "season": "2025",
                    "teams": ["F1", "F2"],
                    "venue": "IPL Ground",
                },
                "innings": [
                    {"team": "F1", "overs": [_over(0, "Player 1", "Player 7", "Player 9", [0, 0, 0, 0, 0, 0])]},
                    {"team": "F2", "overs": [_over(0, "Player 4", "Player 9", "Player 7", [6, 6, 6, 6, 6, 6])]},
                ],
            }
            zf.writestr("i_2025_0.json", json.dumps(doc25))

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    t_ipl = ingest_competition_zip(ipl_zip, "ipl")
    t_sma = ingest_competition_zip(sma_zip, "sma")

    pl.concat([t_ipl["matches"], t_sma["matches"]], how="diagonal_relaxed").write_parquet(proc_dir / "matches.parquet")
    pl.concat([t_ipl["deliveries"], t_sma["deliveries"]], how="diagonal_relaxed").write_parquet(proc_dir / "deliveries.parquet")
    pl.concat([t_ipl["appearances"], t_sma["appearances"]], how="diagonal_relaxed").write_parquet(proc_dir / "player_match_appearances.parquet")
    pl.concat([t_ipl["aliases"], t_sma["aliases"]], how="diagonal_relaxed").unique(subset=["player_id", "alias_name", "competition"]).write_parquet(proc_dir / "player_aliases.parquet")

    return build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)


def test_b2_leakage_identity_and_layer_separation(tmp_path: Path) -> None:
    d_with = tmp_path / "with25"
    d_no = tmp_path / "no25"
    d_with.mkdir()
    d_no.mkdir()

    db_with = _build_b2_test_warehouse(d_with, include_future_2025=True)
    db_no = _build_b2_test_warehouse(d_no, include_future_2025=False)

    ff_with = build_forecast_features(target_seasons=["2023", "2024"], db_path=db_with)
    ff_no = build_forecast_features(target_seasons=["2023", "2024"], db_path=db_no)

    # 1. Zero future leakage: 2023 & 2024 features identical whether 2025 exists or not
    pd.testing.assert_frame_equal(ff_with, ff_no)

    # 2. Canonical identity: "A Khan" SMAT-only vs IPL-only remain strictly separate
    ak_sma = ff_with[(ff_with["player_id"] == "p_ak_sma") & (ff_with["target_season"] == "2024")]
    ak_ipl = ff_with[(ff_with["player_id"] == "p_ak_ipl") & (ff_with["target_season"] == "2024")]
    assert len(ak_sma) == 1 and ak_sma.iloc[0]["eligibility_cohort"] == "cross_league_prospect_pool"
    assert float(ak_sma.iloc[0]["ipl_balls_faced"]) == 0.0
    assert len(ak_ipl) == 1 and ak_ipl.iloc[0]["eligibility_cohort"] == "active_ipl_pool"

    # 3. Rookie with SMAT history (Player 11 before IPL 2024)
    p11_24 = ff_with[(ff_with["player_id"] == "p_11") & (ff_with["target_season"] == "2024")].iloc[0]
    assert p11_24["bat_experience_group"] == "no_ipl_with_other_t20"
    assert float(p11_24["ipl_balls_faced"]) == 0.0
    assert float(p11_24["sma_balls_faced"]) == 72.0


def test_b2_backtest_no_zero_ball_training_and_persistence(tmp_path: Path) -> None:
    db_path = _build_b2_test_warehouse(tmp_path, include_future_2025=True)
    proc_dir = tmp_path / "processed"

    # Seed dummy Engine A & B1 outputs to verify B2 persistence does NOT overwrite them
    write_engine_a_outputs(
        {"player_roles": pd.DataFrame({"player_id": ["p_01"], "competition": ["ipl"]})},
        competition="ipl",
        processed_dir=proc_dir,
        db_path=db_path,
    )
    write_engine_b1_outputs(
        {"player_competition_overlap": pd.DataFrame({"player_id": ["p_01"], "has_ipl": [True]})},
        processed_dir=proc_dir,
        db_path=db_path,
    )

    res1 = run_engine_b2(target_seasons=["2019", "2020", "2021", "2022", "2023", "2024"], eval_seasons=["2022", "2023", "2024"], db_path=db_path)
    res2 = run_engine_b2(target_seasons=["2019", "2020", "2021", "2022", "2023", "2024"], eval_seasons=["2022", "2023", "2024"], db_path=db_path)

    # Reproducible model fitting + Monte Carlo seed
    pd.testing.assert_frame_equal(res1.projections, res2.projections)

    # Conditional batting skill predictions must NEVER contain 0-ball players (Player 7..10 & 19..22 bowled only!)
    bat_preds = res1.skill_predictions[res1.skill_predictions["discipline"] == "batting"]
    assert not bat_preds.empty
    assert (bat_preds["actual_target_balls"] > 0).all()
    assert not set(bat_preds["player_id"]).intersection({"p_07", "p_08", "p_09", "p_10", "p_19", "p_20", "p_21", "p_22"})

    # Conditional bowling skill predictions must NEVER contain 0-over players (Player 1..6 & 15..18 batted only!)
    bowl_preds = res1.skill_predictions[res1.skill_predictions["discipline"] == "bowling"]
    assert not bowl_preds.empty
    assert (bowl_preds["actual_target_balls"] > 0).all()
    assert not set(bowl_preds["player_id"]).intersection({"p_01", "p_02", "p_03", "p_04", "p_05", "p_06", "p_15", "p_16", "p_17", "p_18"})

    # Prediction interval ordering invariant
    sk = res1.skill_predictions
    assert (sk["pred_ci_lower_90"] <= sk["pred_ci_lower_80"] + 1e-9).all()
    assert (sk["pred_ci_lower_80"] <= sk["predicted"] + 1e-9).all()
    assert (sk["predicted"] <= sk["pred_ci_upper_80"] + 1e-9).all()
    assert (sk["pred_ci_upper_80"] <= sk["pred_ci_upper_90"] + 1e-9).all()

    # Opportunity interval ordering invariant
    opp_num = res1.opportunity_predictions[res1.opportunity_predictions["target_name"] != "appeared_in_ipl"]
    assert (opp_num["pred_ci_lower_90"] <= opp_num["pred_ci_lower_80"] + 1e-9).all()
    assert (opp_num["pred_ci_upper_80"] <= opp_num["pred_ci_upper_90"] + 1e-9).all()

    # Persistence does NOT overwrite Engine A or B1 tables
    write_engine_b2_outputs(
        {
            "player_season_forecast_features": res1.forecast_features,
            "opportunity_predictions": res1.opportunity_predictions,
            "conditional_skill_predictions": res1.skill_predictions,
            "player_season_projections": res1.projections,
            "projection_validation": res1.validation,
        },
        processed_dir=proc_dir,
        db_path=db_path,
    )
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM player_roles").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM player_competition_overlap").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM player_season_projections").fetchone()[0] == len(res1.projections)
    finally:
        con.close()
