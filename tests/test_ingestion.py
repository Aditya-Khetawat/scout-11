"""Tests for Cricsheet ingestion, player identity resolution, DuckDB warehouse, and baseline metrics."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import polars as pl

from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.metrics.baselines import compute_batting_baselines, compute_bowling_baselines
from scout11.warehouse.duckdb_store import build_duckdb_warehouse, run_data_quality_checks


def _sample_match_json() -> dict:
    return {
        "meta": {"data_version": "1.1.0"},
        "info": {
            "balls_per_over": 6,
            "city": "Bengaluru",
            "dates": ["2025-04-10"],
            "event": {"name": "Indian Premier League", "stage": "Group"},
            "gender": "male",
            "match_type": "T20",
            "outcome": {"winner": "Royal Challengers Bengaluru", "by": {"runs": 10}},
            "overs": 20,
            "players": {
                "Royal Challengers Bengaluru": ["V Kohli", "R Patidar"],
                "Delhi Capitals": ["KL Rahul", "Kuldeep Yadav"],
            },
            "registry": {
                "people": {
                    "V Kohli": "ba607b88",
                    "R Patidar": "patidar1",
                    "KL Rahul": "rahul123",
                    "Kuldeep Yadav": "kuldeep1",
                }
            },
            "season": "2025",
            "teams": ["Royal Challengers Bengaluru", "Delhi Capitals"],
            "toss": {"decision": "bat", "winner": "Royal Challengers Bengaluru"},
            "venue": "M Chinnaswamy Stadium",
        },
        "innings": [
            {
                "team": "Royal Challengers Bengaluru",
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "V Kohli",
                                "bowler": "Kuldeep Yadav",
                                "non_striker": "R Patidar",
                                "runs": {"batter": 4, "extras": 0, "total": 4},
                            },
                            {
                                "batter": "V Kohli",
                                "bowler": "Kuldeep Yadav",
                                "non_striker": "R Patidar",
                                "extras": {"wides": 1},
                                "runs": {"batter": 0, "extras": 1, "total": 1},
                            },
                            {
                                "batter": "V Kohli",
                                "bowler": "Kuldeep Yadav",
                                "non_striker": "R Patidar",
                                "extras": {"noballs": 1},
                                "runs": {"batter": 6, "extras": 1, "total": 7},
                            },
                            {
                                "batter": "V Kohli",
                                "bowler": "Kuldeep Yadav",
                                "non_striker": "R Patidar",
                                "runs": {"batter": 0, "extras": 0, "total": 0},
                                "wickets": [
                                    {
                                        "kind": "caught",
                                        "player_out": "V Kohli",
                                        "fielders": [{"name": "KL Rahul"}],
                                    }
                                ],
                            },
                        ],
                    },
                    {
                        "over": 16,
                        "deliveries": [
                            {
                                "batter": "R Patidar",
                                "bowler": "Kuldeep Yadav",
                                "non_striker": "V Kohli",
                                "runs": {"batter": 1, "extras": 0, "total": 1},
                                "wickets": [
                                    {
                                        "kind": "run out",
                                        "player_out": "R Patidar",
                                        "fielders": [{"name": "KL Rahul"}],
                                    }
                                ],
                            }
                        ],
                    },
                ],
            },
            {
                "team": "Delhi Capitals",
                "super_over": True,
                "overs": [
                    {
                        "over": 0,
                        "deliveries": [
                            {
                                "batter": "KL Rahul",
                                "bowler": "V Kohli",
                                "non_striker": "Kuldeep Yadav",
                                "runs": {"batter": 6, "extras": 0, "total": 6},
                            }
                        ],
                    }
                ],
            },
        ],
    }


def test_ingestion_warehouse_and_baselines(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    people_csv = raw_dir / "cricsheet" / "people.csv"
    people_csv.write_text(
        "identifier,name,unique_name,key_cricinfo\n"
        "ba607b88,V Kohli,Virat Kohli,253802\n"
        "patidar1,R Patidar,Rajat Patidar,823703\n"
        "rahul123,KL Rahul,KL Rahul,422108\n"
        "kuldeep1,Kuldeep Yadav,Kuldeep Yadav,559235\n",
        encoding="utf-8",
    )

    zip_path = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("1473450.json", json.dumps(_sample_match_json()))

    players_df = build_players_table(people_csv)
    players_df.write_parquet(proc_dir / "players.parquet")

    tables = ingest_competition_zip(zip_path, "ipl")
    tables["matches"].write_parquet(proc_dir / "matches.parquet")
    tables["deliveries"].write_parquet(proc_dir / "deliveries.parquet")
    tables["appearances"].write_parquet(proc_dir / "player_match_appearances.parquet")
    tables["aliases"].write_parquet(proc_dir / "player_aliases.parquet")

    # Verify delivery-level cricket accounting
    deliveries = tables["deliveries"]
    assert deliveries.height == 6
    reg = deliveries.filter(~pl.col("is_super_over"))
    assert reg.height == 5

    kohli = reg.filter(pl.col("batter_id") == "ba607b88")
    # Faced 4 deliveries in over 0: 4 (legal), wide (not batter ball), noball+6 (batter ball), caught 0 (legal) -> 3 batter balls, 10 runs
    assert int(kohli["is_batter_ball"].sum()) == 3
    assert int(kohli["runs_batter"].sum()) == 10

    kuldeep = reg.filter(pl.col("bowler_id") == "kuldeep1")
    # Legal balls: ball 1, ball 4, ball 5 (over 16) = 3 legal balls; runs conceded = 4 + 1(w) + 7(nb+6) + 0 + 1 = 13; bowler wickets = 1 (caught, not run out)
    assert int(kuldeep["is_bowler_ball"].sum()) == 3
    assert int(kuldeep["bowler_runs_conceded"].sum()) == 13
    assert int(kuldeep["is_bowler_wicket"].sum()) == 1

    # Verify DuckDB warehouse + DQ + baselines
    db_path = build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)
    dq = run_data_quality_checks(db_path)
    assert dq["duplicate_match_ids"] == 0
    assert dq["unregistered_batter_balls"] == 0
    assert dq["aliases_missing_in_people_csv"] == 0

    bat_df = compute_batting_baselines("ipl", min_balls=1, db_path=db_path)
    assert set(bat_df["player_id"]) == {"ba607b88", "patidar1"}
    bowl_df = compute_bowling_baselines("ipl", min_balls=1, db_path=db_path)
    assert list(bowl_df["player_id"]) == ["kuldeep1"]
    assert int(bowl_df.iloc[0]["wickets"]) == 1


def test_repeated_ingestion_and_duplicate_entries_are_deduplicated(tmp_path: Path, monkeypatch) -> None:
    """Re-ingesting SMAT after new matches arrive must never duplicate existing matches or balls."""
    import scout11.ingestion.cricsheet as cricsheet_mod

    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    (raw_dir / "cricsheet" / "people.csv").write_text(
        "identifier,name,unique_name,key_cricinfo\n"
        "ba607b88,V Kohli,Virat Kohli,253802\n"
        "patidar1,R Patidar,Rajat Patidar,823703\n"
        "rahul123,KL Rahul,KL Rahul,422108\n"
        "kuldeep1,Kuldeep Yadav,Kuldeep Yadav,559235\n",
        encoding="utf-8",
    )

    m1 = _sample_match_json()
    m2 = _sample_match_json()
    m2["info"]["dates"] = ["2026-11-24"]
    m2["info"]["season"] = "2026/27"

    zip_path = raw_dir / "cricsheet" / "sma_json.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("1473450.json", json.dumps(m1))
        zf.writestr("nested/1473450.json", json.dumps(m1))  # duplicate match stem in archive
        zf.writestr("1473451.json", json.dumps(m2))

    tables = ingest_competition_zip(zip_path, "sma")
    assert tables["matches"].height == 2
    assert tables["deliveries"].height == 12
    assert tables["appearances"].height == 8

    monkeypatch.setattr(cricsheet_mod, "RAW_DIR", raw_dir)
    monkeypatch.setattr(cricsheet_mod, "PROCESSED_DIR", proc_dir)

    out1 = cricsheet_mod.run_ingestion(["sma"], skip_download=True)
    assert pl.read_parquet(out1["matches"]).height == 2
    assert pl.read_parquet(out1["deliveries"]).height == 12

    # Simulate post-final re-ingestion adding one new match while keeping earlier matches in the zip.
    m3 = _sample_match_json()
    m3["info"]["dates"] = ["2026-12-06"]
    m3["info"]["season"] = "2026/27"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("1473450.json", json.dumps(m1))
        zf.writestr("nested/1473450.json", json.dumps(m1))
        zf.writestr("1473451.json", json.dumps(m2))
        zf.writestr("1473452.json", json.dumps(m3))

    out2 = cricsheet_mod.run_ingestion(["sma"], skip_download=True)
    assert pl.read_parquet(out2["matches"]).height == 3
    assert pl.read_parquet(out2["deliveries"]).height == 18
    assert pl.read_parquet(out2["player_match_appearances"]).height == 12

    db_path = build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)
    dq = run_data_quality_checks(db_path)
    assert dq["duplicate_match_ids"] == 0
