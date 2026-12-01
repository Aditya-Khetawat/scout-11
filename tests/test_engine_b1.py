"""Tests for Engine B1: canonical overlap, temporal snapshot leakage prevention, and backtesting."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from scout11.engine_b1 import (
    build_player_competition_overlap,
    build_temporal_snapshots,
    get_ipl_pre_season_cutoffs,
    run_chronological_backtest,
)
from scout11.engine_b1.snapshots import extract_target_ipl_season_outcomes
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import build_duckdb_warehouse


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


def _build_multi_comp_warehouse(tmp_path: Path, include_future_ipl_2025: bool = True) -> Path:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # Notice two DIFFERENT players who share the exact same display name "R Sharma"!
    # Canonical player_id must keep them strictly separate!
    people_csv = raw_dir / "cricsheet" / "people.csv"
    people_csv.write_text(
        "identifier,name,unique_name\n"
        "p_sharma_1,R Sharma,Rohit Sharma\n"
        "p_sharma_2,R Sharma,Rahul Sharma\n"
        "p_rookie,D Rookie,Dev Rookie\n"
        "p_smat_only,S Smat,Sam Smat\n"
        "p_b1,B One,Bowler One\n"
        "p_b2,B Two,Bowler Two\n"
        "p_o1,O One,Opp One\n"
        "p_o2,O Two,Opp Two\n",
        encoding="utf-8",
    )

    sma_zip = raw_dir / "cricsheet" / "sma_json.zip"
    with zipfile.ZipFile(sma_zip, "w") as zf:
        for i in range(6):
            doc = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": [f"2023-10-{10 + i:02d}"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "State A", "by": {"runs": 5}},
                    "overs": 20,
                    "players": {
                        "State A": ["R Sharma", "D Rookie", "B One", "O One"],
                        "State B": ["S Smat", "B Two", "O Two"],
                    },
                    "registry": {
                        "people": {
                            "R Sharma": "p_sharma_1",
                            "D Rookie": "p_rookie",
                            "S Smat": "p_smat_only",
                            "B One": "p_b1",
                            "B Two": "p_b2",
                            "O One": "p_o1",
                            "O Two": "p_o2",
                        }
                    },
                    "season": "2023",
                    "teams": ["State A", "State B"],
                    "venue": "SMAT Ground",
                },
                "innings": [
                    {
                        "team": "State A",
                        "overs": [
                            _over(0, "D Rookie", "R Sharma", "B Two", [4, 1, 4, 0, 2, 1]),
                            _over(1, "D Rookie", "R Sharma", "O Two", [4, 2, 1, 0, 4, 1]),
                            _over(2, "R Sharma", "D Rookie", "B Two", [1, 1, 0, 4, 1, 1]),
                        ],
                    },
                    {
                        "team": "State B",
                        "overs": [
                            _over(0, "S Smat", "O Two", "B One", [0, 1, 0, 4, 1, 0]),
                            _over(1, "O Two", "S Smat", "D Rookie", [1, 0, 1, 1, 0, 1]),
                        ],
                    },
                ],
            }
            zf.writestr(f"s_{i}.json", json.dumps(doc))

    ipl_zip = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(ipl_zip, "w") as zf:
        # IPL 2024: p_sharma_2 (same raw name "R Sharma", different ID!) & p_rookie debut in 2024 (7 matches = 42 balls)
        for i in range(7):
            doc24 = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": [f"2024-04-{10 + i:02d}"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "Franchise X", "by": {"runs": 10}},
                    "overs": 20,
                    "players": {
                        "Franchise X": ["R Sharma", "D Rookie", "B One", "O One"],
                        "Franchise Y": ["B Two", "O Two"],
                    },
                    "registry": {
                        "people": {
                            "R Sharma": "p_sharma_2",  # Different canonical ID!
                            "D Rookie": "p_rookie",
                            "B One": "p_b1",
                            "B Two": "p_b2",
                            "O One": "p_o1",
                            "O Two": "p_o2",
                        }
                    },
                    "season": "2024",
                    "teams": ["Franchise X", "Franchise Y"],
                    "venue": "IPL Ground",
                },
                "innings": [
                    {
                        "team": "Franchise X",
                        "overs": [
                            _over(0, "D Rookie", "R Sharma", "B Two", [1, 4, 1, 0, 4, 1]),
                            _over(1, "R Sharma", "D Rookie", "O Two", [0, 1, 1, 0, 1, 1]),
                        ],
                    },
                    {
                        "team": "Franchise Y",
                        "overs": [
                            _over(0, "O Two", "B Two", "B One", [1, 1, 0, 4, 0, 1]),
                            _over(1, "B Two", "O Two", "D Rookie", [0, 1, 1, 0, 1, 1]),
                        ],
                    },
                ],
            }
            zf.writestr(f"i24_{i}.json", json.dumps(doc24))

        if include_future_ipl_2025:
            doc25 = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": ["2025-04-01"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "Franchise X", "by": {"runs": 10}},
                    "overs": 20,
                    "players": {"Franchise X": ["D Rookie", "O One"], "Franchise Y": ["B Two", "O Two"]},
                    "registry": {"people": {"D Rookie": "p_rookie", "O One": "p_o1", "B Two": "p_b2", "O Two": "p_o2"}},
                    "season": "2025",
                    "teams": ["Franchise X", "Franchise Y"],
                    "venue": "IPL Ground",
                },
                "innings": [
                    {"team": "Franchise X", "overs": [_over(0, "D Rookie", "O One", "B Two", [0, 0, 0, 0, 0, 0])]},
                    {"team": "Franchise Y", "overs": [_over(0, "O Two", "B Two", "D Rookie", [6, 6, 6, 6, 6, 6])]},
                ],
            }
            zf.writestr("i25_0.json", json.dumps(doc25))

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    t_ipl = ingest_competition_zip(ipl_zip, "ipl")
    t_sma = ingest_competition_zip(sma_zip, "sma")

    import polars as pl
    pl.concat([t_ipl["matches"], t_sma["matches"]], how="diagonal_relaxed").write_parquet(proc_dir / "matches.parquet")
    pl.concat([t_ipl["deliveries"], t_sma["deliveries"]], how="diagonal_relaxed").write_parquet(proc_dir / "deliveries.parquet")
    pl.concat([t_ipl["appearances"], t_sma["appearances"]], how="diagonal_relaxed").write_parquet(proc_dir / "player_match_appearances.parquet")
    pl.concat([t_ipl["aliases"], t_sma["aliases"]], how="diagonal_relaxed").unique(subset=["player_id", "alias_name", "competition"]).write_parquet(proc_dir / "player_aliases.parquet")

    return build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)


def test_canonical_identity_and_pre_ipl_transition(tmp_path: Path) -> None:
    db_path = _build_multi_comp_warehouse(tmp_path, include_future_ipl_2025=True)
    ov = build_player_competition_overlap(db_path=db_path).set_index("player_id")

    # Same raw name "R Sharma" must NEVER merge p_sharma_1 (SMAT only) and p_sharma_2 (IPL only)!
    assert bool(ov.at["p_sharma_1", "has_sma"]) is True
    assert bool(ov.at["p_sharma_1", "has_ipl"]) is False
    assert bool(ov.at["p_sharma_2", "has_sma"]) is False
    assert bool(ov.at["p_sharma_2", "has_ipl"]) is True

    # D Rookie played SMAT in Oct 2023 before IPL debut in Apr 2024
    assert bool(ov.at["p_rookie", "sma_before_ipl"]) is True
    assert int(ov.at["p_rookie", "pre_ipl_sma_bat_balls"]) == 72
    assert bool(ov.at["p_smat_only", "has_ipl"]) is False


def test_temporal_snapshot_cutoff_prevents_leakage(tmp_path: Path) -> None:
    dir_with = tmp_path / "with25"
    dir_without = tmp_path / "without25"
    dir_with.mkdir()
    dir_without.mkdir()

    db_with = _build_multi_comp_warehouse(dir_with, include_future_ipl_2025=True)
    db_without = _build_multi_comp_warehouse(dir_without, include_future_ipl_2025=False)

    cutoffs = get_ipl_pre_season_cutoffs(seasons=["2024"], db_path=db_with)
    assert cutoffs == [("2024", "2024-04-09")]

    snap_with = build_temporal_snapshots(target_seasons=["2024"], competitions=("ipl", "sma"), db_path=db_with)
    snap_without = build_temporal_snapshots(target_seasons=["2024"], competitions=("ipl", "sma"), db_path=db_without)

    pd.testing.assert_frame_equal(
        snap_with.sort_values(["player_id", "competition"]).reset_index(drop=True),
        snap_without.sort_values(["player_id", "competition"]).reset_index(drop=True),
    )

    # At IPL 2024 cutoff (2024-04-09), D Rookie must have SMAT snapshot but ZERO IPL snapshot
    rookie_24 = snap_with[(snap_with["player_id"] == "p_rookie") & (snap_with["target_season"] == "2024")]
    assert set(rookie_24["competition"]) == {"sma"}
    assert int(rookie_24.iloc[0]["balls_faced"]) == 72

    # Verify target outcome extraction + panel assembly without KeyError
    outs = extract_target_ipl_season_outcomes(target_seasons=["2024"], db_path=db_with)
    assert not outs.empty
    assert "ipl_season_bat_sr_diff" in outs.columns
    from scout11.engine_b1.backtest import _assemble_panel_for_target
    from scout11.engine_b1.models import TARGET_SPECS
    panel = _assemble_panel_for_target(snap_with, outs, TARGET_SPECS["bat_sr_diff"])
    assert not panel.empty
    assert "ipl_ea_skill" in panel.columns
    assert "sma_ea_skill" in panel.columns
