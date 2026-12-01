"""Synthetic and leakage-prevention tests for Engine A (roles, EB shrinkage, ratings, uncertainty, history)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scout11.engine_a import build_rating_history, compute_player_intelligence
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import build_duckdb_warehouse


def _make_over(over_idx: int, batter: str, non_striker: str, bowler: str, runs_per_ball: list[int], wicket_on_last: str | None = None) -> dict:
    deliveries = []
    for idx, r in enumerate(runs_per_ball):
        d: dict = {
            "batter": batter,
            "bowler": bowler,
            "non_striker": non_striker,
            "runs": {"batter": r, "extras": 0, "total": r},
        }
        if wicket_on_last and idx == len(runs_per_ball) - 1:
            if wicket_on_last in ("caught", "bowled"):
                d["wickets"] = [{"kind": wicket_on_last, "player_out": batter}]
            else:
                d["wickets"] = [{"kind": wicket_on_last, "player_out": batter}]
        deliveries.append(d)
    return {"over": over_idx, "deliveries": deliveries}


def _build_synthetic_warehouse(tmp_path: Path, include_2025_future: bool = True) -> Path:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # 14 players so role/population priors have clean statistics
    people_lines = ["identifier,name,unique_name"]
    roster_a = [
        ("op_steady", "Opener Steady", "Opener Steady"),
        ("star_bat", "Star Batter", "Star Batter"),
        ("mid_1", "Middle One", "Middle One"),
        ("fin_1", "Finisher One", "Finisher One"),
        ("allr_1", "AllRounder One", "AllRounder One"),
        ("flex_1", "Flex Batter", "Flex Batter"),
        ("bowl_pp", "Bowler PP", "Bowler PP"),
        ("bowl_mid", "Bowler Mid", "Bowler Mid"),
    ]
    roster_b = [
        ("opp_op", "Opp Opener", "Opp Opener"),
        ("opp_2", "Opp Two", "Opp Two"),
        ("opp_3", "Opp Three", "Opp Three"),
        ("opp_4", "Opp Four", "Opp Four"),
        ("tiny_45", "Tiny Extreme", "Tiny Extreme"),
        ("tiny_12", "Tiny Insuff", "Tiny Insuff"),
        ("same_60", "Same Sixty", "Same Sixty"),
        ("same_480", "Same FourEighty", "Same FourEighty"),
        ("bowl_b1", "Opp Bowl One", "Opp Bowl One"),
        ("bowl_b2", "Opp Bowl Two", "Opp Bowl Two"),
    ]
    for pid, rname, uname in roster_a + roster_b:
        people_lines.append(f"{pid},{rname},{uname}")
    people_csv = raw_dir / "cricsheet" / "people.csv"
    people_csv.write_text("\n".join(people_lines) + "\n", encoding="utf-8")

    registry = {rname: pid for pid, rname, _ in roster_a + roster_b}
    team_a_names = [r for _, r, _ in roster_a]
    team_b_names = [r for _, r, _ in roster_b]

    zip_path = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        # Generate 28 matches in 2024 (prior to cutoff 2024-05-26) so large-sample star hits >600 balls
        for m_idx in range(28):
            match_date = f"2024-04-{1 + (m_idx % 28):02d}"
            # Flex batter alternates between opening (over 0) and #5 (over 15) to create inconsistent entry pos
            flex_opens = (m_idx % 2 == 0)
            inn1_overs = [
                # Over 0: Opener Steady & Flex/Star (realistic T20 ball variance: 0, 1, 4, 6)
                _make_over(0, "Flex Batter" if flex_opens else "Opener Steady", "Opener Steady" if flex_opens else "Star Batter", "Opp Bowl One", [0, 1, 4, 0, 0, 2]),
                # Over 1-5: Star Batter & Middle One face balls (Star ~1.67 rpb with realistic boundaries & dots)
                _make_over(1, "Star Batter", "Opener Steady", "Opp Bowl Two", [0, 4, 0, 1, 6, 0]),
                _make_over(2, "Star Batter", "Middle One", "Opp Bowl One", [1, 0, 4, 0, 1, 4]),
                _make_over(3, "Star Batter", "Middle One", "Opp Bowl Two", [0, 1, 0, 6, 0, 2]),
                _make_over(4, "Star Batter", "Middle One", "Opp Bowl One", [4, 0, 1, 0, 4, 1]),
                _make_over(5, "Star Batter", "Middle One", "Opp Bowl Two", [0, 4, 0, 4, 1, 1]),
                # Middle overs 6-11: AllRounder One & Middle One
                _make_over(6, "AllRounder One", "Middle One", "Opp Bowl One", [0, 4, 1, 0, 1, 1]),
                _make_over(7, "AllRounder One", "Middle One", "Opp Bowl Two", [1, 0, 4, 0, 1, 2]),
                _make_over(8, "Middle One", "AllRounder One", "Opp Bowl One", [0, 1, 0, 4, 1, 1], wicket_on_last="caught"),
                _make_over(9, "Middle One", "AllRounder One", "Opp Bowl Two", [0, 1, 1, 0, 4, 1]),
                _make_over(10, "AllRounder One", "Finisher One", "Opp Bowl Two", [1, 4, 0, 1, 0, 2]),
                _make_over(11, "Finisher One", "AllRounder One", "Opp Bowl One", [0, 6, 0, 1, 1, 1]),
                # Death overs 15-16: Finisher One & Flex (when not opening) + retired hurt check
                _make_over(15, "Finisher One" if flex_opens else "Flex Batter", "AllRounder One" if flex_opens else "Finisher One", "Opp Bowl Two", [0, 6, 0, 4, 0, 1]),
                _make_over(16, "Finisher One", "AllRounder One", "Opp Bowl One", [1, 0, 4, 0, 4, 0], wicket_on_last="retired hurt" if m_idx == 0 else None),
            ]
            if m_idx == 0:
                # Tiny Extreme: 1 match, 18 balls, 54 runs (SR 300.0)
                inn1_overs.append(_make_over(17, "Tiny Extreme", "Finisher One", "Opp Bowl Two", [6, 4, 6, 0, 4, 6]))
                inn1_overs.append(_make_over(18, "Tiny Extreme", "Finisher One", "Opp Bowl One", [4, 0, 6, 0, 4, 4]))
                inn1_overs.append(_make_over(19, "Tiny Extreme", "Finisher One", "Opp Bowl Two", [0, 4, 0, 6, 0, 0]))
                # Tiny Insuff: 1 match, 12 balls
                inn2_extra = [_make_over(19, "Tiny Insuff", "Opp Two", "Bowler Mid", [6, 0, 4, 0, 6, 0]), _make_over(18, "Tiny Insuff", "Opp Two", "Bowler Mid", [4, 0, 0, 4, 0, 2])]
            else:
                inn2_extra = []

            # Same Sixty faces 60 balls across matches 0..9; Same FourEighty faces 30 balls per match across 16 matches = 480 balls, identical [0, 4, 1, 0, 4, 1] = 10 runs/over!
            inn2_overs = [
                _make_over(0, "Same FourEighty", "Opp Opener", "Bowler PP", [0, 4, 1, 0, 4, 1]),
                _make_over(1, "Same FourEighty", "Opp Opener", "Bowler PP", [0, 4, 1, 0, 4, 1]),
                _make_over(2, "Same FourEighty", "Opp Opener", "Bowler PP", [0, 4, 1, 0, 4, 1]),
                _make_over(3, "Same FourEighty", "Opp Opener", "Bowler PP", [0, 4, 1, 0, 4, 1]),
                _make_over(4, "Same FourEighty", "Opp Opener", "Bowler PP", [0, 4, 1, 0, 4, 1]),
            ]
            if m_idx < 10:
                inn2_overs.append(_make_over(5, "Same Sixty", "Opp Two", "Bowler PP", [0, 4, 1, 0, 4, 1]))
            inn2_overs.extend([
                _make_over(6, "Opp Two", "Opp Three", "Bowler Mid", [0, 4, 1, 0, 1, 1], wicket_on_last="bowled" if m_idx % 2 == 0 else None),
                _make_over(7, "Opp Three", "Opp Four", "AllRounder One", [0, 4, 0, 1, 0, 2], wicket_on_last="retired not out" if m_idx == 1 else "caught" if m_idx % 3 == 0 else None),
                _make_over(8, "Opp Four", "Opp Three", "AllRounder One", [1, 0, 4, 1, 0, 1]),
                _make_over(10, "Opp Opener", "Opp Two", "Bowler Mid", [0, 1, 4, 0, 1, 1]),
            ])
            inn2_overs.extend(inn2_extra)

            innings = [
                {"team": "Team A", "overs": inn1_overs},
                {"team": "Team B", "overs": inn2_overs},
            ]
            if m_idx == 2:
                # Super over where Opener Steady hits 36 off 6 balls — must NOT leak into regulation stats
                innings.append(
                    {
                        "team": "Team A",
                        "super_over": True,
                        "overs": [_make_over(0, "Opener Steady", "Star Batter", "Opp Bowl One", [6, 6, 6, 6, 6, 6])],
                    }
                )

            match_doc = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": [match_date],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "Team A", "by": {"runs": 5}},
                    "overs": 20,
                    "players": {"Team A": team_a_names, "Team B": team_b_names},
                    "registry": {"people": registry},
                    "season": "2024",
                    "teams": ["Team A", "Team B"],
                    "venue": "Test Venue",
                },
                "innings": innings,
            }
            zf.writestr(f"100{m_idx:02d}.json", json.dumps(match_doc))

        if include_2025_future:
            # 2025 future match where Star Batter scores 0 off 24 balls — must NOT affect 2024-05-26 cutoff
            future_doc = {
                "meta": {"data_version": "1.1.0"},
                "info": {
                    "balls_per_over": 6,
                    "dates": ["2025-04-01"],
                    "gender": "male",
                    "match_type": "T20",
                    "outcome": {"winner": "Team B", "by": {"runs": 20}},
                    "overs": 20,
                    "players": {"Team A": team_a_names, "Team B": team_b_names},
                    "registry": {"people": registry},
                    "season": "2025",
                    "teams": ["Team A", "Team B"],
                    "venue": "Test Venue",
                },
                "innings": [
                    {
                        "team": "Team A",
                        "overs": [
                            _make_over(0, "Star Batter", "Opener Steady", "Opp Bowl One", [0, 0, 0, 0, 0, 0], wicket_on_last="bowled"),
                            _make_over(1, "Opener Steady", "Middle One", "Opp Bowl Two", [0, 0, 0, 0, 0, 0]),
                        ],
                    },
                    {
                        "team": "Team B",
                        "overs": [
                            _make_over(0, "Opp Opener", "Opp Two", "AllRounder One", [6, 6, 6, 6, 6, 6]),
                        ],
                    },
                ],
            }
            zf.writestr("20001.json", json.dumps(future_doc))

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    tables = ingest_competition_zip(zip_path, "ipl")
    tables["matches"].write_parquet(proc_dir / "matches.parquet")
    tables["deliveries"].write_parquet(proc_dir / "deliveries.parquet")
    tables["appearances"].write_parquet(proc_dir / "player_match_appearances.parquet")
    tables["aliases"].write_parquet(proc_dir / "player_aliases.parquet")

    return build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)


def test_engine_a_statistical_invariants(tmp_path: Path) -> None:
    db_path = _build_synthetic_warehouse(tmp_path, include_2025_future=True)
    res = compute_player_intelligence(competition="ipl", cutoff_date="2024-05-26", db_path=db_path)

    bat_sr = res.ratings[res.ratings["rating_name"] == "batting_scoring_efficiency"].set_index("player_id")
    bat_ov = res.ratings[res.ratings["rating_name"] == "batting_overall"].set_index("player_id")
    bowl_ov = res.ratings[res.ratings["rating_name"] == "bowling_overall"].set_index("player_id")
    roles = res.roles.set_index("player_id")
    unc = res.uncertainty[res.uncertainty["rating_name"] == "batting_scoring_efficiency"].set_index("player_id")

    # 1. Tiny-sample extreme SR (18 balls, SR ~300) is insufficient_sample in ratings, and in skill_estimates is shrunk toward prior
    bat_skill_sr = res.skill_estimates[res.skill_estimates["metric_name"] == "bat_sr_diff"].set_index("player_id")
    tiny_raw = float(bat_skill_sr.at["tiny_45", "raw_estimate"])
    tiny_post = float(bat_skill_sr.at["tiny_45", "posterior_mean"])
    tiny_prior = float(bat_skill_sr.at["tiny_45", "prior_mean"])
    assert abs(tiny_post - tiny_prior) < abs(tiny_raw - tiny_prior)
    assert float(bat_skill_sr.at["tiny_45", "shrinkage_weight"]) < 0.35

    # 2. Large-sample strong performer (Star Batter) has much higher shrinkage_weight than tiny sample and high rating
    assert float(bat_sr.at["star_bat", "shrinkage_weight"]) > 0.45
    assert float(bat_sr.at["star_bat", "shrinkage_weight"]) > 5.0 * float(bat_skill_sr.at["tiny_45", "shrinkage_weight"])
    assert float(bat_sr.at["star_bat", "rating_0_100"]) > 55.0

    # 3. Identical performance at different sample sizes (60 vs 480 balls) -> larger sample has narrower CI and higher shrinkage_weight
    assert np.isclose(float(unc.at["same_60", "raw_estimate"]), float(unc.at["same_480", "raw_estimate"]), atol=1e-2)
    assert float(unc.at["same_480", "ci_width_90"]) < float(unc.at["same_60", "ci_width_90"])
    assert float(unc.at["same_480", "shrinkage_weight"]) > float(unc.at["same_60", "shrinkage_weight"])

    # 4. Insufficient data -> explicit insufficient_sample
    assert roles.at["tiny_12", "primary_batting_role"] == "insufficient_sample"
    assert bat_ov.at["tiny_12", "status"] == "insufficient_sample"
    assert pd.isna(bat_ov.at["tiny_12", "rating_0_100"])
    assert bat_ov.at["tiny_12", "reliability_tier"] == "insufficient_sample"

    # 5. All-rounder batting and bowling ratings remain independent
    assert roles.at["allr_1", "discipline_profile"] == "all_rounder"
    assert bat_ov.at["allr_1", "status"] == "ok"
    assert bowl_ov.at["allr_1", "status"] == "ok"
    assert bat_ov.at["allr_1", "rating_0_100"] != bowl_ov.at["allr_1", "rating_0_100"]

    # 6. Inconsistent batting position (Flex Batter alternates #1/#2 and #5) -> lower stability & confidence than steady Opener
    assert float(roles.at["flex_1", "batting_position_stability"]) < float(roles.at["op_steady", "batting_position_stability"])
    assert float(roles.at["flex_1", "batting_role_confidence"]) < float(roles.at["op_steady", "batting_role_confidence"])

    # 7. Super Over (Opener Steady hitting 36 off 6 in super over) must NOT contaminate regulation volume or balls
    assert int(roles.at["op_steady", "balls_faced"]) == 14 * 6
    assert float(bat_ov.at["op_steady", "raw_volume"]) == 14 * 7.0

    # 8. Retired hurt & retired not out do NOT count as dismissals or bowler wickets
    bat_out = res.skill_estimates[res.skill_estimates["metric_name"] == "bat_dismissal_rate"].set_index("player_id")
    assert float(bat_out.at["fin_1", "raw_estimate"]) == 0.0
    bowl_wkt = res.skill_estimates[res.skill_estimates["metric_name"] == "bowl_wicket_rate"].set_index("player_id")
    # AllRounder One had 10 caught (m_idx % 3 == 0 for 0..27 -> 10 matches, excl m_idx==1 retired not out) in 28 matches (56 overs = 336 balls)
    expected_wkts = sum(1 for m in range(28) if m != 1 and m % 3 == 0)
    assert np.isclose(float(bowl_wkt.at["allr_1", "raw_estimate"]), expected_wkts / (28 * 12.0), atol=1e-6)


def test_cutoff_date_prevents_future_leakage(tmp_path: Path) -> None:
    dir_with_future = tmp_path / "with_future"
    dir_no_future = tmp_path / "no_future"
    dir_with_future.mkdir()
    dir_no_future.mkdir()

    db_with = _build_synthetic_warehouse(dir_with_future, include_2025_future=True)
    db_without = _build_synthetic_warehouse(dir_no_future, include_2025_future=False)

    res_with = compute_player_intelligence(competition="ipl", cutoff_date="2024-05-26", db_path=db_with)
    res_without = compute_player_intelligence(competition="ipl", cutoff_date="2024-05-26", db_path=db_without)

    pd.testing.assert_frame_equal(
        res_with.ratings.sort_values(["player_id", "rating_name"]).reset_index(drop=True),
        res_without.ratings.sort_values(["player_id", "rating_name"]).reset_index(drop=True),
    )

    hist_with = build_rating_history(competition="ipl", cutoff_date="2024-05-26", db_path=db_with)
    hist_without = build_rating_history(competition="ipl", cutoff_date="2024-05-26", db_path=db_without)
    pd.testing.assert_frame_equal(
        hist_with.sort_values(["player_id", "snapshot_type", "rating_name"]).reset_index(drop=True),
        hist_without.sort_values(["player_id", "snapshot_type", "rating_name"]).reset_index(drop=True),
    )
