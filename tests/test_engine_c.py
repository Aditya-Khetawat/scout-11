"""Tests for Engine C: Franchise Squad Reconstruction, Intelligence, Marginal Valuation, Validation, and Persistence."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.engine_c import (
    compute_franchise_intelligence,
    compute_franchise_marginal_valuations_and_rankings,
    reconstruct_franchise_squads,
    run_engine_c,
)
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import (
    ENGINE_C_PARQUET_TABLES,
    build_duckdb_warehouse,
    write_engine_c_outputs,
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


def _build_engine_c_test_fixture(
    tmp_path: Path,
    mutate_target_season_runs: bool = False,
    mutate_target_auction_price: bool = False,
) -> tuple[Path, Path]:
    """Create a minimal deterministic warehouse + BFF JSON + B2/B3 tables for Engine C tests."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    (raw_dir / "outside_edge").mkdir(parents=True)
    (raw_dir / "iplt20" / "api" / "2021").mkdir(parents=True)
    (raw_dir / "iplt20" / "api" / "2022").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # People registry p_01..p_20 + mid-season replacement p_99
    people_csv = raw_dir / "cricsheet" / "people.csv"
    lines = ["identifier,name,unique_name"]
    for i in range(1, 21):
        lines.append(f"p_{i:02d},Player {i},Player {i}")
    lines.append("p_99,Player 99,Player 99")
    people_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Minimal Cricsheet IPL matches across 2020, 2021, 2022
    ipl_zip = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(ipl_zip, "w") as zf:
        for yr, dt_pre in [(2020, "2020-09"), (2021, "2021-04"), (2022, "2022-04")]:
            for g in range(4):
                csk_b1 = "Player 99" if (yr == 2022 and g == 3) else "Player 1"
                r_list = [6, 6, 4, 6, 4, 6] if (yr == 2022 and mutate_target_season_runs) else [1, 1, 2, 1, 1, 0]
                doc = {
                    "meta": {"data_version": "1.1.0"},
                    "info": {
                        "balls_per_over": 6,
                        "dates": [f"{dt_pre}-{10 + g:02d}"],
                        "gender": "male",
                        "match_type": "T20",
                        "outcome": {"winner": "CSK" if g % 2 == 0 else "MI", "by": {"runs": 10}},
                        "overs": 20,
                        "players": {
                            "Chennai Super Kings": [csk_b1, "Player 2", "Player 3", "Player 4", "Player 5"],
                            "Mumbai Indians": ["Player 6", "Player 7", "Player 8", "Player 9", "Player 10"],
                        },
                        "registry": {
                            "people": {
                                **{f"Player {i}": f"p_{i:02d}" for i in range(1, 12)},
                                **({"Player 99": "p_99"} if yr == 2022 else {}),
                            }
                        },
                        "season": str(yr),
                        "teams": ["Chennai Super Kings", "Mumbai Indians"],
                        "venue": "Wankhede Stadium",
                    },
                    "innings": [
                        {
                            "team": "Chennai Super Kings",
                            "overs": [_over(0, csk_b1, "Player 2", "Player 9", r_list)],
                        },
                        {
                            "team": "Mumbai Indians",
                            "overs": [_over(0, "Player 6", "Player 7", "Player 4", [1, 0, 1, 2, 0, 1])],
                        },
                    ],
                }
                zf.writestr(f"{yr}_{g}.json", json.dumps(doc))

    import polars as pl

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    t_ipl = ingest_competition_zip(ipl_zip, "ipl")
    t_ipl["matches"].write_parquet(proc_dir / "matches.parquet")
    t_ipl["deliveries"].write_parquet(proc_dir / "deliveries.parquet")
    t_ipl["appearances"].write_parquet(proc_dir / "player_match_appearances.parquet")
    t_ipl["aliases"].unique(subset=["player_id", "alias_name", "competition"]).write_parquet(proc_dir / "player_aliases.parquet")

    # Secondary & CPI files expected by build_duckdb_warehouse & B3 helpers
    pd.DataFrame(
        {
            "year": [2019, 2020, 2021, 2022],
            "cpi": [155.0, 165.0, 175.3, 187.0],
            "inflation_factor_2024": [1.329, 1.248, 1.175128, 1.101604],
        }
    ).to_csv(raw_dir / "outside_edge" / "india_cpi.csv", index=False)

    pd.DataFrame(
        [{"ipl_name": f"Player {i}", "cricsheet_id": f"p_{i:02d}"} for i in range(1, 21)]
        + [{"ipl_name": "Player 99", "cricsheet_id": "p_99"}]
    ).to_csv(raw_dir / "outside_edge" / "ipl_cricsheet_registry.csv", index=False)

    buy_price_2022 = 950.0 if mutate_target_auction_price else 200.0
    pd.DataFrame(
        [
            {"year": 2020, "player_id": "OE003", "player_name": "Player 3", "team": "CSK", "role": "Batter", "nationality": "Indian", "base_price_lakh": 50.0, "final_price_lakh": 100.0, "status": "SOLD", "acquisition_type": "auction", "source": "auction_2020"},
            {"year": 2021, "player_id": "OE003", "player_name": "Player 3", "team": "CSK", "role": "Batter", "nationality": "Indian", "base_price_lakh": 50.0, "final_price_lakh": 100.0, "status": "SOLD", "acquisition_type": "auction", "source": "auction_2021"},
            {"year": 2022, "player_id": "OE011", "player_name": "Player 11", "team": "CSK", "role": "Wicket-Keeper", "nationality": "Overseas", "base_price_lakh": 100.0, "final_price_lakh": buy_price_2022, "status": "SOLD", "acquisition_type": "auction", "source": "auction_2022"},
        ]
    ).to_parquet(raw_dir / "outside_edge" / "auction_all_years.parquet", index=False)

    (raw_dir / "outside_edge" / "retained_players.csv").write_text(
        "year,team,player\n2020,CSK,Player 1\n2020,MI,Player 6\n", encoding="utf-8"
    )
    (raw_dir / "outside_edge" / "non_auction_acquisitions.csv").write_text(
        "year,team,player,acquisition_type,price_lakh,notes\n", encoding="utf-8"
    )

    db_path = build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)

    # Official BFF JSONs for 2021 & 2022 (2020 intentionally absent -> partial_secondary_only)
    def _bff_player(pid_i: int, squad_status: str, team_short: str, role: str, ovs: bool, bid_cr: float, age26: int, trade: bool = False) -> dict:
        return {
            "id": str(1000 + pid_i),
            "cricvizId": None,
            "displayName": f"Player {pid_i}",
            "role": role,
            "isOverseas": ovs,
            "nationality": "Overseas" if ovs else "India",
            "capped": True,
            "age": age26,
            "squadStatus": squad_status,
            "status": "SOLD" if squad_status == "bought" else "RETAINED",
            "basePrice": 0.5,
            "winningBid": bid_cr,
            "rtmUsed": False,
            "isTraded": trade,
            "soldTeam": {"shortName": team_short},
        }

    # 2021: CSK retains Player 1 & Player 2, buys Player 3; MI retains Player 6 & buys Player 7
    (raw_dir / "iplt20" / "api" / "2021" / "details.json").write_text(json.dumps({"data": {"auctionDate": "2021-02-18"}}))
    (raw_dir / "iplt20" / "api" / "2021" / "teams.json").write_text(
        json.dumps(
            {
                "data": {
                    "teams": [
                        {"id": "1", "shortName": "CSK", "name": "Chennai Super Kings", "purseTotal": 85.0, "purseSpent": 75.0, "purseRemaining": 10.0, "totalPlayers": 3, "playersBought": 1, "capped": 3, "uncapped": 0, "overseas": 0},
                        {"id": "2", "shortName": "MI", "name": "Mumbai Indians", "purseTotal": 85.0, "purseSpent": 78.0, "purseRemaining": 7.0, "totalPlayers": 2, "playersBought": 1, "capped": 2, "uncapped": 0, "overseas": 0},
                    ]
                }
            }
        )
    )
    (raw_dir / "iplt20" / "api" / "2021" / "sold.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        _bff_player(3, "bought", "CSK", "Batter", False, 1.0, 29),
                        _bff_player(7, "bought", "MI", "Bowler", False, 1.2, 28),
                    ]
                }
            }
        )
    )
    (raw_dir / "iplt20" / "api" / "2021" / "unsold.json").write_text(json.dumps({"data": {"players": []}}))
    (raw_dir / "iplt20" / "api" / "2021" / "squad_CSK.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        _bff_player(1, "retained", "CSK", "Batter", False, 8.0, 31),
                        _bff_player(2, "retained", "CSK", "Wicket-Keeper", False, 6.0, 33),
                        _bff_player(3, "new", "CSK", "Batter", False, 1.0, 29),
                    ]
                }
            }
        )
    )
    (raw_dir / "iplt20" / "api" / "2021" / "squad_MI.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        _bff_player(6, "retained", "MI", "Batter", False, 9.0, 32),
                        _bff_player(7, "new", "MI", "Bowler", False, 1.2, 28),
                    ]
                }
            }
        )
    )

    # 2022: CSK releases Player 2 & trades in Player 4, retains Player 1 & Player 3, buys Player 11 (Overseas WK);
    # MI retains Player 6, 7, 8, 9, 10 (including 4 Overseas players so 4-in-XI hurdle binds)
    (raw_dir / "iplt20" / "api" / "2022" / "details.json").write_text(json.dumps({"data": {"auctionDate": "2022-02-12"}}))
    (raw_dir / "iplt20" / "api" / "2022" / "teams.json").write_text(
        json.dumps(
            {
                "data": {
                    "teams": [
                        {"id": "1", "shortName": "CSK", "name": "Chennai Super Kings", "purseTotal": 90.0, "purseSpent": 42.0, "purseRemaining": 48.0, "totalPlayers": 4, "playersBought": 1, "capped": 4, "uncapped": 0, "overseas": 1},
                        {"id": "2", "shortName": "MI", "name": "Mumbai Indians", "purseTotal": 90.0, "purseSpent": 50.0, "purseRemaining": 40.0, "totalPlayers": 5, "playersBought": 0, "capped": 5, "uncapped": 0, "overseas": 4},
                    ]
                }
            }
        )
    )
    (raw_dir / "iplt20" / "api" / "2022" / "sold.json").write_text(
        json.dumps({"data": {"players": [_bff_player(11, "bought", "CSK", "Wicket-Keeper", True, buy_price_2022 / 100.0, 30)]}})
    )
    (raw_dir / "iplt20" / "api" / "2022" / "unsold.json").write_text(json.dumps({"data": {"players": []}}))
    (raw_dir / "iplt20" / "api" / "2022" / "squad_CSK.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        _bff_player(1, "retained", "CSK", "Batter", False, 8.0, 31),
                        _bff_player(3, "retained", "CSK", "Batter", False, 4.0, 29),
                        _bff_player(4, "traded", "CSK", "Bowler", False, 4.0, 27, trade=True),
                        _bff_player(11, "new", "CSK", "Wicket-Keeper", True, buy_price_2022 / 100.0, 30),
                    ]
                }
            }
        )
    )
    (raw_dir / "iplt20" / "api" / "2022" / "squad_MI.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        _bff_player(6, "retained", "MI", "Wicket-Keeper", False, 12.0, 32),
                        _bff_player(7, "retained", "MI", "Bowler", True, 8.0, 28),
                        _bff_player(8, "retained", "MI", "Batter", True, 8.0, 30),
                        _bff_player(9, "retained", "MI", "Bowler", True, 8.0, 29),
                        _bff_player(10, "retained", "MI", "All-Rounder", True, 8.0, 28),
                    ]
                }
            }
        )
    )

    # Populate lightweight mock B2/B3 warehouse tables needed by Engine C intelligence & valuation
    con = duckdb.connect(str(db_path))
    p_rows = []
    f_rows = []
    proj_rows = []
    val_rows = []
    mon_rows = []
    auc_rows = []
    pred_rows = []
    actual_11 = 42.0 if mutate_target_season_runs else 12.0
    for yr in (2021, 2022):
        for i in range(1, 13):
            pid = f"p_{i:02d}"
            cond_rar = 26.0 if i in (6, 7, 8, 9, 10, 11) else (12.0 if i in (1, 3, 4) else 5.0)
            p_app = 0.85 if i in (1, 6, 7, 8, 9, 10, 11) else 0.65
            role_bat = "opener" if i in (1, 6, 11) else ("finisher" if i == 10 else "lower_order")
            disc = "bowler" if i in (4, 7, 9) else ("all_rounder" if i == 10 else "batter")
            f_rows.append(
                {
                    "player_id": pid,
                    "target_season": str(yr),
                    "cutoff_date": f"{yr}-02-01",
                    "eligibility_cohort": "active_ipl_pool",
                    "ipl_xi_matches": 25.0,
                    "sma_xi_24m": 5.0,
                    "t20i_xi_24m": 10.0,
                    "pre_cutoff_discipline": disc,
                    "pre_cutoff_bat_role": role_bat,
                    "pre_cutoff_bowl_role": "death_specialist" if i in (4, 9) else "middle_overs_specialist",
                    "ipl_primary_batting_role": role_bat,
                    "ipl_primary_bowling_role": "death_specialist" if i in (4, 9) else "middle_overs_specialist",
                    "ipl_pp_bowl_share": 0.25 if i in (4, 7, 9, 10) else np.nan,
                    "ipl_mid_bowl_share": 0.35 if i in (4, 7, 9, 10) else np.nan,
                    "ipl_death_bowl_share": 0.40 if i in (4, 7, 9, 10) else np.nan,
                    "sma_primary_batting_role": role_bat,
                    "sma_primary_bowling_role": "death_specialist",
                    "sma_pp_bowl_share": np.nan,
                    "sma_mid_bowl_share": np.nan,
                    "sma_death_bowl_share": np.nan,
                    "t20i_primary_batting_role": role_bat,
                    "t20i_primary_bowling_role": "death_specialist",
                    "t20i_pp_bowl_share": np.nan,
                    "t20i_mid_bowl_share": np.nan,
                    "t20i_death_bowl_share": np.nan,
                }
            )
            proj_rows.append(
                {
                    "player_id": pid,
                    "target_season": str(yr),
                    "prob_appear_mean": p_app,
                    "cond_xi_mean": 11.0,
                }
            )
            val_rows.append(
                {
                    "player_id": pid,
                    "player_name": f"Player {i}",
                    "target_season": str(yr),
                    "prob_appear_mean": 1.0,  # Mirrors real B3 table: Engine C must ignore 1.0 and use B2 proj!
                    "cond_xi_matches_mean": 11.0,
                    "cond_xi_matches_sd": 2.5,
                    "cond_balls_faced_mean": 200.0 if disc != "bowler" else 20.0,
                    "cond_overs_bowled_mean": 36.0 if disc in ("bowler", "all_rounder") else 0.0,
                    "cond_bat_rar_mean": cond_rar if disc != "bowler" else 0.0,
                    "cond_bowl_rar_mean": cond_rar if disc == "bowler" else 0.0,
                    "cond_total_rar_mean": cond_rar,
                    "cond_total_rar_sd": 8.0,
                    "uncond_bat_rar_mean": cond_rar if disc != "bowler" else 0.0,
                    "uncond_bowl_rar_mean": cond_rar if disc == "bowler" else 0.0,
                    "uncond_total_rar_mean": cond_rar,
                    "uncond_total_rar_sd": 8.0,
                    "uncond_war_mean": cond_rar / 83.0,
                    "uncond_war_sd": 8.0 / 83.0,
                    "runs_per_win": 83.0,
                    "implied_2024_lakh_per_war": 1200.0,
                    "intrinsic_value_2024_lakh_mean": cond_rar / 83.0 * 1200.0,
                    "actual_xi_matches": 10.0,
                    "actual_total_rar": actual_11 if (yr == 2022 and i == 11) else 10.0,
                    "contribution_reliability": "high",
                }
            )
            mon_rows.append(
                {
                    "player_id": pid,
                    "target_season": str(yr),
                    "lpw_2024_model_a": 1200.0,
                    "lpw_2024_model_d": 2400.0,
                    "lpw_2024_model_e": 2200.0,
                }
            )
            pred_rows.append(
                {
                    "player_id": pid,
                    "target_season": str(yr),
                    "model_name": "model_price_gbr",
                    "predicted_price_2024_lakh": 150.0,
                    "pred_price_ci_lower_80": 80.0,
                    "pred_price_ci_upper_80": 260.0,
                }
            )

    auc_rows = [
        {"player_id": "p_02", "auction_year": 2021, "auction_role": "Wicket-Keeper", "nationality": "Indian", "record_category": "RETAINED_EXPLICIT", "final_price_lakh": 600.0},
        {"player_id": "p_06", "auction_year": 2021, "auction_role": "Wicket-Keeper", "nationality": "Indian", "record_category": "RETAINED_EXPLICIT", "final_price_lakh": 900.0},
        {"player_id": "p_11", "auction_year": 2022, "auction_role": "Wicket-Keeper", "nationality": "Overseas", "record_category": "SOLD", "final_price_lakh": buy_price_2022},
        {"player_id": "p_07", "auction_year": 2021, "auction_role": "Bowler", "nationality": "Overseas", "record_category": "SOLD", "final_price_lakh": 120.0},
        {"player_id": "p_08", "auction_year": 2022, "auction_role": "Batter", "nationality": "Overseas", "record_category": "RETAINED_EXPLICIT", "final_price_lakh": 800.0},
        {"player_id": "p_09", "auction_year": 2022, "auction_role": "Bowler", "nationality": "Overseas", "record_category": "RETAINED_EXPLICIT", "final_price_lakh": 800.0},
        {"player_id": "p_10", "auction_year": 2022, "auction_role": "All-Rounder", "nationality": "Overseas", "record_category": "RETAINED_EXPLICIT", "final_price_lakh": 800.0},
    ]

    purse_rows = [
        {"auction_year": 2021, "canonical_team": "CSK", "opening_auction_purse_lakh": 1000.0, "opening_auction_purse_2024_lakh": 1117.0, "remaining_squad_slots_pre_auction": 23, "remaining_overseas_slots_pre_auction": 8, "unreconciled_purse_delta_lakh": 0.0, "reconciliation_status": "reconciled"},
        {"auction_year": 2021, "canonical_team": "MI", "opening_auction_purse_lakh": 800.0, "opening_auction_purse_2024_lakh": 894.0, "remaining_squad_slots_pre_auction": 24, "remaining_overseas_slots_pre_auction": 8, "unreconciled_purse_delta_lakh": 0.0, "reconciliation_status": "reconciled"},
        {"auction_year": 2022, "canonical_team": "CSK", "opening_auction_purse_lakh": 4800.0, "opening_auction_purse_2024_lakh": 5044.0, "remaining_squad_slots_pre_auction": 22, "remaining_overseas_slots_pre_auction": 8, "unreconciled_purse_delta_lakh": 0.0, "reconciliation_status": "reconciled"},
        {"auction_year": 2022, "canonical_team": "MI", "opening_auction_purse_lakh": 4000.0, "opening_auction_purse_2024_lakh": 4203.0, "remaining_squad_slots_pre_auction": 20, "remaining_overseas_slots_pre_auction": 4, "unreconciled_purse_delta_lakh": 0.0, "reconciliation_status": "reconciled"},
    ]

    repl_rows = [
        {"target_season": "2021", "discipline": "batter", "role_group": "top", "metric_name": "rar", "replacement_value": 0.0, "replacement_method": "fringe_weighted_mean"},
        {"target_season": "2022", "discipline": "batter", "role_group": "top", "metric_name": "rar", "replacement_value": 0.0, "replacement_method": "fringe_weighted_mean"},
    ]

    for tbl, rows in [
        ("player_season_forecast_features", f_rows),
        ("player_season_projections", proj_rows),
        ("player_intrinsic_valuations", val_rows),
        ("monetary_regime_valuations", mon_rows),
        ("auction_price_training_data", auc_rows),
        ("auction_price_predictions", pred_rows),
        ("franchise_purse_accounting", purse_rows),
        ("replacement_level_estimates", repl_rows),
    ]:
        df_tmp = pd.DataFrame(rows)
        con.register("_tmp_reg", df_tmp)
        con.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT * FROM _tmp_reg")
        con.unregister("_tmp_reg")
    con.close()

    return raw_dir, db_path


def test_squad_snapshot_isolation_and_completeness_gating(tmp_path: Path) -> None:
    """Verify strict pre/post/final snapshot separation, transaction logs, and 2020 incomplete flagging."""
    raw_dir, db_path = _build_engine_c_test_fixture(tmp_path)
    p1 = reconstruct_franchise_squads(seasons=[2020, 2021, 2022], raw_dir=raw_dir, db_path=db_path)

    comp = p1["franchise_data_completeness"]
    c20 = comp[comp["playing_season"] == 2020]
    assert (c20["completeness_status"] == "partial_secondary_only").all()
    assert (~c20["eligible_for_pre_auction_intelligence"]).all()

    c22 = comp[(comp["playing_season"] == 2022) & (comp["franchise_id"].isin(["CSK", "MI"]))]
    assert (c22["completeness_status"] == "complete_official_bff").all()
    assert c22["eligible_for_pre_auction_intelligence"].all()
    assert c22["exact_official_squad_parity"].all()

    sq = p1["franchise_squad_members"]
    tx = p1["franchise_player_transactions"]

    # Auction buy Player 11 must appear in 2022 post_auction & final_season ONLY, NEVER in 2022 pre_auction
    csk_22_pre = set(sq[(sq["playing_season"] == 2022) & (sq["franchise_id"] == "CSK") & (sq["snapshot_type"] == "pre_auction")]["player_id"])
    csk_22_post = set(sq[(sq["playing_season"] == 2022) & (sq["franchise_id"] == "CSK") & (sq["snapshot_type"] == "post_auction")]["player_id"])
    csk_22_fin = set(sq[(sq["playing_season"] == 2022) & (sq["franchise_id"] == "CSK") & (sq["snapshot_type"] == "final_season")]["player_id"])

    assert "p_11" not in csk_22_pre
    assert "p_11" in csk_22_post
    assert "p_11" in csk_22_fin

    # Released Player 2 must NOT be in 2022 CSK pre_auction and MUST appear as RELEASED in transactions
    assert "p_02" not in csk_22_pre
    assert ((tx["playing_season"] == 2022) & (tx["franchise_id"] == "CSK") & (tx["player_id"] == "p_02") & (tx["transaction_type"] == "RELEASED")).any()

    # Mid-season Cricsheet player p_99 must appear ONLY in final_season
    assert "p_99" not in csk_22_pre
    assert "p_99" not in csk_22_post
    assert "p_99" in csk_22_fin

    # Provenance check: backcast age for CSK Player 1 (age 31 in 2026) -> 27 in 2022
    p1_row = sq[(sq["playing_season"] == 2022) & (sq["franchise_id"] == "CSK") & (sq["snapshot_type"] == "pre_auction") & (sq["player_id"] == "p_01")].iloc[0]
    assert float(p1_row["approx_age_at_season"]) == 27.0
    assert "backcast" in str(p1_row["age_provenance"])


def test_overseas_cap_blocking_and_cross_franchise_spread(tmp_path: Path) -> None:
    """Verify 0 overseas slots blocks candidate, 4-in-XI hurdle creates crowding drag, and needy team outvalues stacked team."""
    raw_dir, db_path = _build_engine_c_test_fixture(tmp_path)
    p1 = reconstruct_franchise_squads(seasons=[2022], raw_dir=raw_dir, db_path=db_path)
    p23 = compute_franchise_intelligence(p1["franchise_squad_members"], p1["franchise_data_completeness"], db_path=db_path)

    # Non-fabricated bowling style check
    assert (p23["player_pre_cutoff_profiles"]["bowling_style"] == "unavailable_in_source").all()
    assert (p23["franchise_squad_strength"]["pace_spin_split_status"] == "unavailable_in_source").all()

    # Force MI pre_auction overseas_slots_remaining = 0 in a separate copy to test hard squad cap block cleanly
    st_blocked = p23["franchise_squad_strength"].copy()
    st_blocked.loc[st_blocked["franchise_id"] == "MI", "overseas_slots_remaining"] = 0

    p45_blk = compute_franchise_marginal_valuations_and_rankings(
        profiles_df=p23["player_pre_cutoff_profiles"],
        squad_members_df=p1["franchise_squad_members"],
        completeness_df=p1["franchise_data_completeness"],
        strength_df=st_blocked,
        gaps_df=p23["franchise_squad_gaps"],
        repl_df=p23["franchise_replacement_levels"],
        db_path=db_path,
        n_draws=200,
        seed=42,
    )
    mv_blk = p45_blk["franchise_player_marginal_value"]
    mi_p11_blk = mv_blk[(mv_blk["franchise_id"] == "MI") & (mv_blk["player_id"] == "p_11")].iloc[0]
    assert not bool(mi_p11_blk["feasible_for_franchise"])
    assert float(mi_p11_blk["marginal_rar_mean"]) == 0.0
    assert "BLOCKED" in str(mi_p11_blk["overseas_implication"])

    # With overseas squad room still open on MI (4 overseas retained -> 4-in-XI hurdle!), WK-empty CSK must value Player 11 much higher than WK+4-OVS-stacked MI
    p45 = compute_franchise_marginal_valuations_and_rankings(
        profiles_df=p23["player_pre_cutoff_profiles"],
        squad_members_df=p1["franchise_squad_members"],
        completeness_df=p1["franchise_data_completeness"],
        strength_df=p23["franchise_squad_strength"],
        gaps_df=p23["franchise_squad_gaps"],
        repl_df=p23["franchise_replacement_levels"],
        db_path=db_path,
        n_draws=250,
        seed=42,
    )
    mv = p45["franchise_player_marginal_value"]
    csk_p11 = mv[(mv["franchise_id"] == "CSK") & (mv["player_id"] == "p_11")].iloc[0]
    mi_p11 = mv[(mv["franchise_id"] == "MI") & (mv["player_id"] == "p_11")].iloc[0]
    assert float(csk_p11["marginal_rar_mean"]) > float(mi_p11["marginal_rar_mean"]) + 5.0
    assert float(csk_p11["franchise_value_2024_lakh_model_d"]) > float(mi_p11["franchise_value_2024_lakh_model_d"])
    assert float(mi_p11["overseas_crowding_drag_rar"]) > 0.0

    # Check explainable rankings string
    rk = p45["franchise_player_rankings"]
    assert not rk.empty
    assert "incumbents [" in str(rk.iloc[0]["ranking_explanation"])


def test_zero_future_leakage_and_non_circularity_and_persistence(tmp_path: Path) -> None:
    """Mutating target-season match outcome or target price must never leak into pre-auction marginal valuations; test DuckDB export."""
    base_dir = tmp_path / "base"
    leak_dir = tmp_path / "leak"
    price_dir = tmp_path / "price"

    raw_b, db_b = _build_engine_c_test_fixture(base_dir)
    raw_l, db_l = _build_engine_c_test_fixture(leak_dir, mutate_target_season_runs=True)
    raw_p, db_p = _build_engine_c_test_fixture(price_dir, mutate_target_auction_price=True)

    res_b = run_engine_c(seasons=[2021, 2022], raw_dir=raw_b, db_path=db_b, n_draws=150, seed=42)
    res_l = run_engine_c(seasons=[2021, 2022], raw_dir=raw_l, db_path=db_l, n_draws=150, seed=42)
    res_p = run_engine_c(seasons=[2021, 2022], raw_dir=raw_p, db_path=db_p, n_draws=150, seed=42)

    mv_b = res_b["franchise_player_marginal_value"].sort_values(["playing_season", "franchise_id", "player_id"]).reset_index(drop=True)
    mv_l = res_l["franchise_player_marginal_value"].sort_values(["playing_season", "franchise_id", "player_id"]).reset_index(drop=True)
    mv_p = res_p["franchise_player_marginal_value"].sort_values(["playing_season", "franchise_id", "player_id"]).reset_index(drop=True)

    # Target-season match mutation changes actual_total_rar ONLY, never pre-auction marginal RAR or monetary valuation
    assert not np.allclose(mv_b["actual_total_rar"], mv_l["actual_total_rar"])
    assert np.allclose(mv_b["marginal_rar_mean"], mv_l["marginal_rar_mean"])
    assert np.allclose(mv_b["franchise_value_2024_lakh_model_d"], mv_l["franchise_value_2024_lakh_model_d"])

    # Mutating target auction price leaves marginal RAR and Model D valuation identical (zero circularity!)
    assert np.allclose(mv_b["marginal_rar_mean"], mv_p["marginal_rar_mean"])
    assert np.allclose(mv_b["franchise_value_2024_lakh_model_d"], mv_p["franchise_value_2024_lakh_model_d"])

    # Persistence: write all 12 Engine C tables into Parquet & DuckDB
    out_proc = base_dir / "processed"
    saved = write_engine_c_outputs(res_b, processed_dir=out_proc, db_path=db_b)
    assert set(saved.keys()) == set(ENGINE_C_PARQUET_TABLES)
    con = duckdb.connect(str(db_b), read_only=True)
    try:
        tbls = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        for t_name in ENGINE_C_PARQUET_TABLES:
            assert t_name in tbls
            assert con.execute(f"SELECT COUNT(*) FROM {t_name}").fetchone()[0] > 0
    finally:
        con.close()
