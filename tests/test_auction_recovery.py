"""Tests for official IPL auction data recovery, identity linkage, provenance, and Engine B3 integration."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

from scout11.engine_b3.audit import build_auction_training_data, link_auction_players
from scout11.ingestion.auction_recovery import normalize_official_auction_data
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import build_duckdb_warehouse, write_auction_recovery_outputs


def _setup_synthetic_recovery_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    meta_dir = tmp_path / "metadata"
    (raw_dir / "cricsheet").mkdir(parents=True)
    (raw_dir / "outside_edge").mkdir(parents=True)
    (raw_dir / "iplt20" / "api" / "2024").mkdir(parents=True)
    (raw_dir / "iplt20" / "api" / "2025").mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)

    # People register including an intentional ambiguous pair and a verified alias target
    people_csv = raw_dir / "cricsheet" / "people.csv"
    people_csv.write_text(
        "\n".join(
            [
                "identifier,name,unique_name",
                "aad0c365,K Nitish Kumar Reddy,K Nitish Kumar Reddy",
                "2f49c897,Mohammed Siraj,Mohammed Siraj",
                "p_star,Star Batter,Star Batter",
                "p_unsold,Unsold Prospect,Unsold Prospect",
                "amb_1,Ambiguous Singh,Ambiguous Singh (1)",
                "amb_2,Ambiguous Singh,Ambiguous Singh (2)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Minimal Cricsheet IPL ZIP + DuckDB warehouse
    ipl_zip = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(ipl_zip, "w") as zf:
        doc = {
            "meta": {"data_version": "1.1.0"},
            "info": {
                "balls_per_over": 6,
                "dates": ["2023-04-10"],
                "gender": "male",
                "match_type": "T20",
                "outcome": {"winner": "RCB", "by": {"runs": 10}},
                "overs": 20,
                "players": {"RCB": ["Star Batter", "Mohammed Siraj"], "SRH": ["K Nitish Kumar Reddy"]},
                "registry": {
                    "people": {
                        "Star Batter": "p_star",
                        "Mohammed Siraj": "2f49c897",
                        "K Nitish Kumar Reddy": "aad0c365",
                    }
                },
                "season": "2023",
                "teams": ["RCB", "SRH"],
                "venue": "M Chinnaswamy",
            },
            "innings": [
                {
                    "team": "RCB",
                    "overs": [
                        {
                            "over": 0,
                            "deliveries": [
                                {
                                    "batter": "Star Batter",
                                    "bowler": "K Nitish Kumar Reddy",
                                    "non_striker": "Mohammed Siraj",
                                    "runs": {"batter": 4, "extras": 0, "total": 4},
                                }
                            ],
                        }
                    ],
                },
                {
                    "team": "SRH",
                    "overs": [
                        {
                            "over": 0,
                            "deliveries": [
                                {
                                    "batter": "K Nitish Kumar Reddy",
                                    "bowler": "Mohammed Siraj",
                                    "non_striker": "Star Batter",
                                    "runs": {"batter": 1, "extras": 0, "total": 1},
                                }
                            ],
                        }
                    ],
                },
            ],
        }
        zf.writestr("1001.json", json.dumps(doc))

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    t_ipl = ingest_competition_zip(ipl_zip, "ipl")
    t_ipl["matches"].write_parquet(proc_dir / "matches.parquet")
    t_ipl["deliveries"].write_parquet(proc_dir / "deliveries.parquet")
    t_ipl["appearances"].write_parquet(proc_dir / "player_match_appearances.parquet")
    t_ipl["aliases"].write_parquet(proc_dir / "player_aliases.parquet")

    # Legacy outside_edge auction parquet: intact 2023 SOLD + partial 2025 RETAINED (no 2024/2025 SOLD)
    oe_df = pd.DataFrame(
        [
            {
                "year": 2023,
                "player_id": "OE001",
                "player_name": "Star Batter",
                "team": "RCB",
                "base_price_lakh": 50.0,
                "final_price_lakh": 400.0,
                "role": "Batsman",
                "nationality": "Indian",
                "status": "SOLD",
                "acquisition_type": "auction",
                "source": "legacy_outside_edge",
            },
            {
                "year": 2025,
                "player_id": "OE001",
                "player_name": "Star Batter",
                "team": "RCB",
                "base_price_lakh": None,
                "final_price_lakh": 1200.0,
                "role": "Batsman",
                "nationality": "Indian",
                "status": "RETAINED",
                "acquisition_type": "retained",
                "source": "retained_espncricinfo",
            },
        ]
    )
    oe_df.to_parquet(raw_dir / "outside_edge" / "auction_all_years.parquet", index=False)
    pd.DataFrame([{"ipl_name": "Star Batter", "cricsheet_id": "p_star"}]).to_csv(
        raw_dir / "outside_edge" / "ipl_cricsheet_registry.csv", index=False
    )
    pd.DataFrame(
        {
            "year": [2023, 2024, 2025],
            "cpi": [197.2, 206.0, 214.0],
            "inflation_factor_2024": [1.044625, 1.0, 0.962617],
        }
    ).to_csv(raw_dir / "outside_edge" / "india_cpi.csv", index=False)
    build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)

    # 2024 Official BFF snapshots
    d24 = raw_dir / "iplt20" / "api" / "2024"
    (d24 / "details.json").write_text(json.dumps({"data": {"auctionDate": "2023-12-19", "venue": "Dubai"}}), encoding="utf-8")
    (d24 / "teams.json").write_text(
        json.dumps(
            {
                "data": {
                    "teams": [
                        {
                            "id": "t_rcb",
                            "name": "Royal Challengers Bengaluru",
                            "shortName": "RCB",
                            "purseTotal": 100.0,
                            "purseSpent": 85.0,
                            "purseRemaining": 15.0,
                            "totalPlayers": 2,
                            "playersBought": 1,
                            "capped": 2,
                            "uncapped": 0,
                            "overseas": 0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (d24 / "sold.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        {
                            "id": "iplt20_24_1",
                            "cricvizId": "cv_1",
                            "displayName": "Mohammad Siraj",
                            "age": 29,
                            "status": "Sold",
                            "squadStatus": "new",
                            "soldTeam": {"shortName": "RCB"},
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": True,
                            "rtmUsed": False,
                            "role": "Bowler",
                            "basePrice": 2.0,
                            "winningBid": 7.5,  # 7.50 Cr = 750.00 Lakh
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (d24 / "unsold.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        {
                            "id": "iplt20_24_u1",
                            "displayName": "Unsold Prospect",
                            "age": 22,
                            "status": "Unsold",
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": False,
                            "rtmUsed": False,
                            "role": "Batter",
                            "basePrice": 0.2,  # 20 Lakh
                            "winningBid": None,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (d24 / "squad_RCB.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        {
                            "id": "iplt20_24_ret1",
                            "displayName": "Star Batter",
                            "squadStatus": "retained",
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": True,
                            "role": "Batter",
                            "winningBid": 15.0,
                        },
                        {
                            "id": "iplt20_24_trd1",
                            "displayName": "Ambiguous Singh",
                            "squadStatus": "traded",
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": False,
                            "role": "All-Rounder",
                            "winningBid": 1.0,
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    # 2025 Official BFF snapshots including CMS date typo "2026-11-24"
    d25 = raw_dir / "iplt20" / "api" / "2025"
    (d25 / "details.json").write_text(json.dumps({"data": {"auctionDate": "2026-11-24", "venue": "Jeddah"}}), encoding="utf-8")
    (d25 / "teams.json").write_text(
        json.dumps(
            {
                "data": {
                    "teams": [
                        {
                            "id": "t_srh",
                            "name": "Sunrisers Hyderabad",
                            "shortName": "SRH",
                            "purseTotal": 120.0,
                            "purseSpent": 110.0,
                            "purseRemaining": 10.0,
                            "totalPlayers": 2,
                            "playersBought": 1,
                            "capped": 2,
                            "uncapped": 0,
                            "overseas": 0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (d25 / "sold.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        {
                            "id": "iplt20_25_1",
                            "displayName": "Nitish Kumar Reddy",
                            "age": 21,
                            "status": "Sold",
                            "squadStatus": "new",
                            "soldTeam": {"shortName": "SRH"},
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": True,
                            "rtmUsed": False,
                            "role": "All-Rounder",
                            "basePrice": 0.5,
                            "winningBid": 6.0,  # 6.00 Cr = 600.00 Lakh
                        },
                        {
                            "id": "iplt20_25_unk",
                            "displayName": "Totally Unknown Domestic",
                            "age": 19,
                            "status": "Sold",
                            "squadStatus": "new",
                            "soldTeam": {"shortName": "SRH"},
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": False,
                            "rtmUsed": True,
                            "role": "Bowler",
                            "basePrice": 0.3,
                            "winningBid": 0.75,  # 75.00 Lakh
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    (d25 / "unsold.json").write_text(json.dumps({"data": {"players": []}}), encoding="utf-8")
    (d25 / "squad_RCB.json").write_text(
        json.dumps(
            {
                "data": {
                    "players": [
                        {
                            "id": "iplt20_25_ret1",
                            "displayName": "Star Batter",
                            "squadStatus": "retained",
                            "isOverseas": False,
                            "nationality": "India",
                            "capped": True,
                            "role": "Batter",
                            "winningBid": 12.0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    manifest_path = meta_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "sources": {
                    "iplt20_bff_2024_sold": {
                        "url": "https://www.iplt20.com/api/bff/auction/2024/sold",
                        "sha256": "abc2024sold",
                        "retrieved_at_utc": "2026-12-01T10:00:00Z",
                    },
                    "iplt20_bff_2025_sold": {
                        "url": "https://www.iplt20.com/api/bff/auction/2025/sold",
                        "sha256": "abc2025sold",
                        "retrieved_at_utc": "2026-12-01T10:00:00Z",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return raw_dir, proc_dir, manifest_path


def test_official_auction_normalization_units_dates_and_status_separation(tmp_path: Path) -> None:
    raw_dir, proc_dir, manifest_path = _setup_synthetic_recovery_workspace(tmp_path)
    db_path = proc_dir / "scout11.duckdb"

    tables = normalize_official_auction_data(
        seasons=(2024, 2025),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        db_path=db_path,
    )
    rec = tables["auction_official_records"]
    purses = tables["auction_official_team_purses"]

    assert len(purses) == 2
    assert set(purses["purse_total_lakh"]) == {10000.0, 12000.0}

    # Check CMS typo override for 2025 auction_date while keeping playing_season=2025 distinct
    row_25 = rec[rec["auction_season"] == 2025].iloc[0]
    assert row_25["auction_date"] == "2024-11-24"
    assert int(row_25["playing_season"]) == 2025
    assert row_25["date_provenance_note"] == "corrected_from_cms_typo:2026-11-24"

    # Check 2024 auction_date is strictly Dec 2023 while playing_season is 2024
    sold_24 = rec[(rec["auction_season"] == 2024) & (rec["record_category"] == "SOLD")].iloc[0]
    assert sold_24["auction_date"] == "2023-12-19"
    assert int(sold_24["playing_season"]) == 2024
    assert sold_24["final_price_lakh"] == 750.0
    assert sold_24["base_price_lakh"] == 200.0
    assert sold_24["source_sha256"] == "abc2024sold"
    assert sold_24["confidence_tier"] == "official_primary"

    # UNSOLD record has null team and null final_price_lakh, preserving base_price_lakh
    unsold_24 = rec[(rec["auction_season"] == 2024) & (rec["record_category"] == "UNSOLD")].iloc[0]
    assert pd.isna(unsold_24["canonical_team"])
    assert pd.isna(unsold_24["final_price_lakh"])
    assert unsold_24["base_price_lakh"] == 20.0

    # RETAINED_EXPLICIT & TRADED must NOT leak into final_price_lakh
    ret_24 = rec[rec["record_category"] == "RETAINED_EXPLICIT"]
    trd_24 = rec[rec["record_category"] == "TRADED"]
    assert ret_24["final_price_lakh"].isna().all()
    assert trd_24["final_price_lakh"].isna().all()
    assert (ret_24["retention_price_lakh"] > 0).all()


def test_identity_resolution_verified_aliases_ambiguous_and_unlinked_flags(tmp_path: Path) -> None:
    raw_dir, proc_dir, manifest_path = _setup_synthetic_recovery_workspace(tmp_path)
    db_path = proc_dir / "scout11.duckdb"
    tables = normalize_official_auction_data(
        seasons=(2024, 2025),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        db_path=db_path,
    )
    rec = tables["auction_official_records"]

    siraj = rec[rec["player_name"] == "Mohammad Siraj"].iloc[0]
    assert siraj["player_id"] == "2f49c897"
    assert siraj["identity_link_tier"] == "tier0_verified_alias"
    assert not bool(siraj["ambiguous_identity_flag"])

    reddy = rec[rec["player_name"] == "Nitish Kumar Reddy"].iloc[0]
    assert reddy["player_id"] == "aad0c365"
    assert reddy["identity_link_tier"] == "tier0_verified_alias"

    ambig = rec[rec["player_name"] == "Ambiguous Singh"].iloc[0]
    assert pd.isna(ambig["player_id"])
    assert bool(ambig["ambiguous_identity_flag"])
    assert ambig["manual_review_reason"] == "multiple_exact_name_matches"

    unk = rec[rec["player_name"] == "Totally Unknown Domestic"].iloc[0]
    assert pd.isna(unk["player_id"])
    assert not bool(unk["ambiguous_identity_flag"])
    assert unk["manual_review_reason"] == "not_in_cricsheet_register"

    # Also test link_auction_players directly preserves existing alias map invariants
    df_probe = pd.DataFrame([{"player_name": "Mohammad Siraj", "canonical_team": "RCB", "auction_year": 2024}])
    linked = link_auction_players(df_probe, raw_dir=raw_dir, db_path=db_path)
    assert linked.iloc[0]["player_id"] == "2f49c897"


def test_build_auction_training_data_integrates_recovered_without_mutating_legacy(tmp_path: Path) -> None:
    raw_dir, proc_dir, manifest_path = _setup_synthetic_recovery_workspace(tmp_path)
    db_path = proc_dir / "scout11.duckdb"
    oe_before = pd.read_parquet(raw_dir / "outside_edge" / "auction_all_years.parquet")

    rec_tables = normalize_official_auction_data(
        seasons=(2024, 2025),
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        db_path=db_path,
    )
    write_auction_recovery_outputs(rec_tables, processed_dir=proc_dir, db_path=db_path)

    # Confirm DuckDB warehouse stores both recovered tables
    con = duckdb.connect(str(db_path), read_only=True)
    tbls = set(con.execute("SHOW TABLES").df()["name"].tolist())
    con.close()
    assert {"auction_official_records", "auction_official_team_purses"}.issubset(tbls)

    auc_df = build_auction_training_data(raw_dir=raw_dir, db_path=db_path)

    # Raw legacy file must never be altered
    oe_after = pd.read_parquet(raw_dir / "outside_edge" / "auction_all_years.parquet")
    pd.testing.assert_frame_equal(oe_before, oe_after)

    # 2023 legacy SOLD preserved, plus 2024 & 2025 official SOLD present, zero 2025 legacy retained duplication
    sold_valid = auc_df[auc_df["is_valid_sold_price"]]
    assert set(sold_valid["auction_year"].astype(int)) == {2023, 2024, 2025}
    assert len(sold_valid[sold_valid["auction_year"] == 2024]) == 1
    assert sold_valid[sold_valid["auction_year"] == 2024].iloc[0]["nominal_price_lakh"] == 750.0
    assert len(sold_valid[sold_valid["auction_year"] == 2025]) == 2

    # Non-SOLD categories never enter is_valid_sold_price
    non_sold = auc_df[auc_df["record_category"] != "SOLD"]
    assert not non_sold["is_valid_sold_price"].any()
    assert len(auc_df[auc_df["auction_year"] == 2025]) == 3  # 2 SOLD + 1 RETAINED_EXPLICIT (legacy 2025 superseded)


def test_real_warehouse_ipl_2027_and_smat_2026_27_updates() -> None:
    """Verify updated IPL 2027 pre-auction state and SMAT 2026-27 ingestion when live warehouse is present."""
    import pytest
    from scout11.config import PROCESSED_DIR

    db_path = PROCESSED_DIR / "scout11.duckdb"
    if not db_path.exists():
        pytest.skip("Real scout11.duckdb warehouse not present in workspace")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        purses_2027 = con.execute(
            """
            SELECT canonical_team, remaining_purse_lakh, unreconciled_purse_delta_lakh,
                   pre_auction_retained_and_traded_count, players_bought_in_auction
            FROM franchise_purse_accounting
            WHERE auction_year = 2027
            """
        ).fetchdf()
        assert len(purses_2027) == 10
        assert (purses_2027["unreconciled_purse_delta_lakh"].abs() == 0.0).all()
        assert float(purses_2027["remaining_purse_lakh"].sum()) == 29560.0
        assert int(purses_2027["pre_auction_retained_and_traded_count"].sum()) == 184
        assert int(purses_2027["players_bought_in_auction"].sum()) == 0

        snaps_2027 = con.execute(
            """
            SELECT snapshot_type, completeness_status, squad_size, eligible_for_engine_c_pre_auction
            FROM franchise_season_snapshots
            WHERE playing_season = 2027
            """
        ).fetchdf()
        assert len(snaps_2027) == 10
        assert (snaps_2027["snapshot_type"] == "pre_auction").all()
        assert (snaps_2027["completeness_status"] == "upcoming_pre_auction_official_bff").all()
        assert not snaps_2027["eligible_for_engine_c_pre_auction"].any()

        tx_2027 = con.execute(
            """
            SELECT transaction_type, COUNT(*) AS cnt
            FROM franchise_player_transactions
            WHERE playing_season = 2027
            GROUP BY transaction_type
            """
        ).fetchdf()
        tx_counts = dict(zip(tx_2027["transaction_type"], tx_2027["cnt"]))
        assert tx_counts.get("RETAINED", 0) == 170
        assert tx_counts.get("TRADED_IN", 0) == 14
        assert tx_counts.get("RELEASED", 0) > 0
        assert tx_counts.get("TRADED_OUT", 0) > 0

        smat = con.execute(
            """
            SELECT COUNT(*) AS n_matches,
                   COUNT(DISTINCT match_id) AS n_distinct,
                   MAX(match_date) AS max_date
            FROM matches
            WHERE competition = 'sma' AND match_date >= '2026-11-14'
            """
        ).fetchdf()
        assert int(smat.iloc[0]["n_matches"]) == int(smat.iloc[0]["n_distinct"])
        assert int(smat.iloc[0]["n_matches"]) >= 104
        assert str(smat.iloc[0]["max_date"]) >= "2026-11-24"
    finally:
        con.close()
