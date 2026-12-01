"""Tests for Engine B3: valuation economics, replacement benchmarks, auction status, separation, and persistence."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from scout11.engine_b2 import build_forecast_features
from scout11.engine_b3 import (
    build_auction_training_data,
    build_ex_ante_contributions,
    build_intrinsic_valuations,
    compute_empirical_runs_per_win,
    run_auction_price_backtest,
    run_valuation_sensitivity,
)
from scout11.engine_b3.backtest import build_mispricing_and_backtest
from scout11.ingestion.cricsheet import build_players_table, ingest_competition_zip
from scout11.warehouse.duckdb_store import (
    build_duckdb_warehouse,
    write_engine_b2_outputs,
    write_engine_b3_outputs,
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


def _build_b3_test_warehouse(tmp_path: Path, future_star_boom: bool = False) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    (raw_dir / "cricsheet").mkdir(parents=True)
    (raw_dir / "outside_edge").mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    people_csv = raw_dir / "cricsheet" / "people.csv"
    lines = ["identifier,name,unique_name"]
    for i in range(1, 29):
        lines.append(f"p_{i:02d},Player {i},Player {i}")
    people_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # IPL seasons 2019..2024: 15 active players across seasons so expanding-window training has >=25 obs by 2023
    ipl_zip = raw_dir / "cricsheet" / "ipl_json.zip"
    with zipfile.ZipFile(ipl_zip, "w") as zf:
        for yr, m_date_base in [(2019, "2019-04"), (2020, "2020-04"), (2021, "2021-04"), (2022, "2022-04"), (2023, "2023-04"), (2024, "2024-04")]:
            for g in range(10):
                b1 = "Player 1" if g % 2 == 0 else "Player 3"
                b2 = "Player 2" if g % 2 == 0 else "Player 4"
                b3 = "Player 5"
                w1 = "Player 6" if g % 2 == 0 else "Player 7"
                w2 = "Player 8"
                # Star batter Player 1 scores fast except optionally mutating 2024 outcome
                r_star = [4, 4, 6, 4, 2, 4] if (yr == 2024 and future_star_boom and b1 == "Player 1") else ([2, 2, 1, 2, 4, 1] if b1 == "Player 1" else [1, 1, 0, 1, 0, 1])
                r_weak = [0, 0, 1, 0, 0, 1]  # Negative RAR replacement/weak player
                doc = {
                    "meta": {"data_version": "1.1.0"},
                    "info": {
                        "balls_per_over": 6,
                        "dates": [f"{m_date_base}-{10 + g:02d}"],
                        "gender": "male",
                        "match_type": "T20",
                        "outcome": {"winner": "RCB" if g % 2 == 0 else "CSK", "by": {"runs": 12}},
                        "overs": 20,
                        "players": {
                            "RCB": [b1, b2, "Player 9", "Player 10", w2],
                            "CSK": [b3, "Player 11", "Player 12", w1, "Player 13"],
                        },
                        "registry": {"people": {f"Player {i}": f"p_{i:02d}" for i in range(1, 16)}},
                        "season": str(yr),
                        "teams": ["RCB", "CSK"],
                        "venue": "M Chinnaswamy",
                    },
                    "innings": [
                        {
                            "team": "RCB",
                            "overs": [
                                _over(0, b1, b2, w1, r_star),
                                _over(1, b1, b2, w1, r_star),
                                _over(2, b2, b1, w1, [1, 1, 2, 1, 0, 1]),
                                _over(7, "Player 9", b2, "Player 11", r_weak),
                                _over(8, "Player 9", b2, "Player 12", r_weak),
                                _over(18, "Player 10", "Player 9", "Player 13", [1, 1, 1, 1, 2, 1]),
                            ],
                        },
                        {
                            "team": "CSK",
                            "overs": [
                                _over(0, b3, "Player 12", w2, [1, 1, 2, 1, 1, 1]),
                                _over(1, b3, "Player 12", w2, [1, 2, 1, 1, 0, 1]),
                                _over(8, "Player 12", b3, "Player 10", [1, 0, 1, 1, 0, 1]),
                                _over(9, "Player 11", b3, "Player 10", [0, 1, 0, 1, 0, 1]),
                            ],
                        },
                    ],
                }
                zf.writestr(f"ipl_{yr}_{g}.json", json.dumps(doc))

    sma_zip = raw_dir / "cricsheet" / "sma_json.zip"
    with zipfile.ZipFile(sma_zip, "w") as zf:
        for yr in [2021, 2022, 2023]:
            for g in range(4):
                doc = {
                    "meta": {"data_version": "1.1.0"},
                    "info": {
                        "balls_per_over": 6,
                        "dates": [f"{yr}-11-{10 + g:02d}"],
                        "gender": "male",
                        "match_type": "T20",
                        "outcome": {"winner": "S1", "by": {"runs": 8}},
                        "overs": 20,
                        "players": {"S1": ["Player 16", "Player 17"], "S2": ["Player 18", "Player 19"]},
                        "registry": {"people": {f"Player {i}": f"p_{i:02d}" for i in range(16, 20)}},
                        "season": str(yr),
                        "teams": ["S1", "S2"],
                        "venue": "Domestic Ground",
                    },
                    "innings": [
                        {"team": "S1", "overs": [_over(0, "Player 16", "Player 17", "Player 18", [2, 4, 1, 2, 0, 4])]},
                        {"team": "S2", "overs": [_over(0, "Player 19", "Player 18", "Player 17", [1, 0, 1, 0, 1, 1])]},
                    ],
                }
                zf.writestr(f"sma_{yr}_{g}.json", json.dumps(doc))

    # Build CPI + synthetic auction table testing SOLD, UNSOLD(corrupted final_price), RETAINED_EXPLICIT, RETAINED_INFERRED, NON_AUCTION
    pd.DataFrame(
        {"year": [2021, 2022, 2023, 2024], "cpi": [175.3, 187.0, 197.2, 206.0], "inflation_factor_2024": [1.175128, 1.101604, 1.044625, 1.0]}
    ).to_csv(raw_dir / "outside_edge" / "india_cpi.csv", index=False)

    reg_rows = [{"ipl_name": f"Player {i}", "cricsheet_id": f"p_{i:02d}"} for i in range(1, 29)]
    pd.DataFrame(reg_rows).to_csv(raw_dir / "outside_edge" / "ipl_cricsheet_registry.csv", index=False)

    auc_rows = []
    for yr, st, src, base_p, fin_p in [
        # 2022 mega auction + retention + non-auction
        (2022, "SOLD", "auction_2022", 50.0, 400.0),
        (2022, "RETAINED", "retained_crictracker", np.nan, 1200.0),
        (2022, "RETAINED", "inferred_retention", np.nan, 500.0),
        # 2023 mini auction + corrupted UNSOLD final_price
        (2023, "SOLD", "auction_2023", 40.0, 350.0),
        (2023, "UNSOLD", "auction_2021", 50.0, 1500.0),
    ]:
        for idx in range(1, 14):
            # Vary players across statuses
            cat_st = st
            fin = fin_p + idx * 15.0
            if yr == 2023 and st == "UNSOLD" and idx > 4:
                continue
            if yr == 2022 and st == "RETAINED" and idx > 4:
                continue
            auc_rows.append(
                {
                    "year": yr,
                    "player_id": f"OE{idx:03d}",
                    "player_name": f"Player {idx}",
                    "team": "RCB" if idx % 2 == 1 else "CSK",
                    "base_price_lakh": base_p,
                    "final_price_lakh": fin,
                    "role": "Batsman" if idx <= 5 else ("Bowler" if idx >= 10 else "All-Rounder"),
                    "nationality": "Indian" if idx % 3 != 0 else "Overseas",
                    "status": cat_st,
                    "acquisition_type": "auction" if cat_st != "RETAINED" else "retained",
                    "source": src,
                }
            )
    # Add additional SOLD rows in 2022 & 2023 & 2024 to meet min training sample threshold (>= 30)
    for yr in [2022, 2023, 2024]:
        for k in range(1, 25):
            pid_num = ((k - 1) % 13) + 1
            auc_rows.append(
                {
                    "year": yr,
                    "player_id": f"OE{pid_num:03d}",
                    "player_name": f"Player {pid_num}",
                    "team": "RCB",
                    "base_price_lakh": 30.0,
                    "final_price_lakh": 100.0 + k * 12.0 + (200.0 if pid_num == 1 else 0.0),
                    "role": "Batsman" if pid_num <= 5 else "Bowler",
                    "nationality": "Indian",
                    "status": "SOLD",
                    "acquisition_type": f"auction_{yr}",
                    "source": f"auction_{yr}",
                }
            )
    pd.DataFrame(auc_rows).to_parquet(raw_dir / "outside_edge" / "auction_all_years.parquet", index=False)
    pd.DataFrame([{"year": 2023, "player": "Player 16"}]).to_csv(
        raw_dir / "outside_edge" / "non_auction_acquisitions.csv", index=False
    )

    build_players_table(people_csv).write_parquet(proc_dir / "players.parquet")
    t_ipl = ingest_competition_zip(ipl_zip, "ipl")
    t_sma = ingest_competition_zip(sma_zip, "sma")
    pl.concat([t_ipl["matches"], t_sma["matches"]], how="diagonal_relaxed").write_parquet(proc_dir / "matches.parquet")
    pl.concat([t_ipl["deliveries"], t_sma["deliveries"]], how="diagonal_relaxed").write_parquet(proc_dir / "deliveries.parquet")
    pl.concat([t_ipl["appearances"], t_sma["appearances"]], how="diagonal_relaxed").write_parquet(proc_dir / "player_match_appearances.parquet")
    pl.concat([t_ipl["aliases"], t_sma["aliases"]], how="diagonal_relaxed").unique(subset=["player_id", "alias_name", "competition"]).write_parquet(proc_dir / "player_aliases.parquet")
    db_path = build_duckdb_warehouse(processed_dir=proc_dir, raw_dir=raw_dir)
    return db_path, raw_dir


def test_b3_auction_hygiene_linkage_and_inflation(tmp_path: Path) -> None:
    db_path, raw_dir = _build_b3_test_warehouse(tmp_path)
    auc = build_auction_training_data(raw_dir=raw_dir, db_path=db_path)

    # UNSOLD anomalous final_price_lakh MUST be scrubbed and never flagged as valid sold price
    unsold = auc[auc["record_category"] == "UNSOLD"]
    assert not unsold.empty
    assert unsold["nominal_price_lakh"].isna().all()
    assert not unsold["is_valid_sold_price"].any()

    # RETAINED_EXPLICIT vs RETAINED_INFERRED vs NON_AUCTION are cleanly separated from SOLD
    cats = set(auc["record_category"].unique())
    assert {"SOLD", "UNSOLD", "RETAINED_EXPLICIT", "RETAINED_INFERRED", "NON_AUCTION"}.issubset(cats)
    assert not auc.loc[auc["record_category"] != "SOLD", "is_valid_sold_price"].any()

    # CPI inflation normalization (2022 factor = 1.101604 -> real > nominal)
    sold_2022 = auc[(auc["auction_year"] == 2022) & (auc["is_valid_sold_price"])].iloc[0]
    assert np.isclose(sold_2022["real_price_2024_lakh"], sold_2022["nominal_price_lakh"] * 1.101604, rtol=1e-4)
    assert sold_2022["player_id"] is not None


def test_b3_temporal_leakage_separation_replacement_and_persistence(tmp_path: Path) -> None:
    db_a, raw_a = _build_b3_test_warehouse(tmp_path / "base", future_star_boom=False)
    db_b, raw_b = _build_b3_test_warehouse(tmp_path / "boom", future_star_boom=True)

    seasons = ["2019", "2020", "2021", "2022", "2023", "2024"]
    ff_a = build_forecast_features(target_seasons=seasons, db_path=db_a)
    ff_b = build_forecast_features(target_seasons=seasons, db_path=db_b)
    write_engine_b2_outputs({"player_season_forecast_features": ff_a}, processed_dir=db_a.parent, db_path=db_a)

    eval_seasons = ["2023", "2024"]
    auc_a = build_auction_training_data(raw_dir=raw_a, db_path=db_a)
    auc_b = build_auction_training_data(raw_dir=raw_b, db_path=db_b)

    res_a = build_ex_ante_contributions(ff_a, eval_seasons=eval_seasons, db_path=db_a, n_draws=200, seed=7)
    res_b = build_ex_ante_contributions(ff_b, eval_seasons=eval_seasons, db_path=db_b, n_draws=200, seed=7)

    val_a = build_intrinsic_valuations(res_a["player_contribution_valuations"], auc_a, db_path=db_a)
    val_b = build_intrinsic_valuations(res_b["player_contribution_valuations"], auc_b, db_path=db_b)

    # 1. Strict temporal leakage invariance: 2024 ex-ante contribution & intrinsic value of Player 1 MUST be identical
    #    despite massive 2024 match-run mutation in db_b
    p1_a = val_a[(val_a["target_season"] == "2024") & (val_a["player_id"] == "p_01")].iloc[0]
    p1_b = val_b[(val_b["target_season"] == "2024") & (val_b["player_id"] == "p_01")].iloc[0]
    assert np.isclose(p1_a["uncond_total_rar_mean"], p1_b["uncond_total_rar_mean"], atol=1e-6)
    assert np.isclose(p1_a["intrinsic_value_2024_lakh_mean"], p1_b["intrinsic_value_2024_lakh_mean"], atol=1e-6)
    assert p1_a["actual_bat_rar"] < p1_b["actual_bat_rar"]  # Realized 2024 actuals DID differ

    # 2. Replacement benchmarks present across 3 formulations & roles
    repl = res_a["replacement_level_estimates"]
    assert set(repl["replacement_method"].unique()) == {"fringe_weighted_mean", "role_p25", "context_zero_avg"}
    assert "all" in set(repl["role_group"].unique())

    # 3. Negative contribution & zero-opportunity behavior verified
    assert (val_a["uncond_total_rar_mean"] < 0).any()
    assert (val_a["intrinsic_value_2024_lakh_mean"] < 0).any()
    assert np.isclose(p1_a["fielding_rar"], 0.0)
    assert (res_a["player_contribution_valuations"]["uncond_total_rar_p90"] >= res_a["player_contribution_valuations"]["uncond_total_rar_p10"]).all()

    # 4. Non-conflation invariant: mutating individual Player 1 auction price in auc_mut does NOT alter Player 1 intrinsic value!
    auc_mut = auc_a.copy()
    mask_p1_24 = (auc_mut["auction_year"] == 2024) & (auc_mut["player_id"] == "p_01")
    auc_mut.loc[mask_p1_24, "real_price_2024_lakh"] = 2500.0
    auc_mut.loc[mask_p1_24, "log_real_price"] = np.log1p(2500.0)
    val_mut = build_intrinsic_valuations(res_a["player_contribution_valuations"], auc_mut, db_path=db_a)
    p1_mut = val_mut[(val_mut["target_season"] == "2024") & (val_mut["player_id"] == "p_01")].iloc[0]
    assert np.isclose(p1_a["intrinsic_value_2024_lakh_mean"], p1_mut["intrinsic_value_2024_lakh_mean"], atol=1e-6)

    # 5. Sensitivity matrix, market price backtest, Layer D mispricing, and persistence isolation
    sens = run_valuation_sensitivity(val_a, auc_a)
    assert len(sens) >= 7
    assert (sens["spearman_vs_baseline"].between(-1.0, 1.0)).all()

    mkt = run_auction_price_backtest(auc_a, ff_a, eval_years=[2023, 2024])
    assert not mkt["auction_price_predictions"].empty
    d_out = build_mispricing_and_backtest(val_a, mkt["auction_price_predictions"], mkt["auction_validation"], n_draws=200, seed=7)
    assert not d_out["player_market_mispricing"].empty
    assert not d_out["hidden_talent_validation"].empty

    rpw_info = compute_empirical_runs_per_win(cutoff_season="2024", db_path=db_a, min_games=4)
    assert 50.0 <= rpw_info["runs_per_win"] <= 120.0

    # Persist B3 outputs and confirm Engine B2 table untouched
    written = write_engine_b3_outputs(
        {
            "replacement_level_estimates": repl,
            "player_contribution_valuations": res_a["player_contribution_valuations"],
            "player_intrinsic_valuations": val_a,
            "auction_price_training_data": mkt["auction_price_training_data"],
            "auction_price_predictions": mkt["auction_price_predictions"],
            "player_market_mispricing": d_out["player_market_mispricing"],
            "valuation_validation": pd.concat([mkt["auction_validation"], d_out["hidden_talent_validation"]], ignore_index=True, sort=False),
        },
        processed_dir=db_a.parent,
        db_path=db_a,
    )
    assert "player_intrinsic_valuations" in written
    con = duckdb.connect(str(db_a), read_only=True)
    try:
        views = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert "player_season_forecast_features" in views
        assert "player_intrinsic_valuations" in views
        assert "player_market_mispricing" in views
    finally:
        con.close()
