"""Tests for B3.1 Auction Economics, Financial Regimes, Retention Slab Accounting, Monetary Models A-E, and Engine C Contracts."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.engine_b2 import build_forecast_features
from scout11.engine_b3 import (
    build_auction_training_data,
    build_comparative_monetary_valuations,
    build_ex_ante_contributions,
    build_franchise_and_league_finances,
    build_intrinsic_valuations,
    run_auction_price_backtest,
)
from scout11.warehouse.duckdb_store import write_engine_b3_outputs
from tests.test_engine_b3 import _build_b3_test_warehouse


def _write_squad_fixture(raw_dir: Path, yr: int, teams_payload: list[dict], squads: dict[str, list[dict]], sold_payload: list[dict]) -> None:
    yd = raw_dir / "iplt20" / "api" / str(yr)
    yd.mkdir(parents=True, exist_ok=True)
    (yd / "details.json").write_text(json.dumps({"data": {"auctionDate": f"{yr - 1}-11-24", "venue": "Test"}}), encoding="utf-8")
    (yd / "teams.json").write_text(json.dumps({"data": {"teams": teams_payload}}), encoding="utf-8")
    (yd / "sold.json").write_text(json.dumps({"data": {"players": sold_payload}}), encoding="utf-8")
    (yd / "unsold.json").write_text(json.dumps({"data": {"players": []}}), encoding="utf-8")
    for tm, plist in squads.items():
        (yd / f"squad_{tm}.json").write_text(json.dumps({"data": {"players": plist}}), encoding="utf-8")


def test_b31_retention_slab_accounting_and_salary_cap_separation(tmp_path: Path) -> None:
    """Verify actual retention remuneration vs BCCI slab deductions and auction purse vs salary cap."""
    db_path, raw_dir = _build_b3_test_warehouse(tmp_path)

    # Build 2025 KKR exact slab test case: 4 capped paid (13+12+12+12 = 49 Cr vs 61 Cr slab -> +12 Cr wedge)
    # + 2 uncapped (4+4 = 8 Cr) + 50.95 Cr auction buys -> 61 + 8 + 50.95 = 119.95 Cr official spent
    _write_squad_fixture(
        raw_dir,
        2025,
        teams_payload=[
            {
                "id": "kkr",
                "name": "Kolkata Knight Riders",
                "shortName": "KKR",
                "purseTotal": 120.0,
                "purseSpent": 119.95,
                "purseRemaining": 0.05,
                "totalPlayers": 8,
                "playersBought": 2,
                "overseas": 3,
            }
        ],
        squads={
            "KKR": [
                {"displayName": "Rinku Singh", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 13.0},
                {"displayName": "Andre Russell", "squadStatus": "retained", "capped": True, "isOverseas": True, "winningBid": 12.0},
                {"displayName": "Sunil Narine", "squadStatus": "retained", "capped": True, "isOverseas": True, "winningBid": 12.0},
                {"displayName": "Varun Chakaravarthy", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 12.0},
                {"displayName": "Harshit Rana", "squadStatus": "retained", "capped": False, "isOverseas": False, "winningBid": 4.0},
                {"displayName": "Ramandeep Singh", "squadStatus": "retained", "capped": False, "isOverseas": False, "winningBid": 4.0},
                {"displayName": "Venkatesh Iyer", "squadStatus": "new", "capped": True, "isOverseas": False, "winningBid": 23.75},
                {"displayName": "Quinton de Kock", "squadStatus": "new", "capped": True, "isOverseas": True, "winningBid": 27.20},
            ]
        },
        sold_payload=[
            {"displayName": "Venkatesh Iyer", "soldTeam": {"shortName": "KKR"}, "rtmUsed": True, "winningBid": 23.75, "basePrice": 2.0, "capped": True},
            {"displayName": "Quinton de Kock", "soldTeam": {"shortName": "KKR"}, "rtmUsed": False, "winningBid": 27.20, "basePrice": 2.0, "capped": True},
        ],
    )
    # 2026 KKR released Andre Russell, leaving 3 capped 2025-cycle core (13+12+12=37 Cr vs 3-capped 43 Cr slab -> +6 Cr wedge)
    _write_squad_fixture(
        raw_dir,
        2026,
        teams_payload=[
            {
                "id": "kkr",
                "name": "Kolkata Knight Riders",
                "shortName": "KKR",
                "purseTotal": 125.0,
                "purseSpent": 124.55,
                "purseRemaining": 0.45,
                "totalPlayers": 7,
                "playersBought": 1,
                "overseas": 2,
            }
        ],
        squads={
            "KKR": [
                {"displayName": "Rinku Singh", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 13.0},
                {"displayName": "Sunil Narine", "squadStatus": "retained", "capped": True, "isOverseas": True, "winningBid": 12.0},
                {"displayName": "Varun Chakaravarthy", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 12.0},
                {"displayName": "Harshit Rana", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 4.0},
                {"displayName": "Ramandeep Singh", "squadStatus": "retained", "capped": True, "isOverseas": False, "winningBid": 4.0},
                {"displayName": "Angkrish Raghuvanshi", "squadStatus": "retained", "capped": False, "isOverseas": False, "winningBid": 9.70},
                {"displayName": "Cameron Green", "squadStatus": "new", "capped": True, "isOverseas": True, "winningBid": 63.85},
            ]
        },
        sold_payload=[
            {"displayName": "Cameron Green", "soldTeam": {"shortName": "KKR"}, "rtmUsed": False, "winningBid": 63.85, "basePrice": 2.0, "capped": True},
        ],
    )

    auc_df = build_auction_training_data(raw_dir=raw_dir, db_path=db_path)
    fin = build_franchise_and_league_finances(auc_df, raw_dir=raw_dir)
    reg = fin["auction_financial_regimes"]
    fr = fin["franchise_purse_accounting"]

    # 1. Purse vs Salary Cap strictly separated
    r24 = reg[reg["auction_year"] == 2024].iloc[0]
    r25 = reg[reg["auction_year"] == 2025].iloc[0]
    r19 = reg[reg["auction_year"] == 2019].iloc[0]
    assert r24["official_purse_per_team_lakh"] == 10000.0
    assert r24["applicable_salary_cap_per_team_lakh"] == 11000.0
    assert r25["official_purse_per_team_lakh"] == 12000.0
    assert r25["applicable_salary_cap_per_team_lakh"] == 14600.0
    assert r25["match_fee_per_match_lakh"] == 7.5
    assert pd.isna(r19["applicable_salary_cap_per_team_lakh"])  # Never fabricated pre-2024

    # 2. Retention remuneration vs slab purse deduction separated & reconciled to 0.00L without peeking
    kkr25 = fr[(fr["auction_year"] == 2025) & (fr["canonical_team"] == "KKR")].iloc[0]
    assert kkr25["retained_actual_remuneration_lakh"] == 5700.0
    assert kkr25["retention_slab_deduction_adjustment_lakh"] == 1200.0
    assert kkr25["total_retention_purse_deduction_lakh"] == 6900.0
    assert kkr25["opening_auction_purse_lakh"] == 5100.0
    assert kkr25["rtm_expenditure_lakh"] == 2375.0
    assert np.isclose(kkr25["unreconciled_purse_delta_lakh"], 0.0, atol=1e-2)
    assert kkr25["reconciliation_status"] == "reconciled_via_retention_slab"

    kkr26 = fr[(fr["auction_year"] == 2026) & (fr["canonical_team"] == "KKR")].iloc[0]
    assert kkr26["retained_actual_remuneration_lakh"] == 5470.0
    assert kkr26["retention_slab_deduction_adjustment_lakh"] == 600.0
    assert kkr26["total_retention_purse_deduction_lakh"] == 6070.0
    assert kkr26["opening_auction_purse_lakh"] == 6430.0
    assert np.isclose(kkr26["unreconciled_purse_delta_lakh"], 0.0, atol=1e-2)


def test_b31_monetary_models_non_circular_and_regime_market_integration(tmp_path: Path) -> None:
    """Verify cricketing ability invariance, Models A-E zero circularity, regime price backtest, and Engine C contracts."""
    db_a, raw_a = _build_b3_test_warehouse(tmp_path / "base", future_star_boom=False)
    seasons = ["2019", "2020", "2021", "2022", "2023", "2024"]
    ff_a = build_forecast_features(target_seasons=seasons, db_path=db_a)
    auc_a = build_auction_training_data(raw_dir=raw_a, db_path=db_a)
    fin_a = build_franchise_and_league_finances(auc_a, raw_dir=raw_a)
    contrib = build_ex_ante_contributions(ff_a, eval_seasons=["2023", "2024"], db_path=db_a, n_draws=150, seed=7)
    val_a = build_intrinsic_valuations(contrib["player_contribution_valuations"], auc_a, db_path=db_a)

    mkt = run_auction_price_backtest(
        auc_a,
        ff_a,
        eval_years=[2023, 2024],
        regimes_df=fin_a["auction_financial_regimes"],
        franchise_df=fin_a["franchise_purse_accounting"],
        contrib_df=val_a,
    )
    mon = build_comparative_monetary_valuations(
        val_a,
        auc_a,
        fin_a["auction_financial_regimes"],
        mkt["auction_price_predictions"],
    )

    m_reg = mon["monetary_regime_valuations"]
    m_comp = mon["monetary_model_comparison"]
    assert not m_reg.empty and not m_comp.empty

    # 1. Cricketing values remain 100% identical across all monetary regimes; mutating a player's target-year price
    #    never changes their own Models A-E monetary valuations in that season.
    auc_mut = auc_a.copy()
    mask_p1 = (auc_mut["auction_year"] == 2024) & (auc_mut["player_id"] == "p_01")
    auc_mut.loc[mask_p1, "real_price_2024_lakh"] = 2400.0
    auc_mut.loc[mask_p1, "log_real_price"] = np.log1p(2400.0)
    val_mut = build_intrinsic_valuations(contrib["player_contribution_valuations"], auc_mut, db_path=db_a)
    mon_mut = build_comparative_monetary_valuations(val_mut, auc_mut, fin_a["auction_financial_regimes"], mkt["auction_price_predictions"])
    p1_base = m_reg[(m_reg["target_season"] == "2024") & (m_reg["player_id"] == "p_01")].iloc[0]
    p1_mut = mon_mut["monetary_regime_valuations"][(mon_mut["monetary_regime_valuations"]["target_season"] == "2024") & (mon_mut["monetary_regime_valuations"]["player_id"] == "p_01")].iloc[0]
    for col in ("uncond_war_mean", "val_2024_lakh_model_a", "val_2024_lakh_model_b", "val_2024_lakh_model_c", "val_2024_lakh_model_d", "val_2024_lakh_model_e"):
        assert np.isclose(p1_base[col], p1_mut[col], atol=1e-6)

    # 2. Both baseline and regime market price layers coexist cleanly
    layers = set(mkt["auction_validation"]["layer"].unique())
    assert {"layer_c_market_price", "layer_c_market_price_b31"}.issubset(layers)
    slices = set(mkt["auction_validation"]["slice_type"].unique())
    assert {"overall", "auction_year", "auction_type", "nationality", "price_tier", "discipline"}.issubset(slices)

    # 3. Engine C contract tables persist cleanly to DuckDB
    write_engine_b3_outputs(
        {
            "replacement_level_estimates": contrib["replacement_level_estimates"],
            "player_contribution_valuations": contrib["player_contribution_valuations"],
            "player_intrinsic_valuations": val_a,
            "auction_price_training_data": mkt["auction_price_training_data"],
            "auction_price_predictions": mkt["auction_price_predictions"],
            "player_market_mispricing": val_a[["player_id", "target_season"]].assign(auction_year=2024),
            "valuation_validation": mkt["auction_validation"],
            "auction_financial_regimes": fin_a["auction_financial_regimes"],
            "franchise_purse_accounting": fin_a["franchise_purse_accounting"],
            "monetary_regime_valuations": m_reg,
            "monetary_model_comparison": m_comp,
        },
        processed_dir=db_a.parent,
        db_path=db_a,
    )
    con = duckdb.connect(str(db_a), read_only=True)
    try:
        tbls = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert {
            "auction_financial_regimes",
            "franchise_purse_accounting",
            "monetary_regime_valuations",
            "monetary_model_comparison",
        }.issubset(tbls)
    finally:
        con.close()
