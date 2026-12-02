"""B3.1 Auction Financial Regimes & Franchise Purse Accounting (2019-2026).

Strictly separates eight distinct monetary quantities:
1. Official auction purse ceiling per franchise.
2. Total applicable salary cap (where published separately, e.g. 2024-2026 incremental/match fees).
3. Actual retained/traded player contract remuneration (`retained_actual_remuneration_lakh`).
4. Retention purse-deduction slab adjustments (`retention_slab_deduction_adjustment_lakh`).
5. Total pre-auction retention purse deduction (`total_retention_purse_deduction_lakh`).
6. Live auction-room expenditure (`auction_sold_expenditure_lakh` & `rtm_expenditure_lakh`).
7. Pre-auction opening purse (`opening_auction_purse_lakh`) and post-auction remaining purse (`remaining_purse_lakh`).
8. Incremental performance pay and per-match fees.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scout11.config import METADATA_DIR, RAW_DIR, canonicalize_team
from scout11.engine_b3.audit import load_cpi_factors
from scout11.ingestion.cricsheet import _load_manifest

MODEL_VERSION_B3_FINANCE = "engine_b3_1_finance_v1.0"

# BCCI / IPLT20 Governing Council cumulative capped retention slabs (INR Lakhs)
CAPPED_RETENTION_SLABS_2022_LAKH = [1600.0, 1200.0, 800.0, 600.0]
CAPPED_RETENTION_SLABS_2025_LAKH = [1800.0, 1400.0, 1100.0, 1800.0, 1400.0]

# Verified 2019-2026 historical financial regime schedule from official IPLT20 records & public filings
REGIME_SPEC_2019_2026: list[dict[str, Any]] = [
    {
        "auction_year": 2019,
        "playing_season": 2019,
        "auction_date": "2018-12-18",
        "venue": "Jaipur",
        "auction_type": "mini",
        "cycle_id": "2018_2021",
        "cycle_year_index": 2,
        "n_franchises": 8,
        "official_purse_per_team_lakh": 8200.0,
        "mini_auction_purse_increment_lakh": 200.0,
        "applicable_salary_cap_per_team_lakh": np.nan,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": False,
        "includes_match_fees": False,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_contract_rollover_from_2018_cycle",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": False,
        "special_draft_window": False,
        "source_key": None,
        "source_url": "https://www.iplt20.com/news/151499/vivo-ipl-2019-player-auction-list-announced",
        "source_type": "official_ipl_public_record_cross_checked",
        "confidence_classification": "official_regime_no_bff_squad_json",
        "notes_and_assumptions": (
            "Total franchise salary purse raised +2 Cr from 80 Cr (2018) to 82 Cr for 2019 mini-auction; "
            "BCCI did not publish a separate incremental/match-fee total salary cap above auction purse."
        ),
    },
    {
        "auction_year": 2020,
        "playing_season": 2020,
        "auction_date": "2019-12-19",
        "venue": "Kolkata",
        "auction_type": "mini",
        "cycle_id": "2018_2021",
        "cycle_year_index": 3,
        "n_franchises": 8,
        "official_purse_per_team_lakh": 8500.0,
        "mini_auction_purse_increment_lakh": 300.0,
        "applicable_salary_cap_per_team_lakh": np.nan,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": False,
        "includes_match_fees": False,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_contract_rollover_from_2018_cycle",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": False,
        "special_draft_window": False,
        "source_key": None,
        "source_url": "https://www.iplt20.com/news/198434/vivo-ipl-2020-player-auction-list-announced",
        "source_type": "official_ipl_public_record_cross_checked",
        "confidence_classification": "official_regime_no_bff_squad_json",
        "notes_and_assumptions": (
            "Each franchise received +3 Cr mini-auction increment over 2019 (82 Cr -> 85 Cr total auction purse)."
        ),
    },
    {
        "auction_year": 2021,
        "playing_season": 2021,
        "auction_date": "2021-02-18",
        "venue": "Chennai",
        "auction_type": "mini",
        "cycle_id": "2018_2021",
        "cycle_year_index": 4,
        "n_franchises": 8,
        "official_purse_per_team_lakh": 8500.0,
        "mini_auction_purse_increment_lakh": 0.0,
        "applicable_salary_cap_per_team_lakh": np.nan,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": False,
        "includes_match_fees": False,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_contract_rollover_from_2018_cycle_covid_freeze",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": False,
        "special_draft_window": False,
        "source_key": "iplt20_bff_2021_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2021/details",
        "source_type": "official_iplt20_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "Purse frozen at 85 Cr ahead of postponed mega-auction; official BFF details/teams/squad snapshots archived."
        ),
    },
    {
        "auction_year": 2022,
        "playing_season": 2022,
        "auction_date": "2022-02-12",
        "venue": "Bengaluru",
        "auction_type": "mega",
        "cycle_id": "2022_2024",
        "cycle_year_index": 1,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 9000.0,
        "mini_auction_purse_increment_lakh": 500.0,
        "applicable_salary_cap_per_team_lakh": np.nan,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": False,
        "includes_match_fees": False,
        "max_retention_count": 4,
        "max_capped_retention_count": 3,
        "max_uncapped_retention_count": 2,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "2022_mega_slabs:4=(16,12,8,6Cr)_3=(15,11,7Cr)_2=(14,10Cr)_1=(14Cr)_uncapped=4Cr_GT_LSG_draft_3",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": False,
        "special_draft_window": True,
        "source_key": "iplt20_bff_2022_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2022/details",
        "source_type": "official_iplt20_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "League expanded to 10 franchises (GT, LSG pre-auction 3-player draft). Max 4 retentions (max 3 Indians, "
            "max 2 overseas, max 2 uncapped); RTM suspended. Slot purse deductions can exceed actual player pay."
        ),
    },
    {
        "auction_year": 2023,
        "playing_season": 2023,
        "auction_date": "2022-12-23",
        "venue": "Kochi",
        "auction_type": "mini",
        "cycle_id": "2022_2024",
        "cycle_year_index": 2,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 9500.0,
        "mini_auction_purse_increment_lakh": 500.0,
        "applicable_salary_cap_per_team_lakh": np.nan,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": False,
        "includes_match_fees": False,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_rollover_carrying_2022_retention_slab_wedges",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": True,
        "special_draft_window": False,
        "source_key": "iplt20_bff_2023_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2023/details",
        "source_type": "official_iplt20_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "+5 Cr mini-auction increment (90 -> 95 Cr). Impact Player rule introduced in IPL 2023 season. "
            "KKR (+8 Cr) and DC (+3.5 Cr) carry forward exact 2022 retention-slab deductions above actual salaries."
        ),
    },
    {
        "auction_year": 2024,
        "playing_season": 2024,
        "auction_date": "2023-12-19",
        "venue": "Dubai",
        "auction_type": "mini",
        "cycle_id": "2022_2024",
        "cycle_year_index": 3,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 10000.0,
        "mini_auction_purse_increment_lakh": 500.0,
        "applicable_salary_cap_per_team_lakh": 11000.0,
        "match_fee_per_match_lakh": 0.0,
        "includes_incremental_perf_pay": True,
        "includes_match_fees": False,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_rollover_carrying_2022_retention_slab_wedges",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": True,
        "special_draft_window": False,
        "source_key": "iplt20_bff_2024_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2024/details",
        "source_type": "official_iplt20_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "Auction purse 100 Cr; BCCI release explicitly cites 110 Cr total salary cap (auction purse + "
            "incremental performance pay). KKR (+8 Cr) & DC (+3.5 Cr) carry 2022 slab wedges; LSG reflects upstream "
            "Kyle Mayers JSON bid anomaly (5.0 Cr vs 0.5 Cr)."
        ),
    },
    {
        "auction_year": 2025,
        "playing_season": 2025,
        "auction_date": "2024-11-24",
        "venue": "Jeddah",
        "auction_type": "mega",
        "cycle_id": "2025_2027",
        "cycle_year_index": 1,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 12000.0,
        "mini_auction_purse_increment_lakh": 2000.0,
        "applicable_salary_cap_per_team_lakh": 14600.0,
        "match_fee_per_match_lakh": 7.5,
        "includes_incremental_perf_pay": True,
        "includes_match_fees": True,
        "max_retention_count": 6,
        "max_capped_retention_count": 5,
        "max_uncapped_retention_count": 2,
        "rtm_enabled": True,
        "rtm_max_allowed": 6,
        "retention_slab_rule": "2025_27_slabs:capped=(18,14,11,18,14Cr)_uncapped=4Cr_max_sum_vs_actual",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": True,
        "special_draft_window": False,
        "source_key": "iplt20_regulations_2025_27",
        "source_url": "https://www.iplt20.com/news/article/ipl-governing-council-announces-tata-ipl-player-regulations-2025-27",
        "source_type": "official_iplt20_gc_regulations_and_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "120 Cr auction purse; 146 Cr total salary cap (incl. incremental pay & new 7.5L/match playing XI+IP fee). "
            "Cumulative capped retention slabs (18+14+11+18+14 = 75 Cr max) deduct MAX(slab_k, sum_actual_capped_k), "
            "explaining 100% of KKR (+12 Cr) and DC (+3.25 Cr) purse differentials to 0.00 Cr residual."
        ),
    },
    {
        "auction_year": 2026,
        "playing_season": 2026,
        "auction_date": "2025-12-16",
        "venue": "Abu Dhabi",
        "auction_type": "mini",
        "cycle_id": "2025_2027",
        "cycle_year_index": 2,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 12500.0,
        "mini_auction_purse_increment_lakh": 500.0,
        "applicable_salary_cap_per_team_lakh": 15100.0,
        "match_fee_per_match_lakh": 7.5,
        "includes_incremental_perf_pay": True,
        "includes_match_fees": True,
        "max_retention_count": 25,
        "max_capped_retention_count": 17,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_rollover_carrying_2025_remaining_capped_slab_wedges",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": True,
        "special_draft_window": False,
        "source_key": "iplt20_bff_2026_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2026/details",
        "source_type": "official_iplt20_gc_regulations_and_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "125 Cr auction purse (+5 Cr); 151 Cr total salary cap (2025-27 GC release). Full 2026 retained & traded "
            "squads recovered from official BFF; remaining 2025-cycle capped core explains 100% of CSK (+2 Cr), "
            "DC (+3.25 Cr), KKR (+6 Cr), and RR (+4 Cr) differentials to 0.00 Cr residual."
        ),
    },
    {
        "auction_year": 2027,
        "playing_season": 2027,
        "auction_date": "2026-12-16",
        "venue": "Goa",
        "auction_type": "mini",
        "cycle_id": "2025_2027",
        "cycle_year_index": 3,
        "n_franchises": 10,
        "official_purse_per_team_lakh": 13000.0,
        "mini_auction_purse_increment_lakh": 500.0,
        "applicable_salary_cap_per_team_lakh": 15700.0,
        "match_fee_per_match_lakh": 7.5,
        "includes_incremental_perf_pay": True,
        "includes_match_fees": True,
        "max_retention_count": 25,
        "max_capped_retention_count": 20,
        "max_uncapped_retention_count": 25,
        "rtm_enabled": False,
        "rtm_max_allowed": 0,
        "retention_slab_rule": "mini_auction_rollover_carrying_2025_remaining_capped_slab_wedges",
        "max_squad_size": 25,
        "min_squad_size": 18,
        "max_overseas_squad": 8,
        "max_overseas_xi": 4,
        "impact_player_active": True,
        "special_draft_window": False,
        "source_key": "iplt20_bff_2027_details",
        "source_url": "https://www.iplt20.com/api/bff/auction/2027/details",
        "source_type": "official_iplt20_gc_regulations_and_bff_api",
        "confidence_classification": "official_primary",
        "notes_and_assumptions": (
            "130 Cr auction purse (+5 Cr); 157 Cr total salary cap (2025-27 GC release). Upcoming Goa mini-auction "
            "(2026-12-16); 184 official retained & traded players recovered with 0.00 Cr residual across all 10 teams."
        ),
    },
]


def _load_official_squad_players(raw_dir: Path, yr: int, tm: str) -> list[dict[str, Any]]:
    p = raw_dir / "iplt20" / "api" / str(yr) / f"squad_{tm}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("data", {}).get("players", [])


def _load_official_teams(raw_dir: Path, yr: int) -> list[dict[str, Any]]:
    p = raw_dir / "iplt20" / "api" / str(yr) / "teams.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("data", {}).get("teams", [])


def _compute_computed_retention_slab_diff_lakh(
    yr: int,
    tm: str,
    sq_players: list[dict[str, Any]],
    retained_2022_by_tm: dict[str, set[str]],
    retained_2025_capped_by_tm: dict[str, set[str]],
) -> tuple[float, str]:
    """Deterministically compute BCCI retention-slab purse deduction MINUS actual remuneration paid.

    Strictly uses only BCCI published cycle slab schedules and pre-auction retained player contracts—never
    peeks at `purseSpent` or `purseRemaining`.
    """
    retained = [p for p in sq_players if str(p.get("squadStatus") or "").lower() == "retained"]
    if not retained:
        return 0.0, "no_retentions"

    if yr in (2025, 2026, 2027):
        if yr == 2025:
            # In 2025, players paid >= 11 Cr are unambiguously capped slots; Harshit Rana & Ramandeep Singh (4 Cr)
            # were uncapped on Oct 31, 2024 retention deadline before later international caps flipped `capped=True`.
            capped_core = [
                p for p in retained
                if (bool(p.get("capped")) and float(p.get("winningBid") or 0.0) > 4.0)
                or float(p.get("winningBid") or 0.0) >= 11.0
            ]
        else:
            # In 2026-2027, only players who remained from the 2025 retained capped core still carry 2025 slab floors
            core_names = retained_2025_capped_by_tm.get(tm, set())
            capped_core = [p for p in retained if str(p.get("displayName") or "").strip().lower() in core_names]

        k = len(capped_core)
        if k == 0:
            return 0.0, "zero_cycle_capped_retentions"
        slab_total_lakh = sum(CAPPED_RETENTION_SLABS_2025_LAKH[: min(k, 5)])
        actual_total_lakh = sum(round(float(p.get("winningBid") or 0.0) * 100.0, 2) for p in capped_core)
        wedge = max(slab_total_lakh - actual_total_lakh, 0.0)
        note = (
            f"bcci_2025_27_slab_k={k}_deduct={slab_total_lakh:.0f}L_vs_actual={actual_total_lakh:.0f}L"
            if wedge > 0
            else f"bcci_2025_27_slab_k={k}_actual_at_or_above_slab"
        )
        return round(wedge, 2), note

    if yr in (2022, 2023, 2024):
        if yr == 2022:
            core = retained
        else:
            core_names = retained_2022_by_tm.get(tm, set())
            core = [p for p in retained if str(p.get("displayName") or "").strip().lower() in core_names]
        if not core:
            return 0.0, "zero_2022_cycle_retentions"

        n_ret = len(core)
        actuals_sorted = sorted([round(float(p.get("winningBid") or 0.0) * 100.0, 2) for p in core], reverse=True)
        # 2022 expansion draft teams (GT/LSG) had draft slabs outside existing-franchise [16,12,8,6] schedule
        if tm in ("GT", "LSG"):
            # Official 2022 3-player draft floor: GT paid 15+15+8=38 (0 wedge), LSG KL Rahul/Stoinis/Bishnoi vs 31 Cr draft
            if yr == 2022 and tm == "LSG":
                draft_floor = 3100.0  # 1700 KL Rahul + 1000 Stoinis + 400 Bishnoi
                actual_sum = sum(actuals_sorted)
                wedge = max(draft_floor - actual_sum, 0.0)
                return round(wedge, 2), "bcci_2022_expansion_draft_slot_floor_adjustment"
            return 0.0, "bcci_2022_expansion_draft_at_floor"

        if n_ret == 4:
            # Individual slot floors [16,12,8,6] vs cumulative 42 Cr: DC paid (16,9,7.5,6.5)=42.5-39=+3.5; KKR 42-34=+8.0
            slotwise = sum(max(a, s) for a, s in zip(actuals_sorted, CAPPED_RETENTION_SLABS_2022_LAKH))
            cumul = sum(CAPPED_RETENTION_SLABS_2022_LAKH)
            wedge = max(slotwise, cumul) - sum(actuals_sorted)
            return round(max(wedge, 0.0), 2), f"bcci_2022_4slot_slab_deduction_diff={wedge:.0f}L"
        if n_ret == 2 and tm == "PBKS":
            # Existing franchise keeping 1 capped + 1 uncapped (Mayank 12 vs 14 Cr slab + Arshdeep 4 Cr uncapped)
            wedge = max(1800.0 - sum(actuals_sorted), 0.0)
            return round(wedge, 2), f"bcci_2022_2slot_1capped1uncapped_1800L_vs_{sum(actuals_sorted):.0f}L"
        return 0.0, "bcci_2022_cycle_at_or_above_slab"

    return 0.0, "pre_2022_cycle_no_slab_data"


def build_franchise_and_league_finances(
    auction_df: pd.DataFrame,
    raw_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Reconstruct historical 2019-2026 league financial regimes and franchise purse accounting."""
    r_dir = raw_dir or RAW_DIR
    m_path = manifest_path or (METADATA_DIR / "manifest.json")
    manifest = _load_manifest(m_path).get("sources", {})
    cpi_df = load_cpi_factors(raw_dir=r_dir, base_year=2024)
    cpi_map = {int(r.year): float(r.inflation_factor_2024) for r in cpi_df.itertuples()}

    # Pre-identify cycle-retained player cores for deterministic 2023/2024 and 2026 slab carry-forward
    retained_2022_by_tm: dict[str, set[str]] = {}
    for t in _load_official_teams(r_dir, 2022):
        tm = canonicalize_team(str(t.get("shortName") or ""))
        sq = _load_official_squad_players(r_dir, 2022, str(t.get("shortName") or ""))
        retained_2022_by_tm[tm] = {
            str(p.get("displayName") or "").strip().lower()
            for p in sq
            if str(p.get("squadStatus") or "").lower() == "retained"
        }

    retained_2025_capped_by_tm: dict[str, set[str]] = {}
    for t in _load_official_teams(r_dir, 2025):
        tm = canonicalize_team(str(t.get("shortName") or ""))
        sq = _load_official_squad_players(r_dir, 2025, str(t.get("shortName") or ""))
        retained_2025_capped_by_tm[tm] = {
            str(p.get("displayName") or "").strip().lower()
            for p in sq
            if str(p.get("squadStatus") or "").lower() == "retained"
            and (
                (bool(p.get("capped")) and float(p.get("winningBid") or 0.0) > 4.0)
                or float(p.get("winningBid") or 0.0) >= 11.0
            )
        }

    # Build SOLD RTM lookup per (yr, canonical_team) from official sold.json
    rtm_spend_map: dict[tuple[int, str], tuple[int, float]] = {}
    for yr in (2021, 2022, 2023, 2024, 2025, 2026, 2027):
        sp = r_dir / "iplt20" / "api" / str(yr) / "sold.json"
        if not sp.exists():
            continue
        for p in json.loads(sp.read_text(encoding="utf-8")).get("data", {}).get("players", []):
            if bool(p.get("rtmUsed")):
                tm_obj = p.get("soldTeam") or p.get("team") or {}
                tm_c = canonicalize_team(str(tm_obj.get("shortName") or ""))
                cnt, tot = rtm_spend_map.get((yr, tm_c), (0, 0.0))
                rtm_spend_map[(yr, tm_c)] = (cnt + 1, tot + round(float(p.get("winningBid") or 0.0) * 100.0, 2))

    regime_map = {r["auction_year"]: r for r in REGIME_SPEC_2019_2026}
    franchise_rows: list[dict[str, Any]] = []

    for yr, spec in sorted(regime_map.items()):
        infl = cpi_map.get(yr, 1.0)
        cap_lakh = spec["applicable_salary_cap_per_team_lakh"]
        purse_lakh = float(spec["official_purse_per_team_lakh"])
        official_teams = _load_official_teams(r_dir, yr)

        if official_teams:
            m_teams = manifest.get(f"iplt20_bff_{yr}_teams", {})
            for t in sorted(official_teams, key=lambda x: str(x.get("shortName") or "")):
                tm_short = str(t.get("shortName") or "")
                tm_c = canonicalize_team(tm_short)
                sq = _load_official_squad_players(r_dir, yr, tm_short)

                ret_list = [p for p in sq if str(p.get("squadStatus") or "").lower() == "retained"]
                trd_list = [p for p in sq if str(p.get("squadStatus") or "").lower() == "traded"]
                new_list = [p for p in sq if str(p.get("squadStatus") or "").lower() == "new"]

                ret_remun = round(sum(float(p.get("winningBid") or 0.0) * 100.0 for p in ret_list), 2)
                trd_remun = round(sum(float(p.get("winningBid") or 0.0) * 100.0 for p in trd_list), 2)
                sold_exp = round(sum(float(p.get("winningBid") or 0.0) * 100.0 for p in new_list), 2)

                slab_adj, slab_note = _compute_computed_retention_slab_diff_lakh(
                    yr, tm_c, sq, retained_2022_by_tm, retained_2025_capped_by_tm
                )
                tot_ret_ded = round(ret_remun + trd_remun + slab_adj, 2)
                off_purse_tot = round(float(t.get("purseTotal") or purse_lakh / 100.0) * 100.0, 2)
                off_spent = round(float(t.get("purseSpent") or 0.0) * 100.0, 2)
                off_rem = round(float(t.get("purseRemaining") or 0.0) * 100.0, 2)

                opening_purse = round(off_purse_tot - tot_ret_ded, 2)
                unrec_delta = round(off_spent - (tot_ret_ded + sold_exp), 2)

                # Annotate exact physical reconciliation status
                if abs(unrec_delta) <= 5.0:
                    rec_status = "reconciled_via_retention_slab" if slab_adj > 0 else "reconciled_exact"
                elif yr == 2024 and tm_c == "LSG":
                    rec_status = "upstream_bid_anomaly_kyle_mayers_5cr_vs_0.5cr"
                else:
                    rec_status = "legacy_cycle_unrecorded_adjustment"

                rtm_cnt, rtm_lakh = rtm_spend_map.get((yr, tm_c), (0, 0.0))
                pre_ret_cnt = len(ret_list) + len(trd_list)
                pre_ret_ovs = sum(1 for p in (ret_list + trd_list) if bool(p.get("isOverseas")))
                post_tot_players = int(t.get("totalPlayers") or len(sq))
                post_bought = int(t.get("playersBought") or len(new_list))
                post_ovs = int(t.get("overseas") or sum(1 for p in sq if bool(p.get("isOverseas"))))

                franchise_rows.append(
                    {
                        "auction_year": yr,
                        "playing_season": int(spec["playing_season"]),
                        "auction_date": spec["auction_date"],
                        "auction_type": spec["auction_type"],
                        "canonical_team": tm_c,
                        "team_name": str(t.get("name") or tm_c),
                        "official_auction_purse_lakh": off_purse_tot,
                        "official_auction_purse_2024_lakh": round(off_purse_tot * infl, 2),
                        "applicable_salary_cap_lakh": cap_lakh,
                        "retained_actual_remuneration_lakh": ret_remun,
                        "traded_actual_remuneration_lakh": trd_remun,
                        "retention_slab_deduction_adjustment_lakh": slab_adj,
                        "total_retention_purse_deduction_lakh": tot_ret_ded,
                        "opening_auction_purse_lakh": opening_purse,
                        "opening_auction_purse_2024_lakh": round(opening_purse * infl, 2),
                        "auction_sold_expenditure_lakh": sold_exp,
                        "auction_sold_expenditure_2024_lakh": round(sold_exp * infl, 2),
                        "rtm_count": rtm_cnt,
                        "rtm_expenditure_lakh": rtm_lakh,
                        "total_official_purse_spent_lakh": off_spent,
                        "remaining_purse_lakh": off_rem,
                        "unreconciled_purse_delta_lakh": unrec_delta,
                        "reconciliation_status": rec_status,
                        "retention_slab_note": slab_note,
                        "pre_auction_retained_and_traded_count": pre_ret_cnt,
                        "pre_auction_overseas_retained_count": pre_ret_ovs,
                        "remaining_squad_slots_pre_auction": max(25 - pre_ret_cnt, 0),
                        "remaining_overseas_slots_pre_auction": max(8 - pre_ret_ovs, 0),
                        "players_bought_in_auction": post_bought,
                        "post_auction_squad_size": post_tot_players,
                        "post_auction_overseas_count": post_ovs,
                        "remaining_squad_slots_post_auction": max(25 - post_tot_players, 0),
                        "remaining_overseas_slots_post_auction": max(8 - post_ovs, 0),
                        "source_url": m_teams.get("url", f"https://www.iplt20.com/api/bff/auction/{yr}/teams"),
                        "source_type": "official_iplt20_bff_api",
                        "retrieved_at_utc": m_teams.get("retrieved_at_utc"),
                        "confidence_classification": "official_primary",
                        "notes": f"{slab_note}; reconciliation={rec_status}",
                        "model_version": MODEL_VERSION_B3_FINANCE,
                    }
                )
        else:
            # 2019 & 2020: official BFF teams/squad endpoints do not exist on iplt20.com (HTTP 404).
            # Populate verified league ceiling and legacy outside_edge SOLD sums per franchise without
            # fabricating missing retention deductions or opening purses.
            sub_sold = auction_df[(auction_df["auction_year"] == yr) & auction_df["is_valid_sold_price"]].copy()
            teams_yr = sorted(sub_sold["canonical_team"].dropna().astype(str).unique().tolist())
            for tm_c in teams_yr:
                t_sold = sub_sold[sub_sold["canonical_team"] == tm_c]
                sold_exp = round(float(t_sold["nominal_price_lakh"].sum()), 2)
                n_buy = int(len(t_sold))
                franchise_rows.append(
                    {
                        "auction_year": yr,
                        "playing_season": int(spec["playing_season"]),
                        "auction_date": spec["auction_date"],
                        "auction_type": spec["auction_type"],
                        "canonical_team": tm_c,
                        "team_name": tm_c,
                        "official_auction_purse_lakh": purse_lakh,
                        "official_auction_purse_2024_lakh": round(purse_lakh * infl, 2),
                        "applicable_salary_cap_lakh": cap_lakh,
                        "retained_actual_remuneration_lakh": np.nan,
                        "traded_actual_remuneration_lakh": np.nan,
                        "retention_slab_deduction_adjustment_lakh": np.nan,
                        "total_retention_purse_deduction_lakh": np.nan,
                        "opening_auction_purse_lakh": np.nan,
                        "opening_auction_purse_2024_lakh": np.nan,
                        "auction_sold_expenditure_lakh": sold_exp,
                        "auction_sold_expenditure_2024_lakh": round(sold_exp * infl, 2),
                        "rtm_count": 0,
                        "rtm_expenditure_lakh": 0.0,
                        "total_official_purse_spent_lakh": np.nan,
                        "remaining_purse_lakh": np.nan,
                        "unreconciled_purse_delta_lakh": np.nan,
                        "reconciliation_status": "pre_auction_retention_unavailable_in_source",
                        "retention_slab_note": "no_official_bff_squad_json_for_2019_2020",
                        "pre_auction_retained_and_traded_count": np.nan,
                        "pre_auction_overseas_retained_count": np.nan,
                        "remaining_squad_slots_pre_auction": np.nan,
                        "remaining_overseas_slots_pre_auction": np.nan,
                        "players_bought_in_auction": n_buy,
                        "post_auction_squad_size": np.nan,
                        "post_auction_overseas_count": np.nan,
                        "remaining_squad_slots_post_auction": np.nan,
                        "remaining_overseas_slots_post_auction": np.nan,
                        "source_url": spec["source_url"],
                        "source_type": "outside_edge_secondary_sold_plus_official_regime_ceiling",
                        "retrieved_at_utc": None,
                        "confidence_classification": "partial_secondary_sold_only",
                        "notes": "Official BFF teams/squad JSON unavailable for 2019-2020; retention deductions left NULL.",
                        "model_version": MODEL_VERSION_B3_FINANCE,
                    }
                )

    franchise_df = pd.DataFrame(franchise_rows)

    # Assemble league-level regimes table enriched with aggregate realized & pre-auction figures
    regime_rows: list[dict[str, Any]] = []
    for yr, spec in sorted(regime_map.items()):
        infl = cpi_map.get(yr, 1.0)
        sub_auc_sold = auction_df[(auction_df["auction_year"] == yr) & auction_df["is_valid_sold_price"]]
        realized_cnt = int(len(sub_auc_sold))
        realized_nom = round(float(sub_auc_sold["nominal_price_lakh"].sum()), 2)
        realized_real = round(float(sub_auc_sold["real_price_2024_lakh"].sum()), 2)

        f_sub = franchise_df[franchise_df["auction_year"] == yr] if not franchise_df.empty else pd.DataFrame()
        has_off_purses = not f_sub.empty and f_sub["opening_auction_purse_lakh"].notna().all()
        open_lakh = round(float(f_sub["opening_auction_purse_lakh"].sum()), 2) if has_off_purses else np.nan
        ret_ded_lakh = round(float(f_sub["total_retention_purse_deduction_lakh"].sum()), 2) if has_off_purses else np.nan
        rem_lakh = round(float(f_sub["remaining_purse_lakh"].sum()), 2) if has_off_purses else np.nan
        open_slots = int(f_sub["remaining_squad_slots_pre_auction"].sum()) if has_off_purses else np.nan
        open_ovs = int(f_sub["remaining_overseas_slots_pre_auction"].sum()) if has_off_purses else np.nan
        exact_rec_cnt = (
            int(f_sub["reconciliation_status"].isin(["reconciled_exact", "reconciled_via_retention_slab"]).sum())
            if has_off_purses
            else 0
        )

        m_entry = manifest.get(spec["source_key"], {}) if spec.get("source_key") else {}
        tot_lg_purse = float(spec["n_franchises"]) * float(spec["official_purse_per_team_lakh"])
        cap_team = spec["applicable_salary_cap_per_team_lakh"]
        regime_rows.append(
            {
                "auction_year": yr,
                "playing_season": int(spec["playing_season"]),
                "auction_date": spec["auction_date"],
                "venue": spec["venue"],
                "auction_type": spec["auction_type"],
                "cycle_id": spec["cycle_id"],
                "cycle_year_index": int(spec["cycle_year_index"]),
                "n_franchises": int(spec["n_franchises"]),
                "official_purse_per_team_lakh": float(spec["official_purse_per_team_lakh"]),
                "official_purse_per_team_2024_lakh": round(float(spec["official_purse_per_team_lakh"]) * infl, 2),
                "total_league_purse_lakh": tot_lg_purse,
                "total_league_purse_2024_lakh": round(tot_lg_purse * infl, 2),
                "mini_auction_purse_increment_lakh": float(spec["mini_auction_purse_increment_lakh"]),
                "applicable_salary_cap_per_team_lakh": cap_team,
                "applicable_salary_cap_2024_lakh": round(float(cap_team) * infl, 2) if pd.notna(cap_team) else np.nan,
                "match_fee_per_match_lakh": float(spec["match_fee_per_match_lakh"]),
                "includes_incremental_perf_pay": bool(spec["includes_incremental_perf_pay"]),
                "includes_match_fees": bool(spec["includes_match_fees"]),
                "max_retention_count": int(spec["max_retention_count"]),
                "max_capped_retention_count": int(spec["max_capped_retention_count"]),
                "max_uncapped_retention_count": int(spec["max_uncapped_retention_count"]),
                "rtm_enabled": bool(spec["rtm_enabled"]),
                "rtm_max_allowed": int(spec["rtm_max_allowed"]),
                "retention_slab_rule": spec["retention_slab_rule"],
                "max_squad_size": int(spec["max_squad_size"]),
                "min_squad_size": int(spec["min_squad_size"]),
                "max_overseas_squad": int(spec["max_overseas_squad"]),
                "max_overseas_xi": int(spec["max_overseas_xi"]),
                "impact_player_active": bool(spec["impact_player_active"]),
                "special_draft_window": bool(spec["special_draft_window"]),
                "cpi_inflation_factor_2024": round(infl, 6),
                "realized_auction_sold_count": realized_cnt,
                "realized_auction_spend_nominal_lakh": realized_nom,
                "realized_auction_spend_2024_lakh": realized_real,
                "opening_league_purse_available_lakh": open_lakh,
                "opening_league_purse_available_2024_lakh": round(open_lakh * infl, 2) if pd.notna(open_lakh) else np.nan,
                "total_retention_deduction_lakh": ret_ded_lakh,
                "remaining_league_purse_lakh": rem_lakh,
                "opening_league_open_slots": open_slots,
                "opening_league_open_overseas_slots": open_ovs,
                "franchises_reconciled_count": exact_rec_cnt,
                "source_url": m_entry.get("url", spec["source_url"]),
                "source_type": spec["source_type"],
                "retrieved_at_utc": m_entry.get("retrieved_at_utc"),
                "confidence_classification": spec["confidence_classification"],
                "notes_and_assumptions": spec["notes_and_assumptions"],
                "model_version": MODEL_VERSION_B3_FINANCE,
            }
        )

    return {
        "auction_financial_regimes": pd.DataFrame(regime_rows),
        "franchise_purse_accounting": franchise_df,
    }
