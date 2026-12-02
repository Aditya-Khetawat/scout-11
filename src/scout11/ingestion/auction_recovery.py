"""Official IPLT20 auction data recovery, normalization, and provenance persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from scout11.config import METADATA_DIR, PROCESSED_DIR, RAW_DIR, canonicalize_team
from scout11.ingestion.cricsheet import _load_manifest, download_with_provenance

MODEL_VERSION_AUCTION_RECOVERY = "auction_recovery_v1.1"
IPLT20_BFF_BASE = "https://www.iplt20.com/api/bff/auction"
IPL_FRANCHISE_CODES = ("CSK", "DC", "GT", "KKR", "LSG", "MI", "PBKS", "RR", "RCB", "SRH")

# Verified official auction start dates cross-checked against official IPLT20 details descriptions.
# Note: 2025 BFF `auctionDate` field contains a CMS migration typo ("2026-11-24") while the official
# text explicitly states "November 24 and 25, 2024" in Jeddah, Saudi Arabia.
OFFICIAL_AUCTION_DATE_OVERRIDES: dict[int, tuple[str, str]] = {
    2021: ("2021-02-18", "Chennai"),
    2022: ("2022-02-12", "Bengaluru"),
    2023: ("2022-12-23", "Kochi"),
    2024: ("2023-12-19", "Dubai"),
    2025: ("2024-11-24", "Jeddah"),
    2026: ("2025-12-16", "Abu Dhabi"),
    2027: ("2026-12-16", "Goa"),
}


def download_official_auction_sources(
    seasons: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026, 2027),
    include_squads_for: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026, 2027),
    raw_dir: Path | None = None,
    manifest_path: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download official IPLT20 auction JSON endpoints and regulation HTML with SHA-256 provenance."""
    r_dir = raw_dir or RAW_DIR
    m_path = manifest_path or (METADATA_DIR / "manifest.json")
    entries: dict[str, Any] = {}

    entries["iplt20_regulations_2025_27"] = download_with_provenance(
        url="https://www.iplt20.com/news/article/ipl-governing-council-announces-tata-ipl-player-regulations-2025-27",
        dest_path=r_dir / "iplt20" / "regulations_2025_27.html",
        source_key="iplt20_regulations_2025_27",
        license_name="Official BCCI/IPL public record",
        attribution="IPLT20 Official Website (https://www.iplt20.com)",
        force=force,
        manifest_path=m_path,
    )

    for yr in seasons:
        for ep in ("details", "sold", "unsold", "teams"):
            key = f"iplt20_bff_{yr}_{ep}"
            entries[key] = download_with_provenance(
                url=f"{IPLT20_BFF_BASE}/{yr}/{ep}",
                dest_path=r_dir / "iplt20" / "api" / str(yr) / f"{ep}.json",
                source_key=key,
                license_name="Official BCCI/IPL public API record",
                attribution="IPLT20 Official Auction API (https://www.iplt20.com)",
                force=force,
                manifest_path=m_path,
            )
    for yr in include_squads_for:
        teams_file = r_dir / "iplt20" / "api" / str(yr) / "teams.json"
        if teams_file.exists():
            t_data = json.loads(teams_file.read_text(encoding="utf-8")).get("data", {}).get("teams", [])
            tm_codes = tuple(str(t.get("shortName") or "").strip().upper() for t in t_data if t.get("shortName"))
        else:
            tm_codes = IPL_FRANCHISE_CODES
        for tm in tm_codes:
            key = f"iplt20_bff_{yr}_squad_{tm}"
            entries[key] = download_with_provenance(
                url=f"{IPLT20_BFF_BASE}/{yr}/squad?team={tm}",
                dest_path=r_dir / "iplt20" / "api" / str(yr) / f"squad_{tm}.json",
                source_key=key,
                license_name="Official BCCI/IPL public API record",
                attribution="IPLT20 Official Auction API (https://www.iplt20.com)",
                force=force,
                manifest_path=m_path,
            )
    return entries


def _clean_player_name(name: object) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip()


def _parse_crore_to_lakh(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f * 100.0, 2)


def normalize_official_auction_data(
    seasons: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026, 2027),
    raw_dir: Path | None = None,
    manifest_path: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Normalize cached official IPLT20 JSON snapshots into provenance-tracked record and purse tables."""
    from scout11.engine_b3.audit import link_auction_players

    r_dir = raw_dir or RAW_DIR
    m_path = manifest_path or (METADATA_DIR / "manifest.json")
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    api_dir = r_dir / "iplt20" / "api"
    manifest = _load_manifest(m_path).get("sources", {})

    record_rows: list[dict[str, Any]] = []
    purse_rows: list[dict[str, Any]] = []

    for yr in seasons:
        yd = api_dir / str(yr)
        if not yd.exists():
            continue

        details_path = yd / "details.json"
        details = json.loads(details_path.read_text(encoding="utf-8")).get("data", {}) if details_path.exists() else {}
        raw_cms_date = str(details.get("auctionDate") or "")
        ver_date, ver_venue = OFFICIAL_AUCTION_DATE_OVERRIDES.get(yr, (raw_cms_date, str(details.get("venue") or "")))
        date_correction_note = (
            f"corrected_from_cms_typo:{raw_cms_date}" if raw_cms_date and raw_cms_date != ver_date else "official_exact"
        )

        # 1. Official franchise purse table
        teams_path = yd / "teams.json"
        if teams_path.exists():
            m_entry = manifest.get(f"iplt20_bff_{yr}_teams", {})
            t_list = json.loads(teams_path.read_text(encoding="utf-8")).get("data", {}).get("teams", [])
            for t in t_list:
                purse_rows.append(
                    {
                        "auction_season": yr,
                        "playing_season": yr,
                        "auction_date": ver_date,
                        "auction_venue": ver_venue,
                        "canonical_team": canonicalize_team(str(t.get("shortName") or t.get("name") or "")),
                        "team_name": str(t.get("name") or ""),
                        "iplt20_team_id": str(t.get("id") or ""),
                        "purse_total_lakh": _parse_crore_to_lakh(t.get("purseTotal")),
                        "purse_spent_lakh": _parse_crore_to_lakh(t.get("purseSpent")),
                        "purse_remaining_lakh": _parse_crore_to_lakh(t.get("purseRemaining")),
                        "total_players": int(t.get("totalPlayers") or 0),
                        "players_bought": int(t.get("playersBought") or 0),
                        "capped_players": int(t.get("capped") or 0),
                        "uncapped_players": int(t.get("uncapped") or 0),
                        "overseas_players": int(t.get("overseas") or 0),
                        "source_url": m_entry.get("url", f"{IPLT20_BFF_BASE}/{yr}/teams"),
                        "source_type": "official_iplt20_bff_api",
                        "retrieved_at_utc": m_entry.get("retrieved_at_utc"),
                        "source_sha256": m_entry.get("sha256"),
                        "confidence_tier": "official_primary",
                        "model_version": MODEL_VERSION_AUCTION_RECOVERY,
                    }
                )

        # 2. Official SOLD and UNSOLD auction lots
        for ep, cat in (("sold", "SOLD"), ("unsold", "UNSOLD")):
            ep_path = yd / f"{ep}.json"
            if not ep_path.exists():
                continue
            m_entry = manifest.get(f"iplt20_bff_{yr}_{ep}", {})
            p_list = json.loads(ep_path.read_text(encoding="utf-8")).get("data", {}).get("players", [])
            for p in p_list:
                tm_obj = p.get("soldTeam") or p.get("team") or {}
                tm_short = tm_obj.get("shortName") if isinstance(tm_obj, dict) else None
                can_tm = canonicalize_team(str(tm_short)) if tm_short else None
                if cat == "UNSOLD":
                    can_tm = None
                is_ovs = bool(p.get("isOverseas", False))
                nat_raw = str(p.get("nationality") or ("Overseas" if is_ovs else "India"))
                record_rows.append(
                    {
                        "iplt20_player_id": str(p.get("id") or ""),
                        "cricviz_id": str(p.get("cricvizId") or "") or None,
                        "player_name": _clean_player_name(p.get("displayName")),
                        "age_at_auction": float(p["age"]) if p.get("age") is not None else None,
                        "auction_season": yr,
                        "playing_season": yr,
                        "auction_date": ver_date,
                        "date_provenance_note": date_correction_note,
                        "auction_venue": ver_venue,
                        "record_category": cat,
                        "raw_status": str(p.get("status") or ""),
                        "raw_squad_status": str(p.get("squadStatus") or ("unsold" if cat == "UNSOLD" else "")),
                        "acquisition_type": "auction",
                        "canonical_team": can_tm,
                        "nationality": "Overseas" if is_ovs else "Indian",
                        "nationality_country": nat_raw,
                        "is_overseas": is_ovs,
                        "capped_status": "capped" if bool(p.get("capped")) else "uncapped",
                        "rtm_used": bool(p.get("rtmUsed", False)),
                        "auction_role": str(p.get("role") or "Unknown"),
                        "base_price_lakh": _parse_crore_to_lakh(p.get("basePrice")),
                        "final_price_lakh": _parse_crore_to_lakh(p.get("winningBid")) if cat == "SOLD" else None,
                        "retention_price_lakh": None,
                        "source": f"iplt20_official_{yr}_{ep}",
                        "source_url": m_entry.get("url", f"{IPLT20_BFF_BASE}/{yr}/{ep}"),
                        "source_type": "official_iplt20_bff_api",
                        "retrieved_at_utc": m_entry.get("retrieved_at_utc"),
                        "source_sha256": m_entry.get("sha256"),
                        "confidence_tier": "official_primary",
                        "model_version": MODEL_VERSION_AUCTION_RECOVERY,
                    }
                )

        # 3. Official retained & traded players from franchise squads (kept strictly separate from SOLD!)
        for tm in IPL_FRANCHISE_CODES:
            sq_path = yd / f"squad_{tm}.json"
            if not sq_path.exists():
                continue
            m_entry = manifest.get(f"iplt20_bff_{yr}_squad_{tm}", {})
            sq_list = json.loads(sq_path.read_text(encoding="utf-8")).get("data", {}).get("players", [])
            for p in sq_list:
                sq_st = str(p.get("squadStatus") or "").lower()
                if sq_st == "new":
                    continue  # Already captured deterministically from official SOLD list
                cat = "RETAINED_EXPLICIT" if sq_st == "retained" else ("TRADED" if sq_st == "traded" else "NON_AUCTION")
                is_ovs = bool(p.get("isOverseas", False))
                nat_raw = str(p.get("nationality") or ("Overseas" if is_ovs else "India"))
                ret_lakh = _parse_crore_to_lakh(p.get("winningBid"))
                record_rows.append(
                    {
                        "iplt20_player_id": str(p.get("id") or ""),
                        "cricviz_id": str(p.get("cricvizId") or "") or None,
                        "player_name": _clean_player_name(p.get("displayName")),
                        "age_at_auction": float(p["age"]) if p.get("age") is not None else None,
                        "auction_season": yr,
                        "playing_season": yr,
                        "auction_date": ver_date,
                        "date_provenance_note": date_correction_note,
                        "auction_venue": ver_venue,
                        "record_category": cat,
                        "raw_status": str(p.get("status") or ""),
                        "raw_squad_status": sq_st,
                        "acquisition_type": sq_st,
                        "canonical_team": canonicalize_team(tm),
                        "nationality": "Overseas" if is_ovs else "Indian",
                        "nationality_country": nat_raw,
                        "is_overseas": is_ovs,
                        "capped_status": "capped" if bool(p.get("capped")) else "uncapped",
                        "rtm_used": bool(p.get("rtmUsed", False)),
                        "auction_role": str(p.get("role") or "Unknown"),
                        "base_price_lakh": None,
                        "final_price_lakh": None,
                        "retention_price_lakh": ret_lakh,
                        "source": f"iplt20_official_{yr}_squad_{tm}",
                        "source_url": m_entry.get("url", f"{IPLT20_BFF_BASE}/{yr}/squad?team={tm}"),
                        "source_type": "official_iplt20_bff_api",
                        "retrieved_at_utc": m_entry.get("retrieved_at_utc"),
                        "source_sha256": m_entry.get("sha256"),
                        "confidence_tier": "official_primary",
                        "model_version": MODEL_VERSION_AUCTION_RECOVERY,
                    }
                )

    rec_df = pd.DataFrame(record_rows)
    if not rec_df.empty:
        rec_df = link_auction_players(
            rec_df,
            name_col="player_name",
            oe_id_col=None,
            team_col="canonical_team",
            year_col="auction_season",
            raw_dir=r_dir,
            db_path=target_db,
        )
        # Reorder cleanly with player_id first
        cols = ["player_id", "identity_link_tier", "ambiguous_identity_flag", "manual_review_reason"] + [
            c
            for c in rec_df.columns
            if c not in ("player_id", "identity_link_tier", "ambiguous_identity_flag", "manual_review_reason")
        ]
        rec_df = rec_df[cols].sort_values(
            ["auction_season", "record_category", "final_price_lakh", "retention_price_lakh"],
            ascending=[True, True, False, False],
            na_position="last",
        ).reset_index(drop=True)

    purse_df = pd.DataFrame(purse_rows)
    if not purse_df.empty:
        purse_df = purse_df.sort_values(["auction_season", "canonical_team"]).reset_index(drop=True)

    return {
        "auction_official_records": rec_df,
        "auction_official_team_purses": purse_df,
    }
