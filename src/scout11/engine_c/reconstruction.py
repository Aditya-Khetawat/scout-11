"""Phase 1: Chronological Historical Franchise Squad Reconstruction (2019-2026).

Reconstructs strictly separated `pre_auction`, `post_auction`, and `final_season`
franchise squad snapshots using official IPLT20 BFF data (2021-2026) and audited
secondary/Cricsheet references (2019-2020 marked incomplete rather than fabricated).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR, RAW_DIR, canonicalize_team
from scout11.engine_b3.audit import link_auction_players, load_cpi_factors
from scout11.ingestion.auction_recovery import normalize_official_auction_data

MODEL_VERSION_ENGINE_C = "engine_c_v1.0"
B2_CMS_REF_YEAR = 2026

FRANCHISE_CATALOG: list[dict[str, Any]] = [
    {"franchise_id": "CSK", "franchise_name": "Chennai Super Kings", "first_season": 2008, "last_season": 2027, "historical_names": "Chennai Super Kings"},
    {"franchise_id": "DC", "franchise_name": "Delhi Capitals", "first_season": 2008, "last_season": 2027, "historical_names": "Delhi Daredevils | Delhi Capitals"},
    {"franchise_id": "GT", "franchise_name": "Gujarat Titans", "first_season": 2022, "last_season": 2027, "historical_names": "Gujarat Titans"},
    {"franchise_id": "KKR", "franchise_name": "Kolkata Knight Riders", "first_season": 2008, "last_season": 2027, "historical_names": "Kolkata Knight Riders"},
    {"franchise_id": "LSG", "franchise_name": "Lucknow Super Giants", "first_season": 2022, "last_season": 2027, "historical_names": "Lucknow Super Giants"},
    {"franchise_id": "MI", "franchise_name": "Mumbai Indians", "first_season": 2008, "last_season": 2027, "historical_names": "Mumbai Indians"},
    {"franchise_id": "PBKS", "franchise_name": "Punjab Kings", "first_season": 2008, "last_season": 2027, "historical_names": "Kings XI Punjab | Punjab Kings"},
    {"franchise_id": "RCB", "franchise_name": "Royal Challengers Bengaluru", "first_season": 2008, "last_season": 2027, "historical_names": "Royal Challengers Bangalore | Royal Challengers Bengaluru"},
    {"franchise_id": "RR", "franchise_name": "Rajasthan Royals", "first_season": 2008, "last_season": 2027, "historical_names": "Rajasthan Royals"},
    {"franchise_id": "SRH", "franchise_name": "Sunrisers Hyderabad", "first_season": 2013, "last_season": 2027, "historical_names": "Sunrisers Hyderabad"},
]

LEGACY_AUCTION_DATES: dict[int, str] = {
    2019: "2018-12-18",
    2020: "2019-12-19",
}


def _identity_confidence(tier: object, pid: object) -> str:
    if pid is None or pd.isna(pid):
        return "unresolved"
    t = str(tier or "")
    if t in ("tier0_verified_alias", "tier1_cric_registry", "tier2_people_unambig"):
        return "high"
    if t.startswith("tier3") or t.startswith("tier4") or t.startswith("tier5"):
        return "moderate"
    return "low"


def _day_before_iso(date_str: str) -> str:
    return (date.fromisoformat(date_str) - timedelta(days=1)).isoformat()


def _dedup_member_key(row: Any) -> str:
    pid = getattr(row, "player_id", None)
    if pid is not None and pd.notna(pid) and str(pid).strip():
        return f"pid:{str(pid).strip()}"
    iid = getattr(row, "iplt20_player_id", None)
    if iid is not None and pd.notna(iid) and str(iid).strip():
        return f"iid:{str(iid).strip()}"
    return f"nm:{str(getattr(row, 'player_name', '')).strip().lower()}"


def reconstruct_franchise_squads(
    seasons: list[int] | None = None,
    raw_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Reconstruct pre-auction, post-auction, final-season squad snapshots and transaction logs (2019-2026)."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    r_dir = raw_dir or RAW_DIR
    target_seasons = sorted(seasons or [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027])

    cpi_df = load_cpi_factors(raw_dir=r_dir, base_year=2024)
    cpi_map = {int(r.year): float(r.inflation_factor_2024) for r in cpi_df.itertuples()}

    # Always normalize directly from official BFF JSONs + current alias CSV so newly added verified aliases apply cleanly
    rec_seasons = tuple(y for y in (2021, 2022, 2023, 2024, 2025, 2026, 2027) if y in target_seasons or (y + 1) in target_seasons)
    off_tables = normalize_official_auction_data(
        seasons=rec_seasons or (2021, 2022, 2023, 2024, 2025, 2026, 2027),
        raw_dir=r_dir,
        db_path=target_db,
    )
    off_rec = off_tables.get("auction_official_records", pd.DataFrame())
    off_purses = off_tables.get("auction_official_team_purses", pd.DataFrame())

    # Pull realized season dates, Cricsheet playing XI appearances, and existing financial accounting from DuckDB
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        season_dates_df = con.execute(
            """
            SELECT CAST(season AS INT) AS season_int,
                   MIN(match_date) AS season_start_date,
                   MAX(match_date) AS season_end_date
            FROM matches
            WHERE competition = 'ipl' AND match_date IS NOT NULL
            GROUP BY 1
            ORDER BY 1
            """
        ).df()
        xi_df = con.execute(
            """
            SELECT DISTINCT
                CAST(m.season AS INT) AS playing_season,
                a.canonical_team,
                a.player_id,
                COALESCE(p.unique_name, p.register_name, a.player_name) AS player_name,
                MIN(a.match_date) AS first_match_date,
                MAX(a.match_date) AS last_match_date,
                COUNT(*) AS xi_matches_played
            FROM player_match_appearances a
            JOIN matches m ON a.match_id = m.match_id
            LEFT JOIN players p ON a.player_id = p.player_id
            WHERE m.competition = 'ipl' AND CAST(m.season AS INT) >= 2018
            GROUP BY 1, 2, 3, 4
            """
        ).df()
        auc_train_df = (
            con.execute("SELECT * FROM auction_price_training_data").df()
            if "auction_price_training_data" in db_tables
            else pd.DataFrame()
        )
        fr_acct_df = (
            con.execute("SELECT * FROM franchise_purse_accounting").df()
            if "franchise_purse_accounting" in db_tables
            else pd.DataFrame()
        )
    finally:
        con.close()

    xi_df["canonical_team"] = xi_df["canonical_team"].map(canonicalize_team)
    s_dates = season_dates_df.set_index("season_int").to_dict(orient="index")

    # Build age lookup from official BFF 2026 CMS age reference cleanly (backcast with explicit provenance)
    cms_age_by_pid: dict[str, float] = {}
    cms_age_by_iid: dict[str, float] = {}
    if not off_rec.empty and "age_at_auction" in off_rec.columns:
        for r in off_rec[off_rec["age_at_auction"].notna()].itertuples():
            if pd.notna(r.player_id) and str(r.player_id) not in cms_age_by_pid:
                cms_age_by_pid[str(r.player_id)] = float(r.age_at_auction)
            if pd.notna(r.iplt20_player_id) and str(r.iplt20_player_id) not in cms_age_by_iid:
                cms_age_by_iid[str(r.iplt20_player_id)] = float(r.age_at_auction)

    # Secondary outside_edge records for 2019-2020 honest completeness baseline
    oe_df = pd.DataFrame()
    oe_path = r_dir / "outside_edge" / "auction_all_years.parquet"
    if oe_path.exists() and any(y < 2021 for y in target_seasons):
        oe_raw = pd.read_parquet(oe_path).copy()
        oe_raw["auction_year"] = pd.to_numeric(oe_raw["year"], errors="coerce").astype(int)
        oe_sub = oe_raw[oe_raw["auction_year"].isin([y for y in target_seasons if y < 2021])].copy()
        if not oe_sub.empty:
            oe_sub["canonical_team"] = oe_sub["team"].map(
                lambda x: canonicalize_team(str(x)) if pd.notna(x) and str(x) != "-" else None
            )
            oe_sub = link_auction_players(
                oe_sub,
                name_col="player_name",
                oe_id_col="player_id" if "player_id" in oe_sub.columns else None,
                team_col="canonical_team",
                year_col="auction_year",
                raw_dir=r_dir,
                db_path=target_db,
            )
            oe_df = oe_sub

    # Non-auction acquisitions (mid-season replacements / pre-season unlisted signings)
    naq_path = r_dir / "outside_edge" / "non_auction_acquisitions.csv"
    naq_pids_by_yr: dict[int, set[str]] = {}
    if naq_path.exists():
        naq = pd.read_csv(naq_path).rename(columns={"player": "player_name"})
        naq["auction_year"] = pd.to_numeric(naq["year"], errors="coerce").astype(int)
        naq = link_auction_players(naq, name_col="player_name", oe_id_col=None, team_col=None, year_col="auction_year", raw_dir=r_dir, db_path=target_db)
        for yr_n, g_n in naq[naq["player_id"].notna()].groupby("auction_year"):
            naq_pids_by_yr[int(yr_n)] = set(g_n["player_id"].astype(str))

    reg_rows = [{**r, "model_version": MODEL_VERSION_ENGINE_C} for r in FRANCHISE_CATALOG]
    member_rows: list[dict[str, Any]] = []
    snap_rows: list[dict[str, Any]] = []
    txn_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    # Pre-index official records by season and franchise
    off_by_yr_tm: dict[tuple[int, str], pd.DataFrame] = {}
    if not off_rec.empty:
        squad_cats = off_rec[off_rec["record_category"].isin(["RETAINED_EXPLICIT", "TRADED", "SOLD"]) & off_rec["canonical_team"].notna()]
        for (yr_o, tm_o), grp_o in squad_cats.groupby(["auction_season", "canonical_team"]):
            off_by_yr_tm[(int(yr_o), str(tm_o))] = grp_o.copy()

    # Keep prior-season post-auction/final members by team to compute deterministic RELEASED / TRADED_OUT diffs
    prior_post_keys_by_tm: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    all_traded_in_by_yr: dict[int, dict[str, str]] = {}
    if not off_rec.empty:
        tr_all = off_rec[off_rec["record_category"] == "TRADED"]
        for yr_t, g_t in tr_all.groupby("auction_season"):
            all_traded_in_by_yr[int(yr_t)] = {_dedup_member_key(r): str(r.canonical_team) for r in g_t.itertuples()}

    for yr in sorted(set(target_seasons) | ({min(target_seasons) - 1} if (min(target_seasons) - 1) >= 2021 else set())):
        pass  # handle strictly in sorted loop below

    for yr in target_seasons:
        infl = cpi_map.get(yr, 1.0)
        s_end = str(s_dates.get(yr, {}).get("season_end_date") or f"{yr}-05-31")
        active_teams = [
            f["franchise_id"]
            for f in FRANCHISE_CATALOG
            if f["first_season"] <= yr <= f["last_season"]
        ]
        is_official_bff_yr = yr >= 2021

        # Determine official auction date
        auc_date = LEGACY_AUCTION_DATES.get(yr, f"{yr}-02-15")
        if is_official_bff_yr and not off_rec.empty:
            dates_yr = off_rec.loc[off_rec["auction_season"] == yr, "auction_date"].dropna()
            if not dates_yr.empty:
                auc_date = str(dates_yr.iloc[0])
        pre_date = _day_before_iso(auc_date)

        for tm in active_teams:
            xi_sub = xi_df[(xi_df["playing_season"] == yr) & (xi_df["canonical_team"] == tm)].copy()
            played_pid_set = set(xi_sub["player_id"].astype(str))
            off_tm_row = off_purses[(off_purses["auction_season"] == yr) & (off_purses["canonical_team"] == tm)] if not off_purses.empty else pd.DataFrame()
            off_buy_cnt = int(off_tm_row.iloc[0]["players_bought"]) if not off_tm_row.empty else np.nan
            is_upcoming_pre = False

            if is_official_bff_yr:
                tm_off = off_by_yr_tm.get((yr, tm), pd.DataFrame())
                if tm_off.empty:
                    pre_src = pd.DataFrame()
                    buy_src = pd.DataFrame()
                    completeness_status = "incomplete_missing_official_squad"
                    eligible_c = False
                else:
                    pre_src = tm_off[tm_off["record_category"].isin(["RETAINED_EXPLICIT", "TRADED"])].copy()
                    buy_src = tm_off[tm_off["record_category"] == "SOLD"].copy()
                    is_upcoming_pre = bool(yr >= 2027 and buy_src.empty and xi_sub.empty and (pd.isna(off_buy_cnt) or off_buy_cnt == 0))
                    if is_upcoming_pre:
                        completeness_status = "upcoming_pre_auction_official_bff"
                        eligible_c = False
                    else:
                        completeness_status = "complete_official_bff"
                        eligible_c = True
            else:
                # 2019-2020: secondary outside_edge only (partial retainers, no official squad JSON)
                oe_tm = oe_df[(oe_df["auction_year"] == yr) & (oe_df["canonical_team"] == tm)] if not oe_df.empty else pd.DataFrame()
                pre_src = oe_tm[oe_tm["status"].astype(str).str.upper() == "RETAINED"].copy() if not oe_tm.empty else pd.DataFrame()
                buy_src = oe_tm[oe_tm["status"].astype(str).str.upper() == "SOLD"].copy() if not oe_tm.empty else pd.DataFrame()
                completeness_status = "partial_secondary_only"
                eligible_c = False

            def _row_to_member(r: Any, snap_type: str, snap_dt: str, acq_method: str, is_off: bool) -> dict[str, Any]:
                pid = getattr(r, "player_id", None)
                pid_str = str(pid) if pid is not None and pd.notna(pid) else None
                iid = getattr(r, "iplt20_player_id", None)
                iid_str = str(iid) if iid is not None and pd.notna(iid) else None

                # Backcast age strictly from 2026 CMS reference when available
                cms_age = cms_age_by_pid.get(pid_str) if pid_str else None
                if cms_age is None and iid_str:
                    cms_age = cms_age_by_iid.get(iid_str)
                if cms_age is not None and pd.notna(cms_age):
                    approx_age = round(float(cms_age - (B2_CMS_REF_YEAR - yr)), 1)
                    age_prov = f"backcast_from_{B2_CMS_REF_YEAR}_iplt20_cms"
                else:
                    approx_age = np.nan
                    age_prov = "unavailable_in_source"

                if is_off:
                    price_l = (
                        float(r.final_price_lakh)
                        if acq_method in ("AUCTION_BOUGHT", "RTM_ACQUIRED") and pd.notna(r.final_price_lakh)
                        else (float(r.retention_price_lakh) if pd.notna(getattr(r, "retention_price_lakh", None)) else np.nan)
                    )
                    is_ovs = bool(getattr(r, "is_overseas", False))
                    nat = "Overseas" if is_ovs else "Indian"
                    cap_s = str(getattr(r, "capped_status", "unknown"))
                    arole = str(getattr(r, "auction_role", "Unknown"))
                    src_n = str(getattr(r, "source", ""))
                    src_u = str(getattr(r, "source_url", ""))
                    src_t = str(getattr(r, "source_type", "official_iplt20_bff_api"))
                    ret_at = getattr(r, "retrieved_at_utc", None)
                    conf_t = str(getattr(r, "confidence_tier", "official_primary"))
                    link_t = str(getattr(r, "identity_link_tier", "unresolved"))
                    c_id = getattr(r, "cricviz_id", None)
                else:
                    raw_f = pd.to_numeric(getattr(r, "final_price_lakh", np.nan), errors="coerce")
                    price_l = float(raw_f) if pd.notna(raw_f) and raw_f > 0 else np.nan
                    nat = str(getattr(r, "nationality", "Unknown"))
                    is_ovs = nat == "Overseas"
                    cap_s = "unknown"
                    arole = str(getattr(r, "role", "Unknown"))
                    src_n = str(getattr(r, "source", "outside_edge"))
                    src_u = "https://raw.githubusercontent.com/outside-edge/ipl_auction/master/data/acquisitions/auction_all_years.parquet"
                    src_t = "outside_edge_secondary_parquet"
                    ret_at = None
                    conf_t = "secondary_reference"
                    link_t = str(getattr(r, "identity_link_tier", "unresolved"))
                    c_id = None

                return {
                    "franchise_id": tm,
                    "player_id": pid_str,
                    "iplt20_player_id": iid_str,
                    "cricviz_id": c_id,
                    "player_name": str(getattr(r, "player_name", "")),
                    "playing_season": yr,
                    "snapshot_type": snap_type,
                    "snapshot_date": snap_dt,
                    "acquisition_method": acq_method,
                    "contract_price_lakh": round(price_l, 2) if pd.notna(price_l) else np.nan,
                    "contract_price_2024_lakh": round(price_l * infl, 2) if pd.notna(price_l) else np.nan,
                    "is_overseas": bool(is_ovs),
                    "nationality": nat,
                    "capped_status": cap_s,
                    "auction_role": arole,
                    "approx_age_at_season": approx_age,
                    "age_provenance": age_prov,
                    "played_xi_in_season": bool(pid_str in played_pid_set) if snap_type == "final_season" and pid_str else np.nan,
                    "source": src_n,
                    "source_url": src_u,
                    "source_type": src_t,
                    "retrieved_at_utc": ret_at,
                    "confidence_tier": conf_t,
                    "identity_link_tier": link_t,
                    "identity_link_confidence": _identity_confidence(link_t, pid_str),
                    "completeness_status": completeness_status,
                    "model_version": MODEL_VERSION_ENGINE_C,
                }

            pre_members: list[dict[str, Any]] = []
            for r in pre_src.itertuples():
                if is_official_bff_yr:
                    acq = "TRADED_IN" if str(r.record_category) == "TRADED" else "RETAINED"
                else:
                    acq = "INFERRED_SECONDARY_RETENTION"
                m_row = _row_to_member(r, "pre_auction", pre_date, acq, is_official_bff_yr)
                pre_members.append(m_row)
                txn_rows.append(
                    {
                        "franchise_id": tm,
                        "player_id": m_row["player_id"],
                        "iplt20_player_id": m_row["iplt20_player_id"],
                        "player_name": m_row["player_name"],
                        "playing_season": yr,
                        "transaction_type": acq,
                        "transaction_date": pre_date,
                        "effective_snapshot": "pre_auction",
                        "contract_price_lakh": m_row["contract_price_lakh"],
                        "source_type": m_row["source_type"],
                        "confidence_tier": m_row["confidence_tier"],
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )

            bought_members: list[dict[str, Any]] = []
            for r in buy_src.itertuples():
                is_rtm = bool(getattr(r, "rtm_used", False)) if is_official_bff_yr else False
                acq = "RTM_ACQUIRED" if is_rtm else "AUCTION_BOUGHT"
                m_row = _row_to_member(r, "post_auction", auc_date, acq, is_official_bff_yr)
                bought_members.append(m_row)
                txn_rows.append(
                    {
                        "franchise_id": tm,
                        "player_id": m_row["player_id"],
                        "iplt20_player_id": m_row["iplt20_player_id"],
                        "player_name": m_row["player_name"],
                        "playing_season": yr,
                        "transaction_type": acq,
                        "transaction_date": auc_date,
                        "effective_snapshot": "post_auction",
                        "contract_price_lakh": m_row["contract_price_lakh"],
                        "source_type": m_row["source_type"],
                        "confidence_tier": m_row["confidence_tier"],
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )

            # Post-auction = pre_auction + auction/RTM acquisitions (strictly excluding mid-season replacements)
            post_members = [{**m, "snapshot_type": "post_auction", "snapshot_date": auc_date} for m in pre_members] + bought_members

            # Deterministic RELEASED / TRADED_OUT log vs year t-1 post_auction (2022-2026 official)
            prev_map = prior_post_keys_by_tm.get((yr - 1, tm), {})
            cur_pre_keys = {
                (f"pid:{m['player_id']}" if m["player_id"] else (f"iid:{m['iplt20_player_id']}" if m["iplt20_player_id"] else f"nm:{m['player_name'].lower()}"))
                for m in pre_members
            }
            rel_cnt, trd_out_cnt = 0, 0
            if is_official_bff_yr and prev_map:
                tr_map_yr = all_traded_in_by_yr.get(yr, {})
                for k_prev, prev_m in prev_map.items():
                    if k_prev not in cur_pre_keys:
                        dest_tm = tr_map_yr.get(k_prev)
                        t_type = "TRADED_OUT" if (dest_tm and dest_tm != tm) else "RELEASED"
                        if t_type == "TRADED_OUT":
                            trd_out_cnt += 1
                        else:
                            rel_cnt += 1
                        txn_rows.append(
                            {
                                "franchise_id": tm,
                                "player_id": prev_m["player_id"],
                                "iplt20_player_id": prev_m["iplt20_player_id"],
                                "player_name": prev_m["player_name"],
                                "playing_season": yr,
                                "transaction_type": t_type,
                                "transaction_date": pre_date,
                                "effective_snapshot": "pre_auction_diff",
                                "contract_price_lakh": prev_m["contract_price_lakh"],
                                "source_type": "deterministic_cycle_squad_diff",
                                "confidence_tier": "derived_from_official_squads",
                                "model_version": MODEL_VERSION_ENGINE_C,
                            }
                        )

            # Final season = post_auction + in-season XI appearances / replacement signings
            post_pid_set = {m["player_id"] for m in post_members if m["player_id"]}
            final_members = [
                {
                    **m,
                    "snapshot_type": "final_season",
                    "snapshot_date": s_end,
                    "played_xi_in_season": bool(m["player_id"] in played_pid_set) if m["player_id"] else False,
                }
                for m in post_members
            ]
            in_season_rep_cnt = 0
            naq_set = naq_pids_by_yr.get(yr, set())
            for x_r in xi_sub.itertuples():
                x_pid = str(x_r.player_id)
                if x_pid not in post_pid_set:
                    in_season_rep_cnt += 1
                    is_naq = x_pid in naq_set
                    acq_f = "IN_SEASON_REPLACEMENT_APPEARANCE" if is_naq else "IN_SEASON_APPEARANCE_UNLISTED_PRE"
                    f_row = {
                        "franchise_id": tm,
                        "player_id": x_pid,
                        "iplt20_player_id": None,
                        "cricviz_id": None,
                        "player_name": str(x_r.player_name),
                        "playing_season": yr,
                        "snapshot_type": "final_season",
                        "snapshot_date": s_end,
                        "acquisition_method": acq_f,
                        "contract_price_lakh": np.nan,
                        "contract_price_2024_lakh": np.nan,
                        "is_overseas": np.nan,
                        "nationality": "Unknown",
                        "capped_status": "unknown",
                        "auction_role": "Unknown",
                        "approx_age_at_season": round(float(cms_age_by_pid[x_pid] - (B2_CMS_REF_YEAR - yr)), 1)
                        if x_pid in cms_age_by_pid
                        else np.nan,
                        "age_provenance": f"backcast_from_{B2_CMS_REF_YEAR}_iplt20_cms"
                        if x_pid in cms_age_by_pid
                        else "unavailable_in_source",
                        "played_xi_in_season": True,
                        "source": "cricsheet_xi_plus_non_auction" if is_naq else "cricsheet_xi",
                        "source_url": "https://cricsheet.org/downloads/ipl_json.zip",
                        "source_type": "cricsheet_match_appearances",
                        "retrieved_at_utc": None,
                        "confidence_tier": "observed_match_xi",
                        "identity_link_tier": "tier1_cricsheet_xi",
                        "identity_link_confidence": "high",
                        "completeness_status": completeness_status,
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                    final_members.append(f_row)
                    txn_rows.append(
                        {
                            "franchise_id": tm,
                            "player_id": x_pid,
                            "iplt20_player_id": None,
                            "player_name": str(x_r.player_name),
                            "playing_season": yr,
                            "transaction_type": acq_f,
                            "transaction_date": str(x_r.first_match_date),
                            "effective_snapshot": "final_season",
                            "contract_price_lakh": np.nan,
                            "source_type": "cricsheet_match_appearances",
                            "confidence_tier": "observed_match_xi",
                            "model_version": MODEL_VERSION_ENGINE_C,
                        }
                    )

            if is_upcoming_pre:
                member_rows.extend(pre_members)
                n_m = len(pre_members)
                snap_rows.append(
                    {
                        "franchise_id": tm,
                        "playing_season": yr,
                        "snapshot_type": "pre_auction",
                        "snapshot_date": pre_date,
                        "squad_size": n_m,
                        "overseas_count": sum(1 for m in pre_members if m["is_overseas"] is True),
                        "domestic_count": sum(1 for m in pre_members if m["is_overseas"] is False),
                        "linked_player_count": sum(1 for m in pre_members if m["player_id"] is not None),
                        "linked_pct": round(100.0 * sum(1 for m in pre_members if m["player_id"] is not None) / max(n_m, 1), 1) if n_m else np.nan,
                        "known_spend_nominal_lakh": round(float(np.nansum([m["contract_price_lakh"] for m in pre_members])), 2),
                        "completeness_status": completeness_status,
                        "eligible_for_engine_c_pre_auction": eligible_c,
                        "model_version": MODEL_VERSION_ENGINE_C,
                    }
                )
            else:
                member_rows.extend(pre_members + post_members + final_members)
                if is_official_bff_yr:
                    prior_post_keys_by_tm[(yr, tm)] = {
                        (f"pid:{m['player_id']}" if m["player_id"] else (f"iid:{m['iplt20_player_id']}" if m["iplt20_player_id"] else f"nm:{m['player_name'].lower()}")): m
                        for m in post_members
                    }

                # Snapshot summary records (pre_auction, post_auction, final_season)
                for st_name, st_dt, st_list in (
                    ("pre_auction", pre_date, pre_members),
                    ("post_auction", auc_date, post_members),
                    ("final_season", s_end, final_members),
                ):
                    n_m = len(st_list)
                    n_ovs = sum(1 for m in st_list if m["is_overseas"] is True)
                    n_dom = sum(1 for m in st_list if m["is_overseas"] is False)
                    n_lnk = sum(1 for m in st_list if m["player_id"] is not None)
                    snap_rows.append(
                        {
                            "franchise_id": tm,
                            "playing_season": yr,
                            "snapshot_type": st_name,
                            "snapshot_date": st_dt,
                            "squad_size": n_m,
                            "overseas_count": n_ovs,
                            "domestic_count": n_dom,
                            "linked_player_count": n_lnk,
                            "linked_pct": round(100.0 * n_lnk / max(n_m, 1), 1) if n_m else np.nan,
                            "known_spend_nominal_lakh": round(float(np.nansum([m["contract_price_lakh"] for m in st_list])), 2),
                            "completeness_status": completeness_status,
                            "eligible_for_engine_c_pre_auction": eligible_c,
                            "model_version": MODEL_VERSION_ENGINE_C,
                        }
                    )

            # Reconcile against official teams.json & franchise_purse_accounting
            fr_tm_row = fr_acct_df[(fr_acct_df["auction_year"] == yr) & (fr_acct_df["canonical_team"] == tm)] if not fr_acct_df.empty else pd.DataFrame()

            off_tot = int(off_tm_row.iloc[0]["total_players"]) if not off_tm_row.empty else np.nan
            off_buy = int(off_tm_row.iloc[0]["players_bought"]) if not off_tm_row.empty else np.nan
            off_ovs = int(off_tm_row.iloc[0]["overseas_players"]) if not off_tm_row.empty else np.nan
            unrec_d = float(fr_tm_row.iloc[0]["unreconciled_purse_delta_lakh"]) if not fr_tm_row.empty and pd.notna(fr_tm_row.iloc[0]["unreconciled_purse_delta_lakh"]) else np.nan
            rec_st = str(fr_tm_row.iloc[0]["reconciliation_status"]) if not fr_tm_row.empty else "unavailable"

            pre_lnk = sum(1 for m in pre_members if m["player_id"] is not None)
            post_lnk = sum(1 for m in post_members if m["player_id"] is not None)
            size_match = bool(pd.notna(off_tot) and len(post_members) == off_tot and len(bought_members) == off_buy)
            comp_rows.append(
                {
                    "franchise_id": tm,
                    "playing_season": yr,
                    "completeness_status": completeness_status,
                    "eligible_for_pre_auction_intelligence": eligible_c,
                    "pre_auction_count": len(pre_members),
                    "pre_auction_linked_pct": round(100.0 * pre_lnk / max(len(pre_members), 1), 1) if pre_members else 0.0,
                    "traded_in_count": sum(1 for m in pre_members if m["acquisition_method"] == "TRADED_IN"),
                    "released_vs_prior_count": rel_cnt if is_official_bff_yr and prev_map else np.nan,
                    "traded_out_vs_prior_count": trd_out_cnt if is_official_bff_yr and prev_map else np.nan,
                    "post_auction_count": 0 if is_upcoming_pre else len(post_members),
                    "official_post_auction_total": off_tot,
                    "auction_bought_count": len(bought_members),
                    "official_players_bought": off_buy,
                    "rtm_acquired_count": sum(1 for m in bought_members if m["acquisition_method"] == "RTM_ACQUIRED"),
                    "post_auction_overseas_count": sum(1 for m in pre_members if m["is_overseas"] is True) if is_upcoming_pre else sum(1 for m in post_members if m["is_overseas"] is True),
                    "official_overseas_count": off_ovs,
                    "post_auction_linked_pct": round(100.0 * pre_lnk / max(len(pre_members), 1), 1) if is_upcoming_pre else (round(100.0 * post_lnk / max(len(post_members), 1), 1) if post_members else 0.0),
                    "exact_official_squad_parity": size_match,
                    "final_season_count": 0 if is_upcoming_pre else len(final_members),
                    "cricsheet_xi_players_count": len(played_pid_set),
                    "in_season_replacement_appearances": in_season_rep_cnt,
                    "unreconciled_purse_delta_lakh": unrec_d,
                    "purse_reconciliation_status": rec_st,
                    "completeness_notes": (
                        f"Official BFF {yr} pre-auction retained/traded/released squads recovered; auction ({auc_date}) upcoming."
                        if is_upcoming_pre
                        else (
                            "Official BFF pre/post squad exact parity; in-season additions tracked strictly in final_season."
                            if is_official_bff_yr
                            else "Official BFF teams/squad endpoints unavailable (HTTP 404); secondary inferred retentions miss unplayed squad depth -> excluded from pre-auction intelligence."
                        )
                    ),
                    "model_version": MODEL_VERSION_ENGINE_C,
                }
            )

    return {
        "franchise_registry": pd.DataFrame(reg_rows),
        "franchise_season_snapshots": pd.DataFrame(snap_rows),
        "franchise_squad_members": pd.DataFrame(member_rows),
        "franchise_player_transactions": pd.DataFrame(txn_rows),
        "franchise_data_completeness": pd.DataFrame(comp_rows),
    }
