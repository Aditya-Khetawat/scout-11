"""Auction data standardization, identity linkage, CPI normalization, and empirical runs-per-win."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from scout11.config import METADATA_DIR, PROCESSED_DIR, RAW_DIR, canonicalize_team

MODEL_VERSION_ENGINE_B3 = "engine_b3_v1.0"


def _norm_name(name: object) -> str:
    if name is None or pd.isna(name):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[.\-']", " ", str(name).lower())).strip()


def load_cpi_factors(raw_dir: Path | None = None, base_year: int = 2024) -> pd.DataFrame:
    """Load India CPI factors and extend transparently to 2026 via trailing CAGR."""
    r_dir = raw_dir or RAW_DIR
    cpi_path = r_dir / "outside_edge" / "india_cpi.csv"
    if cpi_path.exists():
        df = pd.read_csv(cpi_path).sort_values("year").reset_index(drop=True)
        df["year"] = df["year"].astype(int)
        df["cpi"] = pd.to_numeric(df["cpi"], errors="coerce")
        df["is_cpi_extrapolated"] = False
    else:
        # Fallback synthetic table solely for isolated tests lacking outside_edge CSV
        df = pd.DataFrame(
            {
                "year": list(range(2016, 2026)),
                "cpi": [141.6, 146.4, 151.7, 156.4, 166.5, 175.3, 187.0, 197.2, 206.0, 214.0],
                "is_cpi_extrapolated": [False] * 10,
            }
        )

    base_row = df[df["year"] == base_year]
    base_cpi = float(base_row["cpi"].iloc[0]) if not base_row.empty else float(df["cpi"].iloc[-1])

    max_yr = int(df["year"].max())
    if max_yr < 2026 and len(df) >= 2:
        prev_cpi = float(df["cpi"].iloc[-2])
        last_cpi = float(df["cpi"].iloc[-1])
        growth = np.clip(last_cpi / max(prev_cpi, 1e-6), 1.01, 1.12)
        extra_rows = []
        cur = last_cpi
        for yr in range(max_yr + 1, 2027):
            cur = cur * growth
            extra_rows.append({"year": yr, "cpi": round(cur, 2), "is_cpi_extrapolated": True})
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    df["inflation_factor_2024"] = base_cpi / df["cpi"]
    return df[["year", "cpi", "inflation_factor_2024", "is_cpi_extrapolated"]].copy()


def link_auction_players(
    df: pd.DataFrame,
    name_col: str = "player_name",
    oe_id_col: str | None = "player_id",
    team_col: str | None = "team",
    year_col: str | None = "year",
    raw_dir: Path | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Resolve auction player names deterministically to canonical Cricsheet player_id."""
    r_dir = raw_dir or RAW_DIR
    oe_dir = r_dir / "outside_edge"
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")

    reg_cric = (
        pd.read_csv(oe_dir / "ipl_cricsheet_registry.csv")
        if (oe_dir / "ipl_cricsheet_registry.csv").exists()
        else pd.DataFrame(columns=["ipl_name", "cricsheet_id"])
    )
    aliases_oe = (
        pd.read_csv(oe_dir / "name_aliases.csv")
        if (oe_dir / "name_aliases.csv").exists()
        else pd.DataFrame(columns=["auction_name", "performance_name"])
    )
    verified_aliases_path = METADATA_DIR / "auction_player_aliases.csv"
    verified_aliases_df = (
        pd.read_csv(verified_aliases_path)
        if verified_aliases_path.exists()
        else pd.DataFrame(columns=["auction_name", "canonical_player_id"])
    )
    people_csv = r_dir / "cricsheet" / "people.csv"

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        wh_players = con.execute("SELECT player_id, register_name, unique_name FROM players").fetchdf()
        wh_aliases = con.execute("SELECT DISTINCT player_id, alias_name FROM player_aliases").fetchdf()
        ipl_pids = set(
            con.execute("SELECT DISTINCT player_id FROM player_match_appearances WHERE competition='ipl'")
            .fetchdf()["player_id"]
            .astype(str)
        )
        all_comp_pids = set(
            con.execute("SELECT DISTINCT player_id FROM player_match_appearances")
            .fetchdf()["player_id"]
            .astype(str)
        )
        # Historical (player_id, season, canonical_team) exclusively from Cricsheet deliveries
        pt = con.execute(
            """
            SELECT DISTINCT d.season, d.batter_id AS player_id, d.batting_team AS raw_team
            FROM deliveries d WHERE d.competition = 'ipl'
            UNION
            SELECT DISTINCT d.season, d.bowler_id AS player_id, d.bowling_team AS raw_team
            FROM deliveries d WHERE d.competition = 'ipl'
            """
        ).fetchdf()
    finally:
        con.close()

    if people_csv.exists():
        ppl = pd.read_csv(people_csv, usecols=["identifier", "name", "unique_name"]).rename(
            columns={"identifier": "player_id", "name": "register_name"}
        )
        wh_players = pd.concat([wh_players, ppl], ignore_index=True).drop_duplicates(subset=["player_id"])

    known_wh_pids = set(wh_players["player_id"].astype(str))
    verified_alias_map = {
        _norm_name(r.auction_name): str(r.canonical_player_id).strip()
        for r in verified_aliases_df.itertuples()
        if _norm_name(r.auction_name) and str(r.canonical_player_id).strip() in known_wh_pids
    }

    pt["team_c"] = pt["raw_team"].map(canonicalize_team) if not pt.empty else pd.Series(dtype=str)
    # Strictly allow historical verification for seasons <= target year only if team+year needed for disambiguation
    pid_team_seasons: dict[tuple[str, str], set[str]] = {}
    for pid, yr_s, tm_c in zip(pt["player_id"], pt["season"].astype(str), pt["team_c"]):
        pid_team_seasons.setdefault((str(pid), str(tm_c)), set()).add(yr_s)

    # Use only auction_name -> performance_name mapping (avoid player_registry.csv multi-person merges like Rinku/Ravi or Axar/Ansh)
    reg_map = {_norm_name(k): str(v).strip() for k, v in zip(reg_cric["ipl_name"], reg_cric["cricsheet_id"]) if _norm_name(k)}
    auc_to_perf = {
        _norm_name(r.auction_name): _norm_name(r.performance_name)
        for r in aliases_oe.itertuples()
        if _norm_name(r.auction_name) and _norm_name(r.performance_name)
    }

    cand_map: dict[str, set[str]] = {}
    pid_names: dict[str, set[str]] = {}
    pid_primary_name: dict[str, str] = {}
    for df_s, id_c, nm_c in [
        (wh_players, "player_id", "unique_name"),
        (wh_players, "player_id", "register_name"),
        (wh_aliases, "player_id", "alias_name"),
        (reg_cric, "cricsheet_id", "ipl_name"),
    ]:
        for pid, nm in zip(df_s[id_c], df_s[nm_c].fillna("")):
            pid_s = str(pid).strip()
            n = _norm_name(nm)
            if n and pid_s:
                cand_map.setdefault(n, set()).add(pid_s)
                pid_names.setdefault(pid_s, set()).add(n)
                if pid_s not in pid_primary_name and df_s is wh_players:
                    pid_primary_name[pid_s] = n

    unambig = {k: next(iter(v)) for k, v in cand_map.items() if len(v) == 1}
    init_last_wh: dict[tuple[str, str], set[str]] = {}
    init_last_ipl: dict[tuple[str, str], set[str]] = {}
    for pid in all_comp_pids:
        for nm in pid_names.get(pid, ()):
            toks = nm.split()
            if len(toks) >= 2:
                key = (toks[0][0], toks[-1])
                init_last_wh.setdefault(key, set()).add(pid)
                if pid in ipl_pids:
                    init_last_ipl.setdefault(key, set()).add(pid)

    # Track prior IPL seasons count per player for established-star vs minimum-price rookie conflict guard
    pid_all_seasons: dict[str, set[str]] = {}
    for (p_s, _), yrs in pid_team_seasons.items():
        pid_all_seasons.setdefault(p_s, set()).update(yrs)

    def _first_token_compatible(auc_tokens: list[str], cand_pid: str) -> bool:
        """Reject initial+surname match when Cricsheet's spelled-out first name contradicts the auction name."""
        auc_first = auc_tokens[0]
        p_nm = pid_primary_name.get(cand_pid, "")
        p_toks = p_nm.split()
        if len(p_toks) < 2:
            return True
        cric_first = p_toks[0]
        # If Cricsheet uses a full first name (>= 4 chars), require exact prefix/equality, not just 1st letter
        if len(cric_first) >= 4 and len(auc_first) >= 4:
            return cric_first == auc_first or cric_first.startswith(auc_first) or auc_first.startswith(cric_first)
        return True

    def _passes_star_rookie_guard(row_obj: pd.Series, cand_pid: str, yr_s: str | None, tm_c: str | None) -> bool:
        """Prevent uncapped low-price debutants (<= 40L on another franchise) from colliding with established stars."""
        if yr_s is None:
            return True
        prior_seas = [s for s in pid_all_seasons.get(cand_pid, set()) if s < yr_s]
        if len(prior_seas) >= 2 and tm_c and tm_c != "-":
            ever_played_team_on_or_before = any(s <= yr_s for s in pid_team_seasons.get((cand_pid, tm_c), set()))
            fin_p = pd.to_numeric(row_obj.get("final_price_lakh"), errors="coerce")
            if not ever_played_team_on_or_before and pd.notna(fin_p) and float(fin_p) <= 50.0:
                return False
        return True

    resolved_ids: list[str | None] = []
    tiers: list[str] = []
    ambig_flags: list[bool] = []
    review_reasons: list[str | None] = []

    for idx in range(len(df)):
        row = df.iloc[idx]
        raw_nm = _norm_name(row[name_col])
        cands = [raw_nm] if raw_nm else []
        if raw_nm in auc_to_perf:
            cands.append(auc_to_perf[raw_nm])
        seen = list(dict.fromkeys(c for c in cands if c))

        found_id: str | None = None
        tier = "unresolved"
        is_ambig = False
        reason: str | None = None

        if raw_nm in verified_alias_map:
            found_id, tier = verified_alias_map[raw_nm], "tier0_verified_alias"
        if found_id is None:
            for c in seen:
                if c in reg_map:
                    found_id, tier = reg_map[c], "tier1_cric_registry"
                    break
        if found_id is None:
            for c in seen:
                if c in unambig:
                    found_id, tier = unambig[c], "tier2_people_unambig"
                    break
        if found_id is None:
            tm_raw = row[team_col] if team_col and team_col in df.columns and pd.notna(row[team_col]) else None
            tm_c = canonicalize_team(str(tm_raw)) if tm_raw else None
            yr_s = str(int(row[year_col])) if year_col and year_col in df.columns and pd.notna(row[year_col]) else None
            for c in seen:
                toks = c.split()
                if len(toks) >= 2:
                    key = (toks[0][0], toks[-1])
                    ipl_hits = [p for p in init_last_ipl.get(key, set()) if _first_token_compatible(toks, p)]
                    wh_hits = [p for p in init_last_wh.get(key, set()) if _first_token_compatible(toks, p)]
                    if tm_c and tm_c != "-" and yr_s:
                        tm_hits = [
                            p for p in wh_hits
                            if any(s <= yr_s for s in pid_team_seasons.get((p, tm_c), set()))
                        ]
                        if len(tm_hits) == 1:
                            found_id, tier = tm_hits[0], "tier3_init_surname_prior_team"
                            break
                        if len(tm_hits) > 1:
                            is_ambig = True
                            reason = "multiple_prior_team_initial_matches"
                    if len(ipl_hits) == 1 and _passes_star_rookie_guard(row, ipl_hits[0], yr_s, tm_c):
                        found_id, tier = ipl_hits[0], "tier4_init_surname_ipl_unique"
                        break
                    if len(wh_hits) == 1 and _passes_star_rookie_guard(row, wh_hits[0], yr_s, tm_c):
                        found_id, tier = wh_hits[0], "tier5_init_surname_t20_unique"
                        break
                    if len(wh_hits) > 1 and reason is None:
                        is_ambig = True
                        reason = "multiple_cricsheet_candidates"
                if c in cand_map and len(cand_map[c]) > 1 and reason is None:
                    is_ambig = True
                    reason = "multiple_exact_name_matches"

        if found_id is None and reason is None:
            reason = "not_in_cricsheet_register"

        resolved_ids.append(found_id)
        tiers.append(tier)
        ambig_flags.append(is_ambig)
        review_reasons.append(reason)

    out = df.copy()
    out["player_id"] = resolved_ids
    out["identity_link_tier"] = tiers
    out["ambiguous_identity_flag"] = ambig_flags
    out["manual_review_reason"] = review_reasons

    # Final same-year homonym collision scrubber: if a tier3/tier4/tier5 heuristic ID collides in the same year
    # with another row holding a different normalized name (e.g., Tier1 Axar Patel vs Ansh Patel), drop the heuristic match.
    if year_col and year_col in out.columns:
        out["tmp_norm_nm"] = out[name_col].map(_norm_name)
        tier_rank = {
            "tier0_verified_alias": 0,
            "tier1_cric_registry": 1,
            "tier2_people_unambig": 2,
            "tier3_init_surname_prior_team": 3,
            "tier4_init_surname_ipl_unique": 4,
            "tier5_init_surname_t20_unique": 5,
            "unresolved": 9,
        }
        out["tmp_tr"] = out["identity_link_tier"].map(tier_rank).fillna(9)
        yr_pid_best = (
            out[out["player_id"].notna()]
            .sort_values("tmp_tr")
            .groupby([year_col, "player_id"])
            .first()[["tmp_norm_nm", "tmp_tr"]]
            .to_dict(orient="index")
        )
        drop_mask = []
        for r in out.itertuples():
            if pd.isna(r.player_id):
                drop_mask.append(False)
                continue
            yr_val = getattr(r, year_col)
            best = yr_pid_best.get((yr_val, r.player_id))
            if best and r.tmp_tr >= 3 and best["tmp_norm_nm"] != r.tmp_norm_nm:
                drop_mask.append(True)
            else:
                drop_mask.append(False)
        out.loc[drop_mask, "player_id"] = None
        out.loc[drop_mask, "identity_link_tier"] = "unresolved_homonym_guard"
        out.loc[drop_mask, "ambiguous_identity_flag"] = True
        out.loc[drop_mask, "manual_review_reason"] = "same_year_homonym_collision"
        out = out.drop(columns=["tmp_norm_nm", "tmp_tr"])

    return out


def build_auction_training_data(
    raw_dir: Path | None = None,
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Standardize auction, retention, unsold, and non-auction acquisitions with CPI and spend context."""
    r_dir = raw_dir or RAW_DIR
    oe_dir = r_dir / "outside_edge"
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")

    cpi_df = load_cpi_factors(raw_dir=r_dir, base_year=2024)

    frames: list[pd.DataFrame] = []

    # 1. Recovered official IPLT20 records (2024, 2025, 2026) when cached locally under raw_dir/iplt20/api
    from scout11.ingestion.auction_recovery import normalize_official_auction_data

    official_tables = normalize_official_auction_data(
        seasons=(2024, 2025, 2026),
        raw_dir=r_dir,
        db_path=target_db,
    )
    official_df = official_tables.get("auction_official_records", pd.DataFrame())
    official_seasons: set[int] = set()
    if not official_df.empty:
        official_seasons = set(official_df["auction_season"].dropna().astype(int).unique().tolist())
        off_norm = pd.DataFrame(
            {
                "player_id": official_df["player_id"],
                "oe_player_id": None,
                "iplt20_player_id": official_df["iplt20_player_id"],
                "cricviz_id": official_df["cricviz_id"],
                "player_name": official_df["player_name"],
                "auction_year": official_df["auction_season"].astype(int),
                "auction_season": official_df["auction_season"].astype(int),
                "playing_season": official_df["playing_season"].astype(int),
                "auction_date": official_df["auction_date"],
                "canonical_team": official_df["canonical_team"],
                "record_category": official_df["record_category"],
                "acquisition_type": official_df["acquisition_type"],
                "source": official_df["source"],
                "source_url": official_df["source_url"],
                "source_type": official_df["source_type"],
                "retrieved_at_utc": official_df["retrieved_at_utc"],
                "confidence_tier": official_df["confidence_tier"],
                "dataset_origin": "iplt20_official_api",
                "auction_role": official_df["auction_role"],
                "nationality": official_df["nationality"],
                "capped_status": official_df["capped_status"],
                "rtm_used": official_df["rtm_used"],
                "base_price_lakh": pd.to_numeric(official_df["base_price_lakh"], errors="coerce"),
                "nominal_price_lakh": np.where(
                    official_df["record_category"] == "SOLD",
                    pd.to_numeric(official_df["final_price_lakh"], errors="coerce"),
                    np.where(
                        official_df["record_category"].isin(["RETAINED_EXPLICIT", "TRADED"]),
                        pd.to_numeric(official_df["retention_price_lakh"], errors="coerce"),
                        np.nan,
                    ),
                ),
                "retention_price_lakh": pd.to_numeric(official_df["retention_price_lakh"], errors="coerce"),
                "is_valid_sold_price": official_df["record_category"].eq("SOLD")
                & pd.to_numeric(official_df["final_price_lakh"], errors="coerce").gt(0),
                "identity_link_tier": official_df["identity_link_tier"],
                "ambiguous_identity_flag": official_df["ambiguous_identity_flag"],
                "manual_review_reason": official_df["manual_review_reason"],
            }
        )
        frames.append(off_norm)

    # 2. Legacy outside_edge auction_all_years for seasons not superseded by verified official records
    auc_path = oe_dir / "auction_all_years.parquet"
    if auc_path.exists():
        auc = pd.read_parquet(auc_path).copy()
        auc = auc.rename(columns={"player_id": "oe_player_id"})
        auc["auction_year"] = pd.to_numeric(auc["year"], errors="coerce").astype(int)
        if official_seasons:
            auc = auc[~auc["auction_year"].isin(official_seasons)].copy()
        if not auc.empty:
            auc["canonical_team"] = auc["team"].map(lambda x: canonicalize_team(str(x)) if pd.notna(x) and str(x) != "-" else None)

            def _classify_status(row: pd.Series) -> str:
                st = str(row.get("status", "")).upper()
                src = str(row.get("source", "")).lower()
                if st == "SOLD":
                    return "SOLD"
                if st == "UNSOLD":
                    return "UNSOLD"
                if st == "RETAINED":
                    return "RETAINED_INFERRED" if "inferred" in src else "RETAINED_EXPLICIT"
                return "UNKNOWN"

            auc["record_category"] = auc.apply(_classify_status, axis=1)
            raw_final = pd.to_numeric(auc["final_price_lakh"], errors="coerce")
            auc["nominal_price_lakh"] = np.where(
                auc["record_category"].isin(["SOLD", "RETAINED_EXPLICIT", "RETAINED_INFERRED"]) & (raw_final > 0),
                raw_final,
                np.nan,
            )
            auc["retention_price_lakh"] = np.where(
                auc["record_category"].isin(["RETAINED_EXPLICIT", "RETAINED_INFERRED"]),
                auc["nominal_price_lakh"],
                np.nan,
            )
            auc["base_price_lakh"] = pd.to_numeric(auc["base_price_lakh"], errors="coerce")
            auc["is_valid_sold_price"] = auc["record_category"].eq("SOLD") & auc["nominal_price_lakh"].notna()
            auc["auction_role"] = auc["role"].fillna("Unknown").astype(str)
            auc["nationality"] = auc["nationality"].fillna("Unknown").astype(str)
            auc["dataset_origin"] = "auction_all_years"
            auc["auction_season"] = auc["auction_year"]
            auc["playing_season"] = auc["auction_year"]
            auc["auction_date"] = None
            auc["iplt20_player_id"] = None
            auc["cricviz_id"] = None
            auc["capped_status"] = "unknown"
            auc["rtm_used"] = False
            auc["source_url"] = "https://raw.githubusercontent.com/outside-edge/ipl_auction/master/data/acquisitions/auction_all_years.parquet"
            auc["source_type"] = "outside_edge_secondary_parquet"
            auc["retrieved_at_utc"] = None
            auc["confidence_tier"] = "secondary_reference"

            # Enrich missing 2021-2023 base_price_lakh and capped_status from official cached sold.json without changing rows/prices
            off_lookup: dict[tuple[int, str], tuple[str, float | None, bool]] = {}
            for hist_yr in (2021, 2022, 2023):
                sold_json = r_dir / "iplt20" / "api" / str(hist_yr) / "sold.json"
                if not sold_json.exists():
                    continue
                for p in json.loads(sold_json.read_text(encoding="utf-8")).get("data", {}).get("players", []):
                    nm_k = _norm_name(p.get("displayName"))
                    if nm_k:
                        bp_v = float(p["basePrice"]) * 100.0 if p.get("basePrice") is not None else None
                        cap_s = "capped" if bool(p.get("capped")) else "uncapped"
                        off_lookup[(hist_yr, nm_k)] = (cap_s, bp_v, bool(p.get("rtmUsed", False)))
            if off_lookup:
                caps_out, base_out, rtm_out = [], auc["base_price_lakh"].tolist(), []
                for idx_r, row_r in enumerate(auc.itertuples()):
                    k = (int(row_r.auction_year), _norm_name(row_r.player_name))
                    hit = off_lookup.get(k)
                    if hit and str(row_r.record_category) == "SOLD":
                        caps_out.append(hit[0])
                        if pd.isna(base_out[idx_r]) and hit[1] is not None:
                            base_out[idx_r] = round(hit[1], 2)
                        rtm_out.append(hit[2])
                    else:
                        caps_out.append("unknown")
                        rtm_out.append(False)
                auc["capped_status"] = caps_out
                auc["base_price_lakh"] = base_out
                auc["rtm_used"] = rtm_out

            auc = link_auction_players(
                auc,
                name_col="player_name",
                oe_id_col="oe_player_id",
                team_col="canonical_team",
                year_col="auction_year",
                raw_dir=r_dir,
                db_path=target_db,
            )
            frames.append(
                auc[
                    [
                        "player_id",
                        "oe_player_id",
                        "iplt20_player_id",
                        "cricviz_id",
                        "player_name",
                        "auction_year",
                        "auction_season",
                        "playing_season",
                        "auction_date",
                        "canonical_team",
                        "record_category",
                        "acquisition_type",
                        "source",
                        "source_url",
                        "source_type",
                        "retrieved_at_utc",
                        "confidence_tier",
                        "dataset_origin",
                        "auction_role",
                        "nationality",
                        "capped_status",
                        "rtm_used",
                        "base_price_lakh",
                        "nominal_price_lakh",
                        "retention_price_lakh",
                        "is_valid_sold_price",
                        "identity_link_tier",
                        "ambiguous_identity_flag",
                        "manual_review_reason",
                    ]
                ]
            )

    naq_path = oe_dir / "non_auction_acquisitions.csv"
    if naq_path.exists():
        naq = pd.read_csv(naq_path).rename(columns={"player": "player_name"})
        naq["auction_year"] = pd.to_numeric(naq["year"], errors="coerce").astype(int)
        naq["auction_season"] = naq["auction_year"]
        naq["playing_season"] = naq["auction_year"]
        naq["auction_date"] = None
        naq["oe_player_id"] = None
        naq["iplt20_player_id"] = None
        naq["cricviz_id"] = None
        naq["canonical_team"] = None
        naq["record_category"] = "NON_AUCTION"
        naq["acquisition_type"] = "non_auction"
        naq["source"] = "non_auction_acquisitions"
        naq["source_url"] = "https://raw.githubusercontent.com/outside-edge/ipl_auction/master/data/acquisitions/non_auction_acquisitions.csv"
        naq["source_type"] = "outside_edge_secondary_csv"
        naq["retrieved_at_utc"] = None
        naq["confidence_tier"] = "secondary_reference"
        naq["dataset_origin"] = "non_auction_acquisitions"
        naq["auction_role"] = "Unknown"
        naq["nationality"] = "Unknown"
        naq["capped_status"] = "unknown"
        naq["rtm_used"] = False
        naq["base_price_lakh"] = np.nan
        naq["nominal_price_lakh"] = np.nan
        naq["retention_price_lakh"] = np.nan
        naq["is_valid_sold_price"] = False
        naq = link_auction_players(
            naq,
            name_col="player_name",
            oe_id_col=None,
            team_col=None,
            year_col="auction_year",
            raw_dir=r_dir,
            db_path=target_db,
        )
        frames.append(
            naq[
                [
                    "player_id",
                    "oe_player_id",
                    "iplt20_player_id",
                    "cricviz_id",
                    "player_name",
                    "auction_year",
                    "auction_season",
                    "playing_season",
                    "auction_date",
                    "canonical_team",
                    "record_category",
                    "acquisition_type",
                    "source",
                    "source_url",
                    "source_type",
                    "retrieved_at_utc",
                    "confidence_tier",
                    "dataset_origin",
                    "auction_role",
                    "nationality",
                    "capped_status",
                    "rtm_used",
                    "base_price_lakh",
                    "nominal_price_lakh",
                    "retention_price_lakh",
                    "is_valid_sold_price",
                    "identity_link_tier",
                    "ambiguous_identity_flag",
                    "manual_review_reason",
                ]
            ]
        )

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out = out.merge(cpi_df, left_on="auction_year", right_on="year", how="left").drop(columns=["year"])
    out["inflation_factor_2024"] = out["inflation_factor_2024"].fillna(1.0)
    out["real_price_2024_lakh"] = np.where(
        out["nominal_price_lakh"].notna(),
        out["nominal_price_lakh"] * out["inflation_factor_2024"],
        np.nan,
    )
    out["log_real_price"] = np.where(
        out["real_price_2024_lakh"].notna() & (out["real_price_2024_lakh"] > 0),
        np.log1p(out["real_price_2024_lakh"]),
        np.nan,
    )

    # Season-level IPL auction market index (computed from SOLD prices per season relative to 2023 baseline)
    sold_sub = out[out["is_valid_sold_price"]]
    if not sold_sub.empty:
        yr_stats = (
            sold_sub.groupby("auction_year")
            .agg(
                season_sold_count=("nominal_price_lakh", "size"),
                season_sold_median_lakh=("nominal_price_lakh", "median"),
                season_sold_mean_lakh=("nominal_price_lakh", "mean"),
                season_sold_real_mean_2024=("real_price_2024_lakh", "mean"),
            )
            .reset_index()
        )
        ref_2023 = float(
            yr_stats.loc[yr_stats["auction_year"] == 2023, "season_sold_mean_lakh"].iloc[0]
        ) if (yr_stats["auction_year"] == 2023).any() else float(yr_stats["season_sold_mean_lakh"].median())
        yr_stats["market_index_to_2023"] = np.where(
            yr_stats["season_sold_mean_lakh"] > 0,
            ref_2023 / yr_stats["season_sold_mean_lakh"],
            1.0,
        )
        out = out.merge(yr_stats, on="auction_year", how="left")
    else:
        out["season_sold_count"] = 0
        out["season_sold_median_lakh"] = np.nan
        out["season_sold_mean_lakh"] = np.nan
        out["season_sold_real_mean_2024"] = np.nan
        out["market_index_to_2023"] = 1.0

    # Mark mega-auction cycles strictly by year
    mega_years = {2011, 2014, 2018, 2022, 2025}
    out["is_mega_auction_cycle"] = out["auction_year"].isin(mega_years).astype(int)
    out["model_version"] = MODEL_VERSION_ENGINE_B3
    return out.sort_values(["auction_year", "record_category", "nominal_price_lakh"], ascending=[True, True, False]).reset_index(drop=True)


def compute_empirical_runs_per_win(
    cutoff_season: str | None = None,
    db_path: Path | None = None,
    min_games: int = 8,
    default_rpw: float = 80.0,
) -> dict[str, float]:
    """Estimate IPL runs-per-marginal-win chronologically from historical match run differentials."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        filter_sql = " AND season < ?" if cutoff_season is not None else ""
        params = [cutoff_season] if cutoff_season is not None else []
        m = con.execute(
            f"""
            SELECT match_id, season, canonical_team1, canonical_team2, canonical_winner
            FROM matches
            WHERE competition = 'ipl'
              AND canonical_winner IS NOT NULL
              AND COALESCE(outcome_type, '') != 'no result'
              {filter_sql};
            """,
            params,
        ).fetchdf()
        d = con.execute(
            f"""
            SELECT match_id, season, batting_team, SUM(runs_total) AS runs
            FROM deliveries
            WHERE competition = 'ipl' AND NOT is_super_over
            {filter_sql}
            GROUP BY 1, 2, 3;
            """,
            params,
        ).fetchdf()
    finally:
        con.close()

    if m.empty or d.empty:
        return {"runs_per_win": default_rpw, "n_team_seasons": 0.0, "r2": 0.0}

    d["team"] = d["batting_team"].map(canonicalize_team)
    d = d.groupby(["season", "match_id", "team"])["runs"].sum().reset_index()

    j = m.merge(d, left_on=["season", "match_id", "canonical_team1"], right_on=["season", "match_id", "team"], how="inner").rename(columns={"runs": "r1"}).drop(columns=["team"])
    j = j.merge(d, left_on=["season", "match_id", "canonical_team2"], right_on=["season", "match_id", "team"], how="inner").rename(columns={"runs": "r2"}).drop(columns=["team"])
    if j.empty:
        return {"runs_per_win": default_rpw, "n_team_seasons": 0.0, "r2": 0.0}

    t1 = j[["season", "canonical_team1", "r1", "r2", "canonical_winner"]].rename(columns={"canonical_team1": "team", "r1": "rf", "r2": "ra"})
    t2 = j[["season", "canonical_team2", "r2", "r1", "canonical_winner"]].rename(columns={"canonical_team2": "team", "r2": "rf", "r1": "ra"})
    ts_all = pd.concat([t1, t2], ignore_index=True)
    ts_all["win"] = (ts_all["team"] == ts_all["canonical_winner"]).astype(int)
    ts = ts_all.groupby(["season", "team"]).agg(games=("win", "size"), wins=("win", "sum"), rf=("rf", "sum"), ra=("ra", "sum")).reset_index()
    ts = ts[ts["games"] >= min_games].copy()
    if len(ts) < 6:
        return {"runs_per_win": default_rpw, "n_team_seasons": float(len(ts)), "r2": 0.0}

    ts["run_diff"] = ts["rf"] - ts["ra"]
    ts["wins_above_500"] = ts["wins"] - 0.5 * ts["games"]
    denom = float(np.sum(ts["run_diff"] ** 2))
    if denom <= 0:
        return {"runs_per_win": default_rpw, "n_team_seasons": float(len(ts)), "r2": 0.0}

    slope = float(np.sum(ts["run_diff"] * ts["wins_above_500"]) / denom)
    rpw = float(np.clip(1.0 / max(slope, 1e-4), 50.0, 120.0)) if slope > 0 else default_rpw
    ss_tot = float(np.sum(ts["wins_above_500"] ** 2))
    r2 = float(1.0 - np.sum((ts["wins_above_500"] - slope * ts["run_diff"]) ** 2) / ss_tot) if ss_tot > 0 else 0.0
    return {"runs_per_win": round(rpw, 2), "n_team_seasons": float(len(ts)), "r2": round(r2, 4)}
