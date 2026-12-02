"""Reproducible Cricsheet & reference dataset ingestion and normalization."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from scout11.config import (
    COMPETITIONS,
    CRICSHEET_PEOPLE_URL,
    METADATA_DIR,
    NON_BOWLER_WICKET_KINDS,
    OUTSIDE_EDGE_FILES,
    PROCESSED_DIR,
    RAW_DIR,
    canonicalize_team,
    over_to_phase,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {"sources": {}}


def _save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def download_with_provenance(
    url: str,
    dest_path: Path,
    source_key: str,
    license_name: str,
    attribution: str,
    force: bool = False,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Download a source file locally if missing (or forced) and record provenance metadata."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path or (METADATA_DIR / "manifest.json")
    manifest = _load_manifest(m_path)

    if dest_path.exists() and not force and source_key in manifest["sources"]:
        return manifest["sources"][source_key]

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        resp = client.get(url)
        resp.raise_for_status()
        dest_path.write_bytes(resp.content)
        headers = resp.headers

    entry = {
        "source_key": source_key,
        "url": url,
        "local_path": str(dest_path),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "last_modified": headers.get("last-modified"),
        "etag": headers.get("etag"),
        "bytes": dest_path.stat().st_size,
        "sha256": _sha256_file(dest_path),
        "license": license_name,
        "attribution": attribution,
    }
    manifest["sources"][source_key] = entry
    _save_manifest(m_path, manifest)
    return entry


def download_all_sources(
    competitions: list[str],
    include_outside_edge: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Download Cricsheet people register, requested competition zips, and auction reference files."""
    entries: dict[str, Any] = {}
    entries["cricsheet_people"] = download_with_provenance(
        url=CRICSHEET_PEOPLE_URL,
        dest_path=RAW_DIR / "cricsheet" / "people.csv",
        source_key="cricsheet_people",
        license_name="ODC-By",
        attribution="Cricsheet (https://cricsheet.org/)",
        force=force,
    )
    for comp in competitions:
        if comp not in COMPETITIONS:
            raise ValueError(f"Unknown competition '{comp}'. Available: {sorted(COMPETITIONS)}")
        spec = COMPETITIONS[comp]
        entries[f"cricsheet_{comp}"] = download_with_provenance(
            url=spec.url,
            dest_path=RAW_DIR / "cricsheet" / f"{comp}_json.zip",
            source_key=f"cricsheet_{comp}",
            license_name=spec.license_name,
            attribution=spec.attribution,
            force=force,
        )
    if include_outside_edge:
        for fname, url in OUTSIDE_EDGE_FILES.items():
            entries[f"outside_edge_{fname}"] = download_with_provenance(
                url=url,
                dest_path=RAW_DIR / "outside_edge" / fname,
                source_key=f"outside_edge_{fname}",
                license_name="Open-source reference (verify repo LICENSE)",
                attribution="outside-edge/ipl_auction (https://github.com/outside-edge/ipl_auction)",
                force=force,
            )
    return entries


def build_players_table(people_csv: Path) -> pl.DataFrame:
    """Normalize Cricsheet people.csv into a canonical players DataFrame."""
    df = pl.read_csv(people_csv, infer_schema=False)
    rename_map = {"identifier": "player_id", "name": "register_name"}
    existing_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(existing_renames)
    keep_cols = [
        c
        for c in [
            "player_id",
            "register_name",
            "unique_name",
            "key_bcci",
            "key_bcci_2",
            "key_cricbuzz",
            "key_cricheroes",
            "key_crichq",
            "key_cricinfo",
            "key_cricinfo_2",
            "key_cricinfo_3",
            "key_cricketarchive",
            "key_nvplay",
            "key_opta",
        ]
        if c in df.columns
    ]
    return df.select(keep_cols).unique(subset=["player_id"], keep="first")


def _normalize_season(raw_season: Any, match_date: str | None) -> str:
    if raw_season is not None:
        s = str(raw_season).strip()
        if "/" in s and match_date:
            return match_date[:4]
        return s
    if match_date:
        return match_date[:4]
    return "unknown"


def parse_match_json(
    match_data: dict[str, Any],
    match_id: str,
    competition: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse one Cricsheet match JSON object into normalized rows.

    Returns (match_row, delivery_rows, appearance_rows, alias_rows).
    """
    info = match_data.get("info", {})
    dates = info.get("dates") or []
    match_date = str(dates[0]) if dates else None
    season = _normalize_season(info.get("season"), match_date)
    teams = info.get("teams") or []
    team1 = teams[0] if len(teams) > 0 else None
    team2 = teams[1] if len(teams) > 1 else None
    outcome = info.get("outcome") or {}
    toss = info.get("toss") or {}
    registry_people: dict[str, str] = (info.get("registry") or {}).get("people") or {}

    def resolve_pid(name: str | None) -> str | None:
        if name is None:
            return None
        pid = registry_people.get(name)
        if pid:
            return pid
        # Deterministic fallback ID flagged with prefix so missing registry entries are auditable
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
        return f"unreg_{digest}"

    innings_list = match_data.get("innings") or []
    has_super_over = any(bool(inn.get("super_over")) for inn in innings_list)

    outcome_by = outcome.get("by") or {}
    if outcome.get("winner"):
        outcome_type = "winner"
        if "runs" in outcome_by:
            outcome_margin = f"{outcome_by['runs']} runs"
        elif "wickets" in outcome_by:
            outcome_margin = f"{outcome_by['wickets']} wickets"
        else:
            outcome_margin = None
    else:
        outcome_type = outcome.get("result") or "unknown"
        outcome_margin = None

    match_row = {
        "match_id": match_id,
        "competition": competition,
        "season": season,
        "raw_season": str(info.get("season")) if info.get("season") is not None else None,
        "match_date": match_date,
        "match_type": info.get("match_type"),
        "gender": info.get("gender"),
        "venue": info.get("venue"),
        "city": info.get("city"),
        "team1": team1,
        "team2": team2,
        "canonical_team1": canonicalize_team(team1),
        "canonical_team2": canonicalize_team(team2),
        "toss_winner": toss.get("winner"),
        "canonical_toss_winner": canonicalize_team(toss.get("winner")),
        "toss_decision": toss.get("decision"),
        "winner": outcome.get("winner"),
        "canonical_winner": canonicalize_team(outcome.get("winner")),
        "outcome_type": outcome_type,
        "outcome_margin": outcome_margin,
        "eliminator": outcome.get("eliminator"),
        "balls_per_over": int(info.get("balls_per_over", 6)),
        "overs_limit": int(info.get("overs", 20)) if info.get("overs") is not None else 20,
        "has_super_over": has_super_over,
        "event_name": (info.get("event") or {}).get("name"),
        "event_stage": (info.get("event") or {}).get("stage"),
    }

    alias_rows: list[dict[str, Any]] = []
    for raw_name, pid in registry_people.items():
        alias_rows.append(
            {
                "player_id": pid,
                "alias_name": raw_name,
                "competition": competition,
                "source": "cricsheet_match_registry",
            }
        )

    batted_ids: set[str] = set()
    bowled_ids: set[str] = set()
    fielded_ids: set[str] = set()
    delivery_rows: list[dict[str, Any]] = []

    for inn_idx, inn in enumerate(innings_list, start=1):
        batting_team = inn.get("team")
        bowling_team = team2 if batting_team == team1 else team1
        is_super_over = bool(inn.get("super_over", False))
        target = inn.get("target") or {}
        target_runs = target.get("runs")

        cum_runs = 0
        cum_wickets = 0
        legal_ball_count = 0

        for over_obj in inn.get("overs") or []:
            over_idx = int(over_obj.get("over", 0))
            phase = "super_over" if is_super_over else over_to_phase(over_idx)

            for ball_seq, d in enumerate(over_obj.get("deliveries") or [], start=1):
                batter = d.get("batter")
                bowler = d.get("bowler")
                non_striker = d.get("non_striker")
                batter_id = resolve_pid(batter)
                bowler_id = resolve_pid(bowler)
                non_striker_id = resolve_pid(non_striker)

                if batter_id:
                    batted_ids.add(batter_id)
                if non_striker_id:
                    batted_ids.add(non_striker_id)
                if bowler_id:
                    bowled_ids.add(bowler_id)

                runs = d.get("runs") or {}
                runs_batter = int(runs.get("batter", 0))
                runs_extras = int(runs.get("extras", 0))
                runs_total = int(runs.get("total", 0))

                extras = d.get("extras") or {}
                wides = int(extras.get("wides", 0))
                noballs = int(extras.get("noballs", 0))
                byes = int(extras.get("byes", 0))
                legbyes = int(extras.get("legbyes", 0))
                penalty = int(extras.get("penalty", 0))

                is_legal_ball = (wides == 0) and (noballs == 0)
                is_batter_ball = wides == 0
                is_bowler_ball = is_legal_ball
                bowler_runs_conceded = runs_batter + wides + noballs

                if is_legal_ball:
                    legal_ball_count += 1

                wickets = d.get("wickets") or []
                is_wicket = len(wickets) > 0
                wicket_kind = wickets[0].get("kind") if is_wicket else None
                player_out = wickets[0].get("player_out") if is_wicket else None
                player_out_id = resolve_pid(player_out) if player_out else None
                is_bowler_wicket = is_wicket and (wicket_kind not in NON_BOWLER_WICKET_KINDS)

                for w in wickets:
                    for f in w.get("fielders") or []:
                        f_name = f.get("name") if isinstance(f, dict) else None
                        f_id = resolve_pid(f_name)
                        if f_id:
                            fielded_ids.add(f_id)

                cum_runs_before = cum_runs
                cum_wickets_before = cum_wickets
                cum_runs += runs_total
                cum_wickets += len(wickets)

                delivery_rows.append(
                    {
                        "match_id": match_id,
                        "competition": competition,
                        "season": season,
                        "match_date": match_date,
                        "innings": inn_idx,
                        "is_super_over": is_super_over,
                        "batting_team": batting_team,
                        "bowling_team": bowling_team,
                        "canonical_batting_team": canonicalize_team(batting_team),
                        "canonical_bowling_team": canonicalize_team(bowling_team),
                        "over_idx": over_idx,
                        "ball_in_over": ball_seq,
                        "legal_ball_in_innings": legal_ball_count if is_legal_ball else None,
                        "phase": phase,
                        "batter": batter,
                        "batter_id": batter_id,
                        "bowler": bowler,
                        "bowler_id": bowler_id,
                        "non_striker": non_striker,
                        "non_striker_id": non_striker_id,
                        "runs_batter": runs_batter,
                        "runs_extras": runs_extras,
                        "runs_total": runs_total,
                        "wides": wides,
                        "noballs": noballs,
                        "byes": byes,
                        "legbyes": legbyes,
                        "penalty": penalty,
                        "is_legal_ball": is_legal_ball,
                        "is_batter_ball": is_batter_ball,
                        "is_bowler_ball": is_bowler_ball,
                        "bowler_runs_conceded": bowler_runs_conceded,
                        "is_four": runs_batter == 4 and not bool(runs.get("non_boundary", False)),
                        "is_six": runs_batter == 6 and not bool(runs.get("non_boundary", False)),
                        "is_dot_legal": is_legal_ball and runs_total == 0,
                        "is_wicket": is_wicket,
                        "wicket_kind": wicket_kind,
                        "player_out": player_out,
                        "player_out_id": player_out_id,
                        "is_bowler_wicket": is_bowler_wicket,
                        "target_runs": int(target_runs) if target_runs is not None else None,
                        "innings_runs_before": cum_runs_before,
                        "innings_wickets_before": cum_wickets_before,
                        "innings_runs_after": cum_runs,
                        "innings_wickets_after": cum_wickets,
                    }
                )

    appearance_rows: list[dict[str, Any]] = []
    players_by_team: dict[str, list[str]] = info.get("players") or {}
    for team_name, player_list in players_by_team.items():
        for pname in player_list:
            pid = resolve_pid(pname)
            appearance_rows.append(
                {
                    "match_id": match_id,
                    "competition": competition,
                    "season": season,
                    "match_date": match_date,
                    "team": team_name,
                    "canonical_team": canonicalize_team(team_name),
                    "player_name": pname,
                    "player_id": pid,
                    "in_playing_xi": True,
                    "batted": pid in batted_ids,
                    "bowled": pid in bowled_ids,
                    "fielded_dismissal": pid in fielded_ids,
                }
            )

    return match_row, delivery_rows, appearance_rows, alias_rows


MATCHES_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String,
    "competition": pl.String,
    "season": pl.String,
    "raw_season": pl.String,
    "match_date": pl.String,
    "match_type": pl.String,
    "gender": pl.String,
    "venue": pl.String,
    "city": pl.String,
    "team1": pl.String,
    "team2": pl.String,
    "canonical_team1": pl.String,
    "canonical_team2": pl.String,
    "toss_winner": pl.String,
    "canonical_toss_winner": pl.String,
    "toss_decision": pl.String,
    "winner": pl.String,
    "canonical_winner": pl.String,
    "outcome_type": pl.String,
    "outcome_margin": pl.String,
    "eliminator": pl.String,
    "balls_per_over": pl.Int64,
    "overs_limit": pl.Int64,
    "has_super_over": pl.Boolean,
    "event_name": pl.String,
    "event_stage": pl.String,
}

DELIVERIES_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String,
    "competition": pl.String,
    "season": pl.String,
    "match_date": pl.String,
    "innings": pl.Int64,
    "is_super_over": pl.Boolean,
    "batting_team": pl.String,
    "bowling_team": pl.String,
    "canonical_batting_team": pl.String,
    "canonical_bowling_team": pl.String,
    "over_idx": pl.Int64,
    "ball_in_over": pl.Int64,
    "legal_ball_in_innings": pl.Int64,
    "phase": pl.String,
    "batter": pl.String,
    "batter_id": pl.String,
    "bowler": pl.String,
    "bowler_id": pl.String,
    "non_striker": pl.String,
    "non_striker_id": pl.String,
    "runs_batter": pl.Int64,
    "runs_extras": pl.Int64,
    "runs_total": pl.Int64,
    "wides": pl.Int64,
    "noballs": pl.Int64,
    "byes": pl.Int64,
    "legbyes": pl.Int64,
    "penalty": pl.Int64,
    "is_legal_ball": pl.Boolean,
    "is_batter_ball": pl.Boolean,
    "is_bowler_ball": pl.Boolean,
    "bowler_runs_conceded": pl.Int64,
    "is_four": pl.Boolean,
    "is_six": pl.Boolean,
    "is_dot_legal": pl.Boolean,
    "is_wicket": pl.Boolean,
    "wicket_kind": pl.String,
    "player_out": pl.String,
    "player_out_id": pl.String,
    "is_bowler_wicket": pl.Boolean,
    "target_runs": pl.Int64,
    "innings_runs_before": pl.Int64,
    "innings_wickets_before": pl.Int64,
    "innings_runs_after": pl.Int64,
    "innings_wickets_after": pl.Int64,
}

APPEARANCES_SCHEMA: dict[str, pl.DataType] = {
    "match_id": pl.String,
    "competition": pl.String,
    "season": pl.String,
    "match_date": pl.String,
    "team": pl.String,
    "canonical_team": pl.String,
    "player_name": pl.String,
    "player_id": pl.String,
    "in_playing_xi": pl.Boolean,
    "batted": pl.Boolean,
    "bowled": pl.Boolean,
    "fielded_dismissal": pl.Boolean,
}

ALIASES_SCHEMA: dict[str, pl.DataType] = {
    "player_id": pl.String,
    "alias_name": pl.String,
    "competition": pl.String,
    "source": pl.String,
}


def ingest_competition_zip(zip_path: Path, competition: str) -> dict[str, pl.DataFrame]:
    """Parse all JSON match files in a Cricsheet zip archive into normalized Polars DataFrames."""
    matches: list[dict[str, Any]] = []
    deliveries: list[dict[str, Any]] = []
    appearances: list[dict[str, Any]] = []
    aliases: list[dict[str, Any]] = []

    seen_match_ids: set[str] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(n for n in zf.namelist() if n.endswith(".json"))
        for name in json_names:
            match_id = f"{competition}_{Path(name).stem}"
            if match_id in seen_match_ids:
                continue
            seen_match_ids.add(match_id)
            raw_bytes = zf.read(name)
            match_data = json.loads(raw_bytes.decode("utf-8"))
            m_row, d_rows, a_rows, al_rows = parse_match_json(match_data, match_id, competition)
            matches.append(m_row)
            deliveries.extend(d_rows)
            appearances.extend(a_rows)
            aliases.extend(al_rows)

    return {
        "matches": pl.DataFrame(matches, schema=MATCHES_SCHEMA).unique(
            subset=["match_id"], keep="last", maintain_order=True
        ),
        "deliveries": pl.DataFrame(deliveries, schema=DELIVERIES_SCHEMA).unique(
            subset=["match_id", "innings", "over_idx", "ball_in_over"],
            keep="last",
            maintain_order=True,
        ),
        "appearances": pl.DataFrame(appearances, schema=APPEARANCES_SCHEMA).unique(
            subset=["match_id", "canonical_team", "player_name"],
            keep="last",
            maintain_order=True,
        ),
        "aliases": pl.DataFrame(aliases, schema=ALIASES_SCHEMA).unique(
            subset=["player_id", "alias_name", "competition"]
        ),
    }


def run_ingestion(
    competitions: list[str],
    force_download: bool = False,
    skip_download: bool = False,
) -> dict[str, Path]:
    """Download sources (if needed) and write normalized Parquet tables to data/processed/."""
    if not skip_download:
        download_all_sources(competitions=competitions, include_outside_edge=True, force=force_download)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    people_df = build_players_table(RAW_DIR / "cricsheet" / "people.csv")
    people_path = PROCESSED_DIR / "players.parquet"
    people_df.write_parquet(people_path)

    all_matches: list[pl.DataFrame] = []
    all_deliveries: list[pl.DataFrame] = []
    all_appearances: list[pl.DataFrame] = []
    all_aliases: list[pl.DataFrame] = []

    for comp in competitions:
        zip_path = RAW_DIR / "cricsheet" / f"{comp}_json.zip"
        tables = ingest_competition_zip(zip_path, comp)
        all_matches.append(tables["matches"])
        all_deliveries.append(tables["deliveries"])
        all_appearances.append(tables["appearances"])
        all_aliases.append(tables["aliases"])

    out_paths: dict[str, Path] = {"players": people_path}

    for name, frames in [
        ("matches", all_matches),
        ("deliveries", all_deliveries),
        ("player_match_appearances", all_appearances),
        ("player_aliases", all_aliases),
    ]:
        combined = pl.concat(frames, how="diagonal_relaxed")
        if name == "matches":
            combined = combined.unique(subset=["match_id"], keep="last", maintain_order=True)
        elif name == "deliveries":
            combined = combined.unique(
                subset=["match_id", "innings", "over_idx", "ball_in_over"],
                keep="last",
                maintain_order=True,
            )
        elif name == "player_match_appearances":
            combined = combined.unique(
                subset=["match_id", "canonical_team", "player_name"],
                keep="last",
                maintain_order=True,
            )
        elif name == "player_aliases":
            combined = combined.unique(subset=["player_id", "alias_name", "competition"])
        dest = PROCESSED_DIR / f"{name}.parquet"
        combined.write_parquet(dest)
        out_paths[name] = dest

    return out_paths
