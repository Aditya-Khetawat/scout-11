"""Central configuration, competition catalog, and canonical mappings for SCOUT//11."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT = get_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"


@dataclass(frozen=True)
class CompetitionSpec:
    code: str
    name: str
    url: str
    tier: str
    license_name: str = "ODC-By"
    attribution: str = "Cricsheet (https://cricsheet.org/)"


CRICSHEET_PEOPLE_URL = "https://cricsheet.org/register/people.csv"

COMPETITIONS: dict[str, CompetitionSpec] = {
    "ipl": CompetitionSpec(
        code="ipl",
        name="Indian Premier League",
        url="https://cricsheet.org/downloads/ipl_json.zip",
        tier="ipl",
    ),
    "sma": CompetitionSpec(
        code="sma",
        name="Syed Mushtaq Ali Trophy",
        url="https://cricsheet.org/downloads/sma_json.zip",
        tier="indian_domestic_t20",
    ),
    "t20s_male": CompetitionSpec(
        code="t20s_male",
        name="Men's T20 Internationals",
        url="https://cricsheet.org/downloads/t20s_male_json.zip",
        tier="international_t20",
    ),
    "bbl": CompetitionSpec(
        code="bbl",
        name="Big Bash League",
        url="https://cricsheet.org/downloads/bbl_json.zip",
        tier="major_franchise_t20",
    ),
    "psl": CompetitionSpec(
        code="psl",
        name="Pakistan Super League",
        url="https://cricsheet.org/downloads/psl_json.zip",
        tier="major_franchise_t20",
    ),
    "cpl": CompetitionSpec(
        code="cpl",
        name="Caribbean Premier League",
        url="https://cricsheet.org/downloads/cpl_json.zip",
        tier="major_franchise_t20",
    ),
    "sat": CompetitionSpec(
        code="sat",
        name="SA20",
        url="https://cricsheet.org/downloads/sat_json.zip",
        tier="major_franchise_t20",
    ),
    "ilt": CompetitionSpec(
        code="ilt",
        name="ILT20",
        url="https://cricsheet.org/downloads/ilt_json.zip",
        tier="major_franchise_t20",
    ),
    "mlc": CompetitionSpec(
        code="mlc",
        name="Major League Cricket",
        url="https://cricsheet.org/downloads/mlc_json.zip",
        tier="major_franchise_t20",
    ),
    "ntb": CompetitionSpec(
        code="ntb",
        name="Vitality Blast",
        url="https://cricsheet.org/downloads/ntb_json.zip",
        tier="domestic_franchise_t20",
    ),
    "bpl": CompetitionSpec(
        code="bpl",
        name="Bangladesh Premier League",
        url="https://cricsheet.org/downloads/bpl_json.zip",
        tier="major_franchise_t20",
    ),
    "lpl": CompetitionSpec(
        code="lpl",
        name="Lanka Premier League",
        url="https://cricsheet.org/downloads/lpl_json.zip",
        tier="major_franchise_t20",
    ),
    "ssm": CompetitionSpec(
        code="ssm",
        name="Super Smash",
        url="https://cricsheet.org/downloads/ssm_json.zip",
        tier="domestic_franchise_t20",
    ),
}

OUTSIDE_EDGE_RAW_BASE = "https://raw.githubusercontent.com/outside-edge/ipl_auction/master/data"
OUTSIDE_EDGE_FILES: dict[str, str] = {
    "auction_all_years.parquet": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/auction_all_years.parquet",
    "retained_players.csv": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/retained_players.csv",
    "non_auction_acquisitions.csv": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/non_auction_acquisitions.csv",
    "player_registry.csv": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/player_registry.csv",
    "name_aliases.csv": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/name_aliases.csv",
    "india_cpi.csv": f"{OUTSIDE_EDGE_RAW_BASE}/acquisitions/sources/india_cpi.csv",
    "ipl_cricsheet_registry.csv": f"{OUTSIDE_EDGE_RAW_BASE}/analysis/joined/ipl_cricsheet_registry.csv",
}

CANONICAL_TEAM_MAP: dict[str, str] = {
    "Royal Challengers Bangalore": "RCB",
    "Royal Challengers Bengaluru": "RCB",
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Kolkata Knight Riders": "KKR",
    "Rajasthan Royals": "RR",
    "Delhi Daredevils": "DC",
    "Delhi Capitals": "DC",
    "Kings XI Punjab": "PBKS",
    "Punjab Kings": "PBKS",
    "Sunrisers Hyderabad": "SRH",
    "Deccan Chargers": "DCH",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Gujarat Lions": "GL",
    "Rising Pune Supergiant": "RPS",
    "Rising Pune Supergiants": "RPS",
    "Pune Warriors": "PWI",
    "Kochi Tuskers Kerala": "KTK",
}

NON_BOWLER_WICKET_KINDS: frozenset[str] = frozenset(
    {
        "run out",
        "retired hurt",
        "retired out",
        "retired not out",
        "obstructing the field",
        "handled the ball",
        "hit the ball twice",
        "timed out",
    }
)

NON_BATTER_DISMISSAL_KINDS: frozenset[str] = frozenset(
    {
        "retired hurt",
        "retired not out",
    }
)


def canonicalize_team(team_name: str | None) -> str | None:
    """Map franchise historical renames to a canonical short code, preserving unknown names."""
    if team_name is None:
        return None
    return CANONICAL_TEAM_MAP.get(team_name, team_name)


def over_to_phase(over_idx: int) -> str:
    """Map 0-indexed over number (0..19) to T20 match phase."""
    if over_idx < 6:
        return "powerplay"
    if over_idx < 15:
        return "middle"
    return "death"
