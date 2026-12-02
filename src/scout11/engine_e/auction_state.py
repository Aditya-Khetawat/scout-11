"""Dynamic IPL Auction State, Season Regulations, Tier Sequencing & Atomic Transitions.

Tracks every franchise's remaining auction purse (strictly separate from total salary cap
and retention deductions), squad slots, overseas cap, live role coverage, and season-exact
RTM rights (enabled historically only in 2025).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from scout11.engine_d.constraints import REGIME_MIN_BASE_PRICE_LAKH
from scout11.engine_e.candidate_pool import EngineEPreAuctionBundle
from scout11.engine_e.willingness_to_pay import (
    compute_franchise_live_state_summary,
    floor_to_ipl_bid_increment,
)


@dataclass(frozen=True)
class SeasonAuctionRules:
    """Verified IPL auction regulation contract for a single season."""

    playing_season: int
    auction_type: str
    official_purse_per_team_lakh: float
    applicable_salary_cap_lakh: float | None
    min_squad_size: int
    max_squad_size: int
    max_overseas_squad: int
    max_overseas_xi: int
    min_base_price_lakh: float
    rtm_enabled: bool
    max_retention_plus_rtm: int
    impact_player_active: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_season_auction_rules(bundle: EngineEPreAuctionBundle, season: int) -> SeasonAuctionRules:
    """Build verified historical rules strictly for `season` without retroactive leakage."""
    reg_df = bundle.regimes_df
    r_sub = reg_df[reg_df["auction_year"] == int(season)]
    if r_sub.empty:
        raise ValueError(f"No auction_financial_regimes record found for season {season}")
    rg = r_sub.iloc[0]
    yr = int(season)
    sal_raw = rg.get("applicable_salary_cap_per_team_lakh")
    return SeasonAuctionRules(
        playing_season=yr,
        auction_type=str(rg.get("auction_type") or ("mega" if yr in (2022, 2025) else "mini")),
        official_purse_per_team_lakh=float(rg["official_purse_per_team_lakh"]),
        applicable_salary_cap_lakh=float(sal_raw) if pd.notna(sal_raw) else None,
        min_squad_size=int(rg.get("min_squad_size") or 18),
        max_squad_size=int(rg.get("max_squad_size") or 25),
        max_overseas_squad=int(rg.get("max_overseas_squad") or 8),
        max_overseas_xi=int(rg.get("max_overseas_xi") or 4),
        min_base_price_lakh=float(REGIME_MIN_BASE_PRICE_LAKH.get(yr, 30.0)),
        # Historically RTM applied ONLY in 2025 among 2021-2026 seasons
        rtm_enabled=bool(rg.get("rtm_enabled", False)) and (yr == 2025),
        max_retention_plus_rtm=int(rg.get("max_retention_count") or 6) if yr == 2025 else 0,
        impact_player_active=bool(rg.get("impact_player_active", yr >= 2023)),
    )


@dataclass
class FranchiseAuctionState:
    """Mutable dynamic room state for one competing franchise."""

    franchise_id: str
    official_purse_lakh: float
    retention_deduction_lakh: float
    opening_auction_purse_lakh: float
    applicable_salary_cap_lakh: float | None
    auction_spent_lakh: float
    rtm_spent_lakh: float
    remaining_purse_lakh: float
    retained_count: int
    acquired_count: int
    rtm_used_count: int
    rtm_remaining: int
    min_squad_size: int
    max_squad_size: int
    max_overseas_squad: int
    min_base_price_lakh: float
    roster_df: pd.DataFrame
    acquired_keys: list[str] = field(default_factory=list)
    live_summary: dict[str, Any] = field(default_factory=dict)

    def refresh_summary(self) -> None:
        self.live_summary = compute_franchise_live_state_summary(
            self.roster_df,
            remaining_purse_lakh=float(self.remaining_purse_lakh),
            max_squad_size=int(self.max_squad_size),
            min_squad_size=int(self.min_squad_size),
            max_overseas_squad=int(self.max_overseas_squad),
            min_base_price_lakh=float(self.min_base_price_lakh),
        )

    @property
    def squad_size(self) -> int:
        return int(self.live_summary["squad_size"])

    @property
    def overseas_count(self) -> int:
        return int(self.live_summary["overseas_count"])

    @property
    def remaining_slots(self) -> int:
        return int(self.live_summary["remaining_slots"])

    @property
    def remaining_overseas_slots(self) -> int:
        return int(self.live_summary["remaining_overseas_slots"])

    @property
    def remaining_min_required(self) -> int:
        return int(self.live_summary["remaining_min_required"])

    @property
    def budget_max_bid_lakh(self) -> float:
        return float(self.live_summary["budget_max_bid_lakh"])

    def can_bid(self, bid_lakh: float, is_overseas: bool) -> tuple[bool, str]:
        """Verify hard squad, overseas, and reserve-protected budget feasibility for `bid_lakh`."""
        if self.remaining_slots <= 0:
            return False, "squad_full_max_size_reached"
        if is_overseas and self.remaining_overseas_slots <= 0:
            return False, "overseas_squad_cap_reached"
        if bid_lakh > self.budget_max_bid_lakh + 1e-6:
            return False, "exceeds_reserve_protected_purse"
        if bid_lakh > self.remaining_purse_lakh + 1e-6:
            return False, "exceeds_remaining_purse"
        return True, "ok"

    def clone(self) -> FranchiseAuctionState:
        return FranchiseAuctionState(
            franchise_id=self.franchise_id,
            official_purse_lakh=self.official_purse_lakh,
            retention_deduction_lakh=self.retention_deduction_lakh,
            opening_auction_purse_lakh=self.opening_auction_purse_lakh,
            applicable_salary_cap_lakh=self.applicable_salary_cap_lakh,
            auction_spent_lakh=self.auction_spent_lakh,
            rtm_spent_lakh=self.rtm_spent_lakh,
            remaining_purse_lakh=self.remaining_purse_lakh,
            retained_count=self.retained_count,
            acquired_count=self.acquired_count,
            rtm_used_count=self.rtm_used_count,
            rtm_remaining=self.rtm_remaining,
            min_squad_size=self.min_squad_size,
            max_squad_size=self.max_squad_size,
            max_overseas_squad=self.max_overseas_squad,
            min_base_price_lakh=self.min_base_price_lakh,
            roster_df=self.roster_df.copy(),
            acquired_keys=list(self.acquired_keys),
            live_summary=deepcopy(self.live_summary),
        )


def build_auction_lot_sequence(
    pool_df: pd.DataFrame,
    sequence_mode: str = "approximate_ipl_tier_order",
    seed: int = 42,
) -> tuple[list[str], str]:
    """Order candidate_keys into an explicit IPL auction sequence (exact historical order unavailable).

    Modes:
    - `approximate_ipl_tier_order`: Marquee (>=150L & high projection/capped) -> Capped role sets
      descending by base_price -> Uncapped role sets descending by base_price, with deterministic
      CRN within-set shuffling.
    - `perturbed_lot_order`: Shuffled within capped/uncapped super-tiers for sequence sensitivity.
    - `synthetic_scenario`: Preserves exact row order provided by caller (for deterministic unit tests).
    """
    if pool_df.empty:
        return [], sequence_mode
    df = pool_df.copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)

    if sequence_mode == "synthetic_scenario":
        return [str(k) for k in df["candidate_key"].tolist()], "synthetic_scenario"

    df["_rng"] = rng.random(len(df))
    if sequence_mode == "perturbed_lot_order":
        capped_flag = (df["capped_status"].astype(str).str.lower() == "capped").astype(int)
        df["_sort_primary"] = -capped_flag
        df["_sort_sec"] = rng.random(len(df))
        ordered = df.sort_values(["_sort_primary", "_sort_sec"], kind="mergesort")
        return [str(k) for k in ordered["candidate_key"].tolist()], "perturbed_lot_order"

    if sequence_mode != "approximate_ipl_tier_order":
        raise ValueError(f"Unsupported sequence_mode: {sequence_mode}")

    # Default authentic approximate IPL tier order:
    # Tier 0 (Marquee): capped & base_price >= 150 & (projected high RAR or international pedigree)
    # Tier 1..4 (Capped sets by base price): Batters / WK / All-Rounders / Bowlers
    # Tier 5 (Uncapped & remaining cold-start sets descending by base price)
    is_cap = df["capped_status"].astype(str).str.lower() == "capped"
    bp = pd.to_numeric(df["base_price_lakh"], errors="coerce").fillna(20.0)
    uncond = pd.to_numeric(df.get("uncond_total_rar_mean", pd.Series(0.0, index=df.index)), errors="coerce").fillna(-3.0)
    is_marq = is_cap & (bp >= 150.0) & ((uncond >= 6.0) | (bp >= 200.0))

    ar = df["auction_role"].fillna("Unknown").astype(str).str.lower()
    role_ord = np.where(
        ar.str.contains("batter|batsman"),
        1,
        np.where(
            ar.str.contains("all"),
            2,
            np.where(ar.str.contains("keeper"), 3, np.where(ar.str.contains("bowler"), 4, 5)),
        ),
    )
    tier_group = np.where(is_marq, 0, np.where(is_cap, 1, 2))
    df["_tier"] = tier_group
    df["_bp_neg"] = -bp
    df["_role_ord"] = role_ord
    ordered = df.sort_values(["_tier", "_bp_neg", "_role_ord", "_rng"], kind="mergesort")
    return [str(k) for k in ordered["candidate_key"].tolist()], "approximate_ipl_tier_order"


@dataclass
class AuctionState:
    """Complete dynamic auction room state across all competing franchises and available lots."""

    run_id: str
    playing_season: int
    rules: SeasonAuctionRules
    sequence_mode: str
    seed: int
    franchises: dict[str, FranchiseAuctionState]
    pool_df: pd.DataFrame
    lot_sequence: list[str]
    current_lot_idx: int = 0
    sold_keys: set[str] = field(default_factory=set)
    unsold_keys: set[str] = field(default_factory=set)
    acquired_by_any_keys: set[str] = field(default_factory=set)
    event_log: list[dict[str, Any]] = field(default_factory=list)
    _pool_row_cache: dict[str, pd.Series] = field(default_factory=dict, repr=False)

    def get_lot_row(self, candidate_key: str) -> pd.Series:
        ck = str(candidate_key)
        if not self._pool_row_cache and not self.pool_df.empty:
            for pos, (_idx, r) in enumerate(self.pool_df.iterrows()):
                self._pool_row_cache[str(r["candidate_key"])] = self.pool_df.iloc[pos]
        if ck not in self._pool_row_cache:
            raise KeyError(f"Candidate '{ck}' does not exist in auction pool.")
        return self._pool_row_cache[ck]

    def remaining_lots_count(self) -> int:
        return max(len(self.lot_sequence) - self.current_lot_idx, 0)

    def available_pool_df(self) -> pd.DataFrame:
        if self.pool_df.empty:
            return self.pool_df
        mask = ~self.pool_df["candidate_key"].isin(self.acquired_by_any_keys)
        return self.pool_df[mask].reset_index(drop=True)

    def is_auction_complete(self) -> bool:
        if self.current_lot_idx >= len(self.lot_sequence):
            return True
        # Stop early ONLY if every franchise has zero open slots OR cannot meet base price
        min_bp = self.rules.min_base_price_lakh
        any_can_buy = any(
            fs.remaining_slots > 0 and fs.budget_max_bid_lakh >= min_bp
            for fs in self.franchises.values()
        )
        return not any_can_buy

    def clone(self) -> AuctionState:
        return AuctionState(
            run_id=self.run_id,
            playing_season=self.playing_season,
            rules=self.rules,
            sequence_mode=self.sequence_mode,
            seed=self.seed,
            franchises={k: v.clone() for k, v in self.franchises.items()},
            pool_df=self.pool_df.copy(),
            lot_sequence=list(self.lot_sequence),
            current_lot_idx=self.current_lot_idx,
            sold_keys=set(self.sold_keys),
            unsold_keys=set(self.unsold_keys),
            acquired_by_any_keys=set(self.acquired_by_any_keys),
            event_log=deepcopy(self.event_log),
            _pool_row_cache=self._pool_row_cache,
        )


def _candidate_to_roster_row(cand_row: pd.Series, franchise_id: str, season: int, price_lakh: float, rtm_used: bool) -> pd.DataFrame:
    """Convert an acquired candidate Series cleanly into the exact schema of FranchiseAuctionState.roster_df."""
    cpi_f = float(cand_row.get("cpi_inflation_factor_2024", 1.0) or 1.0)
    data = {
        "franchise_id": franchise_id,
        "player_id": cand_row.get("player_id"),
        "candidate_key": str(cand_row["candidate_key"]),
        "player_name": str(cand_row.get("player_name") or cand_row["candidate_key"]),
        "playing_season": int(season),
        "acquisition_method": "SIM_RTM" if rtm_used else "SIM_AUCTION_BOUGHT",
        "contract_price_lakh": float(price_lakh),
        "contract_price_2024_lakh": round(float(price_lakh) * cpi_f, 2),
        "is_overseas": bool(cand_row.get("is_overseas", False)),
        "is_wicketkeeper": bool(cand_row.get("is_wicketkeeper", False)),
        "prob_appear_mean": float(cand_row.get("prob_appear_mean", 0.25) or 0.25),
        "cond_total_rar_mean": float(cand_row.get("cond_total_rar_mean", -2.0) or -2.0),
        "cond_total_rar_sd": float(cand_row.get("cond_total_rar_sd", 14.0) or 14.0),
        "cond_overs_mean": float(cand_row.get("cond_overs_mean", 0.0) or 0.0),
        "is_rankable_cricketing": bool(cand_row.get("is_rankable_cricketing", True)),
        "pool_cohort": str(cand_row.get("pool_cohort", "projected_b2_pool")),
        "role_w_opener": float(cand_row.get("role_w_opener", 0.0) or 0.0),
        "role_w_top_order": float(cand_row.get("role_w_top_order", 0.0) or 0.0),
        "role_w_middle_order": float(cand_row.get("role_w_middle_order", 0.0) or 0.0),
        "role_w_finisher": float(cand_row.get("role_w_finisher", 0.0) or 0.0),
        "role_w_lower_order": float(cand_row.get("role_w_lower_order", 0.0) or 0.0),
        "role_w_pp": float(cand_row.get("role_w_pp", 0.0) or 0.0),
        "role_w_mid": float(cand_row.get("role_w_mid", 0.0) or 0.0),
        "role_w_death": float(cand_row.get("role_w_death", 0.0) or 0.0),
    }
    return pd.DataFrame([data])


def apply_sale_transaction(
    state: AuctionState,
    candidate_key: str,
    winning_franchise_id: str,
    winning_price_lakh: float,
    rtm_exercised: bool = False,
    num_bids: int = 1,
    bid_trace: str = "",
) -> dict[str, Any]:
    """Atomically execute a valid player sale, enforcing every hard budget, roster, and RTM invariant."""
    ck = str(candidate_key)
    if ck in state.acquired_by_any_keys:
        raise ValueError(f"Candidate '{ck}' has already been sold in run '{state.run_id}'.")

    cand_row = state.get_lot_row(ck)

    if winning_franchise_id not in state.franchises:
        raise KeyError(f"Franchise '{winning_franchise_id}' not in auction.")
    fs = state.franchises[winning_franchise_id]

    is_ovs = bool(cand_row["is_overseas"])
    bp = float(cand_row["base_price_lakh"])
    price = round(float(winning_price_lakh), 2)

    if price + 1e-6 < bp:
        raise ValueError(f"Winning bid {price}L is below declared base price {bp}L for '{ck}'.")

    ok, reason = fs.can_bid(price, is_overseas=is_ovs)
    if not ok:
        raise ValueError(f"Illegal sale of '{ck}' to '{winning_franchise_id}' at {price}L: {reason}")

    # Enforce player identity uniqueness inside franchise roster
    existing_keys = set(fs.roster_df["candidate_key"].astype(str)) if "candidate_key" in fs.roster_df.columns else set()
    existing_pids = (
        {str(x) for x in fs.roster_df["player_id"].dropna().tolist()}
        if "player_id" in fs.roster_df.columns
        else set()
    )
    cand_pid = str(cand_row["player_id"]) if pd.notna(cand_row.get("player_id")) else None
    if ck in existing_keys or (cand_pid and cand_pid in existing_pids):
        raise ValueError(f"Franchise '{winning_franchise_id}' already holds player '{ck}' / '{cand_pid}'.")

    if rtm_exercised:
        if not state.rules.rtm_enabled:
            raise ValueError(f"RTM is disabled under season {state.playing_season} auction rules.")
        if fs.rtm_remaining <= 0:
            raise ValueError(f"Franchise '{winning_franchise_id}' has 0 RTM cards remaining.")
        prior_tm = cand_row.get("prior_season_team")
        if not prior_tm or str(prior_tm) != winning_franchise_id:
            raise ValueError(
                f"Franchise '{winning_franchise_id}' cannot exercise RTM on '{ck}' (prior team={prior_tm})."
            )

    # Atomic state mutation
    new_row_df = _candidate_to_roster_row(cand_row, winning_franchise_id, state.playing_season, price, rtm_exercised)
    fs.roster_df = pd.concat([fs.roster_df, new_row_df], ignore_index=True)
    fs.acquired_keys.append(ck)
    fs.acquired_count += 1
    fs.remaining_purse_lakh = round(fs.remaining_purse_lakh - price, 2)
    if rtm_exercised:
        fs.rtm_spent_lakh = round(fs.rtm_spent_lakh + price, 2)
        fs.rtm_used_count += 1
        fs.rtm_remaining = max(fs.rtm_remaining - 1, 0)
    else:
        fs.auction_spent_lakh = round(fs.auction_spent_lakh + price, 2)
    fs.refresh_summary()

    # Double-check conservation invariant after update
    expected_rem = round(fs.opening_auction_purse_lakh - fs.auction_spent_lakh - fs.rtm_spent_lakh, 2)
    assert abs(fs.remaining_purse_lakh - expected_rem) <= 0.05, "Purse conservation invariant violated"
    assert fs.remaining_purse_lakh >= -1e-6, "Negative purse invariant violated"

    state.sold_keys.add(ck)
    state.acquired_by_any_keys.add(ck)
    lot_idx = state.current_lot_idx
    state.current_lot_idx += 1

    ev = {
        "run_id": state.run_id,
        "playing_season": state.playing_season,
        "sequence_mode": state.sequence_mode,
        "seed": state.seed,
        "lot_idx": lot_idx,
        "candidate_key": ck,
        "player_id": cand_pid,
        "player_name": str(cand_row.get("player_name") or ck),
        "pool_cohort": str(cand_row.get("pool_cohort") or "projected_b2_pool"),
        "is_rankable_cricketing": bool(cand_row.get("is_rankable_cricketing", True)),
        "is_overseas": is_ovs,
        "base_price_lakh": bp,
        "event_outcome": "RTM" if rtm_exercised else "SOLD",
        "winning_franchise_id": winning_franchise_id,
        "winning_price_lakh": price,
        "rtm_exercised": bool(rtm_exercised),
        "num_bids": int(num_bids),
        "bid_trace": bid_trace,
        "remaining_purse_after_lakh": fs.remaining_purse_lakh,
        "squad_size_after": fs.squad_size,
        "overseas_count_after": fs.overseas_count,
        "remaining_slots_after": fs.remaining_slots,
        "rtm_remaining_after": fs.rtm_remaining,
    }
    state.event_log.append(ev)
    return ev


def apply_unsold_transaction(
    state: AuctionState,
    candidate_key: str,
    reason: str = "no_eligible_bidder_above_base_price",
) -> dict[str, Any]:
    """Atomically record an UNSOLD lot, advancing lot index and updating unsold tracking."""
    ck = str(candidate_key)
    if ck in state.acquired_by_any_keys:
        raise ValueError(f"Candidate '{ck}' is already acquired and cannot go UNSOLD.")
    cand_row = state.get_lot_row(ck)

    state.unsold_keys.add(ck)
    lot_idx = state.current_lot_idx
    state.current_lot_idx += 1

    ev = {
        "run_id": state.run_id,
        "playing_season": state.playing_season,
        "sequence_mode": state.sequence_mode,
        "seed": state.seed,
        "lot_idx": lot_idx,
        "candidate_key": ck,
        "player_id": str(cand_row["player_id"]) if pd.notna(cand_row.get("player_id")) else None,
        "player_name": str(cand_row.get("player_name") or ck),
        "pool_cohort": str(cand_row.get("pool_cohort") or "projected_b2_pool"),
        "is_rankable_cricketing": bool(cand_row.get("is_rankable_cricketing", True)),
        "is_overseas": bool(cand_row["is_overseas"]),
        "base_price_lakh": float(cand_row["base_price_lakh"]),
        "event_outcome": "UNSOLD",
        "winning_franchise_id": None,
        "winning_price_lakh": 0.0,
        "rtm_exercised": False,
        "num_bids": 0,
        "bid_trace": reason,
        "remaining_purse_after_lakh": None,
        "squad_size_after": None,
        "overseas_count_after": None,
        "remaining_slots_after": None,
        "rtm_remaining_after": None,
    }
    state.event_log.append(ev)
    return ev


def initialize_auction_state_from_bundle(
    bundle: EngineEPreAuctionBundle,
    season: int,
    sequence_mode: str = "approximate_ipl_tier_order",
    seed: int = 42,
    run_id: str | None = None,
) -> AuctionState:
    """Initialize all franchises' strictly pre-auction purses, rosters, and lot sequence from warehouse data."""
    yr = int(season)
    rules = build_season_auction_rules(bundle, yr)

    c_yr = bundle.candidates_df[bundle.candidates_df["playing_season"] == yr].copy().reset_index(drop=True)
    lot_seq, seq_label = build_auction_lot_sequence(c_yr, sequence_mode=sequence_mode, seed=seed)

    purse_yr = bundle.purse_df[bundle.purse_df["auction_year"] == yr].copy()
    sq_yr = bundle.pre_auction_squads_df[bundle.pre_auction_squads_df["playing_season"] == yr].copy()

    # Standardize incumbent schema cleanly
    roster_keep_cols = [
        "franchise_id",
        "player_id",
        "player_name",
        "playing_season",
        "acquisition_method",
        "contract_price_lakh",
        "contract_price_2024_lakh",
        "is_overseas",
        "is_wicketkeeper",
        "prob_appear_mean",
        "cond_total_rar_mean",
        "cond_total_rar_sd",
        "cond_overs_mean",
        "role_w_opener",
        "role_w_top_order",
        "role_w_middle_order",
        "role_w_finisher",
        "role_w_lower_order",
        "role_w_pp",
        "role_w_mid",
        "role_w_death",
    ]
    franchises: dict[str, FranchiseAuctionState] = {}
    for pr in purse_yr.sort_values("canonical_team").itertuples():
        fid = str(pr.canonical_team)
        sq_tm = sq_yr[sq_yr["franchise_id"] == fid].copy()
        for col in roster_keep_cols:
            if col not in sq_tm.columns:
                sq_tm[col] = None
        sq_tm = sq_tm[roster_keep_cols].copy()
        sq_tm["candidate_key"] = np.where(
            sq_tm["player_id"].notna(),
            sq_tm["player_id"].astype(str),
            "ret_" + sq_tm["player_name"].astype(str),
        )
        sq_tm["is_rankable_cricketing"] = sq_tm["player_id"].notna()
        sq_tm["pool_cohort"] = "pre_auction_incumbent"

        ret_cnt = int(len(sq_tm))
        rtm_avail = max(rules.max_retention_plus_rtm - ret_cnt, 0) if rules.rtm_enabled else 0
        open_purse = float(pr.opening_auction_purse_lakh)
        off_purse = float(pr.official_auction_purse_lakh)
        ret_ded = float(pr.total_retention_purse_deduction_lakh)

        fs = FranchiseAuctionState(
            franchise_id=fid,
            official_purse_lakh=off_purse,
            retention_deduction_lakh=ret_ded,
            opening_auction_purse_lakh=open_purse,
            applicable_salary_cap_lakh=rules.applicable_salary_cap_lakh,
            auction_spent_lakh=0.0,
            rtm_spent_lakh=0.0,
            remaining_purse_lakh=open_purse,
            retained_count=ret_cnt,
            acquired_count=0,
            rtm_used_count=0,
            rtm_remaining=rtm_avail,
            min_squad_size=rules.min_squad_size,
            max_squad_size=rules.max_squad_size,
            max_overseas_squad=rules.max_overseas_squad,
            min_base_price_lakh=rules.min_base_price_lakh,
            roster_df=sq_tm.reset_index(drop=True),
        )
        fs.refresh_summary()
        franchises[fid] = fs

    rid = run_id or f"auc_{yr}_{seq_label}_seed{seed}"
    return AuctionState(
        run_id=rid,
        playing_season=yr,
        rules=rules,
        sequence_mode=seq_label,
        seed=int(seed),
        franchises=franchises,
        pool_df=c_yr,
        lot_sequence=lot_seq,
    )


def initialize_synthetic_auction_state(
    season: int,
    team_purses_lakh: dict[str, float],
    candidates_df: pd.DataFrame,
    team_rosters: dict[str, pd.DataFrame] | None = None,
    min_squad_size: int = 2,
    max_squad_size: int = 6,
    max_overseas_squad: int = 2,
    min_base_price_lakh: float = 30.0,
    rtm_enabled: bool | None = None,
    max_retention_plus_rtm: int = 4,
    sequence_mode: str = "synthetic_scenario",
    seed: int = 42,
    run_id: str = "synthetic_test",
) -> AuctionState:
    """Create a minimal deterministic synthetic AuctionState for controlled unit verification."""
    rtm_active = bool((season == 2025) if rtm_enabled is None else rtm_enabled)
    rules = SeasonAuctionRules(
        playing_season=int(season),
        auction_type="mega" if season in (2022, 2025) else "mini",
        official_purse_per_team_lakh=max(team_purses_lakh.values()) if team_purses_lakh else 1000.0,
        applicable_salary_cap_lakh=None,
        min_squad_size=int(min_squad_size),
        max_squad_size=int(max_squad_size),
        max_overseas_squad=int(max_overseas_squad),
        max_overseas_xi=min(4, int(max_overseas_squad)),
        min_base_price_lakh=float(min_base_price_lakh),
        rtm_enabled=rtm_active,
        max_retention_plus_rtm=int(max_retention_plus_rtm) if rtm_active else 0,
        impact_player_active=season >= 2023,
    )
    c_df = candidates_df.copy().reset_index(drop=True)
    lot_seq, seq_label = build_auction_lot_sequence(c_df, sequence_mode=sequence_mode, seed=seed)

    franchises: dict[str, FranchiseAuctionState] = {}
    for fid, open_p in sorted(team_purses_lakh.items()):
        r_df = team_rosters[fid].copy() if (team_rosters and fid in team_rosters) else pd.DataFrame()
        ret_n = int(len(r_df))
        rtm_av = max(rules.max_retention_plus_rtm - ret_n, 0) if rules.rtm_enabled else 0
        fs = FranchiseAuctionState(
            franchise_id=str(fid),
            official_purse_lakh=float(open_p),
            retention_deduction_lakh=0.0,
            opening_auction_purse_lakh=float(open_p),
            applicable_salary_cap_lakh=None,
            auction_spent_lakh=0.0,
            rtm_spent_lakh=0.0,
            remaining_purse_lakh=float(open_p),
            retained_count=ret_n,
            acquired_count=0,
            rtm_used_count=0,
            rtm_remaining=rtm_av,
            min_squad_size=rules.min_squad_size,
            max_squad_size=rules.max_squad_size,
            max_overseas_squad=rules.max_overseas_squad,
            min_base_price_lakh=rules.min_base_price_lakh,
            roster_df=r_df,
        )
        fs.refresh_summary()
        franchises[str(fid)] = fs

    return AuctionState(
        run_id=run_id,
        playing_season=int(season),
        rules=rules,
        sequence_mode=seq_label,
        seed=int(seed),
        franchises=franchises,
        pool_df=c_df,
        lot_sequence=lot_seq,
    )
