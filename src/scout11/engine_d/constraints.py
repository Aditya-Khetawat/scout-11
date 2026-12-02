"""Season-specific IPL squad and Playing XI rule configurations and explicit feasibility validators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR

MODEL_VERSION_ENGINE_D = "engine_d_v1.0"
CONSTRAINTS_VERSION_ENGINE_D = "rules_ipl_2019_2026_v1.0"

# Minimum auction base price in nominal INR lakhs by historical regulation cycle
REGIME_MIN_BASE_PRICE_LAKH: dict[int, float] = {
    2019: 20.0,
    2020: 20.0,
    2021: 20.0,
    2022: 20.0,
    2023: 20.0,
    2024: 20.0,
    2025: 30.0,
    2026: 30.0,
}


@dataclass(frozen=True)
class SeasonFranchiseRuleConfig:
    """Immutable rule and budget contract for one franchise x season decision cutoff."""

    franchise_id: str
    playing_season: int
    auction_type: str
    auction_date: str
    completeness_status: str
    eligible_for_optimisation: bool
    ineligible_reason: str | None
    purse_reconciliation_status: str
    official_auction_purse_lakh: float
    total_retention_deduction_lakh: float
    opening_auction_purse_lakh: float
    applicable_salary_cap_lakh: float | None
    min_squad_size: int
    max_squad_size: int
    pre_auction_retained_count: int
    pre_auction_overseas_count: int
    remaining_squad_slots_pre_auction: int
    remaining_overseas_slots_pre_auction: int
    max_overseas_squad: int
    max_overseas_xi: int
    playing_xi_size: int
    impact_player_active: bool
    min_wicketkeepers_squad: int
    min_wicketkeepers_xi: int
    min_xi_bowling_overs: float
    min_xi_viable_bowlers: int
    min_xi_batters_or_ar: float
    min_base_price_lakh: float
    constraints_version: str = CONSTRAINTS_VERSION_ENGINE_D

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_season_franchise_rule_configs(
    seasons: list[int] | None = None,
    db_path: Path | None = None,
) -> list[SeasonFranchiseRuleConfig]:
    """Load season-specific franchise rule & pre-auction purse contracts directly from B3.1 and Engine C."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    target_seasons = sorted(seasons or [2021, 2022, 2023, 2024, 2025, 2026])
    yr_csv = ",".join(str(int(y)) for y in target_seasons)

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        db_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        reg_df = (
            con.execute(
                f"SELECT * FROM auction_financial_regimes WHERE auction_year IN ({yr_csv})"
            ).df()
            if "auction_financial_regimes" in db_tables
            else pd.DataFrame()
        )
        purse_df = (
            con.execute(
                f"SELECT * FROM franchise_purse_accounting WHERE auction_year IN ({yr_csv})"
            ).df()
            if "franchise_purse_accounting" in db_tables
            else pd.DataFrame()
        )
        comp_df = (
            con.execute(
                f"SELECT * FROM franchise_data_completeness WHERE playing_season IN ({yr_csv})"
            ).df()
            if "franchise_data_completeness" in db_tables
            else pd.DataFrame()
        )
    finally:
        con.close()

    reg_by_yr = (
        {int(r.auction_year): r for r in reg_df.itertuples()}
        if not reg_df.empty
        else {}
    )
    comp_by_key = (
        {(str(r.franchise_id), int(r.playing_season)): r for r in comp_df.itertuples()}
        if not comp_df.empty
        else {}
    )
    purse_by_key = (
        {(str(r.canonical_team), int(r.auction_year)): r for r in purse_df.itertuples()}
        if not purse_df.empty
        else {}
    )

    all_keys = sorted(set(comp_by_key.keys()) | set(purse_by_key.keys()), key=lambda k: (k[1], k[0]))
    configs: list[SeasonFranchiseRuleConfig] = []

    for tm, yr in all_keys:
        reg_r = reg_by_yr.get(yr)
        comp_r = comp_by_key.get((tm, yr))
        purse_r = purse_by_key.get((tm, yr))

        comp_status = str(getattr(comp_r, "completeness_status", "missing_completeness_record"))
        elig_c = bool(getattr(comp_r, "eligible_for_pre_auction_intelligence", False))
        open_purse = float(getattr(purse_r, "opening_auction_purse_lakh", np.nan)) if purse_r is not None else np.nan
        rec_status = str(getattr(purse_r, "reconciliation_status", "missing_purse_record"))

        inelig_reason: str | None = None
        if not elig_c:
            inelig_reason = f"excluded_incomplete_squad_reconstruction:{comp_status}"
        elif pd.isna(open_purse) or open_purse < 0:
            elig_c = False
            inelig_reason = f"excluded_missing_or_negative_opening_purse:{rec_status}"

        def _s_int(v: Any, default: int = 0) -> int:
            return int(float(v)) if v is not None and pd.notna(v) else default

        def _s_float(v: Any, default: float = 0.0) -> float:
            return float(v) if v is not None and pd.notna(v) else default

        pre_n = _s_int(getattr(comp_r, "pre_auction_count", getattr(purse_r, "pre_auction_retained_and_traded_count", 0)), 0)
        pre_ovs = _s_int(getattr(purse_r, "pre_auction_overseas_retained_count", 0), 0)
        max_sq = _s_int(getattr(reg_r, "max_squad_size", 25), 25)
        min_sq = _s_int(getattr(reg_r, "min_squad_size", 18), 18)
        max_ovs_sq = _s_int(getattr(reg_r, "max_overseas_squad", 8), 8)
        max_ovs_xi = _s_int(getattr(reg_r, "max_overseas_xi", 4), 4)
        rem_slots = max(max_sq - pre_n, 0)
        rem_ovs = max(max_ovs_sq - pre_ovs, 0)

        off_purse = _s_float(getattr(purse_r, "official_auction_purse_lakh", getattr(reg_r, "official_purse_per_team_lakh", np.nan)), np.nan)
        ret_ded = _s_float(getattr(purse_r, "total_retention_purse_deduction_lakh", 0.0), 0.0)
        sal_cap_raw = getattr(purse_r, "applicable_salary_cap_lakh", getattr(reg_r, "applicable_salary_cap_per_team_lakh", np.nan))
        sal_cap = float(sal_cap_raw) if pd.notna(sal_cap_raw) else None

        configs.append(
            SeasonFranchiseRuleConfig(
                franchise_id=tm,
                playing_season=yr,
                auction_type=str(getattr(reg_r, "auction_type", "mega" if yr in (2022, 2025) else "mini")),
                auction_date=str(getattr(reg_r, "auction_date", getattr(purse_r, "auction_date", f"{yr}-02-15"))),
                completeness_status=comp_status,
                eligible_for_optimisation=elig_c,
                ineligible_reason=inelig_reason,
                purse_reconciliation_status=rec_status,
                official_auction_purse_lakh=off_purse if np.isfinite(off_purse) else 0.0,
                total_retention_deduction_lakh=ret_ded,
                opening_auction_purse_lakh=float(open_purse) if np.isfinite(open_purse) else 0.0,
                applicable_salary_cap_lakh=sal_cap,
                min_squad_size=min_sq,
                max_squad_size=max_sq,
                pre_auction_retained_count=pre_n,
                pre_auction_overseas_count=pre_ovs,
                remaining_squad_slots_pre_auction=rem_slots,
                remaining_overseas_slots_pre_auction=rem_ovs,
                max_overseas_squad=max_ovs_sq,
                max_overseas_xi=max_ovs_xi,
                playing_xi_size=11,
                impact_player_active=bool(getattr(reg_r, "impact_player_active", yr >= 2023)),
                min_wicketkeepers_squad=1,
                min_wicketkeepers_xi=1,
                min_xi_bowling_overs=15.0,
                min_xi_viable_bowlers=5,
                min_xi_batters_or_ar=6.0,
                min_base_price_lakh=REGIME_MIN_BASE_PRICE_LAKH.get(yr, 30.0),
            )
        )

    return configs


def validate_squad_feasibility(
    squad_df: pd.DataFrame,
    rule_cfg: SeasonFranchiseRuleConfig,
    fixed_incumbent_keys: set[str],
    cost_col: str = "decision_cost_nominal_lakh",
    player_key_col: str = "player_key",
) -> dict[str, Any]:
    """Explicitly check all IPL squad constraints without silently mutating or relaxing failures."""
    reasons: list[str] = []
    if squad_df.empty:
        return {
            "is_feasible": False,
            "purse_ok": False,
            "squad_size_ok": False,
            "overseas_ok": False,
            "wicketkeeper_ok": False,
            "incumbents_preserved_ok": False,
            "no_duplicates_ok": True,
            "eligible_pool_ok": False,
            "auction_spend_lakh": 0.0,
            "remaining_purse_lakh": rule_cfg.opening_auction_purse_lakh,
            "squad_size": 0,
            "overseas_count": 0,
            "wicketkeeper_count": 0,
            "failure_reasons": ["empty_squad"],
        }

    # Check duplicates
    n_unique = int(squad_df[player_key_col].astype(str).nunique())
    no_dups = n_unique == len(squad_df)
    if not no_dups:
        reasons.append(f"duplicate_players:{len(squad_df) - n_unique}")

    # Check fixed incumbents preserved strictly
    present_keys = set(squad_df[player_key_col].astype(str))
    missing_inc = fixed_incumbent_keys - present_keys
    inc_ok = len(missing_inc) == 0
    if not inc_ok:
        reasons.append(f"missing_incumbents:{len(missing_inc)}")

    # Check auction eligibility (no released/excluded players slipped in)
    non_inc = squad_df[~squad_df["is_fixed_incumbent"].astype(bool)]
    eligible_ok = bool(non_inc["is_eligible_candidate"].astype(bool).all()) if not non_inc.empty else True
    if not eligible_ok:
        reasons.append("ineligible_candidate_selected")

    # Auction spend comes ONLY from newly acquired players against opening_auction_purse_lakh
    if not non_inc.empty:
        spend_vals = pd.to_numeric(non_inc[cost_col], errors="coerce")
        if spend_vals.isna().any():
            reasons.append("missing_candidate_cost")
            spend = float(spend_vals.fillna(np.inf).sum())
        else:
            spend = float(spend_vals.sum())
    else:
        spend = 0.0

    purse_ok = np.isfinite(spend) and (spend <= rule_cfg.opening_auction_purse_lakh + 1e-6)
    if not purse_ok:
        reasons.append(f"purse_exceeded:{spend:.1f}>{rule_cfg.opening_auction_purse_lakh:.1f}")

    # Squad size bounds
    sq_size = int(len(squad_df))
    size_ok = (rule_cfg.min_squad_size <= sq_size) and (sq_size <= rule_cfg.max_squad_size)
    if sq_size < rule_cfg.min_squad_size:
        reasons.append(f"below_min_squad_size:{sq_size}<{rule_cfg.min_squad_size}")
    if sq_size > rule_cfg.max_squad_size:
        reasons.append(f"above_max_squad_size:{sq_size}>{rule_cfg.max_squad_size}")

    # Overseas cap
    ovs_cnt = int(squad_df["is_overseas"].astype(bool).sum())
    ovs_ok = ovs_cnt <= rule_cfg.max_overseas_squad
    if not ovs_ok:
        reasons.append(f"overseas_exceeded:{ovs_cnt}>{rule_cfg.max_overseas_squad}")

    # Wicketkeeper coverage
    wk_cnt = int(squad_df["is_wicketkeeper"].astype(bool).sum())
    wk_ok = wk_cnt >= rule_cfg.min_wicketkeepers_squad
    if not wk_ok:
        reasons.append(f"missing_wicketkeeper:{wk_cnt}<{rule_cfg.min_wicketkeepers_squad}")

    is_feas = no_dups and inc_ok and eligible_ok and purse_ok and size_ok and ovs_ok and wk_ok
    return {
        "is_feasible": is_feas,
        "purse_ok": purse_ok,
        "squad_size_ok": size_ok,
        "overseas_ok": ovs_ok,
        "wicketkeeper_ok": wk_ok,
        "incumbents_preserved_ok": inc_ok,
        "no_duplicates_ok": no_dups,
        "eligible_pool_ok": eligible_ok,
        "auction_spend_lakh": round(spend, 2) if np.isfinite(spend) else np.nan,
        "remaining_purse_lakh": round(rule_cfg.opening_auction_purse_lakh - spend, 2) if np.isfinite(spend) else np.nan,
        "squad_size": sq_size,
        "overseas_count": ovs_cnt,
        "wicketkeeper_count": wk_cnt,
        "failure_reasons": reasons,
    }


def validate_xi_feasibility(
    xi_df: pd.DataFrame,
    rule_cfg: SeasonFranchiseRuleConfig,
    impact_sub_row: pd.Series | None = None,
    player_key_col: str = "player_key",
) -> dict[str, Any]:
    """Verify exact 11-player Playing XI (+ optional Impact Player) structural feasibility."""
    reasons: list[str] = []
    if xi_df.empty:
        return {
            "is_feasible": False,
            "xi_size_ok": False,
            "overseas_xi_ok": False,
            "wicketkeeper_xi_ok": False,
            "bowling_overs_ok": False,
            "viable_bowlers_ok": False,
            "batting_depth_ok": False,
            "impact_player_ok": not rule_cfg.impact_player_active or impact_sub_row is None,
            "xi_size": 0,
            "xi_overseas_count": 0,
            "xi_wicketkeepers": 0,
            "xi_projected_overs": 0.0,
            "xi_viable_bowlers": 0,
            "failure_reasons": ["empty_xi"],
        }

    n_xi = int(len(xi_df))
    no_dups = int(xi_df[player_key_col].astype(str).nunique()) == n_xi
    size_ok = (n_xi == rule_cfg.playing_xi_size) and no_dups
    if not size_ok:
        reasons.append(f"xi_size_invalid:{n_xi}_unique:{int(xi_df[player_key_col].nunique())}")

    ovs_xi = int(xi_df["is_overseas"].astype(bool).sum())
    ovs_ok = ovs_xi <= rule_cfg.max_overseas_xi
    if not ovs_ok:
        reasons.append(f"xi_overseas_exceeded:{ovs_xi}>{rule_cfg.max_overseas_xi}")

    wk_xi = int(xi_df["is_wicketkeeper"].astype(bool).sum())
    wk_ok = wk_xi >= rule_cfg.min_wicketkeepers_xi
    if not wk_ok:
        reasons.append(f"xi_missing_wicketkeeper:{wk_xi}<{rule_cfg.min_wicketkeepers_xi}")

    overs_vec = pd.to_numeric(xi_df["cond_overs_mean"], errors="coerce").fillna(0.0)
    # Effective bowling overs capacity per match across 14 games (capped at 4.0 overs/match per bowler)
    ov_cap_per_match = float(np.minimum(4.0, overs_vec / 14.0).sum())
    viab_bowlers = int((overs_vec >= 10.0).sum())
    bowl_ov_ok = ov_cap_per_match >= rule_cfg.min_xi_bowling_overs
    if not bowl_ov_ok:
        reasons.append(f"xi_bowling_overs_short:{ov_cap_per_match:.1f}<{rule_cfg.min_xi_bowling_overs:.1f}")

    viab_ok = viab_bowlers >= rule_cfg.min_xi_viable_bowlers
    if not viab_ok:
        reasons.append(f"xi_viable_bowlers_short:{viab_bowlers}<{rule_cfg.min_xi_viable_bowlers}")

    bat_units = float(
        (
            pd.to_numeric(xi_df["role_w_opener"], errors="coerce").fillna(0.0)
            + pd.to_numeric(xi_df["role_w_top_order"], errors="coerce").fillna(0.0)
            + pd.to_numeric(xi_df["role_w_middle_order"], errors="coerce").fillna(0.0)
            + pd.to_numeric(xi_df["role_w_finisher"], errors="coerce").fillna(0.0)
        ).sum()
    )
    bat_ok = bat_units >= rule_cfg.min_xi_batters_or_ar
    if not bat_ok:
        reasons.append(f"xi_batting_depth_short:{bat_units:.2f}<{rule_cfg.min_xi_batters_or_ar}")

    ip_ok = True
    if impact_sub_row is not None:
        if not rule_cfg.impact_player_active:
            ip_ok = False
            reasons.append("impact_player_unsupported_pre_2023")
        else:
            ip_key = str(impact_sub_row[player_key_col])
            if ip_key in set(xi_df[player_key_col].astype(str)):
                ip_ok = False
                reasons.append("impact_sub_duplicates_xi_player")
            total_ovs = ovs_xi + int(bool(impact_sub_row["is_overseas"]))
            if total_ovs > rule_cfg.max_overseas_xi:
                ip_ok = False
                reasons.append(f"impact_sub_overseas_exceeds_4:{total_ovs}")

    is_feas = size_ok and ovs_ok and wk_ok and bowl_ov_ok and viab_ok and bat_ok and ip_ok
    return {
        "is_feasible": is_feas,
        "xi_size_ok": size_ok,
        "overseas_xi_ok": ovs_ok,
        "wicketkeeper_xi_ok": wk_ok,
        "bowling_overs_ok": bowl_ov_ok,
        "viable_bowlers_ok": viab_ok,
        "batting_depth_ok": bat_ok,
        "impact_player_ok": ip_ok,
        "xi_size": n_xi,
        "xi_overseas_count": ovs_xi,
        "xi_wicketkeepers": wk_xi,
        "xi_projected_overs_per_match": round(ov_cap_per_match, 2),
        "xi_viable_bowlers": viab_bowlers,
        "xi_batting_units": round(bat_units, 2),
        "failure_reasons": reasons,
    }
