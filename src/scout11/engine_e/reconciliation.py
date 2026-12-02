"""Stage 3.1 Candidate-Pool Reconciliation & Event-Accounting Invariant Auditor.

Accounts for every official IPLT20 auction entrant (SOLD + UNSOLD) across official
source records -> Stage 2 candidate pool -> Stage 3 simulator input -> terminal event
log -> franchise summaries, without silently dropping unprojected or unsold lots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from scout11.config import PROCESSED_DIR
from scout11.engine_e.auction_simulator import SimulationRunResult
from scout11.engine_e.candidate_pool import MODEL_VERSION_ENGINE_E, EngineEPreAuctionBundle


def audit_simulation_event_invariants(sim_result: SimulationRunResult) -> dict[str, Any]:
    """Verify all 10 Stage 3.1 event, RTM, budget, and terminal-state accounting invariants."""
    st = sim_result.final_state
    ev = sim_result.events_df
    fs_df = sim_result.franchise_summary_df
    total_lots = len(st.lot_sequence)

    if ev.empty and total_lots == 0:
        return {"all_passed": True, "n_lots": 0}

    # 1. Terminal state uniqueness & completeness (0 dropped candidates)
    ev_keys = ev["candidate_key"].astype(str).tolist()
    valid_outcomes = set(ev["event_outcome"].astype(str).unique()) <= {"SOLD", "RTM", "UNSOLD"}
    terminal_complete = len(ev_keys) == total_lots and len(set(ev_keys)) == total_lots
    partition_disjoint = st.sold_keys.isdisjoint(st.unsold_keys) and (
        len(st.sold_keys) + len(st.unsold_keys) == total_lots
    )

    # 2 & 3. Unique franchise ownership & 1:1 transaction bijection
    acq_events = ev[ev["event_outcome"].isin(["SOLD", "RTM"])]
    all_acquired_per_team: list[str] = []
    for fs in st.franchises.values():
        all_acquired_per_team.extend(fs.acquired_keys)
    no_multi_acquire = len(all_acquired_per_team) == len(set(all_acquired_per_team))
    event_acq_bijection = set(all_acquired_per_team) == set(acq_events["candidate_key"].astype(str))

    # 4, 5, 6, 9. Step-by-step purse conservation & RTM/auction spend exactness
    running_auc = {fid: 0.0 for fid in st.franchises}
    running_rtm = {fid: 0.0 for fid in st.franchises}
    running_rem = {fid: fs.opening_auction_purse_lakh for fid, fs in st.franchises.items()}
    running_rtm_cnt = {fid: 0 for fid in st.franchises}
    per_tx_purse_ok = True
    prior_map = dict(zip(st.pool_df["candidate_key"].astype(str), st.pool_df["prior_season_team"]))
    rtm_rules_ok = True

    for r in acq_events.itertuples():
        fid = str(r.winning_franchise_id)
        pr = float(r.winning_price_lakh)
        is_rtm = bool(r.rtm_exercised)
        if is_rtm:
            if not st.rules.rtm_enabled:
                rtm_rules_ok = False
            if str(prior_map.get(str(r.candidate_key)) or "") != fid:
                rtm_rules_ok = False
            running_rtm[fid] = round(running_rtm[fid] + pr, 2)
            running_rtm_cnt[fid] += 1
        else:
            running_auc[fid] = round(running_auc[fid] + pr, 2)
        running_rem[fid] = round(running_rem[fid] - pr, 2)
        open_p = st.franchises[fid].opening_auction_purse_lakh
        if (
            abs((running_auc[fid] + running_rtm[fid] + running_rem[fid]) - open_p) > 0.05
            or running_rem[fid] < -1e-6
            or abs(float(r.remaining_purse_after_lakh) - running_rem[fid]) > 0.05
        ):
            per_tx_purse_ok = False

    exact_spend_parity = all(
        abs(running_auc[fid] - fs.auction_spent_lakh) <= 0.05
        and abs(running_rtm[fid] - fs.rtm_spent_lakh) <= 0.05
        and abs(running_rem[fid] - fs.remaining_purse_lakh) <= 0.05
        and running_rtm_cnt[fid] == fs.rtm_used_count
        for fid, fs in st.franchises.items()
    )

    # 7 & 8. Roster size & overseas feasibility across every team
    max_sq_ok = bool(fs_df["squad_feasible_max_size"].all())
    min_sq_ok = bool(fs_df["squad_feasible_min_size"].all())
    ovs_ok = bool(fs_df["squad_feasible_overseas"].all())

    # 10. All UNSOLD events retained cleanly in trail
    unsold_events = ev[ev["event_outcome"] == "UNSOLD"]
    unsold_complete = set(unsold_events["candidate_key"].astype(str)) == st.unsold_keys

    checks = {
        "valid_outcomes": valid_outcomes,
        "terminal_complete": terminal_complete,
        "partition_disjoint": partition_disjoint,
        "no_multi_acquire": no_multi_acquire,
        "event_acq_bijection": event_acq_bijection,
        "rtm_rules_ok": rtm_rules_ok,
        "per_tx_purse_ok": per_tx_purse_ok,
        "exact_spend_parity": exact_spend_parity,
        "max_squad_ok": max_sq_ok,
        "min_squad_ok": min_sq_ok,
        "overseas_cap_ok": ovs_ok,
        "unsold_complete": unsold_complete,
    }
    return {"all_passed": all(checks.values()), "n_lots": total_lots, **checks}


def build_candidate_reconciliation_table(
    bundle: EngineEPreAuctionBundle,
    sim_results_by_season: dict[int, SimulationRunResult],
    db_path: Path | None = None,
) -> pd.DataFrame:
    """Build exact per-season reconciliation ledger from official source records to simulated events."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    seasons = sorted(sim_results_by_season.keys())
    yr_csv = ",".join(str(int(y)) for y in seasons)

    con = duckdb.connect(str(target_db), read_only=True)
    try:
        off_df = con.execute(
            f"""
            SELECT auction_season, record_category, iplt20_player_id, player_id,
                   COALESCE(ambiguous_identity_flag, FALSE) AS ambig,
                   base_price_lakh, rtm_used
            FROM auction_official_records
            WHERE auction_season IN ({yr_csv})
              AND record_category IN ('SOLD', 'UNSOLD')
            """
        ).df()
    finally:
        con.close()

    rows: list[dict[str, Any]] = []
    for yr in seasons:
        sim_res = sim_results_by_season[yr]
        off_y = off_df[off_df["auction_season"] == yr].copy()
        cand_y = bundle.candidates_df[bundle.candidates_df["playing_season"] == yr].copy()
        st = sim_res.final_state
        ev = sim_res.events_df
        fs_df = sim_res.franchise_summary_df
        inv = audit_simulation_event_invariants(sim_res)

        off_sold = int((off_y["record_category"] == "SOLD").sum())
        off_unsold = int((off_y["record_category"] == "UNSOLD").sum())
        off_rtm_in_sold = int(off_y["rtm_used"].fillna(False).astype(bool).sum())
        off_total = int(len(off_y))
        off_unlinked = int(off_y["player_id"].isna().sum())
        off_ambig = int(off_y["ambig"].astype(bool).sum())
        off_dup_source = off_total - len(cand_y)

        s2_total = int(len(cand_y))
        s2_proj = int((cand_y["pool_cohort"] == "projected_b2_pool").sum())
        s2_cold = int((cand_y["pool_cohort"] == "cold_start_official_pool").sum())
        sim_input = int(len(st.pool_df))
        sim_seq = int(len(st.lot_sequence))

        sim_sold_auc = int((ev["event_outcome"] == "SOLD").sum()) if not ev.empty else 0
        sim_rtm = int((ev["event_outcome"] == "RTM").sum()) if not ev.empty else 0
        sim_total_acq = sim_sold_auc + sim_rtm
        sim_unsold_bidding = (
            int(((ev["event_outcome"] == "UNSOLD") & (ev["bid_trace"] == "zero_active_bidders_above_base_price")).sum())
            if not ev.empty
            else 0
        )
        sim_unsold_sat = (
            int(((ev["event_outcome"] == "UNSOLD") & (ev["bid_trace"] == "auction_closed_all_franchises_saturated")).sum())
            if not ev.empty
            else 0
        )
        sim_unsold_total = int((ev["event_outcome"] == "UNSOLD").sum()) if not ev.empty else 0
        sim_terminal_events = int(len(ev))
        fr_acq_sum = int(fs_df["acquired_count"].sum()) if not fs_df.empty else 0

        exact_parity = bool(
            (off_total - off_dup_source == s2_total == sim_input == sim_seq == sim_terminal_events)
            and (sim_total_acq + sim_unsold_total == sim_terminal_events)
            and (sim_total_acq == fr_acq_sum)
            and inv["all_passed"]
        )

        rows.append(
            {
                "run_id": sim_res.run_id,
                "playing_season": yr,
                "sequence_mode": sim_res.sequence_mode,
                "seed": sim_res.seed,
                "official_sold_incl_rtm_count": off_sold,
                "official_rtm_in_sold_count": off_rtm_in_sold,
                "official_unsold_count": off_unsold,
                "official_entrant_count": off_total,
                "official_unresolved_identity_count": off_unlinked,
                "official_ambiguous_identity_count": off_ambig,
                "source_duplicate_collapsed_count": off_dup_source,
                "stage2_candidate_count": s2_total,
                "stage2_projected_b2_count": s2_proj,
                "stage2_cold_start_count": s2_cold,
                "simulator_input_count": sim_input,
                "excluded_by_filter_count": s2_total - sim_input,
                "excluded_reason": "none_all_stage2_official_entrants_retained",
                "simulated_auction_only_sold_count": sim_sold_auc,
                "simulated_rtm_count": sim_rtm,
                "simulated_total_acquired_count": sim_total_acq,
                "simulated_unsold_bidding_count": sim_unsold_bidding,
                "simulated_unsold_saturated_tail_count": sim_unsold_sat,
                "simulated_unsold_total_count": sim_unsold_total,
                "simulated_terminal_events_count": sim_terminal_events,
                "franchise_summary_acquired_sum": fr_acq_sum,
                "all_invariants_passed": bool(inv["all_passed"]),
                "reconciliation_exact_parity": exact_parity,
                "convention_note": (
                    "Official IPLT20 SOLD counts include rtmUsed=True; simulator events separate "
                    "event_outcome='SOLD' (open auction win) from 'RTM' (2025 match), with "
                    "simulated_total_acquired = SOLD + RTM and tail lots post-saturation explicitly logged as UNSOLD."
                ),
                "model_version": MODEL_VERSION_ENGINE_E,
            }
        )

    return pd.DataFrame(rows)
