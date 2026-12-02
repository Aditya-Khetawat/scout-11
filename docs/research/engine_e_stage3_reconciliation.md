# SCOUT//11 — Engine E Stage 3.1: Simulation Coverage & Accounting Audit

**Scope**: Narrow audit tracing `auction_official_records` (`2025` Mega & `2026` Mini) through Stage 2 candidate construction ([candidate_pool.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/candidate_pool.py)), Stage 3 dynamic state ([auction_state.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/auction_state.py)), and sequential clearing ([auction_simulator.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/auction_simulator.py)), without redesigning the simulator or implementing Stage 4 policies.

---

## 1. Root Cause of the Reported Count Discrepancy

Tracing every entrant from `auction_official_records` (`SOLD` + `UNSOLD`) through Stage 2 and Stage 3 established **two exact causes**:

1. **Primary Root Cause — Early Loop Termination Dropped Saturated Tail Lots (`-179` in `2025`, `-206` in `2026`)**:
   Zero candidates were excluded prior to simulation: Stage 2 `candidates_df`, simulator `pool_df`, and `lot_sequence` all contained the complete **`575`** (`2025`) and **`369`** (`2026`) official entrants (`0` duplicates, `0` eligibility exclusions). However, `run_sequential_auction()` terminated its `while not sim_state.is_auction_complete():` loop as soon as all 10 franchises either reached `max_squad_size = 25` or fell below `budget_max_bid_lakh = ₹30L` (`current_lot_idx = 396` in `2025`, `163` in `2026`), leaving the remaining **`179`** (`2025`) and **`206`** (`2026`) unvisited tail lots without terminal `UNSOLD` rows in `events_df`.
2. **Secondary Reporting Convention — `SOLD` vs. `RTM` Mutual Exclusivity in `2025`**:
   Official IPLT20 `sold.json` includes `rtmUsed = True` records inside its `182` `SOLD` count (`174` non-RTM + `8` RTM). By contrast, Stage 3 event logs split `event_outcome = 'SOLD'` (`186`) from `event_outcome = 'RTM'` (`4`), giving `186 + 4 = 190` total acquisitions (plus `206` active-bidding `UNSOLD` = `396` active lots prior to the `179` saturated tail).

**Targeted Resolution Applied**:
- In [auction_simulator.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/auction_simulator.py), `run_sequential_auction()` now flushes any remaining tail lots after early franchise saturation via `apply_unsold_transaction(..., reason="auction_closed_all_franchises_saturated")` (when `max_lots is None`). Because flushing consumes zero RNG draws and occurs only after every franchise's feasible purchasing capacity is exhausted, active bidding prices and winners stay bit-for-bit identical while `events_df` achieves **100% terminal lot coverage (`575 == 575` in `2025`, `369 == 369` in `2026`)**.
- Implemented [reconciliation.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/reconciliation.py) (`build_candidate_reconciliation_table`, `audit_simulation_event_invariants`) and persisted `auction_candidate_reconciliation` to `data/processed/auction_candidate_reconciliation.parquet` and `data/processed/scout11.duckdb`.

---

## 2. Candidate Pool & Cold-Start Treatment Audit

- **No Incorrect Exclusions (`2025` & `2026`)**: All `575` (`2025`) and `369` (`2026`) official entrants enter Stage 2, `pool_df`, `lot_sequence`, and `events_df` (`excluded_by_filter_count = 0`).
- **Unresolved & Ambiguous Identities Preserved**: `105` unlinked / `20` ambiguous entrants (`2025`) and `109` unlinked / `23` ambiguous entrants (`2026`) remain in `cold_start_official_pool` keyed by `cold_<iplt20_player_id>`.
- **Cold-Start Fallback Provenance**: All `235` (`2025`) and `238` (`2026`) unprojected entrants carry `is_rankable_cricketing = False`, `projection_status = "unranked_cold_start_no_b2_projection"`, known official `base_price_lakh`, `auction_role`, `is_overseas`, `capped_status`, and conservative `< t` historical cold-start priors (never silently dropped or converted to fabricated zero-variance ratings). Under `seed = 42`, `38` cold-start entrants cleared in `2025` and `31` in `2026`.

---

## 3. Final Candidate Reconciliation (`auction_candidate_reconciliation`)

| Metric | `2025` (`Mega`) | `2026` (`Mini`) | Notes |
| :--- | :---: | :---: | :--- |
| **Official `SOLD` (incl. RTM)** | **182** (`8` RTM) | **77** (`0` RTM) | Directly from `auction_official_records` |
| **Official `UNSOLD`** | **393** | **292** | Directly from `auction_official_records` |
| **Official Entrant Count** | **575** | **369** | Exact sum of official `SOLD + UNSOLD` |
| Unresolved / Ambiguous Identity | `105` / `20` | `109` / `23` | Routed cleanly into `cold_start_official_pool` |
| Source Duplicates Collapsed | `0` | `0` | Unique `(season, candidate_key)` parity |
| **Stage 2 Candidate Count** | **575** | **369** | `340` projected + `235` cold (`25`); `131` + `238` (`26`) |
| **Simulator Input & `lot_sequence`** | **575** | **369** | `0` excluded by simulator filters |
| Simulated Auction `SOLD` (`!= RTM`) | `186` | `73` | Open ascending auction wins |
| Simulated `RTM` Acquisitions | `4` | `0` | Enabled **only** in `2025` (`6 - retained` caps) |
| **Simulated Total Acquisitions** | **190** | **73** | Matches `SUM(franchise_summary.acquired_count)` |
| Simulated `UNSOLD` (Active Bidding) | `206` | `90` | `bid_trace = zero_active_bidders_above_base_price` |
| Simulated `UNSOLD` (Saturated Tail) | `179` | `206` | `bid_trace = auction_closed_all_franchises_saturated` |
| **Simulated Total `UNSOLD`** | **385** | **296** | Zero omitted `UNSOLD` entrants |
| **Simulated Terminal Events** | **575** | **369** | **`100.0%` exact official parity (`True`)** |

---

## 4. Event Accounting & Purse Invariant Validation (`audit_simulation_event_invariants`)

All **12** programmatic invariant checks passed (`all_passed = True`) on both `2025` (`575` lots) and `2026` (`369` lots):
1. **Terminal State Uniqueness (`valid_outcomes`, `terminal_complete`, `partition_disjoint`)**: Every `lot_sequence` candidate terminates in exactly one mutually exclusive state (`SOLD`, `RTM`, or `UNSOLD`); `len(events_df) == len(lot_sequence)`.
2. **Unique Franchise Ownership (`no_multi_acquire`, `event_acq_bijection`)**: Disjoint `acquired_keys` across all 10 teams matching `SOLD | RTM` events 1:1.
3. **Season-Exact RTM Accounting (`rtm_rules_ok`)**: All `4` `2025` RTMs matched prior `2024` `final_season` teams (`PBKS`, `SRH`, `RCB`, `LSG`), decremented `rtm_remaining` cleanly by `1`, and `2026` recorded exact `0` RTMs.
4. **Per-Transaction & Aggregate Purse Conservation (`per_tx_purse_ok`, `exact_spend_parity`)**: After every individual sale event, `auction_spent_lakh + rtm_spent_lakh + remaining_purse_lakh == opening_auction_purse_lakh` (`±0.05L`) with `remaining_purse_lakh >= 0.0`, summing exactly to final franchise spend (`₹61,575L` total spend in `2025`; `₹16,065L` in `2026`).
5. **Hard Squad & Overseas Limits (`max_squad_ok`, `min_squad_ok`, `overseas_cap_ok`)**: All `10/10` teams satisfy `18 <= squad_size <= 25` and `overseas <= 8` in both seasons.
6. **Complete UNSOLD Ledger (`unsold_complete`)**: Every `UNSOLD` candidate (both active-bidding and post-saturation tail) is preserved in `events_df`.
