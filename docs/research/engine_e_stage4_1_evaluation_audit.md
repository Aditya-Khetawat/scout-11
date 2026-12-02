# SCOUT//11 — Engine E Stage 4.1: Policy Evaluation Integrity Audit

**Scope**: Narrow evaluation, efficiency-metric, squad-accounting, paired-fairness, and statistical-interpretation audit of Stage 4 (`360` paired runs across `2025` Mega & `2026` Mini × `10` franchises × `3` seeds `[42, 101, 202]` × `6` policies), **without** modifying Engines A–D or redesigning policies prior to Stage 5.

---

## 1. Exact Reconciliation of `RAR / ₹1 Cr` (`policy_evaluation.py`)

### Root Cause of Inflated `expected_rar_per_crore_spent` Figures
In Stage 4, `expected_rar_per_crore_spent` was computed per `(season, seed, franchise, policy)` as:

$$\text{total\_rar\_per\_auction\_cr} = \frac{\text{Expected Final Squad RAR}}{\max(\text{Auction Spend Lakh} / 100,\; 0.25)}$$

and averaged unweighted across the 10 franchises. That created **two compounding distortions**:
1. **Numerator–Denominator Scope Mismatch**: The numerator (`expected_team_rar`) includes all **pre-auction retained/traded incumbents** (`55.15` RAR avg in `2025` Mega; `252.89` RAR avg in `2026` Mini), whereas the denominator counts **only new live auction spend** (`₹7.41–₹60.22 Cr`), completely omitting BCCI retention purse deductions (`₹55.85 Cr` avg in `2025`; `₹101.25 Cr` avg in `2026`).
2. **Small-Spend Ratio Explosion in Arithmetic Means**: In `2026` Mini, cash-tight retained squads like **MI** (`407.88` pre-auction retained RAR) spent only `₹260L` (`Balanced` / `Cost-Efficient`: `158.81` / `160.37`) or **`₹30L`** (`Risk-Adjusted`: `421.41 / 0.30 Cr = 1,404.70 RAR/Cr`), skewing the unweighted 10-franchise mean upward (`186.28` vs aggregate `44.83`, `56.27` vs `42.23`, `42.35` vs `22.14`).

### Complete Reconciled Efficiency Table (`n = 30` Runs per Policy × Season)

Legacy `expected_rar_per_crore_spent` is preserved for backward compatibility alongside explicitly named `total_rar_per_auction_crore`, **`total_rar_per_committed_crore`** ($\text{TotalRAR} / \text{CommittedCr}$), **`incremental_acquisition_rar`** ($\text{FinalRAR} - \text{PreAuctionRAR}$), **`incremental_rar_per_auction_crore`** ($\Delta\text{RAR}_{\text{acq}} / \text{AuctionCr}$), and true aggregate portfolio ratios ($\sum \text{RAR} / \sum \text{Cr}$):

| Season | Policy | Total Squad RAR | Retained RAR | Incremental Acq. RAR | Auction Spend (₹L) | Retention Ded. *(Actual Rem.)* ₹L | Legacy `Total / Auc Cr` *(Mean)* | `Total / Committed Cr` *(Mean / Agg)* | **`Incremental RAR / Auc Cr`** *(Mean / **Agg**)* |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2025`** | `baseline_projected_value` | 357.63 | 55.15 | **302.48** | 4,709.0 | 5,585.0 *(5,432.5)* | 7.76 | 3.52 / 3.47 | 6.43 / **6.42** |
| | `balanced_squad_builder` | 337.15 | 55.15 | 282.00 | 6,021.8 | 5,585.0 *(5,432.5)* | 6.14 | 2.90 / 2.90 | 4.85 / **4.68** |
| | `expected_value_maximiser` | 327.75 | 55.15 | 272.60 | 6,000.7 | 5,585.0 *(5,432.5)* | 6.00 | 2.83 / 2.83 | 4.70 / **4.54** |
| | `cost_efficient_value_hunter` | 299.04 | 55.15 | 243.90 | **2,415.3** | 5,585.0 *(5,432.5)* | **13.29** | **3.82 / 3.74** | **10.38 / 10.10** |
| | `baseline_static_wtp` | 275.70 | 55.15 | 220.55 | 6,412.8 | 5,585.0 *(5,432.5)* | 4.82 | 2.30 / 2.30 | 3.59 / **3.44** |
| | `risk_adjusted_strategist` | 221.96 | 55.15 | 166.81 | 1,891.7 | 5,585.0 *(5,432.5)* | 12.68 | 3.04 / 2.97 | 9.02 / **8.82** |
| **`2026`** | `balanced_squad_builder` | **324.50** | 252.89 | **71.60** | 1,465.5 | 10,124.5 *(9,424.0)* | **42.35** | 2.80 / 2.80 | 5.85 / **4.89** |
| | `cost_efficient_value_hunter` | 312.99 | 252.89 | 60.10 | **741.2** | 10,124.5 *(9,424.0)* | **56.27** | **2.90 / 2.88** | **8.41 / 8.11** |
| | `baseline_projected_value` | 310.39 | 252.89 | 57.50 | 1,775.3 | 10,124.5 *(9,424.0)* | 31.68 | 2.61 / 2.61 | 2.99 / **3.24** |
| | `expected_value_maximiser` | 307.37 | 252.89 | 54.48 | 1,721.0 | 10,124.5 *(9,424.0)* | 36.44 | 2.60 / 2.59 | 3.39 / **3.17** |
| | `baseline_static_wtp` | 307.33 | 252.89 | 54.44 | 1,998.3 | 10,124.5 *(9,424.0)* | 32.29 | 2.54 / 2.54 | 2.47 / **2.72** |
| | `risk_adjusted_strategist` | 293.17 | 252.89 | 40.28 | 654.0 | 10,124.5 *(9,424.0)* | 186.28 | 2.74 / 2.72 | 9.93 / **6.16** |

- **Specific Reconciliations**:
  - **2025 `cost_efficient_value_hunter`**: `299.04` total vs `55.15` retained = **`+243.90`** incremental RAR over `₹24.15 Cr` auction spend $\rightarrow$ **`10.38` mean / `10.10` aggregate incremental RAR/Cr**, or **`3.82` mean / `3.74` aggregate total RAR per committed crore** (`₹24.15 + ₹55.85 = ₹80.00 Cr`), vs `13.29` mixed total/auction.
  - **2026 `balanced_squad_builder`**: `324.50` total vs `252.89` retained = **`+71.60`** incremental RAR over `₹14.66 Cr` auction spend $\rightarrow$ **`5.85` mean / `4.89` aggregate incremental RAR/Cr**, and **`2.80` total RAR per committed crore**, whereas `42.35` divided total squad RAR (80% inherited from retainers) by auction spend alone.
  - **2026 `cost_efficient_value_hunter`**: `312.99` total vs `252.89` retained = **`+60.10`** incremental RAR over `₹7.41 Cr` auction spend $\rightarrow$ **`8.41` mean / `8.11` aggregate incremental RAR/Cr** and **`2.90` / `2.88` total RAR per committed crore**, NOT `56.27`.

---

## 2. Squad-Value & Financial Commitment Accounting Verification

Verified programmatically via `audit_simulation_event_invariants` (`360/360` passing) and [test_engine_e_stage4_1.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/tests/test_engine_e_stage4_1.py):
- **Single-Counting Integrity**: Pre-auction retained/traded incumbents (`retained_count`), open-auction purchases (`SOLD`), and `2025` RTM wins (`RTM`) appear **exactly once** in `roster_df` and Engine D `pos_idx`. Zero `UNSOLD` entrants enter any squad; zero candidates appear in multiple teams.
- **Non-Additive Evaluation Parity**: `evaluate_squad_scenarios` uses a shared season-level Engine D `ScenarioPack` (`S = 250`, `seed = 42`) for both `pre_auction_team_rar` and final `expected_team_rar`.
- **Financial Separation**: `opening_auction_purse_lakh` is strictly net of BCCI `retention_slab_deduction_lakh` (kept separate from `retained_actual_remuneration_lakh` and `applicable_salary_cap_lakh` `₹146/₹151 Cr` incremental/match-fee caps).

---

## 3. Policy Comparison Fairness & Leakage Checks

- **Identical Starting Basis & Paired CRNs**: Within each `(season, seed, franchise_id)`, all 6 policies initialize from `base_state.clone()`, identical `lot_sequence`, identical pools, and pre-drawn competitor CRNs (`crn_draws[(ck, fid)] = (u_enter, z_noise)`), isolating target policy behavior cleanly across all `10` franchises × `3` seeds (`30` paired runs per policy × season).
- **Zero Future Leakage Verification**: Poisoning `2026` held-out `actual_total_rar`, `actual_xi_matches`, and `actual_nominal_price_lakh` to `9999.0` in [test_engine_e_stage4_1.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/tests/test_engine_e_stage4_1.py) left `results_df` (all non-descriptive columns) and `decisions_df` **bit-for-bit identical**.

---

## 4. Empirical Investigation of Stage 4 Trade-Offs (`seed = 42` Decision Audit)

From exact decision-reason logs across `2025` Mega (`30` runs/policy):
1. **Why `balanced_squad_builder` averages `19.53` players (`14.9` buys) in `2025`**:
   Across `10` teams (`seed = 42`), Balanced emitted **`2,927` `PASS` (`low_structural_gap_fit`)** + **`186` `WAIT` (`role_saturated`)** + **`116` `WAIT` (`purse_reserved_for_unresolved_gaps`)** + **`220` `PASS_CONSTRAINT` (`reserve_protected_purse`)**. Once core 8 roles reach `7.53/8` (`0.03` gaps), `gap_score < 0.20 and mrar < 4.0` vetoes inexpensive bench upgrades until emergency `urgent_slot_need` kicks in near `19` players. **Yes — both the `110L` gap-reserve heuristic and `low_structural_gap_fit` filter overly restrict squad depth**, cutting `depth_insurance_rar` (`4.30` vs `7.65` EV).
2. **Why `risk_adjusted_strategist` leaves `₹4,523.3L` unspent (`2025`)**:
   Balanced against competitors using `calibrated_central_wtp`, `risk_adjusted_strategist` logged **`2,856` `PASS` (`excess_downside_variance_vs_risk_adjusted_wtp`)** + `90` `cold_start` rejections. **Yes — compounding variance shrinkage** (`wtp_conservative` already discounting `p25` RAR + lower log residual, shrunk again by clearing/availability spread and filtered by `mrar - 0.30*msd - 2.5*avail_spread`) systematically loses contested starter auctions.
3. **Why `cost_efficient_value_hunter` reported extreme efficiency**: Driven primarily by the legacy `TotalSquadRAR / AuctionSpend` scope mismatch + small-denominator mini-auction outliers (`160.37` at `2026 MI`), though it still leads true **incremental efficiency (`10.10` in `2025`, `8.11` in `2026`)** and **`total_rar_per_committed_crore` (`3.74` / `2.88`)**.
4. **Why `baseline_projected_value` topped `2025` Mega (`357.63`)**: Authentic mechanical insight, not an evaluation bug. In `2025` rebuilds, myopic `marginal_rar` against an empty 11 over-inflates early bids (`expected_value_maximiser` spends `₹6,001L`), whereas `baseline_projected_value` prices steadily on standalone `uncond_rar * 1.35 * LPW_E` (`932` bids, `₹4,709L` spend, `19.9` deep high-value buys), outscoring Balanced (`337.15`) in `2025` while trailing Balanced (`324.50` vs `310.39`) and leaving `0.43` critical gaps vs `0.03` once retained cores dominate (`2026` Mini).

---

## 5. Statistical Interpretation Across Three Seeds (`42`, `101`, `202`)

With only **$n_{\text{seeds}} = 3$ independent auction-order replicates**, **no policy can be declared statistically superior**, and `2025` Mega vs `2026` Mini must remain strictly separate:

| Season | Policy | Seed `42` | Seed `101` | Seed `202` | 3-Seed Mean ± SD (`Range`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`2025`** | `baseline_projected_value` | 355.48 | 342.03 | 375.37 | `357.63 ± 16.77` (`33.33`) |
| (`Mega`) | `balanced_squad_builder` | 347.45 | 329.80 | 334.19 | `337.15 ± 9.19` (`17.65`) |
| | `expected_value_maximiser` | 329.93 | 328.62 | 324.70 | `327.75 ± 2.72` (`5.23`) |
| | `cost_efficient_value_hunter` | 278.97 | 293.98 | 324.18 | `299.04 ± 23.02` (`45.20`) |
| | `baseline_static_wtp` | 276.30 | 275.00 | 275.79 | `275.70 ± 0.65` (`1.30`) |
| | `risk_adjusted_strategist` | 199.06 | 237.06 | 229.78 | `221.96 ± 20.17` (`38.00`) |
| **`2026`** | `balanced_squad_builder` | 322.50 | 321.31 | 329.69 | `324.50 ± 4.53` (`8.38`) |
| (`Mini`) | `cost_efficient_value_hunter` | 310.92 | 310.36 | 317.69 | `312.99 ± 4.08` (`7.32`) |
| | `baseline_projected_value` | 309.27 | 317.35 | 304.54 | `310.39 ± 6.48` (`12.81`) |
| | `expected_value_maximiser` | 308.10 | 306.16 | 307.87 | `307.37 ± 1.06` (`1.94`) |
| | `baseline_static_wtp` | 307.65 | 302.87 | 311.48 | `307.33 ± 4.31` (`8.60`) |
| | `risk_adjusted_strategist` | 293.18 | 292.40 | 293.93 | `293.17 ± 0.77` (`1.53`) |

- **Paired Differences (`n = 30` Franchise × Seed Pairs)**:
  - In `2025` Mega, `balanced_squad_builder - expected_value_maximiser` averages **`+9.40 ± 33.08 RAR`** (range `[-49.78, +76.21]`, Balanced wins `63.3%`) — substantial overlap across franchises; meanwhile `expected_value - risk_adjusted` is **`+105.79 ± 39.19 RAR`** (`100%` positive).
  - In `2026` Mini, `balanced_squad_builder - expected_value_maximiser` averages **`+17.12 ± 17.58 RAR`** (range `[-19.22, +42.89]`, Balanced wins `80.0%` and leads every seed cleanly), while `balanced_squad_builder - cost_efficient_value_hunter` averages `+11.51 ± 18.08 RAR` (`76.7%` positive) vs `₹724.3L` extra auction spend.
