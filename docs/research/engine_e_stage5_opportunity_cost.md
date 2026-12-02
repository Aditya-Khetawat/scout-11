# SCOUT//11 — Engine E Stage 5: Dynamic Opportunity Cost & Continuation Value

> **Executive Verdict**: Replacing myopic reserve heuristics with explicit forward-looking continuation value $V(Q, B, \mathcal{R}_{\text{future}})$ across $M$ shared-CRN future opportunity scenarios systematically elevates final squad strength and CVaR-20% across both auction regimes (`100.0%` hard-invariant compliance across all `600` paired simulations; `2025` Mega `+74.97` to `+140.07` expected team RAR across the four strategic policy families; `2026` Mini `+21.67` to `+46.90` RAR at `86.7%–100.0%` paired win rates). Crucially, modelling competition uncertainty and non-additive portfolio continuation reveals an essential economic nuance: in `2025` Mega, continuation-aware policies deploy substantially more previously idle purse (`+1,746L` to `+2,286L`) to buy higher-value squads (`431.26–479.01` RAR), which trades away peak marginal RAR per crore (`9.15 -> 7.16` RAR/Cr for `cost_efficient_value_hunter_oc`), whereas in `2026` Mini they simultaneously lift squad quality **and** incremental RAR per crore across three of the four policies.

---

## 1. Motivation & Economic Formulation

Stage 4 established that dynamic marginal RAR, role gaps, and overseas crowding differentiate auction philosophies under shared CRNs (`run_paired_policy_evaluation`). However, Stage 4 policies relied on **local, myopic state summaries** and **fixed budget-reserve heuristics** (e.g., reserving `₹110L` / `₹75L` per unresolved role gap or static pace hurdles) without inspecting the **actual remaining unvisited candidate queue** $\mathcal{R}_{\text{future}} = \text{lot\_sequence}[\text{idx}+1:] \setminus \mathcal{A}_{\text{sold}}$.

Stage 5 replaces those static approximations with an explicit sequential decision comparison at every candidate lot $p$ at bid price $c$:

$$
\Delta_{\text{net}}(p, c \mid Q, B, \mathcal{R}_{\text{future}}) = V_{\text{cont}}\big(Q \cup \{p\},\; B - c,\; \mathcal{R}_{\text{future}} \setminus \{p\}\big) - V_{\text{cont}}\big(Q,\; B,\; \mathcal{R}_{\text{future}} \setminus \{p\}\big)
$$

$$
\text{Opportunity Cost}(p, c) = \underbrace{\big[V_{\text{static}}(Q \cup \{p\}) - V_{\text{static}}(Q)\big]}_{\text{Standalone non-additive marginal RAR}} - \Delta_{\text{net}}(p, c \mid Q, B, \mathcal{R}_{\text{future}})
$$

and defines the **continuation reservation bid** $c^*$ cleanly as the discrete IPL-grid clearing ceiling where $\Delta_{\text{net}}(p, c^* \mid \cdot) \ge -0.25\text{ RAR}$ respects the reserve-protected purse cap `budget_max_bid_lakh`:

$$
\text{Acquire}(p, c) \iff \Delta_{\text{net}}(p, c \mid Q, B, \mathcal{R}_{\text{future}}) \ge 0 \iff c \le c^*(Q, B, \mathcal{R}_{\text{future}})
$$

Three structural safeguards prevent estimation pathologies:

1. **Zero double-counting**: $\mathcal{R}_{\text{future}}$ strictly excludes the current candidate `lot_sequence[current_lot_idx]`, already-acquired players `acquired_by_any_keys`, and retained incumbents $Q$. Standalone value is evaluated purely on $Q \cup \{p\}$ and compared directly against full end-of-auction continuation portfolios under **identical CRN draws (`lot_seed`)**.
2. **Competition-discounted future availability**: Naive continuation assuming every future target remains available for `base_price` creates a destructive "pass everything now, buy everyone cheap later" mirage. Each future lot $j \in \mathcal{R}_{\text{future}}$ draws availability from $p_{\text{win\_avail}, j} = \text{clip}(0.92 - 0.45 \cdot \min(p_{\text{2+ comp}, j}, 1.0),\; 0.28,\; 0.94)$ and log-normal clearing uncertainty around Stage 2 two-stage OOS clearing predictions (`pred_clear_price_if_sold_nominal_lakh`, `clearing_price_sd_log`).
3. **Strict zero future leakage**: Continuation lookahead consumes only pre-cutoff Engine A/B2/B3/D features, OOS $< t$ Stage 2 clearing/demand predictions, and live room state. Poisoning held-out `actual_total_rar`, `actual_is_sold`, and `actual_nominal_price_lakh` induces **zero numerical change** (`test_zero_future_leakage_poisoning_stage5`).

---

## 2. Continuation Architecture & Implementation

| Module | Purpose | Implementation |
|---|---|---|
| Fast Team & Continuation Estimator | Pre-indexed CRN team evaluator (`fast_evaluate_squad_subset`), role/value future shortlist (`select_future_shortlist`), M-scenario continuation rollouts (`estimate_continuation_value`), and exact HiGHS MILP benchmark (`benchmark_continuation_vs_exact_milp`) | [`continuation_value.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/continuation_value.py) |
| Acquire-vs-Pass Decomposition | Shared-CRN counterfactual comparator computing `v_pass_expected_rar`, `v_acq_expected_rar`, `net_acquisition_advantage_rar`, `purse_slot_opportunity_cost_rar`, monotonic binary-search `continuation_reservation_bid_lakh`, and `+25%` competition sensitivity (`evaluate_acquire_vs_pass`) | [`opportunity_cost.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/opportunity_cost.py) |
| Stage 5 Policy Integration | Preserves all 6 `ALL_STAGE4_POLICIES` untouched while adding 4 continuation-aware counterparts (`STAGE5_OPPORTUNITY_POLICIES`) inside `_evaluate_stage5_opportunity_policy` | [`policies.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/policies.py#L549-L780) |
| Paired Multi-Seed Harness & Diagnostics | Runs all 10 policies paired under identical CRNs, summarizes paired `Stage5 - Stage4` deltas, isolates lot-level decision flips, and runs MILP & order-sensitivity benchmarks | [`stage5_evaluation.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/stage5_evaluation.py) |
| Warehouse Persistence | Adds `auction_stage5_results`, `auction_stage5_comparison`, `auction_stage5_decisions`, and `auction_continuation_diagnostics` to DuckDB/Parquet | [`duckdb_store.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/warehouse/duckdb_store.py#L92-L99) |

### Strategic Integration Across the Four Policy Philosophies

1. **`expected_value_maximiser_oc`**: Bids strictly up to the continuation breakeven reservation ceiling `continuation_reservation_bid_lakh` where `V(Acquire at c) >= V(Pass)` under expected Engine D portfolio RAR (`net_acquisition_advantage_rar >= -0.25`), emitting `WAIT` whenever `purse_slot_opportunity_cost_rar > 1.0` outweighs standalone gain.
2. **`risk_adjusted_strategist_oc`**: Combines `0.60 * net_acquisition_advantage_rar + 0.40 * net_cvar20_advantage_rar` minus availability-spread and RAR-SD penalties, discounting `continuation_reservation_bid_lakh` for `clearing_price_sd_log` and availability dispersion while rejecting downside traps that hurt portfolio CVaR-20.
3. **`balanced_squad_builder_oc`**: Replaces Stage 4's hardcoded `₹110L`/`₹75L` gap reserve with endogenous future `role_balance_penalty` across `SQUAD_BALANCE_TARGETS`. When the team already holds depth in the candidate's role while scarce gaps (`>= 0.50`) remain unfilled and future alternatives carry positive opportunity cost, it emits `WAIT`.
4. **`cost_efficient_value_hunter_oc`**: Requires `net_acquisition_advantage_rar >= 0` and reservation value above expected clearing cost, capping ceiling via `min(continuation_reservation_bid_lakh, max(1.25 * wtp_model_e, 0.90 * continuation_reservation_bid_lakh))` so purchases remain anchored to Model E clearing value while deploying capital dynamically when remaining purse shadow price (`shadow_price_per_100l_rar`) falls.

---

## 3. Approximation Parity vs Exact Engine D MILP & Competition Discount

Table 1 summarizes `benchmark_continuation_vs_exact_milp` (`seed=42`) across representative opening/tight-purse states in `2025` Mega and `2026` Mini (`auction_continuation_diagnostics`). To isolate approximation error cleanly from competition sniping uncertainty, we report **both** the deterministic-availability fast rollout (`deterministic_fast_expected_rar`, matching HiGHS MILP's 100%-availability assumption) and the competition-discounted stochastic rollout (`stochastic_fast_expected_rar`).

| Season | Franchise | Opening Purse (L) | Open Slots | Stochastic Fast RAR | Det. Fast RAR | Exact MILP RAR | Det. Fast − MILP | Comp. Discount (Det − Stoch) | Fast (ms) | MILP (ms) | Speedup |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 | PBKS | 11,050.0 | 23 | 243.32 | 508.37 | 655.07 | -146.70 | +265.05 | 5.35 | 193.53 | **36.2x** |
| 2025 | CSK | 5,500.0 | 20 | 383.94 | 559.52 | 563.79 | -4.27 | +175.59 | 5.03 | 406.29 | **80.8x** |
| 2025 | RR | 4,100.0 | 19 | 370.32 | 531.00 | 546.53 | -15.53 | +160.68 | 5.22 | 852.35 | **163.3x** |
| 2026 | KKR | 6,430.0 | 13 | 296.80 | 341.03 | 384.18 | -43.15 | +44.23 | 6.21 | 114.10 | **18.4x** |
| 2026 | RCB | 1,640.0 | 8 | 372.08 | 375.54 | 392.92 | -17.38 | +3.46 | 4.56 | 121.28 | **26.6x** |
| 2026 | MI | 275.0 | 5 | 453.74 | 458.53 | 431.42 | +27.11 | +4.80 | 3.60 | 137.61 | **38.2x** |

**Key Diagnostic Findings**:
- **Speed**: Fast continuation runs in **3.60–6.21 ms** per state vs **114.10–852.35 ms** for HiGHS (`18.4x–163.3x` faster), keeping 600 full multi-seed paired auctions feasible inside ~22 minutes (`4.4–6.5 s` per 2025 team run vs `1.6–1.8 s` for Stage 4).
- **Approximation Accuracy & Where It Diverges**: On constrained purses (`CSK 2025`, `RR 2025`, `RCB 2026`), the fast shortlist approximation matches exact MILP within **`-4.27` to `-17.38` RAR** (`0.8%–4.4%`). On ultra-deep `PBKS 2025` (`₹11,050L`, 23 slots), truncating to the top `28`-player shortlist and sequential greedy picks understates full-universe MILP by **`-146.70` RAR**; conversely on `MI 2026` (`₹275L`, 5 slots), sequential pick greedy differs by `+27.11` RAR because `fast_evaluate_squad_subset` uses `40` scenarios and unconstrained XI-ordering heuristic relative to exact MILP's strict 120-scenario feasible overs/bowler constraints.
- **Competition Uncertainty Haircut**: Pricing in rival competition wipes **`160.68–265.05 RAR`** off naive deterministic lookahead in `2025` Mega (vs only `3.46–44.23 RAR` in `2026` Mini). Increasing competitor intensity by `+25%` (`availability_sensitivity_plus25pct_comp_rar` on lot 0) shifts initial net acquisition advantage cleanly in opposite directions depending on whether the lot is relatively protected (`+8.17` / `+7.29` RAR on KKR/RCB 2026 when tightening hurts future alternatives more) vs contested (`-0.64` on CSK 2025). Holding `future_pool` set identical at `lot_idx=0`, `v_pass_tier_order_rar` equals `v_pass_shuffled_order_rar` (`232.068`, `394.230`) because `select_future_shortlist` operates order-agnostically across unvisited lots; sequence order matters only through prior lots depleting `future_pool` (`test_sequence_position_and_availability_sensitivity`).

---

## 4. Full Paired Multi-Seed Results (`2025` Mega & `2026` Mini, `n = 30` Runs/Policy)

All `600` paired simulations (`2 seasons × 10 franchises × 3 seeds [42, 101, 202] × 10 policies`) passed `100.0%` of Stage 3.1/4.1 accounting, overseas, squad-size, and purse-conservation invariants.

### Table 2: Overall Season Policy Ranking (Post-Auction Engine D 250-Scenario Evaluation)

| Season | Policy | Category | EV Team RAR | Inc. RAR | CVaR-20 RAR | Spend (L) | Rem. Purse (L) | Squad | OVS | Roles (/8) | Crit. Gaps | Agg. Inc RAR/Cr |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2025** | `cost_efficient_value_hunter_oc` | **Stage 5** | **479.01** | **423.76** | **334.21** | 5,922.5 | 492.5 | 24.53 | 7.73 | **7.90** | **0.00** | 7.16 |
| 2025 | `expected_value_maximiser_oc` | **Stage 5** | 447.39 | 392.13 | 301.98 | 6,244.3 | 170.7 | 23.70 | 7.63 | 7.40 | 0.17 | 6.28 |
| 2025 | `baseline_projected_value` | Baseline | 438.80 | 383.54 | 285.23 | 6,311.8 | 103.2 | 19.33 | 7.53 | 6.67 | 0.50 | 6.08 |
| 2025 | `balanced_squad_builder_oc` | **Stage 5** | 431.26 | 376.00 | 290.19 | 6,005.8 | 409.2 | 24.83 | 7.97 | 7.63 | **0.00** | 6.26 |
| 2025 | `cost_efficient_value_hunter` | Stage 4 | 404.04 | 348.79 | 270.56 | 3,811.7 | 2,603.3 | 25.00 | 6.57 | 7.50 | 0.03 | 9.15 |
| 2025 | `risk_adjusted_strategist_oc` | **Stage 5** | 346.77 | 291.52 | 226.63 | 3,325.5 | 3,089.5 | 25.00 | 8.00 | 7.27 | 0.27 | 8.77 |
| 2025 | `balanced_squad_builder` | Stage 4 | 340.23 | 284.98 | 203.81 | 4,259.8 | 2,155.2 | 20.47 | 7.93 | 7.60 | 0.00 | 6.69 |
| 2025 | `baseline_static_wtp` | Baseline | 336.38 | 281.12 | 205.51 | 4,477.7 | 1,937.3 | 25.00 | 8.00 | 6.60 | 0.37 | 6.28 |
| 2025 | `expected_value_maximiser` | Stage 4 | 324.48 | 269.23 | 196.97 | 3,958.0 | 2,457.0 | 25.00 | 8.00 | 6.60 | 0.33 | 6.80 |
| 2025 | `risk_adjusted_strategist` | Stage 4 | 206.70 | 151.45 | 101.67 | 1,353.5 | 5,061.5 | 22.50 | 8.00 | 4.17 | 0.87 | **11.19** |
| **2026** | `expected_value_maximiser_oc` | **Stage 5** | **347.96** | **95.06** | 223.17 | 2,104.2 | 271.3 | 24.67 | 7.93 | 7.37 | 0.03 | 4.52 |
| 2026 | `cost_efficient_value_hunter_oc` | **Stage 5** | 346.77 | 93.88 | **223.36** | 1,378.7 | 996.8 | 24.80 | 7.93 | 7.50 | 0.07 | 6.81 |
| 2026 | `balanced_squad_builder_oc` | **Stage 5** | 344.57 | 91.67 | 221.64 | 1,748.8 | 626.7 | 24.67 | 7.97 | **7.53** | **0.00** | 5.24 |
| 2026 | `risk_adjusted_strategist_oc` | **Stage 5** | 343.24 | 90.34 | 220.77 | 868.8 | 1,506.7 | 24.83 | 7.93 | **7.53** | 0.07 | **10.40** |
| 2026 | `balanced_squad_builder` | Stage 4 | 322.90 | 70.01 | 201.81 | 1,741.3 | 634.2 | 22.53 | 7.93 | 7.27 | 0.07 | 4.02 |
| 2026 | `expected_value_maximiser` | Stage 4 | 308.30 | 55.41 | 186.53 | 1,962.7 | 412.8 | 24.57 | 7.97 | 6.73 | 0.13 | 2.82 |
| 2026 | `baseline_projected_value` | Baseline | 305.21 | 52.31 | 184.75 | 1,525.7 | 849.8 | 24.67 | 7.97 | 6.67 | 0.20 | 3.43 |
| 2026 | `baseline_static_wtp` | Baseline | 303.48 | 50.59 | 180.70 | 2,259.5 | 116.0 | 23.57 | 7.83 | 6.60 | 0.23 | 2.24 |
| 2026 | `cost_efficient_value_hunter` | Stage 4 | 302.40 | 49.50 | 180.75 | 692.8 | 1,682.7 | 24.63 | 7.87 | 7.23 | 0.13 | 7.15 |
| 2026 | `risk_adjusted_strategist` | Stage 4 | 296.34 | 43.44 | 177.14 | 752.2 | 1,623.3 | 22.07 | 8.00 | 6.63 | 0.20 | 5.78 |

*Note: Retained pre-auction baseline team RAR equals `55.26` (`2025`) and `252.89` (`2026`). `Inc. RAR = EV Team RAR − Pre-Auction Team RAR`. Stage 4 vs Stage 5 comparisons use identical paired starting pools, sequences, and CRN competitor shocks.*

### Table 3: Paired `Stage 5 (_oc) − Stage 4` Deltas & Efficiency Trade-Offs

| Season | Policy Family | $\Delta$ EV RAR | $\Delta$ CVaR-20 | $\Delta$ Spend (L) | $\Delta$ Roles | $\Delta$ Crit. Gaps | $\Delta$ Agg Inc RAR/Cr | EV Win Rate | CVaR Win Rate | Acq Jaccard | Wall ms (S4 $\to$ S5) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 | `expected_value_maximiser` | **+122.90** | **+105.01** | +2,286.3 | +0.80 | -0.17 | -0.52 | 100.0% | 100.0% | 0.153 | 1,611 $\to$ 4,992 |
| 2025 | `risk_adjusted_strategist` | **+140.07** | **+124.97** | +1,972.0 | +3.10 | -0.60 | -2.42 | 100.0% | 100.0% | 0.098 | 1,709 $\to$ 6,532 |
| 2025 | `balanced_squad_builder` | **+91.02** | **+86.39** | +1,746.0 | +0.03 | 0.00 | -0.43 | 100.0% | 100.0% | 0.248 | 1,758 $\to$ 5,144 |
| 2025 | `cost_efficient_value_hunter` | **+74.97** | **+63.64** | +2,110.8 | +0.40 | -0.03 | -2.00 | 100.0% | 96.7% | 0.200 | 1,703 $\to$ 4,403 |
| 2026 | `expected_value_maximiser` | **+39.66** | **+36.64** | +141.5 | +0.63 | -0.10 | **+1.69** | 96.7% | 96.7% | 0.122 | 577 $\to$ 2,039 |
| 2026 | `risk_adjusted_strategist` | **+46.90** | **+43.63** | +116.7 | +0.90 | -0.13 | **+4.62** | 100.0% | 96.7% | 0.116 | 655 $\to$ 3,024 |
| 2026 | `balanced_squad_builder` | **+21.67** | **+19.83** | +7.5 | +0.27 | -0.07 | **+1.22** | 86.7% | 86.7% | 0.251 | 624 $\to$ 2,182 |
| 2026 | `cost_efficient_value_hunter` | **+44.37** | **+42.62** | +685.8 | +0.27 | -0.07 | -0.34 | 100.0% | 96.7% | 0.150 | 611 $\to$ 1,435 |

---

## 5. Why Outcomes Shifted: Decision Flips, Pass-vs-Acquire Economics & Honest Trade-Offs

### Table 4: Lot-Level Decision Flip Rates (`seed = 42`, `auction_stage5_decisions`)

| Season | Policy Family | Matched Lots | Participation Flips | Flip Rate (%) | BID $\to$ WAIT/PASS | PASS $\to$ BID | Mean $|\Delta \text{Max Bid}|$ (L) | Mean Opp Cost (Lapsed Lots, RAR) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2025 | `expected_value_maximiser` | 3,594 | 580 | 16.14% | 424 | 156 | 50.07 | 10.51 |
| 2025 | `risk_adjusted_strategist` | 4,833 | 950 | 19.66% | 316 | 634 | 44.13 | 6.17 |
| 2025 | `balanced_squad_builder` | 4,201 | 478 | 11.38% | 246 | 232 | 61.88 | 8.57 |
| 2025 | `cost_efficient_value_hunter` | 4,244 | 559 | 13.17% | 309 | 250 | 33.50 | 10.67 |
| 2026 | `expected_value_maximiser` | 1,909 | 172 | 9.01% | 114 | 58 | 39.79 | 7.84 |
| 2026 | `risk_adjusted_strategist` | 2,635 | 196 | 7.44% | 102 | 94 | 28.06 | 6.09 |
| 2026 | `balanced_squad_builder` | 2,248 | 130 | 5.78% | 68 | 62 | 65.42 | 7.10 |
| 2026 | `cost_efficient_value_hunter` | 2,066 | 169 | 8.18% | 85 | 84 | 28.85 | 8.60 |

### Illustrative Concrete Candidate Cases (from `seed = 42`)

1. **Disciplined `BID -> WAIT` (High Opportunity Cost Avoided)**:
   - **`2025` Mega — SRH, Faf Du Plessis (`base 200L`, `exp_cost 339.19L`, `mrar = 33.16`)**: Myopic `expected_value_maximiser` bid up to `₹440L`, `balanced_squad_builder` to `₹525L`, and `cost_efficient_value_hunter` to `₹500L`. **Every Stage 5 `_oc` counterpart flipped to `WAIT` (`max_bid = 0.0L`)** because $V(\text{Pass}) = 365.45\text{ RAR}$ vs $V(\text{Acquire}) = 338.58\text{ RAR}$ ($\Delta_{\text{net}} = -26.87\text{ RAR}$, opportunity cost $= 61.29\text{ RAR}$), preserving cash and an overseas slot for scarce `opener`, `death_bowling`, and `powerplay_bowling` alternatives (`Maheesh Theekshana`, `Moeen Ali`, `Simarjeet Singh`, `Jitesh Sharma`).
   - **`2025` Mega — MI, Ishan Kishan (`base 200L`, `exp_cost 378.40L`, `mrar = 46.92`)**: Stage 4 `cost_efficient_value_hunter` bid up to `₹440L`; Stage 5 flipped to `WAIT` ($\Delta_{\text{net}} = -18.76\text{ RAR}$, opportunity cost $= 58.34\text{ RAR}$) because `Jitesh Sharma`, `Simarjeet Singh`, and `Jos Buttler` remained in the queue (`shadow_price = 10.62 RAR/Cr`).
   - **`2026` Mini — CSK, David Miller (`base 200L`, `exp_cost 635.16L`, `mrar = 28.24`)**: Stage 4 `balanced_squad_builder` bid `₹1,125L` and won him; Stage 5 flipped to `WAIT` ($\Delta_{\text{net}} = -3.94\text{ RAR}$, `opp_cost = 29.25 RAR`) because spending `₹635L+` blocked critical `death_bowling` needs (`Matheesha Pathirana` / `Mustafizur Rahman`), saving purse to land `Matheesha Pathirana` later!

2. **Strategic `PASS -> BID` (False Conservation Overturned When Alternatives Are Scarce)**:
   - **`2025` Mega — LSG, Shreyas Iyer (`base 200L`, `exp_cost 393.50L`, `mrar = 43.71`)**: Stage 4 `risk_adjusted_strategist` passed (`excess_downside_variance_vs_risk_adjusted_wtp`), hoarding `₹5,061L` idle cash. Stage 5 flipped to `BID` (`max_bid = ₹340L`, reservation bid `₹380L`) because $V(\text{Acq}) = 369.07$ vs $V(\text{Pass}) = 286.41$ ($\Delta_{\text{net}} = +82.66\text{ RAR}$, CVaR-20 improves markedly when top-order instability is resolved early).
   - **`2026` Mini — RCB, Liam Livingstone (`base 200L`, `exp_cost 762.37L`, `mrar = 17.47`)**: Stage 4 `expected_value_maximiser` passed; Stage 5 flipped to `BID` (`max_bid = ₹975L`, $\Delta_{\text{net}} = +2.52\text{ RAR}$) and **won Liam Livingstone** for RCB's middle-order gap where remaining comparable domestic/overseas finishers (`Mustafizur Rahman, Venkatesh Iyer`) carried high clearing competition.

### Honest Assessment: What Improved, What Deteriorated, and Remaining Gaps

- **What Clearly Improved**:
  - Overall team Expected RAR improved **+74.97 to +140.07 RAR** in `2025` Mega (`100.0%` paired win rates) and **+21.67 to +46.90 RAR** in `2026` Mini (`86.7%–100.0%` win rates), alongside **+19.83 to +124.97 CVaR-20 RAR** and lower unresolved critical gaps (`0.00` critical gaps on both `balanced_squad_builder_oc` and `cost_efficient_value_hunter_oc` in 2025 Mega).
  - Crucially, Stage 5 reversed Stage 4's worst failure mode (`baseline_projected_value` beating all Stage 4 policies on raw EV RAR in `2025`): in Stage 5, **both** `cost_efficient_value_hunter_oc` (`479.01` vs `438.80`) and `expected_value_maximiser_oc` (`447.39` vs `438.80`) beat `baseline_projected_value` decisively while spending less (`5,922L`/`6,244L` vs `6,312L`) and keeping larger, deeper squads (`24.53`/`23.70` vs `19.33`).
- **What Deteriorated / Trade-Offs**:
  - **2025 Mega Spend & Marginal Efficiency**: Total auction expenditure jumped sharply (`+₹1,746L` to `+₹2,286L`), pushing `agg_incremental_rar_per_auction_cr` down (`-0.43` to `-2.42 RAR/Cr`). Teams seeking strict return-per-rupee ceiling rather than maximal total team strength may still prefer the tighter Model-E capital discipline of Stage 4 `cost_efficient_value_hunter` (`9.15 RAR/Cr`).
  - **Runtime Overhead**: Adding per-lot shared-CRN lookahead raised simulation runtime **~2.3×–4.6×** per run (`1.6–1.8s -> 4.4–6.5s` in 2025 Mega; `0.58–0.65s -> 1.4–3.0s` in 2026 Mini).
  - **Finite-Horizon & Imperfect Competitor Proxy Sensitivity**: Continuation rollouts cap greedy shortlist horizon at `max_shortlist = 28`, `max_picks = 8`, which understates deterministic MILP ceilings on mega-rebuild purses (`PBKS 2025: -146.70 RAR` before competition discounting). Furthermore, future availability probabilities depend on Stage 2 competitor demand (`pooled buyer AUC 0.545`), preserving meaningful structural uncertainty.

---

## 6. Verification Scope

- `python -m pytest tests/test_engine_e_stage3.py tests/test_engine_e_stage4.py tests/test_engine_e_stage4_1.py tests/test_engine_e_stage5.py -v` -> **`15 passed, 0 failed, 0 skipped`** (`214.11s`), covering:
  - Fast evaluator parity vs Engine D (`fast_evaluate_squad_subset` role penalty & expected/CVaR ordering).
  - Scarcity vs abundant future substitutes monotonic reservation shift and zero double-counting.
  - Early-vs-late sequence position and `+25%` competition intensity response.
  - Poisoning post-auction outcomes (`actual_total_rar`, `actual_nominal_price_lakh`, `actual_is_sold`) causing bit-for-bit identical Stage 5 economic & policy outputs.
  - Real-warehouse paired reproducibility, `100%` Stage 3.1/4.1 invariants, and MILP benchmark execution.
- Full 600-run multi-seed execution (`2025` & `2026` × `10` teams × `3` seeds × `10` policies) persisted cleanly to `data/processed/auction_stage5_{results,comparison,decisions}.parquet` and `data/processed/auction_continuation_diagnostics.parquet` with DuckDB views refreshed in `scout11.duckdb`. (No `2027` season exists in `auction_financial_regimes` / warehouse).
