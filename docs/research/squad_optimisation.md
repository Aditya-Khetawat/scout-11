# SCOUT//11 — Engine D Research Report: Constraint-Aware Squad Construction, Playing XI Optimisation & Historical Validation

**Scope**: Chronological squad and Playing XI optimisation across `2019–2026` (`74` franchise-seasons audited: `58` officially reconstructed pre-auction contexts optimised across `2021–2026`; `16` `2019–2020` franchise-seasons explicitly logged as `skipped_ineligible` due to `partial_secondary_only` retention coverage).

---

## 1. Research Objective

Engine D translates SCOUT//11's player skill, opportunity, market-price, financial-regime, and franchise-intelligence layers (Engines A, B1, B2, B3/B3.1, C) into **feasible, uncertainty-aware franchise squads and Playing XIs**:

> **Given a franchise's pre-auction retained/traded roster, opening auction purse, season-specific IPL rules, pre-cutoff player projections, and auction candidate pool, what combination of players maximises expected team-level contribution while protecting downside tail performance and budget feasibility?**

Engine D strictly stops short of Engine E (dynamic auction bidding strategy, multi-franchise competition, and live auction simulation).

---

## 2. Verified Data Contracts & Decision Cutoffs

| Decision Input | Upstream Table / Module | Decision-Time Contract & Leakage Safeguard |
| :--- | :--- | :--- |
| **Season Rules & Purse** | `auction_financial_regimes`, `franchise_purse_accounting` (B3.1) | Uses `opening_auction_purse_lakh` (net of retention slabs — **never** double-deducted or conflated with salary cap), `max_squad_size` (`25`), `min_squad_size` (`18`), `max_overseas_squad` (`8`), `max_overseas_xi` (`4`), `impact_player_active` (`False` for `2021–2022`, `True` for `2023–2026`), and `min_base_price_lakh` (`₹20L` for `2021–2024`, `₹30L` for `2025–2026`). |
| **Fixed Incumbents** | `franchise_squad_members` (`snapshot_type = 'pre_auction'`, Engine C) | All pre-retained & pre-auction traded-in players pinned (`x_i = 1`, `cost = 0.0` against opening purse). Retainers lacking B2 IDs stay fixed with conservative `-2.0 RAR` cold-start priors (`incumbent_cold_start_prior`), never erased. |
| **Candidate Eligibility Pool** | `auction_price_training_data` (`SOLD`/`UNSOLD`) & `player_season_projections` (B2) | Excludes all pre-retained players across all franchises. Entrants with `player_id IS NULL` or `ambiguous_identity_flag = True` are counted & excluded (`excluded_unresolved_identity`). Candidates lacking B2/B3 projections are counted & excluded (`excluded_missing_projection`, never silently coerced to zero). On `2022` & `2023` (where official `UNSOLD` lists had 0 entries), augments cleanly with non-retained active IPL/SMAT players (`active_ipl_augmented_pool_no_unsold_archive`) to prevent hindsight `SOLD`-only leakage. |
| **Pre-Cutoff Cost Basis** | `auction_price_predictions` (`model_price_regime_baseprice_gbr`, fallback `model_price_gbr`) | Strictly out-of-sample 2024 real price predictions converted back to nominal `auction_year` INR lakhs (`pred_2024 / cpi_inflation_factor_2024`), floored at `max(base_price_lakh, min_base_price_lakh)`. **Realized `SOLD.nominal_price_lakh` is never passed to the optimizer.** |
| **Projections & Uncertainty** | `player_season_projections` (B2), `player_intrinsic_valuations` (B3), `engine_a.roles` | Pulls genuine `prob_appear_{mean,p10,p90}` (B2), `cond_overs_mean`, `cond_{bat,bowl,total}_rar_{mean,sd}`, `runs_per_win`, and strictly `< cutoff_date` Engine A continuous role weights (`prob_opener..prob_lower_order`). Realized target-season `actual_total_rar` and `actual_xi_matches` are quarantined solely for post-hoc evaluation. |

---

## 3. Mathematical Formulation

Engine D separates **Problem A (Auction Squad Construction)** from **Problem B (Playing XI Selection)** using `scipy.optimize.milp` (HiGHS solver):

### 3.1 Problem A — Two-Tier Auction Squad MILP (`squad_optimizer.py`)
Naive additive sums over `Engine C` marginal values double-count overlapping starters and stack redundant benchwarmers into the same XI slot. Engine D avoids double-counting via coupled squad ($x_i \in \{0,1\}$) and primary XI rotation-core ($y_i \in \{0,1\}$) variables alongside continuous functional-role deficit slacks ($d_r \ge 0$):

$$\max_{x, y, d \ge 0} \; \sum_{i=1}^{N} \Big( V^{\text{res}}_{i} x_i + \big(V^{\text{XI}}_{i}(w_r) - V^{\text{res}}_{i}\big) y_i \Big) - \lambda_{\text{bal}} \sum_{r=1}^{8} \frac{\text{pen}_r}{T_r} d_r - \frac{\eta_{\text{cost}}}{100} \sum_{i=1}^{N} c_i x_i$$

where:
- **Core vs. Reserve Separation**: $y_i \le x_i$, $\sum_i y_i = 11$, $\sum_i \text{ovs}_i y_i \le 4$, $\sum_i \text{wk}_i y_i \ge 1$, $\sum_i \min(4, \text{overs}_i/14) y_i \ge 15.0$, $\sum_i \mathbb{I}[\text{overs}_i \ge 10] y_i \ge 5$, and $\sum_i (\sum_{\text{top..fin}} w_{r,i}) y_i \ge 6.0$. Reserve members $(x_i - y_i = 1)$ earn only calibrated injury-cover value $V^{\text{res}}_i \approx 0.16 \cdot \mathbb{E}[a_i R_i]$, preventing double counting.
- **Role Deficit Slacks ($R = 8$ roles)**: $\sum_i w_{r,i} \max(p_i, 0.25) x_i + d_r \ge T_r$ across `wicketkeeper`, `opener`, `top_order`, `middle_order`, `finisher`, `powerplay_bowling`, `middle_overs_bowling`, and `death_bowling`. Surpluses above target $T_r$ receive zero extra role credit.
- **Incumbents & Budget**: $x_i = 1$ for all pre-auction retainers/trades ($c_i = 0$); $\sum_i c_i x_i \le \text{opening\_auction\_purse\_lakh} \cdot f_{\text{purse}}$, $S_{\min} \le \sum_i x_i \le S_{\max}$, $\sum_i \text{ovs}_i x_i \le 8$, $\sum_i \text{wk}_i x_i \ge W_{\min}$, and optional diversity cuts (`diversity_avoid_keys`).
- **Risk Penalization**: Under risk-adjusted settings ($w_r > 0$), $V^{\text{XI}}_i(w_r) = \mathbb{E}[a_{i,s} R_{i,s}] - 0.30\, w_r\, \text{SD}[a_{i,s} R_{i,s}]$ penalizes boom-bust availability/skill variance without zeroing high-impact stars.

### 3.2 Problem B — Standalone Playing XI MILP (`xi_optimizer.py`)
Given any finalized squad $Q$, solves the optimal 11-player XI (`milp`) enforcing `len = 11`, `overseas <= 4`, `wicketkeeper >= 1`, `match_overs >= 15.0`, `viable_bowlers >= 5`, and `batting_units >= 6.0`.
- **Seasonal Impact Player Rule**: Evaluated conditionally **only** for `2023–2026` (`impact_player_active = True`) as a 12th bench specialization delta subject to $\text{ovs}_{\text{XI}} + \text{ovs}_{\text{IP}} \le 4$. Explicitly marked `unsupported_not_in_season_rules` for `2021–2022`.

---

## 4. Team-Level Objective & Uncertainty Scenarios (`scenarios.py`, `objective.py`)

Every candidate squad is evaluated on a shared Common Random Numbers (`S = 400`, `seed = 42`) Monte Carlo pack drawing:
1. Availability shocks from B2 `[prob_appear_p10, prob_appear_p90]` paired with injury/rotation noise (`94%` active factor $\times U[0.75, 1.05]$).
2. Heavy-tailed `Student-t(df=6)` batting and bowling conditional RAR draws scaled to B2/B3 standard deviations.

Within each scenario $s$, `_select_scenario_xi_indices` allocates the active XI respecting overseas, WK, and 5-bowler availability constraints, adds diminishing-returns reserve insurance (`10% + 35% * starter_miss_fraction` capped at `28%`) across top-5 available bench backups, and subtracts uncovered structural role penalties. Outputs include `expected_team_rar`, `expected_xi_rar`, `expected_depth_insurance_rar`, `rar_sd`, `rar_p10`, `rar_p90`, **`cvar_20_rar`** (worst 20% scenario tail mean), and `injury_downside_rar`.

---

## 5. Alternative Strategies & Trade-Off Analysis (`alternatives.py`)

For each franchise-season, Engine D generates **4 distinct feasible squads** (enforcing MILP diversity cuts if Jaccard overlap exceeds `0.78`):
1. **`expected_value`**: Maximizes expected team contribution across the opening purse.
2. **`risk_adjusted`**: Incorporates volatility penalty (`risk_cvar_weight = 0.90`), prefers `>= 2` WKs and `>= 7` viable bowlers, higher bench cover.
3. **`balanced_depth`**: Elevates role-deficit penalties (`balance_weight = 2.40`) and targets larger deep rosters (`min_wk_squad = 2`, `min_viable_bowlers = 8`).
4. **`cost_efficient`**: Caps purse usage (`<= 70%`) and prices spend (`₹2.50 RAR` penalty per `₹100L`), maximizing return per `₹100L`.

![2026 Sample Franchise Alternatives](figures/d_franchise_alternatives_2026.png)

![Risk Return Cost Frontier](figures/d_alternatives_risk_return_cost.png)

### Sample 2026 Franchise Alternative Comparison (`squad_alternative_comparison`)

| Franchise | Strategy | Feasible | Squad (New) | OVS / WK | Roles (/8) | Spend (₹L) | Remaining (₹L) | Expected RAR | CVaR-20% | Overlap vs EV | Key New Acquisitions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **KKR** | `expected_value` | Yes | 25 (13) | 8 / 2 | 8 | 5,094.2 | 1,335.8 | **379.53** | **261.95** | 1.000 | M Pathirana, DA Miller, M Theekshana, JP Inglis, LS Livingstone, Q de Kock |
| | `risk_adjusted` | Yes | 25 (13) | 8 / 3 | 8 | 5,007.0 | 1,423.1 | 374.25 | 251.87 | 0.529 | M Pathirana, DA Miller, M Theekshana, JP Inglis, Mustafizur Rahman, J Fraser-McGurk |
| | `balanced_depth` | Yes | 25 (13) | 8 / 2 | 8 | 4,800.8 | 1,629.2 | 368.90 | 251.61 | 0.733 | M Pathirana, DA Miller, M Theekshana, JP Inglis, Q de Kock, VR Iyer |
| | `cost_efficient` | Yes | 18 (6) | 6 / 3 | 8 | **2,288.3** | **4,141.7** | 300.67 | 181.11 | 0.357 | M Pathirana, JP Inglis, Q de Kock, Ravi Bishnoi, Atharva Taide, RK Bhui |
| **CSK** | `expected_value` | Yes | 25 (9) | 8 / 3 | 8 | 3,589.3 | 750.8 | **319.56** | **209.92** | 1.000 | M Pathirana, DA Miller, M Theekshana, VR Iyer, PP Shaw, Ravi Bishnoi |
| | `risk_adjusted` | Yes | 25 (9) | 8 / 3 | 8 | 3,409.6 | 930.4 | 317.32 | 206.34 | 0.636 | M Pathirana, DA Miller, M Theekshana, VR Iyer, PP Shaw, Ravi Bishnoi |
| | `balanced_depth` | Yes | 25 (9) | 8 / 3 | 8 | 3,425.1 | 914.9 | 306.54 | 202.39 | 0.500 | M Pathirana, Mustafizur Rahman, VR Iyer, C Green, PP Shaw, Ravi Bishnoi |
| | `cost_efficient` | Yes | 22 (6) | 7 / 5 | 8 | **1,651.7** | **2,688.3** | 248.34 | 150.38 | 0.154 | M Pathirana, Ravi Bishnoi, L Ngidi, M Vohra, RK Bhui, Vishnu Solanki |
| **MI** | `balanced_depth` | Yes | 24 (4) | 8 / 3 | 8 | 259.6 | 15.4 | **446.23** | **298.98** | 0.750 | PP Shaw, Atharva Taide, RK Bhui, Vishnu Solanki |
| | `expected_value` | Yes | 23 (3) | 8 / 2 | 8 | 222.0 | 53.0 | 443.83 | 296.48 | 1.000 | PP Shaw, Atharva Taide, RK Bhui |
| | `cost_efficient` | Yes | 23 (3) | 8 / 3 | 7 | **120.9** | **154.1** | 433.89 | 283.94 | 0.200 | M Vohra, RK Bhui, Hardik Tamore |

Notice **2026 KKR `expected_value` Playing XI**: selects retained Indians (`Rinku Singh, Varun Chakaravarthy, Ramandeep Singh, Angkrish Raghuvanshi, Vaibhav Arora`) + `Sunil Narine` (OVS) alongside optimal buys `M Pathirana` (OVS), `LS Livingstone` (OVS), `JP Inglis` (OVS WK), `Ravi Bishnoi`, and `VR Iyer` (`11` players, exact `4` overseas, `1` WK, `6` bowlers, `15.25` overs/match, plus Indian 12th Impact Sub `PP Shaw +4.63`), explicitly reporting `Mustafizur Rahman`, `J Fraser-McGurk`, `MM Ali`, and `JM Bairstow` as excluded due to `overseas_squad_cap_8_reached`.

---

## 6. Chronological Historical Backtesting (`2021–2026`, `58` Franchise-Seasons)

![Optimised vs Baselines Backtest](figures/d_optimised_vs_baselines_backtest.png)

![Role Coverage Comparison](figures/d_role_coverage_comparison.png)

### 6.1 Aggregate Comparison (`squad_optimisation_validation`)

| Method / Benchmark | Category | Runs | Feasible Rate | Mean Squad Size | Mean Spend (₹L) | Mean Expected RAR | Mean CVaR-20% | Mean XI RAR | Roles Covered (/8) | RAR per ₹100L |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`engine_d_expected_value`** | Optimiser | 58 | **100.0%** | 24.0 | 3,425.6 | **455.03** | **315.86** | 287.60 | 7.93 | 21.16 |
| **`engine_d_balanced_depth`** | Optimiser | 58 | **100.0%** | 24.2 | 3,359.5 | 452.50 | 314.08 | 286.87 | **7.95** | 21.20 |
| **`engine_d_risk_adjusted`** | Optimiser | 58 | **100.0%** | 24.0 | 3,365.2 | 448.26 | 309.23 | 283.86 | 7.91 | 21.40 |
| `baseline_greedy_marginal_c` | Greedy Heuristic | 58 | 60.3% | 21.8 | 3,459.5 | 429.37 | 283.59 | — | 7.55 | 19.55 |
| `baseline_greedy_intrinsic` | Greedy Heuristic | 58 | 58.6% | 21.3 | 3,446.0 | 428.53 | 281.19 | — | 7.43 | 19.53 |
| `baseline_greedy_cost_eff` | Greedy Heuristic | 58 | 48.3% | 24.9 | 2,495.6 | 416.65 | 281.89 | — | 7.38 | 26.86 |
| **`engine_d_cost_efficient`** | Optimiser | 58 | **100.0%** | 20.4 | **1,856.0** | 381.49 | 244.66 | 277.30 | 7.81 | **50.64** |
| `actual_historical` | Historical | 58 | 100.0% | 24.1 | 3,360.4 | 305.09 | 182.28 | 208.73 | 6.79 | 19.57 |
| `baseline_random_feasible` | Random Heuristic | 58 | 39.7% | 21.4 | 1,686.1 | 279.95 | 159.40 | — | 6.31 | 45.02 |

### 6.2 Mega (`N = 20`) vs. Mini (`N = 38`) Regime Breakdown

- **Mega Auctions (`2022, 2025`, `20` franchise-seasons)**:
  - Greedy heuristics break down heavily (`30.0%` feasible for `greedy_marginal_c`, **`10.0%`** for `greedy_intrinsic` / `greedy_cost_eff`, **`0.0%`** for `random_feasible`) because naive ranking violates bowling/WK/slot budget minimums.
  - All 4 Engine D strategies achieve **`100.0%` feasibility (`8.00/8.00` roles covered)**, led by `balanced_depth` (`597.05` RAR, `439.68` CVaR-20%) and `expected_value` (`594.76` RAR, `436.65` CVaR-20%) vs `greedy_marginal_c` (`526.82`) and `actual_historical` (`289.79` ex-ante RAR, `6.60` roles, `₹5,954.3L`).
- **Mini Auctions (`2021, 2023, 2024, 2026`, `38` franchise-seasons)**:
  - `expected_value`: `381.48` RAR (`100%` feasible, `7.89/8` roles, `₹2,070.0L`) vs `greedy_intrinsic` (`379.50`, `84.2%` feasible), `greedy_marginal_c` (`378.09`, `76.3%` feasible), and `actual_historical` (`313.15`, `₹1,995.3L`). `cost_efficient` cuts average mini-auction spend by **57%** (`₹859.7L`) while still scoring `333.55` RAR (`70.38 RAR / ₹100L`).
- **Descriptive Matched Realized Outcomes**: Among selected players who actually appeared in target IPL matches, top-11 matched realized RAR averages `843.0` (`mega`) / `541.0` (`mini`) under `expected_value` vs `500.2` / `500.9` for `actual_historical` — though **strictly descriptive**, because counterfactual bids/opportunity for `UNSOLD` or unplayed targets cannot be observed retrospectively.

---

## 7. Sensitivity & Failure Analysis (`squad_optimisation_sensitivity`)

Evaluated across `11` representative tight/deep mega and mini franchise-seasons (`8` perturbations = `88` runs), scoring perturbed squads against baseline CRN scenarios:

![Sensitivity and Stability Analysis](figures/d_sensitivity_stability.png)

| Perturbation | Feasibility (%) | Mean Jaccard Overlap | Mean EV Delta (Base Scenarios) | Key Insight & Fragile Signings |
| :--- | :---: | :---: | :---: | :--- |
| **`replacement_bar_shift_minus5`** | 100.0% | **0.853** | `-1.55 RAR` | Top core signings remain highly stable under baseline bar shifts. |
| **`min_squad_22`** | 100.0% | **0.913** | `+0.55 RAR` | Raising floor from 18 to 22 scarcely alters optimal rosters (EV already drafts ~24). |
| **`avail_downside_0.75x`** | 100.0% | **0.802** | `-0.62 RAR` | Core starters preserve rankings under proportional availability compression. |
| **`overseas_xi_cap_3`** | 100.0% | 0.793 | `+2.21 RAR` | Tightening XI overseas limit swaps marginal overseas batters (e.g., `JC Buttler`) for Indian stars (`KL Rahul`). |
| **`bowling_workload_17.5ov`** | **90.9%** | 0.684 | `+1.20 RAR` | **Genuine Infeasibility Found (`CSK 2026`, HiGHS Status 8)**: tighter `17.5` ov/match XI workload is impossible given retained 4 overseas slots and thin domestic bowling depth. |
| **`purse_haircut_25pct`** | 100.0% | 0.620 | `-32.62 RAR` | 25% purse cut shifts marquee targets toward high-efficiency mid-tier Indians. |
| **`uncertainty_2x_sd_risk`** | 100.0% | 0.576 | `-8.69 RAR` | Doubling skill SD replaces volatile hitters with steadier multi-season anchors (`R Ashwin`, `DA Miller`). |
| **`cost_inflation_p80`** | 100.0% | **0.224** | **`-135.43 RAR`** | **Highest Sensitivity**: uniform 80th-percentile price surges force large roster turnover (`0.224` Jaccard), replacing marquee signings (`RR Pant`, `YS Chahal`, `JC Buttler`) with budget specialists. |

---

## 8. Limitations & Methodological Honesty

1. **Counterfactual Realized Performance Unidentifiability**: Historical auctions did not actually happen under counterfactual candidate signings; realized season totals for players who went `UNSOLD` or played elsewhere cannot isolate true causal team synergy or alternate franchise coaching/opportunity.
2. **Independent Draw Assumption in Monte Carlo**: `generate_crn_scenarios` draws availability and skill shocks independently per player rather than modeling correlated pitch/injury shocks or tactical left/right batting-lineup matchup interactions (since handedness/pace-spin splits are `unavailable_in_source`).
3. **2022–2023 Unsold Archive Gap**: Official IPLT20 BFF JSONs contained zero `UNSOLD` rows in `2022` and `2023`; augmenting with active B2 IPL/SMAT players prevents hindsight `SOLD`-only selection bias, though some international overseas entrants who skipped those auctions could remain in the candidate set if flagged `active_ipl_pool`.
4. **Static Price Elasticity**: Single-franchise price expectations (`decision_cost_nominal_lakh`) treat market prices as fixed exogenous estimates (`cost_inflation_p80` demonstrates `-135.4 RAR` vulnerability if clearing prices surge). Dynamic competitor bidding competition is intentionally deferred to **Engine E**.

---

## 9. Reproducibility Instructions

```bash
# Run Engine D optimisation, XI selection, chronological backtest, sensitivity, and figures
python scripts/run_pipeline.py --engine squad-optimisation

# Run Engine D tests + full SCOUT//11 test suite
python -m pytest tests/test_engine_d.py -v
python -m pytest -v
```

All outputs are persisted in `data/processed/scout11.duckdb` and `data/processed/{squad_optimisation_*,optimised_*,squad_alternative_comparison}.parquet` under `seed = 42` (`MODEL_VERSION = engine_d_v1.0`, `CONSTRAINTS_VERSION = rules_ipl_2019_2026_v1.0`).
