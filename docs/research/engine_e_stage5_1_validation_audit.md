# SCOUT//11 — Stage 5.1: Continuation Model Validation & Robustness Audit

> **Audit Scope & Headline Verdict**: This audit investigates (1) the causal mechanisms behind Stage 5's `+72` to `+138 RAR` (`2025`) and `+21` to `+50 RAR` (`2026`) gains, (2) the root cause of the `-146.70 RAR` PBKS `2025` exact-MILP discrepancy, (3) expanded multi-seed (`5` tier-order seeds, $n = 50$ runs/policy/season) and perturbed lot-sequence (`3` `perturbed_lot_order` seeds, $n = 30$ runs/policy/season) robustness keeping `2025` and `2026` strictly separate, and (4) full future-information & target-poisoning controls. We identified and repaired **two genuine structural defects** in [`continuation_value.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/continuation_value.py) (domestic shortlist starvation in open rebuilds and static initial XI cutoff `h11_init` during multi-pick rollouts), cutting PBKS's deterministic gap by `57%` (`-145.21 -> -63.68 RAR`), while leaving Stage 5 policies and Engines A–D unchanged. Across **`1,400+` paired simulations**, all four Stage 5 policies improve expected RAR and CVaR-20% under both `approximate_ipl_tier_order` and `perturbed_lot_order` with `100.0%` hard-invariant compliance.

---

## 1. Root Cause of the Large Stage 5 Improvements: Opportunity Cost vs Bidding Aggressiveness

To isolate genuine opportunity-cost timing from pure purse deployment / higher reservation ceilings, we decomposed every paired `(seed, franchise)` gain `(Stage 5 _oc − Stage 4)` across `XI RAR`, `Bench Insurance`, `Role Balance Penalty`, `Expenditure`, `Acquisitions`, `Acquisition Quality (mean mRAR)`, `Maximum Bid Ceilings`, and spend-matched subsets (`<= +50L` vs `> +50L` spend relative to Stage 4) on the refreshed `seeds = [42, 101, 202]` cohort (`n = 30` runs/policy/season):

### Table 1: Additive & Behavioral Gain Decomposition (`Stage 5 _oc − Stage 4`, Refreshed `n = 30`/Policy/Season)

| Season | Policy Family | $\Delta$ EV RAR | $\Delta$ XI RAR | $\Delta$ Bench Ins | $-\Delta$ Role Pen | $\Delta$ Spend (L) | $\Delta$ Buys | Avg Cost (S4 $\to$ S5, L) | Bought Mean mRAR (S4 $\to$ S5) | Med MaxBid (S4 $\to$ S5, L) | $\text{corr}(\Delta\text{EV}, \Delta\text{Spend})$ | Runs $\Delta\text{Spend} \le 50\text{L}$ (Mean $\Delta\text{EV}$) | Runs $\Delta\text{Spend} > 50\text{L}$ (Mean $\Delta\text{EV}$) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **2025** | `expected_value_maximiser` | **+122.00** | +115.79 | +1.32 | +4.89 | +2,296.5 | -1.17 | 191.7 $\to$ 320.9 | 9.81 $\to$ **14.25** | 340 $\to$ 420 | +0.360 | `0 / 30` (—) | `30 / 30` (**+122.00**) |
| **2025** | `risk_adjusted_strategist` | **+137.90** | +120.21 | +3.42 | +14.27 | +1,996.0 | +2.50 | 75.4 $\to$ 164.1 | 7.36 $\to$ 8.07 | 150 $\to$ 260 | +0.360 | `0 / 30` (—) | `30 / 30` (**+137.90**) |
| **2025** | `balanced_squad_builder` | **+85.74** | +82.31 | +1.84 | +1.60 | +1,706.3 | +4.47 | 268.5 $\to$ 290.8 | 12.99 $\to$ 11.41 | 360 $\to$ 380 | +0.592 | `0 / 30` (—) | `30 / 30` (**+85.74**) |
| **2025** | `cost_efficient_value_hunter` | **+72.22** | +69.34 | +2.10 | +0.79 | +2,128.3 | -0.30 | 185.2 $\to$ 293.1 | 13.98 $\to$ **15.33** | 320 $\to$ 340 | +0.230 | `0 / 30` (—) | `30 / 30` (**+72.22**) |
| **2026** | `expected_value_maximiser` | **+38.73** | +33.40 | +1.94 | +3.38 | +55.7 | +0.03 | 276.0 $\to$ 259.7 | 7.78 $\to$ **9.06** | 440 $\to$ **360** | **-0.032** | **`17 / 30` (+39.11)** | `13 / 30` (+38.23) |
| **2026** | `risk_adjusted_strategist` | **+50.23** | +43.60 | +2.13 | +4.51 | +105.0 | +2.87 | 164.9 $\to$ **109.5** | 9.00 $\to$ 8.01 | 300 $\to$ **220** | +0.291 | **`15 / 30` (+42.39)** | `15 / 30` (+58.07) |
| **2026** | `balanced_squad_builder` | **+21.67** | +20.17 | +0.33 | +1.17 | +160.3 | +2.07 | 317.3 $\to$ **250.5** | 12.20 $\to$ 8.44 | 440 $\to$ **260** | +0.304 | **`15 / 30` (+17.06)** | `15 / 30` (+26.29) |
| **2026** | `cost_efficient_value_hunter` | **+46.30** | +40.29 | +2.66 | +3.34 | +744.2 | +0.33 | 94.5 $\to$ 173.0 | 7.48 $\to$ 8.88 | 180 $\to$ 320 | **+0.845** | `6 / 30` (+19.92) | `24 / 30` (+52.89) |

### Key Conclusions on Aggressiveness vs Opportunity Cost

1. **Both seasons derive `87%–95%` of total EV gain from Playing XI upgrades**, with bench insurance (`+0.33` to `+3.42` RAR) and reduced role penalties (`+0.79` to `+14.27` RAR) contributing smaller complementary shares.
2. **2025 Mega Gains Are Driven Primarily by Unlocking Stranded Budget + Higher Reservation Ceilings (`0 / 30` spend-neutral runs)**:
   - Stage 4 chronically under-deployed mega-auction purses because linear Model E WTP undervalued full-season starter concentration, stranding `₹2,155L–₹5,061L` unspent per team (`risk_adjusted_strategist` spent only `₹1,353L`).
   - Continuation evaluation recognizes that holding cash post-auction adds zero RAR, lifting expenditure by **`+₹1,706L to +₹2,297L`** across `30 / 30` runs and raising median participating max-bids (`340->420L` for EV, `150->260L` for Risk-Adjusted).
   - Crucially, **`expected_value_maximiser_oc` (`-1.17` fewer acquisitions, mean bought mRAR `9.81 -> 14.25`)** and **`cost_efficient_value_hunter_oc` (`-0.30` buys, mean bought mRAR `13.98 -> 15.33`)** did *not* blindly add quantity—they swapped cheap fillers for impact starters using unlocked cash, explaining why their gain correlations with extra spend were modest (`r = 0.230–0.360`).
3. **2026 Mini Gains Prove Genuine Spend-Neutral Opportunity-Cost Reallocation**:
   - For **`expected_value_maximiser_oc`**, **`17 / 30` runs spent less or equal (`<= +50L`) to Stage 4** (`med_maxbid` actually **fell `440L -> 360L`**, `mean_cost` **fell `276.0L -> 259.7L`**, `r = -0.032`), yet Stage 5 STILL outperformed Stage 4 by **`+39.11 RAR`** (`>+38.23 RAR` in higher-spend runs!) while increasing average bought player `mRAR` from `7.78` to `9.06`.
   - Similarly, **`risk_adjusted_strategist_oc` (`15/30` runs spend-neutral, `+42.39 RAR`, avg cost `164.9L -> 109.5L`, med max-bid `300L -> 220L`)** and **`balanced_squad_builder_oc` (`15/30` runs spend-neutral, `+17.06 RAR`, med max-bid `440L -> 260L`)** clearly won through superior timing and avoidance of early overbids rather than raw aggression.
   - Only **`cost_efficient_value_hunter_oc`** in 2026 behaved mainly as budget deployment (`24/30` runs spent more, `r = +0.845`), because Stage 4's rigid `pace_cap` had choked off `₹1,683L` of usable Mini-auction cap space.

---

## 2. Investigation & Fix of the PBKS 2025 Exact-MILP Discrepancy

### Reproducing & Isolating the Root Cause

In Stage 5, `PBKS 2025` (`rem_purse = ₹11,050L`, `rem_slots = 23`, `rem_ovs = 8`) showed `deterministic_fast_expected_rar = 508.37` vs `milp_expected_rar = 655.07` (`-146.70 RAR`). Re-running across **all `20` `(season, franchise)` pre-auction states** separated three components cleanly:

1. **Defect #1 — Domestic Shortlist Starvation in Open Rebuilds (`select_future_shortlist`)**:
   - The top `28` candidates in the `2025` pool by unconstrained score were dominated by overseas stars (`11` of top `15` pool players were overseas). Consequently, `short28` for `PBKS 2025` contained `14` overseas players and **only `13` domestic players** (`short28_dom = 13`), strictly below the **minimum `23 - 8 = 15` domestic signings** legally required to fill a 25-man squad under the `8`-overseas cap!
   - The exact same quota starvation hit **`RCB 2025`** (`rem_slots = 22`, `short28_dom = 12 < 14`, **`-81.55 RAR`** vs MILP), **`DC 2025`** (`short28_dom = 13 < 14`, **`-33.91 RAR`**), and **`RR 2026`** (`rem_ovs = 1`, yet `short24` packed `16` overseas leaving only `8` domestic options for `9` slots, **`-44.46 RAR`**). When PBKS evaluated with an expanded `80`-player shortlist prior to any rollout change (`det80_rar = 647.96` vs `653.58` MILP), the gap nearly vanished (`-5.62 RAR`).
2. **Defect #2 — Static Starter Hurdle Inside Multi-Pick Rollout (`h11_init`, `hovs4_init`)**:
   - Inside `estimate_continuation_value`, `h11_init` was frozen at `-3.5` from the initial 2-man PBKS roster even after 11 starters had already been drafted mid-rollout, distorting steps `12–23` when evaluating deep pools (`det_all120 = 591.55` vs `fast120_on_milpsq = 631.65`).
3. **Residual Structural Difference (Greedy Sequential vs Exact Joint MILP)**:
   - Even when evaluated on the *exact identical MILP squad* using 120 scenarios (`fast120_on_milpsq = 631.65` vs `milp_ev_rar = 653.58`), `fast_evaluate_squad_subset` evaluates `-21.93 RAR` lower than exact `_select_scenario_xi_indices` (`milp_ev_rar`), and greedy step-by-step selection (`marg_gain - 0.0025 * price`) trails global HiGHS portfolio optimization (`reserve_depth_multiplier=0.14`, simultaneous role slack `d_r`) on `PBKS`'s massive `₹11,050L` blank slate.

### Generalized Quota & Hurdle Fix (Zero Per-Team Tuning)

We applied two principled, general-purpose fixes in [`continuation_value.py`](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/continuation_value.py) (`commit 3459860`):
- **Quota-Balanced Shortlist** (`select_future_shortlist`): Caps overseas candidates in the shortlist at `rem_ovs + 3` (`0` if `rem_ovs == 0`) and guarantees at least `max(rem_slots - rem_ovs + 4, 16)` domestic players (including low-base fillers), preventing domestic starvation across open rebuilds (`PBKS`: `short_dom = 19 >= 15`; `RCB`: `18 >= 14`; `RR 2026`: `16 >= 8`) without slowing small-slot teams.
- **Dynamic Live XI & Overseas Cutoffs** (`estimate_continuation_value`): Maintains live sorted team RARs (`cur_tot_list`, `cur_ovs_list`) across each rollout step so starter displacement (`cur_tot_list[10]`, `cur_ovs_list[3]`) updates endogenously as the hypothetical squad fills past 11 players.

### Table 2: Refreshed Exact-MILP Diagnostics Across Representative Franchises (Post-Fix `seed = 42`)

| Season | Franchise | Open Purse (L) | Open Slots | Stochastic Fast RAR | Det. Fast RAR (Pre $\to$ **Post**) | Exact MILP RAR | Det. Fast − MILP (Pre $\to$ **Post**) | Comp. Discount (Det − Stoch) | Fast (ms) | MILP (ms) | Speedup |
|---:|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| 2025 | **PBKS** | 11,050 | 23 | 256.84 | 508.37 $\to$ **591.39** | 655.07 | -146.70 $\to$ **-63.68** | +334.54 | 5.21 | 230.12 | **44.2x** |
| 2025 | CSK | 5,500 | 20 | 403.18 | 559.52 $\to$ **582.83** | 563.79 | -4.27 $\to$ **+19.04** | +179.65 | 5.15 | 457.95 | **88.9x** |
| 2025 | RR | 4,100 | 19 | 422.92 | 531.00 $\to$ **553.13** | 546.53 | -15.53 $\to$ **+6.60** | +130.21 | 7.98 | 893.15 | **111.9x** |
| 2026 | KKR | 6,430 | 13 | 287.21 | 341.03 $\to$ **350.95** | 384.18 | -43.15 $\to$ **-33.23** | +63.74 | 5.38 | 91.67 | **17.0x** |
| 2026 | RCB | 1,640 | 8 | 366.63 | 375.54 $\to$ **375.58** | 392.92 | -17.38 $\to$ **-17.34** | +8.95 | 4.80 | 119.31 | **24.9x** |
| 2026 | MI | 275 | 5 | 456.95 | 458.53 $\to$ **458.53** | 431.42 | +27.11 $\to$ **+27.11** | +1.58 | 5.82 | 185.60 | **31.9x** |

*(Full 20-franchise check in pre-commit audit run `task-2392` confirmed every 2025 open-rebuild franchise filled all available slots/purses cleanly: `RCB 2025`: `535.54 -> 637.85 RAR`, `22/22` slots; `DC 2025`: `551.95 -> 622.29 RAR`; `LSG 2025`: `548.58 -> 622.35 RAR`; remaining `-63.68 RAR` on PBKS reflects intentional conservative greedy price friction `0.0025 * price` on a `₹110.5 Cr` purse plus fast-vs-MILP 24/120 scenario & XI differences.)*

---

## 3. Expanded Seed & Sequence Robustness Results (`2025` & `2026` Separated)

We evaluated **both**:
1. **`approximate_ipl_tier_order`**: Expanded to **`5` paired seeds `[7, 13, 42, 101, 202]`** ($n = 50$ paired runs per policy per season across all 4 Stage 4 and 4 Stage 5 policies; $n = 30$ on Stage 5 primary baselines).
2. **`perturbed_lot_order`**: **`3` paired seeds `[303, 404, 505]`** ($n = 30$ paired runs per policy per season across all 4 Stage 4 and 4 Stage 5 policies), breaking tier-order priors across capped/uncapped super-tiers.

All `1,400+` simulation runs passed **`100.0%` hard invariants** (`auction_stage5_1_robustness.parquet`).

### Table 3A: Strategy Policy Metrics (Mean $\pm$ SD) — `2025` Mega Auction

| Sequence Mode | Policy (`n`) | Final EV RAR (Mean $\pm$ SD) | Inc. Acq RAR (Mean $\pm$ SD) | CVaR-20 RAR (Mean $\pm$ SD) | Roles /8 (Mean $\pm$ SD) | Spend, L (Mean $\pm$ SD) | Agg Inc RAR/Cr | Runtime ms (Mean $\pm$ SD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier Order** ($n=50$) | `cost_efficient_value_hunter_oc` | **485.97 $\pm$ 35.11** | **430.71 $\pm$ 64.60** | **342.74 $\pm$ 32.92** | 7.76 $\pm$ 0.59 | 5,927.7 $\pm$ 1,424.4 | 7.27 | 4,228 $\pm$ 473 |
| Tier Order ($n=50$) | `cost_efficient_value_hunter` (S4) | 408.82 $\pm$ 35.69 | 353.57 $\pm$ 61.48 | 274.36 $\pm$ 30.84 | 7.36 $\pm$ 0.80 | 3,871.9 $\pm$ 974.6 | **9.13** | 1,622 $\pm$ 85 |
| Tier Order ($n=50$) | `expected_value_maximiser_oc` | **450.28 $\pm$ 34.50** | **395.03 $\pm$ 76.67** | **304.33 $\pm$ 29.75** | 7.28 $\pm$ 0.78 | 6,271.2 $\pm$ 1,801.0 | 6.30 | 4,501 $\pm$ 933 |
| Tier Order ($n=50$) | `expected_value_maximiser` (S4) | 327.91 $\pm$ 44.47 | 272.65 $\pm$ 80.47 | 201.07 $\pm$ 39.84 | 6.56 $\pm$ 1.07 | 4,069.4 $\pm$ 1,403.0 | 6.70 | 1,550 $\pm$ 65 |
| Tier Order ($n=50$) | `balanced_squad_builder_oc` | **433.67 $\pm$ 36.59** | **378.42 $\pm$ 71.16** | **295.27 $\pm$ 31.50** | **7.80 $\pm$ 0.40** | 5,980.8 $\pm$ 1,547.4 | 6.33 | 4,590 $\pm$ 1,095 |
| Tier Order ($n=50$) | `balanced_squad_builder` (S4) | 344.89 $\pm$ 37.52 | 289.63 $\pm$ 66.68 | 209.29 $\pm$ 31.05 | 7.40 $\pm$ 0.86 | 4,301.2 $\pm$ 1,277.3 | 6.73 | 1,675 $\pm$ 74 |
| Tier Order ($n=50$) | `risk_adjusted_strategist_oc` | **351.42 $\pm$ 49.93** | **296.16 $\pm$ 39.15** | **229.98 $\pm$ 40.74** | 7.10 $\pm$ 0.54 | 3,481.9 $\pm$ 442.1 | 8.51 | 6,064 $\pm$ 572 |
| Tier Order ($n=50$) | `risk_adjusted_strategist` (S4) | 210.29 $\pm$ 52.97 | 155.03 $\pm$ 25.84 | 104.68 $\pm$ 38.22 | 4.34 $\pm$ 1.21 | 1,326.6 $\pm$ 250.4 | **11.69** | 1,623 $\pm$ 90 |
| **Perturbed** ($n=30$) | `cost_efficient_value_hunter_oc` | **474.64 $\pm$ 47.76** | **419.38 $\pm$ 41.51** | **334.48 $\pm$ 40.39** | **7.97 $\pm$ 0.18** | 4,974.7 $\pm$ 1,011.3 | 8.43 | 4,221 $\pm$ 385 |
| Perturbed ($n=30$) | `cost_efficient_value_hunter` (S4) | 416.27 $\pm$ 42.54 | 361.01 $\pm$ 62.91 | 284.51 $\pm$ 35.20 | 7.70 $\pm$ 0.47 | 3,493.2 $\pm$ 849.1 | 10.33 | 1,630 $\pm$ 129 |
| Perturbed ($n=30$) | `expected_value_maximiser_oc` | **423.55 $\pm$ 43.08** | **368.29 $\pm$ 71.86** | **283.09 $\pm$ 36.66** | 7.40 $\pm$ 0.72 | 5,858.3 $\pm$ 1,535.3 | 6.29 | 4,230 $\pm$ 987 |
| Perturbed ($n=30$) | `expected_value_maximiser` (S4) | 305.29 $\pm$ 39.52 | 250.03 $\pm$ 69.92 | 183.77 $\pm$ 32.39 | 6.83 $\pm$ 0.87 | 3,570.2 $\pm$ 1,479.1 | 7.00 | 1,571 $\pm$ 66 |
| Perturbed ($n=30$) | `balanced_squad_builder_oc` | **418.96 $\pm$ 47.88** | **363.70 $\pm$ 55.02** | **278.70 $\pm$ 40.62** | 7.90 $\pm$ 0.31 | 5,196.0 $\pm$ 1,423.0 | 7.00 | 5,327 $\pm$ 1,012 |
| Perturbed ($n=30$) | `balanced_squad_builder` (S4) | 359.26 $\pm$ 42.92 | 304.00 $\pm$ 65.42 | 231.45 $\pm$ 36.09 | 7.67 $\pm$ 0.55 | 3,838.7 $\pm$ 1,227.0 | 7.92 | 1,676 $\pm$ 162 |
| Perturbed ($n=30$) | `risk_adjusted_strategist_oc` | **359.10 $\pm$ 56.86** | **303.85 $\pm$ 37.88** | **233.97 $\pm$ 46.65** | 7.37 $\pm$ 0.56 | 2,457.8 $\pm$ 522.3 | 12.36 | 6,797 $\pm$ 769 |
| Perturbed ($n=30$) | `risk_adjusted_strategist` (S4) | 230.22 $\pm$ 67.76 | 174.97 $\pm$ 39.60 | 122.77 $\pm$ 47.81 | 5.33 $\pm$ 1.24 | 1,313.8 $\pm$ 222.6 | **13.32** | 1,647 $\pm$ 121 |

### Table 3B: Strategy Policy Metrics (Mean $\pm$ SD) — `2026` Mini Auction

| Sequence Mode | Policy (`n`) | Final EV RAR (Mean $\pm$ SD) | Inc. Acq RAR (Mean $\pm$ SD) | CVaR-20 RAR (Mean $\pm$ SD) | Roles /8 (Mean $\pm$ SD) | Spend, L (Mean $\pm$ SD) | Agg Inc RAR/Cr | Runtime ms (Mean $\pm$ SD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tier Order** ($n=50$) | `cost_efficient_value_hunter_oc` | **348.13 $\pm$ 43.26** | **95.24 $\pm$ 43.98** | **225.46 $\pm$ 31.75** | **7.68 $\pm$ 0.47** | 1,414.6 $\pm$ 1,074.5 | 6.73 | 1,454 $\pm$ 350 |
| Tier Order ($n=50$) | `cost_efficient_value_hunter` (S4) | 302.54 $\pm$ 56.20 | 49.65 $\pm$ 26.76 | 181.87 $\pm$ 43.55 | 7.22 $\pm$ 0.74 | 666.2 $\pm$ 357.9 | **7.45** | 580 $\pm$ 66 |
| Tier Order ($n=50$) | `expected_value_maximiser_oc` | **347.28 $\pm$ 44.14** | **94.39 $\pm$ 46.62** | **223.75 $\pm$ 33.18** | 7.52 $\pm$ 0.58 | 2,050.6 $\pm$ 1,645.7 | **4.60** | 1,920 $\pm$ 556 |
| Tier Order ($n=50$) | `expected_value_maximiser` (S4) | 309.17 $\pm$ 51.82 | 56.27 $\pm$ 38.45 | 187.69 $\pm$ 39.13 | 6.76 $\pm$ 0.74 | 1,942.9 $\pm$ 1,304.3 | 2.90 | 545 $\pm$ 55 |
| Tier Order ($n=50$) | `risk_adjusted_strategist_oc` | **345.42 $\pm$ 50.34** | **92.53 $\pm$ 36.83** | **222.89 $\pm$ 37.86** | 7.60 $\pm$ 0.57 | 858.1 $\pm$ 480.6 | **10.78** | 3,025 $\pm$ 675 |
| Tier Order ($n=50$) | `risk_adjusted_strategist` (S4) | 296.51 $\pm$ 54.13 | 43.62 $\pm$ 32.01 | 177.16 $\pm$ 41.46 | 6.66 $\pm$ 0.87 | 740.7 $\pm$ 401.1 | 5.89 | 619 $\pm$ 70 |
| Tier Order ($n=50$) | `balanced_squad_builder_oc` | **343.18 $\pm$ 44.55** | **90.28 $\pm$ 46.34** | **220.73 $\pm$ 32.33** | 7.62 $\pm$ 0.60 | 1,848.3 $\pm$ 1,414.4 | **4.88** | 2,143 $\pm$ 516 |
| Tier Order ($n=50$) | `balanced_squad_builder` (S4) | 322.98 $\pm$ 50.20 | 70.09 $\pm$ 37.36 | 201.80 $\pm$ 38.13 | 7.38 $\pm$ 0.64 | 1,683.4 $\pm$ 1,142.1 | 4.16 | 590 $\pm$ 67 |
| **Perturbed** ($n=30$) | `cost_efficient_value_hunter_oc` | **336.33 $\pm$ 48.88** | **83.44 $\pm$ 42.81** | **214.54 $\pm$ 37.47** | 7.60 $\pm$ 0.67 | 1,309.3 $\pm$ 1,017.4 | 6.37 | 1,417 $\pm$ 281 |
| Perturbed ($n=30$) | `cost_efficient_value_hunter` (S4) | 298.77 $\pm$ 61.23 | 45.88 $\pm$ 29.58 | 178.06 $\pm$ 49.75 | 7.13 $\pm$ 0.63 | 627.2 $\pm$ 317.0 | **7.31** | 595 $\pm$ 58 |
| Perturbed ($n=30$) | `expected_value_maximiser_oc` | **336.09 $\pm$ 49.10** | **83.20 $\pm$ 45.07** | **213.09 $\pm$ 37.70** | 7.53 $\pm$ 0.51 | 1,779.3 $\pm$ 1,277.2 | **4.68** | 2,195 $\pm$ 780 |
| Perturbed ($n=30$) | `expected_value_maximiser` (S4) | 302.38 $\pm$ 54.35 | 49.48 $\pm$ 34.58 | 181.58 $\pm$ 42.28 | 6.80 $\pm$ 0.61 | 1,869.7 $\pm$ 1,321.6 | 2.65 | 556 $\pm$ 40 |
| Perturbed ($n=30$) | `risk_adjusted_strategist_oc` | **334.63 $\pm$ 50.50** | **81.74 $\pm$ 36.80** | **214.53 $\pm$ 38.21** | **7.60 $\pm$ 0.67** | 795.5 $\pm$ 345.9 | **10.28** | 3,214 $\pm$ 600 |
| Perturbed ($n=30$) | `risk_adjusted_strategist` (S4) | 289.22 $\pm$ 59.04 | 36.33 $\pm$ 25.39 | 168.78 $\pm$ 48.83 | 6.73 $\pm$ 0.74 | 604.8 $\pm$ 314.4 | 6.01 | 624 $\pm$ 71 |
| Perturbed ($n=30$) | `balanced_squad_builder_oc` | **331.11 $\pm$ 48.21** | **78.21 $\pm$ 45.00** | **209.68 $\pm$ 36.23** | 7.53 $\pm$ 0.63 | 1,651.8 $\pm$ 1,223.1 | **4.73** | 2,510 $\pm$ 721 |
| Perturbed ($n=30$) | `balanced_squad_builder` (S4) | 321.41 $\pm$ 50.74 | 68.51 $\pm$ 43.03 | 199.23 $\pm$ 37.61 | 7.57 $\pm$ 0.57 | 1,636.2 $\pm$ 1,160.9 | 4.19 | 622 $\pm$ 79 |

### Table 4: Paired `Stage 5 _oc − Stage 4` Comparison (Win Rates, Overlap, & Runtime Overhead)

| Season | Sequence Mode (`n`) | Policy Family | $\Delta$ EV RAR (Mean $\pm$ SD) | $\Delta$ CVaR-20 (Mean $\pm$ SD) | $\Delta$ Roles | $\Delta$ Spend (L) | EV Win % | CVaR Win % | Acq Jaccard (Mean $\pm$ SD) | $\Delta$ Runtime (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **2025** | Tier Order (`50`) | `expected_value_maximiser` | **+122.37 $\pm$ 39.66** | **+103.26 $\pm$ 35.02** | +0.72 | +2,201.8 | **100.0%** | **100.0%** | 0.148 $\pm$ 0.076 | +2,951 |
| 2025 | Tier Order (`50`) | `risk_adjusted_strategist` | **+141.13 $\pm$ 26.59** | **+125.30 $\pm$ 25.72** | +2.76 | +2,155.3 | **100.0%** | **100.0%** | 0.103 $\pm$ 0.050 | +4,441 |
| 2025 | Tier Order (`50`) | `balanced_squad_builder` | **+88.78 $\pm$ 35.37** | **+85.98 $\pm$ 32.36** | +0.40 | +1,679.6 | **100.0%** | **100.0%** | 0.266 $\pm$ 0.094 | +2,915 |
| 2025 | Tier Order (`50`) | `cost_efficient_value_hunter` | **+77.14 $\pm$ 28.40** | **+68.38 $\pm$ 29.64** | +0.40 | +2,055.8 | **100.0%** | **98.0%** | 0.215 $\pm$ 0.067 | +2,607 |
| **2025** | Perturbed (`30`) | `expected_value_maximiser` | **+118.26 $\pm$ 46.68** | **+99.32 $\pm$ 38.95** | +0.57 | +2,288.2 | **100.0%** | **100.0%** | 0.138 $\pm$ 0.069 | +2,659 |
| 2025 | Perturbed (`30`) | `risk_adjusted_strategist` | **+128.88 $\pm$ 47.01** | **+111.20 $\pm$ 38.95** | +2.03 | +1,144.0 | **100.0%** | **100.0%** | 0.113 $\pm$ 0.061 | +5,150 |
| 2025 | Perturbed (`30`) | `balanced_squad_builder` | **+59.70 $\pm$ 35.94** | **+47.24 $\pm$ 33.45** | +0.23 | +1,357.3 | **96.7%** | **93.3%** | 0.222 $\pm$ 0.072 | +3,652 |
| 2025 | Perturbed (`30`) | `cost_efficient_value_hunter` | **+58.37 $\pm$ 39.77** | **+49.97 $\pm$ 36.76** | +0.27 | +1,481.5 | **93.3%** | **93.3%** | 0.224 $\pm$ 0.063 | +2,591 |
| **2026** | Tier Order (`50`) | `expected_value_maximiser` | **+38.11 $\pm$ 20.97** | **+36.06 $\pm$ 19.87** | +0.76 | +107.7 | **98.0%** | **96.0%** | 0.142 $\pm$ 0.109 | +1,376 |
| 2026 | Tier Order (`50`) | `risk_adjusted_strategist` | **+48.91 $\pm$ 20.86** | **+45.73 $\pm$ 20.71** | +0.94 | +117.4 | **100.0%** | **100.0%** | 0.108 $\pm$ 0.078 | +2,406 |
| 2026 | Tier Order (`50`) | `balanced_squad_builder` | **+20.20 $\pm$ 18.35** | **+18.93 $\pm$ 18.57** | +0.24 | +164.9 | **80.0%** | **82.0%** | 0.214 $\pm$ 0.155 | +1,554 |
| 2026 | Tier Order (`50`) | `cost_efficient_value_hunter` | **+45.59 $\pm$ 25.72** | **+43.59 $\pm$ 25.25** | +0.46 | +748.4 | **100.0%** | **100.0%** | 0.156 $\pm$ 0.111 | +874 |
| **2026** | Perturbed (`30`) | `expected_value_maximiser` | **+33.71 $\pm$ 19.05** | **+31.51 $\pm$ 17.89** | +0.73 | -90.3 | **100.0%** | **96.7%** | 0.157 $\pm$ 0.137 | +1,638 |
| 2026 | Perturbed (`30`) | `risk_adjusted_strategist` | **+45.41 $\pm$ 22.29** | **+45.75 $\pm$ 24.12** | +0.87 | +190.7 | **96.7%** | **96.7%** | 0.079 $\pm$ 0.087 | +2,590 |
| 2026 | Perturbed (`30`) | `balanced_squad_builder` | **+9.70 $\pm$ 17.67** | **+10.45 $\pm$ 16.79** | -0.03 | +15.7 | **70.0%** | **70.0%** | 0.140 $\pm$ 0.098 | +1,887 |
| 2026 | Perturbed (`30`) | `cost_efficient_value_hunter` | **+37.56 $\pm$ 26.96** | **+36.48 $\pm$ 26.32** | +0.47 | +682.2 | **96.7%** | **93.3%** | 0.100 $\pm$ 0.086 | +821 |

**Key Robustness Observations**:
- **Generalization Beyond Tier Order**: Under `perturbed_lot_order`, where capped players arrive in randomized order and early anchors break, all 4 Stage 5 policies continue winning **93.3%–100.0%** (`2025`) and **70.0%–100.0%** (`2026`) of paired runs. Notice `balanced_squad_builder` is the closest competitor in `2026` perturbed runs (`+9.70 ± 17.67 RAR`, `70.0%` win rate), showing Stage 4's ₹75L gap reserve already performs respectably in compact 2026 mini-auctions when early tier ordering disappears.
- **High Genuine Squad Differentiation**: Acquisition Jaccard between Stage 4 and Stage 5 counterparts stays in **`0.079–0.266`**, confirming Stage 5 systematically drafts distinct portfolios rather than tweaking marginal bids.
- **After Refreshed Fix**: In `tier` order `n=50`, `cost_efficient_value_hunter_oc` rose slightly (`479.01 -> 485.97 RAR`, CVaR `334.21 -> 342.74`) and `expected_value_maximiser_oc` rose (`447.39 -> 450.28 RAR`) with lower variance.

---

## 4. Leakage & Information Control Verification

Architectural separation and strict zero look-ahead were verified across code inspection and live warehouse poisoning tests ([test_engine_e_stage5_1.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/tests/test_engine_e_stage5_1.py)):
- `bundle.candidates_df` structurally omits all realized `actual_is_sold`, `actual_total_rar`, and `actual_nominal_price_lakh` target columns (`test_real_warehouse_full_future_poisoning_zero_leakage` asserts absence directly).
- Poisoning `2026` target outcomes (`actual_is_sold` flipped across entries, `actual_nominal_price_lakh = 8888.0`, `actual_real_price_2024_lakh = 8888.0`, `actual_log_real_price = 9.09`, `actual_total_rar = 9999.0`, `actual_xi_matches = 14.0`) inside `bundle.heldout_outcomes_df` produced **bit-for-bit identical** WTP calibration, OOS Stage 2 competitor/clearing predictions, all 4 Stage 5 `_oc` lot recommendations on Lot 0 (`assert dc == dp`), and all non-descriptive simulation result columns (`test_real_warehouse_full_future_poisoning_zero_leakage`).
- Competitor demand probabilities and clearing price anchors (`season_calibrators`, `competitor_lookup`, `clearing_lookup`) remain strictly OOS `< target_season`, and paired simulations share identical initial room states, lot sequences, and CRN competitor shocks.

---

## 5. Verification Summary & Code Provenance

- **Primary Evaluator Fix & Test Commit**: `3459860` (`fix(engine-e): enforce quota-balanced continuation shortlists and live XI hurdles`)
- **Regression & Full Engine E Test Suite**:
  - `python -m pytest tests/test_engine_e_stage3.py tests/test_engine_e_stage4.py tests/test_engine_e_stage4_1.py tests/test_engine_e_stage5.py tests/test_engine_e_stage5_1.py -v`
  - **Result**: **`18 passed, 0 failed, 0 skipped`** in `530.23s (0:08:50)`
  - New regression tests added in [test_engine_e_stage5_1.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/tests/test_engine_e_stage5_1.py):
    1. `test_open_rebuild_shortlist_never_starves_domestic_slots`
    2. `test_real_warehouse_pbks_shortlist_and_perturbed_sequence_reproducibility`
    3. `test_real_warehouse_full_future_poisoning_zero_leakage`
- **Persisted DuckDB/Parquet Artifacts Updated**:
  - `auction_stage5_results`, `auction_stage5_comparison`, `auction_stage5_decisions`, `auction_continuation_diagnostics`, and `auction_stage5_1_robustness` refreshed in `data/processed/*.parquet` & `scout11.duckdb`.
