# SCOUT//11 — Engine C Research Report: Franchise Intelligence, Historical Squad Reconstruction & Context-Dependent Marginal Player Valuation

**Scope**: Chronological franchise intelligence across `2019–2026` (`74` franchise-seasons, `10` IPL franchises), strictly verified on `2021–2026` (`58` official BFF franchise-seasons) with `2019–2020` (`16` franchise-seasons) explicitly quarantined from pre-auction optimization as `partial_secondary_only`.

---

## 1. Executive Summary & Core Research Question

Previous SCOUT//11 modules estimated player ability (Engine A), cross-league translation (Engine B1), next-season opportunity & conditional rate projections (Engine B2), and league-independent cricketing/monetary value alongside auction economics (Engines B3 / B3.1). Engine C resolves the franchise context question:

> **How does an identical player's expected marginal cricketing contribution (`RAR`/`WAR`) and monetary valuation shift across IPL franchises given each franchise's existing retained squad, structural role gaps, incumbent quality bar, overseas `4-in-XI` / `8-in-squad` rules, and feasible alternative pool?**

Key verified conclusions:
1. **Verified Multi-Stage Squad Reconstruction (`2021–2026` Exact Parity)**: Using official `iplt20.com` Next.js BFF API snapshots reconciled against Cricsheet XI appearances and `outside_edge` historical records, Engine C separates strictly pre-auction (`pre_auction`), post-auction (`post_auction`), and end-of-season (`final_season`) rosters (`4,435` snapshot member-rows, `2,465` inter-season transaction events). All `58/58` franchise-seasons across `2021–2026` achieve exact parity with official post-auction team counts (`pre_auction` player linkage `99.0%–100.0%`; `post_auction` `94.8%–98.4%`), whereas `2019–2020` (`16/16` franchise-seasons) are flagged `partial_secondary_only` and excluded from pre-auction intelligence.
2. **Material Cross-Franchise Valuation Divergence**: Across `986` auction-pool player-seasons (`2021–2026`) and `18,618` candidate-franchise evaluations, the **identical player** carries a mean cross-franchise marginal RAR spread of **`5.40` RAR** (`90th` percentile **`15.90` RAR**, reaching **`33.5–37.5` RAR** in 2026). For example, before the 2026 auction (`standalone +20.4 RAR`), **Q de Kock** projects `+49.3 RAR` (`Model D ₹1,487L`, surplus `₹+1,074L`) for wicketkeeper-less **KKR** (`gap=1.014`, `P(XI)=0.95`) versus only `+12.9 RAR` (`Model D ₹388L`, surplus `₹-25L`) for stacked **SRH** (`Heinrich Klaasen + Ishan Kishan`, `Travis Head + Abhishek Sharma`, overseas XI crowding drag `8.74 RAR`). Similarly, **M Pathirana** (`standalone +32.8 RAR`) projects `+39.3 RAR` for **KKR** and `+34.5 RAR` for **CSK** (`death_bowling` gap `0.578`), versus `+10.75 RAR` (`P(XI)=0.067`, surplus `₹-301L`) for **MI** (`Jasprit Bumrah + Trent Boult + Shardul Thakur`, bar `+85.35`, overseas crowding drag `12.59`).
3. **Chronological Empirical Support (`2021–2026` Backtest)**:
   - **Track 1 — Pre-Auction Gaps Predict Post-Auction Role Demand (`n = 638` team-role-seasons)**: Demeaning acquired role units within `(playing_season, role_name)` to control for mega/mini volume differences and role-weight scales, franchises facing critical/moderate pre-auction shortages acquire **`+0.126` excess role units** (and `+1.45%` excess purse share) versus **`-0.069` excess units** when adequate/surplus (`Spearman ρ = +0.1382`, purse share `ρ = +0.1250`), led by `wicketkeeper` (`ρ = +0.4763`), `death_bowling` (`ρ = +0.2087`), `top_order` (`ρ = +0.2044`), and `middle_overs_bowling` (`ρ = +0.1736`), and positive in **all 6 seasons (`2021–2026`)** and both **mega (`+0.2762`)** and **mini (`+0.1542`)** cycles.
   - **Track 2 — Counterfactual Buyer Advantage (`n = 525` actual auction acquisitions)**: Buying franchises obtain higher ex-ante Engine C marginal RAR (`12.12` vs `11.61`, `Δ = +0.52 RAR`, **`56.57%` positive rate**) than the average counterfactual non-buying franchise across **all 6 individual seasons (`2021–2026`)**, both `mega` (`+0.52`, `61.3%`) and `mini` (`+0.51`, `49.3%`), both `Indian` (`+0.34`, `57.4%`) and `Overseas` (`+0.81`, `55.6%`), and all `8` primary roles. Importantly, franchise slices reveal genuine strategic heterogeneity: rebuilding squads (`PBKS +2.30 / 91.8%`, `RCB +2.06 / 65.3%`, `GT +1.90 / 88.2%`, `RR +1.36 / 74.5%`) exhibit strong need-aligned buying, whereas already-stacked cores (`MI -1.67 / 16.7%`, `CSK -0.98 / 34.0%`) frequently sign luxury stars/bench depth behind strong incumbents.

---

## 2. Architecture, Chronological Integrity & Data Audit

### 2.1 Snapshot & Cut-Off Discipline
Engine C enforces strict temporal partitioning before modeling:
- **`pre_auction` (`snapshot_date = auction_date(t) - 1 day`)**: Strictly retained + pre-auction traded-in players (`RETAINED_EXPLICIT`, `TRADED_IN`). Auction buys (`AUCTION_BOUGHT`, `RTM_ACQUIRED`) and mid-season replacements are excluded.
- **`post_auction` (`snapshot_date = auction_date(t)`)**: `pre_auction` plus realized `SOLD` / `RTM` acquisitions. Used **only** for completeness verification and Track 1/2 chronological backtesting, never as an ex-ante input.
- **`final_season` (`snapshot_date = season_end_date(t)`)**: `post_auction` plus mid-season injury/replacement appearances (`MID_SEASON_APPEARED_UNLISTED`, e.g., players debuting in Cricsheet `player_match_appearances` without appearing in pre/post auction squads).
- **Pre-Cutoff Feature Lock**: All player role vectors (`Engine A` softmax probabilities via `extract_player_features(..., cutoff_date)` + `classify_roles`), opportunity probabilities (`Engine B2` `player_season_projections.prob_appear_mean`), conditional RAR draws (`Engine B3` `player_intrinsic_valuations`), and monetary regime scalars (`Engine B3.1` `monetary_regime_valuations` Model A/D) are filtered strictly by `target_season = str(t)` computed strictly prior to `cutoff_date(t)`.

### 2.2 Explicit Non-Fabrication Provenance
In accordance with SCOUT//11's statistical audit:
- **Pace vs. Spin Bowler Split**: Neither DuckDB `player_roles.bowling_style` nor IPLT20 BFF/auction sources supply pace/spin metadata (`100%` marked `unavailable_in_source` in `player_pre_cutoff_profiles` and `franchise_squad_strength`). Engine C purposefully does **not** fabricate pace/spin targets or quotas, using verified phase-allocated bowling shares (`powerplay_bowling`, `middle_overs_bowling`, `death_bowling`) instead.
- **Age Provenance**: Official IPLT20 BFF JSONs store current 2026 CMS ages identically across historical endpoints (`Ishan Kishan = 28` in both 2022 and 2025). Every snapshot row computes `approx_age_at_season = bff_age_2026 - (2026 - playing_season)` labeled `backcast_from_iplt20_bff_2026_cms`.
- **Opportunity Probability Separation**: Because B3 `player_intrinsic_valuations.prob_appear_mean` equals `1.0` globally (`intrinsic` convention), Engine C pulls genuine pre-season `prob_appear_mean` from Engine B2 `player_season_projections` (`median 0.609` for `active_ipl_pool`, `0.012` for `cross_league_prospect_pool` in 2026) and weights candidate pool eligibility (`min_candidate_prob = 0.05` or `in_season_auction_pool` or `active_ipl_pool`), preventing zero-pedigree Associate T20I outliers from distorting IPL franchise rankings.
- **Homonym & Historical Nationality Guard**: Prior-season `SOLD`/`RETAINED` nationality records carry `3x` weight over `UNSOLD` records in historical `<= playing_season` voting so an `UNSOLD` name-collision cannot flip an established overseas player (`e.g., MM Ali`) to domestic status.

---

## 3. Phase 1 Results: Historical Squad Reconstruction (`2019–2026`)

| Season | Teams | Completeness Status | Pre-Auction | Traded In | Released | Traded Out | Post-Auction | Official Post | Auction Bought | Official Bought | Final Season | Mid-Season Unlisted | Pre-Lnk % | Post-Lnk % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2019** | 8 | `partial_secondary_only` | 90 | 0 | — | — | 150 | — | 60 | — | 186 | 36 | 99.0% | 97.4% |
| **2020** | 8 | `partial_secondary_only` | 77 | 0 | — | — | 138 | — | 61 | — | 176 | 38 | 99.0% | 95.2% |
| **2021** | 8 | `complete_official_bff` | 139 | 0 | — | — | 196 | 196 | 57 | 57 | 208 | 12 | 100.0% | 96.3% |
| **2022** | 10 | `complete_official_bff` | 33 | 0 | 170 | 0 | 237 | 237 | 204 | 204 | 247 | 10 | 100.0% | 96.6% |
| **2023** | 10 | `complete_official_bff` | 163 | 5 | 82 | 4 | 243 | 243 | 80 | 80 | 262 | 19 | 100.0% | 98.3% |
| **2024** | 10 | `complete_official_bff` | 173 | 7 | 74 | 7 | 245 | 245 | 72 | 72 | 262 | 17 | 100.0% | 98.4% |
| **2025** | 10 | `complete_official_bff` | 46 | 0 | 199 | 0 | 228 | 228 | 182 | 182 | 249 | 21 | 100.0% | 97.9% |
| **2026** | 10 | `complete_official_bff` | 173 | 10 | 66 | 9 | 250 | 250 | 77 | 77 | 264 | 14 | 99.0% | 94.8% |

All `58/58` franchise-seasons across `2021–2026` match official IPLT20 `totalPlayers`, `playersBought`, and retention/trade movements exactly.

---

## 4. Phases 2 & 3 Results: Squad Role Composition, Strength & Gaps (`2025–2026`)

![Pre-Auction Role Composition](figures/c_franchise_role_composition.png)

![Pre-Auction Squad Strength and Bowling Phase Coverage](figures/c_squad_strength_by_role.png)

![Pre-Auction Composite Role Shortages](figures/c_squad_gap_comparisons.png)

### Sample 2026 Pre-Auction Squad Strength & Key Deficits (`franchise_squad_strength` & `franchise_squad_gaps`)

| Franchise | Pre-Auc Squad | OVS Occ / Rem | Open Slots | Purse (₹ Lakh) | Proj Pre-Auc XI RAR | Bench Depth RAR | Top Pre-Auction Role Shortages (Composite Score) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MI** | 20 | 7 / 1 | 5 | 275 | 412.2 | +29.4 | `opener` (0.44, moderate), `wicketkeeper` (0.40, moderate) |
| **RCB** | 17 | 6 / 2 | 8 | 1,640 | 320.7 | +8.4 | `middle_order` (0.31, moderate) |
| **SRH** | 15 | 6 / 2 | 10 | 2,550 | 276.6 | +4.6 | `bowling_all_rounder` (0.34, moderate) |
| **RR** | 16 | 7 / 1 | 9 | 1,605 | 248.6 | +3.7 | `top_order` (0.70, **critical**), `middle_order` (0.65, **critical**) |
| **DC** | 17 | 3 / 5 | 8 | 2,180 | 244.6 | +3.5 | `opener` (0.46, moderate), `wicketkeeper` (0.42, moderate) |
| **GT** | 20 | 4 / 4 | 5 | 1,290 | 226.4 | +0.6 | `middle_order` (0.65, **critical**), `batting_all_rounder` (0.41, moderate) |
| **LSG** | 19 | 4 / 4 | 6 | 2,295 | 225.7 | +4.8 | `opener` (0.91, **critical**), `all_rounder` (0.23, adequate) |
| **PBKS** | 21 | 6 / 2 | 4 | 1,150 | 194.2 | +3.0 | `wicketkeeper` (0.44, moderate) |
| **CSK** | 16 | 4 / 4 | 9 | 4,340 | 184.2 | +4.6 | `death_bowling` (0.58, moderate — only Nathan Ellis retained, 0.501 units) |
| **KKR** | 12 | 2 / 6 | 13 | 6,430 | 186.4 | +1.7 | `wicketkeeper` (1.01, **critical** — 0 retained), `opener` (0.69, **critical**) |

Notice how accurately Phase 2/3 reflects real roster construction entering the 2026 mini-auction:
- **KKR** retained zero wicketkeepers (`availability_weighted_units = 0.000`, `shortage = 1.0141 critical`) and thin opening (`0.745`, Ajinkya Rahane), entering with `₹6,430L` purse and `6` free overseas slots.
- **LSG** faced an acute `opener` gap (`0.185` units, `0.9077 critical`) despite strong middle/keeper core (`Rishabh Pant + Nicholas Pooran`).
- **CSK** held a clean wicketkeeper/top-order base (`Sanju Samson, Ruturaj Gaikwad`) while retaining minimal death bowling (`0.501` units, `0.5781 moderate`, only `Nathan Ellis`), holding `₹4,340L`.

---

## 5. Phases 4 & 5 Results: Franchise-Specific Marginal Valuation & Rankings

### 5.1 Monte Carlo Formulation
For each franchise $f$, season $t$, and eligible external candidate $i$ ($M \times N$ with shared CRN standard-normal skill draws `seed=42`, $N=1,000$ draws), marginal franchise value decomposes additively without circularity to observed target auction prices:

$$\Delta V_{i \to f, t} = \underbrace{P_{\text{XI}}(i \mid f)\,\max\big(0, R_{i} - \max(H_{\text{inc}}, H_{\text{OVS},4})\big) + \text{VacancyFill}}_{\text{Component A: Direct XI Starter Upgrade}} + \underbrace{\text{Insurance}_{i \to f}}_{\text{Component B: Depth \& Rotation Cover}} + \underbrace{\text{ScarcityBonus}_{i \to f}}_{\text{Component C: Structural Gap Mitigation}} - \text{Drag}_{i \to f}$$

- Hard feasibility checks `remaining_squad_slots >= 1` and `(not overseas) or (overseas_slots_remaining >= 1)` (blocking ineligible overseas signings to `0.0` marginal RAR).
- When `is_overseas` is `True` and `f` already retains $\ge 4$ overseas starters, the candidate must clear the **4th-best retained overseas starter's hurdle** $H_{\text{OVS},4}$ and incurs explicit `overseas_crowding_drag_rar` on $P_{\text{XI}}(i \mid f)$.
- Cricketing marginal value (`marginal_rar_mean`, `marginal_war_mean = marginal_rar_mean / runs_per_win`) stays completely separate from monetary conversion via **Engine B3.1** `Model A` (fixed baseline LPW) and `Model D` (purse-regime scaled LPW).

![Cross-Franchise Marginal RAR Spread](figures/c_player_to_franchise_marginal_value.png)

### 5.2 Counterfactual Case Studies (2026 Auction Pool — Same Player Across Competing Franchises)

| Player | Standalone B3 Uncond RAR | Best-Fit Franchise | Best-Fit Marginal RAR [P10, P90] | Best-Fit `P(XI)` / Role Gap | Best-Fit Model D Val (Surplus) | Crowded Franchise | Crowded Marginal RAR | Crowded `P(XI)` / Hurdle Reason | Crowded Model D Val (Surplus) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :--- | :---: |
| **JP Inglis** (OVS WK) | `+29.22` | **KKR** | **`+52.69`** [`+5.5`, `+112.1`] | `0.95` / WK (`1.01`, crit) | ₹1,589L (`+₹1,057L`) | **SRH** | `+15.17` | `0.36` / `H. Klaasen, I. Kishan` (`bar 55.0`) + `9.13` OVS drag | ₹457L (`-₹74L`) |
| **Q de Kock** (OVS WK) | `+20.37` | **KKR** | **`+49.32`** [`+7.9`, `+108.4`] | `0.95` / WK (`1.01`, crit) | ₹1,487L (`+₹1,074L`) | **SRH** | `+12.88` | `0.38` / `T. Head, A. Sharma` (`bar 47.6`) + `8.74` OVS drag | ₹388L (`-₹25L`) |
| **M Pathirana** (OVS Death) | `+32.84` | **KKR** | **`+39.34`** [`+2.0`, `+92.7`] | `0.86` / Death (`0.40`, mod) | ₹1,186L (`+₹561L`) | **MI** | **`+10.75`** | `0.07` / `Bumrah, Boult` (`bar 85.4`) + `12.59` OVS drag | ₹324L (`-₹301L`) |
| **M Pathirana** *(2nd fit)* | `+32.84` | **CSK** | **`+34.51`** [`+1.8`, `+76.6`] | `0.67` / Death (`0.58`, mod) | ₹1,041L (`+₹415L`) | — | — | Beats `N. Ellis` (`bar 4.1`); minor `3.47` OVS drag | — |
| **PP Shaw** (Indian Opener) | `+9.03` | **LSG** | **`+24.44`** [`+4.5`, `+49.3`] | `0.64` / Opener (`0.91`, crit) | ₹737L (`+₹607L`) | **SRH** | `+5.81` | `0.49` / `T. Head, A. Sharma` (`bar 47.6`, `0` OVS drag) | ₹175L (`+₹45L`) |

### 5.3 Sample 2026 Auction-Pool Franchise-Specific Rankings (`rank_auction_pool_surplus_d`)

![2026 Sample Franchise Surplus Targets](figures/c_franchise_specific_rankings.png)

Sample audit-ready explanation string from `franchise_player_rankings`:
- **KKR #1 (`Q de Kock`)**: `"Fills wicketkeeper (critical_shortage, gap=1.01); marginal=+49.3 RAR [+7.9, +108.4] (standalone +20.4; XI upgrade +35.4, insurance +5.6) vs incumbents [none_in_pre_auction_squad] (bar=-2.4); P(XI)=0.95; Model D val=₹1487L vs pred ₹413L (surplus ₹+1074L)."`
- **CSK #2 (`M Pathirana`)**: `marginal=+34.51 RAR`, `P(XI)=0.67`, fills `death_bowling` (`moderate_gap=0.58`) alongside `Nathan Ellis` (`bar=4.12`), `Model D val=₹1,041L` (`surplus +₹415L`).
- **MI #1 (`PP Shaw`)**: `marginal=+17.43 RAR`, domestic opener (`0` overseas crowding, `moderate_gap=0.44` alongside `Ryan Rickelton`), `Model D val=₹525L` (`surplus +₹396L`) — outranking higher-RAR overseas stars because **MI** holds only `1` free overseas slot and a stacked 4-overseas XI core.

---

## 6. Phase 6: Chronological Historical Validation (`2021–2026`)

![Historical Validation Summary](figures/c_historical_validation_results.png)

### 6.1 Validation Matrix Across Layers & Slices (`franchise_intelligence_validation`)

| Validation Track | Slice | $N$ | Primary Metric | Secondary Metric | Shortage / Buyer Mean | Surplus / CF Other Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Squad-Gap Role Demand** | Overall (`2021–2026`) | 638 | $\rho(\text{gap}, \Delta\text{units}) = \mathbf{+0.1382}$ | $\rho(\text{gap}, \Delta\text{purse\%}) = \mathbf{+0.1250}$ | **`+0.126`** excess units | **`-0.069`** excess units |
| | Mega (`2022, 2025`) | 220 | $\rho = +0.2762$ | $\rho = +0.1268$ | `+0.095` excess units | `-0.279` excess units |
| | Mini (`2021, 2023, 2024, 2026`) | 418 | $\rho = +0.1542$ | $\rho = +0.0929$ | `+0.205` excess units | `-0.036` excess units |
| | Role: `wicketkeeper` | 58 | $\rho = \mathbf{+0.4763}$ | $\rho = +0.2287$ | `+0.321` excess units | `-0.454` excess units |
| | Role: `death_bowling` | 58 | $\rho = +0.2087$ | $\rho = +0.2060$ | `+0.058` excess units | `-0.036` excess units |
| | Role: `top_order` | 58 | $\rho = +0.2044$ | $\rho = -0.0429$ | `+0.074` excess units | `-0.056` excess units |
| | Role: `middle_overs_bowling` | 58 | $\rho = +0.1736$ | $\rho = +0.1990$ | `+0.326` excess units | `-0.094` excess units |
| **2. Counterfactual Spread** | Pool (`2021–2026` auction) | 986 | Mean spread = **`5.40` RAR** | P90 spread = **`15.90` RAR** | Best-fit `10.08` RAR | Worst-fit `4.68` RAR |
| **3. Buyer vs Counterfactual** | All `2021–2026` buys | 525 | $\Delta = \mathbf{+0.52}$ RAR | **Win rate = `56.57%`** | Buyer **`12.12`** RAR | CF Others **`11.61`** RAR |
| | Mega (`2022, 2025`) | 320 | $\Delta = +0.52$ RAR | Win rate = **`61.25%`** | `16.89` RAR | `16.37` RAR |
| | Mini (`2021, 2023, 2024, 2026`) | 205 | $\Delta = +0.51$ RAR | Win rate = `49.27%` | `4.69` RAR | `4.18` RAR |
| | Nationality: `Indian` | 310 | $\Delta = +0.34$ RAR | Win rate = `57.42%` | `11.33` RAR | `10.99` RAR |
| | Nationality: `Overseas` | 214 | $\Delta = +0.81$ RAR | Win rate = `55.61%` | `13.31` RAR | `12.50` RAR |
| | Role: `wicketkeeper` / `death_bowling` | 58 / 27 | `+1.07` / `+1.00` RAR | `67.2%` / `66.7%` | `17.89` / `17.55` | `16.82` / `16.55` |
| **4. Realized Fit (Selection-Aware)** | All buys (`2021–2026`) | 525 | Engine C $\rho = 0.1934$ | B3 Standalone $\rho = 0.2085$ | High-fit XI res **`+2.38`** | Low-fit XI res **`+2.04`** |
| | Conditioned (`XI > 0`) | 403 | Engine C $\rho = 0.2280$ | B3 Standalone $\rho = 0.2468$ | High-fit XI res `+3.44` | Low-fit XI res `+3.50` |

### 6.2 Franchise-Level Heterogeneity (Reported Honestly)
While aggregate historical acquisitions validate role-gap alignment (`56.6%` buyer advantage, `+0.138` demand rank correlation), franchise slices show meaningful strategic divergence across IPL front offices:
- **Strongly Need-Aligned Acquirers**: `PBKS` (`buyer - CF = +2.30 RAR`, `91.8%` beat rate; gap-demand $\rho = +0.428$), `RCB` (`+2.06`, `65.3%`; $\rho = +0.479$), `GT` (`+1.90`, `88.2%`; $\rho = +0.361$), `RR` (`+1.36`, `74.5%`), `DC` (`+0.12`, `45.0%`; $\rho = +0.208$), `SRH` (`+0.18`, `58.8%`).
- **Core-Stacked / Opportunistic Acquirers**: `MI` (`-1.67`, `16.7%`), `CSK` (`-0.98`, `34.0%`), `LSG` (`-0.28`, `49.0%`), `KKR` (`-0.06`, `39.0%`). Stacked teams frequently acquire high-upside bench cover, injuries backup, or long-term successors despite lower immediate marginal XI delta relative to depleted franchises.

---

## 7. Honest Limitations & Boundary Before Engine D

1. **Right-Handed / Left-Handed & Pace / Spin Unavailability**: Cricsheet ball-by-ball and IPLT20 auction APIs lack bowler style (`right-arm fast` vs `left-arm wrist spin`), fielding metrics (`dropped/saved runs`), and batting handedness splits in Engine A/B tables; Engine C records `"unavailable_in_source"` rather than guessing.
2. **Realized Outcomes vs. Ex-Ante Marginal Value**: On realized single-season `actual_total_rar`, standalone B3 conditional/unconditional expectations correlate marginally higher (`ρ = 0.2085` overall, `0.2468` conditioned on playing) than franchise-marginalized RAR (`ρ = 0.1934` / `0.2280`), because single-season realized RAR measures *individual* on-field variance when given matches rather than counterfactual team-level substitution benefit. Across *all* `525` buys (including unplayed squad signings), high role-fit acquisitions log `+2.38` excess XI appearances over B2 expectation versus `+2.04` for crowded low-gap signings (especially `+2.42` vs `+1.24` in mega auctions, `n=320`).
3. **Pre-2021 Coverage**: `2019–2020` remain marked `partial_secondary_only` (`90` and `77` inferred retainers without complete pre-auction reserves) and are excluded from Engine C intelligence and valuation.
4. **Sequential Bidding Not Yet Modeled**: Engine C evaluates marginal player value against a **static pre-auction roster** (`Engine C` scope); sequential auction path-dependence, budget allocation across multiple simultaneous gaps, and game-theoretic bidding competition belong to **Engine D** (Portfolio / Squad Optimization & Auction Simulator, deferred).
