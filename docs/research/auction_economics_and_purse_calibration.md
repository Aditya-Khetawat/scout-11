# SCOUT//11 Research Report: Auction Economics & Purse-Regime Calibration (Engine B3.1)

## 1. Executive Summary & Epistemic Accounting

This report answers how an IPL player's **monetary valuation** and **predicted league auction price** vary across IPL auction seasons (`2019–2026`), purse sizes (`₹82 Cr` → `₹125 Cr`), total salary caps (`₹110 Cr` → `₹151 Cr`), retention-slab rules, and franchise budget constraints—**without altering Engine B3's underlying cricketing contribution estimates (`RAR`, `WAR`, `ContributionIndex`)**.

Every quantitative claim in this milestone falls into one of six strict methodological buckets:

| Epistemic Category | Exact Components |
|---|---|
| **Recovered from Official Sources (`iplt20.com` + SHA-256)** | • `2021–2026` official auction details (`date, venue, totalPursePerTeam`), team purses (`58` team-seasons), `SOLD`/`UNSOLD` records, and full franchise squads (`retained`, `traded`, `new`, totalling `3,299` records).<br>• Official **2026 pre-auction retentions (`163` rows, ₹942.40 Cr) & trades (`10` rows, ₹54.80 Cr)** recovered from `/api/bff/auction/2026/squad?team=...`.<br>• Official `2024` (`₹110 Cr`) and `2025–2027` (`₹146 Cr / ₹151 Cr / ₹157 Cr`) total salary caps and ₹7.5 Lakh match-fee regulation (`regulations_2025_27.html`).<br>• Published league-level `2019` (`₹82 Cr`) and `2020` (`₹85 Cr`) purse ceilings & dates. |
| **Derived Mathematically (Zero Free Parameters)** | • Deterministic **BCCI retention-slab deduction accounting** for `2022–2026`: $\max(\text{cumulative slab}_k, \sum \text{actual capped pay}_k)$ computed strictly from BCCI slabs and squad flags without peeking at `purseSpent`.<br>• Exact resolution of **10/10 teams in 2025**, **10/10 teams in 2026**, **10/10 teams in 2022**, and **9/10 teams in 2024** to `0.00 Cr` discrepancy.<br>• Pre-auction `opening_auction_purse_lakh`, remaining squad/overseas slots, and `Models A–D` constant-2024 INR / nominal INR / purse-scaled conversions. |
| **Estimated Statistically (Chronological OOS `< t`)** | • **Model E** empirical marginal market clearing slope ($\hat{\beta}_{\text{WAR}}$ controlling for overseas, mega-cycle, purse, and discipline).<br>• Regime-aware league market price models (`model_price_regime_ridge`, `model_price_regime_gbr`, `model_price_regime_baseprice_gbr`).<br>• Preliminary franchise-level pre-auction willingness-to-pay diagnostic (`franchise_wtp_diagnostic`). |
| **What Remains Unavailable (`NULL`, Never Fabricated)** | • Official franchise-level BFF `teams.json` / `squad_*.json` endpoints for `2019–2020` (HTTP 404).<br>• Total salary cap breakdown (incremental performance pay separate from auction purse) prior to `2024`.<br>• Real-time in-room lot ordering & exact mid-auction purse state at the instant each player goes under the hammer.<br>• Unlinked domestic rookies (`9` in `2024–2025` `SOLD`, `11` in `2026` `SOLD` including `Mangesh Yadav` flagged cleanly by the homonym guard). |
| **What Improved Empirically** | • **Purse reconciliation**: `2025` (`8/10 -> 10/10`), `2026` (`0` retentions -> `10/10` exact `0.00 Cr`), `2022` (`10/10`).<br>• **2026 false-homonym detection**: Recovering `Mayank Yadav` (`LSG` retained) caught `Mangesh Yadav` (`RCB 520L` `SOLD`) false initial-surname match (`n = 618 -> 617` cleaner evaluation).<br>• **Market price prediction (2023–2026 post-2021 regime data, `n=307`)**: `model_price_regime_gbr` (no `base_price`) beats baseline in **every single season `2023–2026`** (`mae_log`: `0.7671 -> 0.7543`, $\rho$: `0.7248 -> 0.7350`); adding declared `base_price` (`model_price_regime_baseprice_gbr`) improves full `8`-year `n=617` (`0.7839 -> 0.7802`, $\rho$: `0.7089 -> 0.7176`) and `2025` mega-auction (`0.6756 -> 0.6549`, $\rho$: `0.7739 -> 0.8029`). |
| **What Did Not Improve** | • Pure regime features **without `base_price`** slightly hurt early cycles (`2020`: `0.901 vs 0.891`; `2022`: `0.775 vs 0.733`), making pooled `8`-year `model_price_regime_gbr` (`0.7880`) fractionally noisier than compact `model_price_gbr` (`0.7839`) when pre-2021 regime history is sparse.<br>• Static pre-auction franchise purse/slots (`prelim_franchise_pre_auction_wtp`) produce negligible gain over league-only features (`0.8105` vs `0.8108` across `n=475` `2022–2026`), proving dynamic in-room budget state & team positional needs must wait for Engine C. |

---

## 2. Historical IPL Financial Regimes (`auction_financial_regimes`, 2019–2026)

Crucially separating **official auction purse**, **total salary cap** (which adds incremental performance pay from `2024` and ₹7.5L match fees from `2025`), and **realized live auction clearing expenditure**:

| Year | Type (`Cycle`) | Teams | Auction Date (`Venue`) | Official Purse / Team | Applicable Total Salary Cap | Match Fee / XI+IP | Retention / RTM Rule | Opening League Purse Available | Realized Auction `SOLD` Spend | Official Reconciled Purses | Source Confidence |
|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|
| `2019` | `mini` (`18-21`) | 8 | `2018-12-18` (Jaipur) | **₹82.00 Cr** | `NULL` *(n/p)* | ₹0.0L | Rollover (`max 25`), no RTM | `NULL` *(no BFF)* | `₹106.80 Cr` (`60`) | `0/8` *(n/a)* | `official_regime_no_bff` |
| `2020` | `mini` (`18-21`) | 8 | `2019-12-19` (Kolkata) | **₹85.00 Cr** *(+₹3 Cr)* | `NULL` *(n/p)* | ₹0.0L | Rollover (`max 25`), no RTM | `NULL` *(no BFF)* | `₹140.10 Cr` (`61`) | `0/8` *(n/a)* | `official_regime_no_bff` |
| `2021` | `mini` (`18-21`) | 8 | `2021-02-18` (Chennai) | **₹85.00 Cr** *(frozen)* | `NULL` *(n/p)* | ₹0.0L | Rollover (`max 25`), no RTM | **₹214.15 Cr** | `₹143.05 Cr` (`63`) | `3/8` | `official_primary` |
| `2022` | `mega` (`22-24`) | 10 | `2022-02-12` (Bengaluru) | **₹90.00 Cr** | `NULL` *(n/p)* | ₹0.0L | Max `4` retained (slabs `16/12/8/6`); `0` RTM; GT/LSG 3-draft | **₹561.50 Cr** | `₹551.50 Cr` (`201`) | **10/10** | `official_primary` |
| `2023` | `mini` (`22-24`) | 10 | `2022-12-23` (Kochi) | **₹95.00 Cr** *(+₹5 Cr)* | `NULL` *(n/p)* | ₹0.0L | Rollover carrying `2022` slabs; Impact Player active | **₹207.80 Cr** | `₹163.75 Cr` (`73`) | `8/10` | `official_primary` |
| `2024` | `mini` (`22-24`) | 10 | `2023-12-19` (Dubai) | **₹100.00 Cr** *(+₹5 Cr)* | **₹110.00 Cr** *(incl. perf pay)* | ₹0.0L | Rollover carrying `2022` slabs; no RTM | **₹259.20 Cr** | `₹230.45 Cr` (`72`) | **9/10** *(LSG anomaly)* | `official_primary` |
| `2025` | `mega` (`25-27`) | 10 | `2024-11-24` (Jeddah) | **₹120.00 Cr** | **₹146.00 Cr** *(+match fee)* | **₹7.5L** | Max `6` ret+RTM (max `5` cap, `2` uncap; slabs `18/14/11/18/14` / `4`) | **₹641.50 Cr** | `₹639.15 Cr` (`182`) | **10/10** | `official_primary` |
| `2026` | `mini` (`25-27`) | 10 | `2025-12-16` (Abu Dhabi) | **₹125.00 Cr** *(+₹5 Cr)* | **₹151.00 Cr** *(+match fee)* | **₹7.5L** | Rollover carrying active `2025` capped core slabs | **₹237.55 Cr** | `₹215.45 Cr` (`77`) | **10/10** | `official_primary` |

*(n/p = not published separately from auction purse by BCCI prior to 2024; `outside_edge` `SOLD` sums shown for `2019–2023`, `official_iplt20_bff_api` sums for `2024–2026`.)*

---

## 3. Franchise Purse Reconciliation & Retention Accounting Fix (`franchise_purse_accounting`)

Previously, reconciling official `teams.json` `purseSpent` against `SUM(winningBid)` left `+₹12.00 Cr` at `2025 KKR`, `+₹3.25 Cr` at `2025 DC`, `+₹8.00 Cr` / `+₹3.50 Cr` at `2022–2024 KKR/DC`, and `-₹3.70 Cr` at `2024 LSG`.

Our audit proved the original logic **conflated actual individual player contract remuneration with BCCI cycle retention purse deductions**:

- **2025 Mega-Auction (`[18, 14, 11, 18, 14]` Cr capped slabs, `4` Cr uncapped)**:
  - **KKR** retained `4` capped players (`Rinku 13`, `Russell 12`, `Narine 12`, `Varun 12` = `₹49.00 Cr` actual remuneration) + `2` uncapped at the Oct 31, 2024 retention deadline (`Harshit Rana 4`, `Ramandeep Singh 4` = `₹8.00 Cr`). Official 4-capped deduction = `18 + 14 + 11 + 18` = **`₹61.00 Cr`**, producing an exact **`+₹12.00 Cr` retention-slab wedge** (`61 + 8 + 50.95 bought = ₹119.95 Cr` → **0.00 Cr unreconciled residual**).
  - **DC** retained `3` capped players (`Axar 16.50`, `Kuldeep 13.25`, `Stubbs 10.00` = `₹39.75 Cr` actual) + `1` uncapped (`Porel 4.00`). Official 3-capped deduction = `18 + 14 + 11` = **`₹43.00 Cr`**, explaining **`+₹3.25 Cr`** identically (`43 + 4 + 72.80 bought = ₹119.80 Cr` → **0.00 Cr residual**).
- **2026 Mini-Auction Recovery (`10/10` Exact `0.00 Cr` Residual)**:
  - Recovering `2026/squad_{CSK..SRH}.json` (`163` retained, `10` traded) reveals IPL dynamically applies the `2025–27` cumulative slab strictly to **remaining `2025`-cycle capped retentions**:
    - **CSK (`+₹2.00 Cr`)**: Kept `Ruturaj (18)` + `Dube (12)` = `₹30.00 Cr` (`2`-capped slab `₹32.00 Cr` after trading `Jadeja` & releasing `Pathirana`) → `+2.00 Cr` wedge.
    - **DC (`+₹3.25 Cr`)**: Kept `Axar (16.50)` + `Kuldeep (13.25)` + `Stubbs (10.00)` (`₹39.75 Cr` vs `3`-capped slab `₹43.00 Cr`) → `+3.25 Cr` wedge.
    - **KKR (`+₹6.00 Cr`)**: Released `Russell (12)`, keeping `3` capped core (`Rinku 13 + Narine 12 + Varun 12 = ₹37.00 Cr` vs `₹43.00 Cr`) → `+6.00 Cr` wedge.
    - **RR (`+₹4.00 Cr`)**: Traded `Samson (18)` out, keeping `4` capped core (`Jaiswal 18 + Parag 14 + Jurel 14 + Hetmyer 11 = ₹57.00 Cr` vs `₹61.00 Cr`) → `+4.00 Cr` wedge.
- **2022–2024 Cycle (`[16, 12, 8, 6]` Cr / 2-player `14` Cr / LSG draft)**: Explains `KKR +8.00 Cr` (`2022–2024`), `DC +3.50 Cr` (`2022–2024`), `PBKS +2.00 Cr` (`2022`), and `LSG +2.80 Cr` (`2022`).
- **2024 LSG (`-₹3.70 Cr`) & Legacy `2021`/`2023`**: Explicitly flagged (`upstream_bid_anomaly_kyle_mayers_5cr_vs_0.5cr` — `Kyle Mayers` shows `5.0 Cr` in `2024/squad_LSG.json` vs `0.5 Cr` in `2023`, accounting for `-₹4.50 Cr`) rather than smoothed away.

![Monetary Regimes and Franchise Purses](figures/b31_monetary_regimes_comparison.png)

---

## 4. Comparative Intrinsic Monetary Valuation Models (`Models A–E`)

Expected cricketing contribution (`uncond_total_rar_mean`, `uncond_war_mean`, `intrinsic_contribution_index`) is **held strictly invariant across all five monetary models**. Evaluated across `17,487` player-seasons (`2019–2026`):

| Model | Economic Rationale & Formula | Mean `2024` L/WAR (Range `2019–2026`) | Cross-Year SD (CV) | Active Pool Mean (`2024` L) | Rank Corr vs Model A | Corr vs Paid (`n=617`) | HT Top-10 `+RAR%` / `RAR/Cr` | Pick Overlap vs Model A (`n=80`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **A (`model_a_b3_baseline`)** | Existing B3 clipped `[250, 1200]` macro spend/WAR | **1,175.0** (`1,000–1,200`) | 66.1 (`0.056`) | 261.3 | 1.0000 | 0.4876 | 41.3% / **4.51** | Baseline (`80/80`) |
| **B (`model_b_cpi_anchored`)** | Constant real purchasing power anchored pre-`2019` (`1,000` `2024` L/WAR) | **1,000.0** (flat real; `759–1,079` nominal) | **0.0** (`0.000`) | 223.1 | 0.9998 | 0.4848 | 37.5% / 3.74 | 72/80 (`Jacc=0.818`) |
| **C (`model_c_league_spend`)** | Uncapped prior `<t` league `spend / active +WAR` | **2,044.4** (`1,178–2,259`) | 357.3 (`0.175`) | 455.1 | 0.9990 | **0.4935** | 50.0% / 3.65 | 59/80 (`Jacc=0.584`) |
| **D (`model_d_regime_purse`)** | Prior `<t` `spend/WAR` × known pre-auction real purse ratio | **2,060.8** (`1,171–2,558` in `2025`) | 416.0 (`0.202`) | 460.6 | 0.9984 | 0.4917 | **52.5%** / 4.08 | 61/80 (`Jacc=0.616`) |
| **E (`model_e_marginal_mkt`)** | Strictly `<t` OOS marginal regression $\hat{\beta}_{\text{WAR}}$ scaled by real purse | **499.9** (`250–922`) | 230.4 (`0.461`) | 115.8 | 0.9867 | 0.4436 | 28.8% / 4.14 | 48/80 (`Jacc=0.429`) |

### Economic Insights from Comparing Models A–E
1. **Model A's artificial `1,200 L/WAR` ceiling suppressed actual league WAR cost**: Uncapping historical spend/WAR (**Model C**) reveals IPL teams actually spend `~₹20.4–22.6 Cr` in constant `2024` INR per `+1.0` aggregate ex-ante active-pool WAR (`~₹25.6 Cr/WAR` under the expanded `₹120 Cr` `2025` purse in **Model D**).
2. **Average cost vs Marginal slope (`Model D` vs `Model E`)**: Because every auction roster spot carries a ₹20–30 Lakh minimum reserve bid plus brand/nationality intercepts, the **marginal auction clearing price per `+1.0` expected WAR** (**Model E**) sits much lower (`~₹5.0 Cr/WAR`, climbing toward `₹6.3–9.2 Cr/WAR` in `2025–2026`). Using **Model D** (`2,061 L/WAR` average full-roster shadow value) vs **Model E** (`500 L/WAR` marginal clearing premium) represents the structural distinction between **franchise average roster value** and **marginal auction slope**.
3. **Why constant-multiplier changes still alter "Undervalued" selections**: Within any single season, all five models yield near-identical intrinsic rankings (`rho >= 0.987`, `Top-20 Jaccard = 1.000`). However, **value surplus ($\lambda_t \cdot \text{WAR}_i - \widehat{P}_i$) is NOT scale-invariant**: **Model D**'s larger $\lambda_t$ elevates proven high-WAR starters (`52.5%` positive-RAR hit rate, `50.0%` top-quartile hit rate, `24.47` mean RAR at `K=10` vs `Model A` `41.3%` / `17.42` RAR), while **Model E** shifts `32/80` Top-10 picks down toward ₹1.45 Cr cheap flyers (`48/80` overlap).
4. **Sensitivity (`Model D`)**: `Model D` stays completely invariant to `RPW` (`65` vs `95`, `rho = 1.000`, `Jaccard = 1.000`) and purse-scaling elasticity (`0.5` vs `1.0`, `rho = 0.9999`), sensitive primarily to replacement-pool definition (`role_p25 rho = 0.786`, `context_zero rho = 0.608`).

---

## 5. Chronological Market Price Evaluation & Regime Features (`n = 617`, `2019–2026`)

*Note on `n = 618 -> 617` sample improvement*: Recovering `2026` pre-auction retentions surfaced `Mayank Yadav` (`b1ad996b`, retained at `LSG` for ₹11 Cr), triggering Engine B3's same-year homonym collision guard on `Mangesh Yadav` (`RCB`, ₹5.20 Cr `SOLD`, absent from `people.csv`), who had previously matched `(M, Yadav)` falsely to `Mayank Yadav` (`2026` linked eval `44 -> 43`, pooled `618 -> 617`).

| Slice (`SOLD` OOS) | Model | $n$ | MAE ($\log$) | MAE (`2024` L) | MdAPE | Spearman $\rho$ | Cov 80% / 90% | Verdict |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Overall (`2019–2026`)** | `baseline_prior_price` | 617 | 0.9870 | 251.59 | 69.5% | 0.4940 | 82.7% / 91.7% | Lag-only baseline |
| **Overall (`2019–2026`)** | `model_price_gbr` *(B3 baseline)* | 617 | 0.7839 | **216.56** | **68.7%** | 0.7089 | 82.2% / 89.8% | Strong compact baseline |
| **Overall (`2019–2026`)** | `model_price_regime_gbr` *(no base_price)* | 617 | 0.7880 | 220.41 | 69.6% | 0.7070 | 81.7% / 90.1% | Collinear regime vars hurt `2020/2022` |
| **Overall (`2019–2026`)** | **`model_price_regime_baseprice_gbr`** | **617** | **0.7802** | 218.25 | 70.1% | **0.7176** | **82.8% / 90.1%** | **Best overall Log MAE & rank $\rho$** |
| **Post-2021 Regime (`2023–2026`)** | `model_price_gbr` *(B3 baseline)* | 307 | 0.7671 | 231.92 | — | 0.7248 | — | Baseline after 2021+ regime data enters |
| **Post-2021 Regime (`2023–2026`)** | **`model_price_regime_gbr`** *(no base_price)* | **307** | **0.7543** | **231.00** | — | **0.7350** | — | **Beats baseline in ALL 4 years `2023–2026`** |
| **Post-2021 Regime (`2023–2026`)** | **`model_price_regime_baseprice_gbr`** | **307** | **0.7386** | **226.66** | — | **0.7636** | — | **`+0.039` Spearman gain** |
| **2025 Mega-Auction** | `model_price_gbr` *(B3 baseline)* | 151 | 0.6756 | 230.13 | 56.6% | 0.7739 | 89.4% / 96.0% | Strong marquee separation |
| **2025 Mega-Auction** | **`model_price_regime_gbr`** | 151 | **0.6682** | 230.90 | 57.1% | **0.7790** | 88.7% / 96.0% | Regime beats baseline |
| **2025 Mega-Auction** | **`model_price_regime_baseprice_gbr`** | **151** | **0.6549** | **224.16** | 59.9% | **0.8029** | **90.7% / 96.0%** | **Best `2025` mega accuracy & ranking** |
| **Mini-Auctions (`2019–21, 23–24, 26`)** | `model_price_gbr` | 300 | 0.8664 | 220.00 | 79.3% | 0.6474 | 76.0% | Higher vacancy variance |
| **Mini-Auctions (`2019–21, 23–24, 26`)** | **`model_price_regime_baseprice_gbr`** | **300** | **0.8462** | **217.44** | **78.5%** | **0.6715** | **78.0%** | **`2024`: `0.950 -> 0.877`; `2023`: `0.927 -> 0.894`** |
| **Mega-Auctions (`2022, 2025` pooled)** | `model_price_gbr` | 317 | **0.7059** | **213.30** | **60.1%** | **0.7640** | **88.0%** | `2022` drags pooled `regime_gbr` (`0.775 vs 0.733`) |
| **Price Tiers (`<100 / 100-500 / >=500L`)** | `regime_baseprice_gbr` vs `gbr` | `258/209/150` | `0.736/0.689/0.984` vs `0.774/0.653/0.985` | — | — | — | — | Biggest gain in `<100L` budget tier (`0.774 -> 0.736`) |
| **Nationality (`Indian / Overseas`)** | `regime_baseprice_gbr` vs `gbr` | `364/253` | `0.780/0.781` vs `0.795/0.768` | — | — | `0.679/0.408` vs `0.669/0.379` | — | Improves Indian accuracy + both rank orders |

### Preliminary Franchise-Level WTP Diagnostic (`franchise_wtp_diagnostic`, `2022–2026`, `n = 475`)
Evaluating buying franchises' strictly pre-auction `(opening_auction_purse_2024_lakh, remaining_squad_slots_pre_auction, remaining_overseas_slots_pre_auction, opening_purse_share)` against league-only features yields `mae_log = 0.8105` vs `0.8108` (`spearman_rho = 0.6677` vs `0.6703`, slight help in `2024` `0.944 vs 0.962` and `2025` `0.671 vs 0.674`). Static starting purses do not reflect **in-room remaining purse** or **competitor positional demand** at the exact lot moment—confirming why franchise bidding requires **Engine C** state tracking rather than static team regression.

![Market Model Regime Slices](figures/b31_market_model_regime_slices.png)

---

## 6. Engine C-Compatible Data Contracts & Limitations

All immutable, reproducible Parquet & DuckDB tables share canonical Cricsheet `player_id`, `canonical_team`, `auction_year`/`target_season`, and consistent constant-`2024` / nominal INR Lakh units:
- **`auction_financial_regimes`** (`8` rows, `2019–2026`): league purse ceilings, separate salary caps, match fees, retention/RTM rules, opening available purse & open slots.
- **`franchise_purse_accounting`** (`74` rows): strictly separated actual remuneration, BCCI retention-slab deductions, opening auction purse, RTM spend, auction spend, remaining purse, and remaining total & overseas slots.
- **`monetary_regime_valuations`** (`17,487` rows) & **`monetary_model_comparison`** (`51` rows): invariant cricketing value (`RAR`/`WAR`/`CI`) paired cleanly with Models A–E monetary valuations (`2024` & nominal INR).
- **`auction_price_predictions`** (`122,409` rows) & **`player_intrinsic_valuations`** (`17,487` rows) & **`player_market_mispricing`** (`17,487` rows) & **`franchise_wtp_diagnostic`** (`12` rows).

### Remaining Limitations
1. **`2019–2020` franchise pre-auction retentions** remain `NULL` (official BFF endpoints HTTP 404).
2. **`2022` transition sparsity**: Early mega-auction `2022` only has `2018` as prior mega-cycle in training, reducing pure-regime GBR generalization there (`0.775 vs 0.733`), whereas `2023–2026` improves consistently.
3. **`2024 LSG` (`-₹3.70 Cr`) & `2021/2023` minor legacy purse deltas** stem from upstream IPLT20 JSON bid anomalies (`Kyle Mayers 5.0 Cr`) and unrecorded mid-cycle trade/replacement credits.
4. **Static vs dynamic auction state**: Preliminary franchise WTP uses pre-auction opening states rather than dynamic lot-by-lot remaining purses (deferred intentionally to **Engine C**).
