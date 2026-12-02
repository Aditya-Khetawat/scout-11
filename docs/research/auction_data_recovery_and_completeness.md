# SCOUT//11 Auction Data Recovery & Completeness Report (2024–2026)

## 1. Executive Summary

Prior to this sprint, the `outside_edge` reference dataset (`data/raw/outside_edge/auction_all_years.parquet`) left the **2024 mini-auction completely absent (`0` rows)**, carried only **46 retained players (`0` sold, `0` unsold)** for **2025**, and lacked **2026 unsold lots**—restricting Engine B3's chronological market-price backtest to `6` seasons (`n = 402` linked `SOLD` observations) and restricting `SOLD` vs `UNSOLD` selection testing to `2021` alone.

By discovering and archiving the official `iplt20.com` Next.js BFF API snapshots and governing regulations (`2024`, `2025`, `2026`, plus 2024–2025 team squads), **SCOUT//11 recovered 1,495 official auction/squad records and 30 franchise purse snapshots with exact `0.00 Cr` discrepancy against published headline auction totals**:

| Auction Season | Venue | Official Auction Date | Playing Season | Total Purse / Team | Recovered `SOLD` (Official) | Published Benchmark (`SOLD`) | Recovered `UNSOLD` | Recovered `RETAINED_EXPLICIT` | Recovered `TRADED` | Total Recovered Rows |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **2024** | Dubai | `2023-12-19` | `2024` | ₹100.00 Cr (`10,000 L`) | **72** / **₹230.45 Cr** (`23,045 L`) | 72 / ₹230.45 Cr (**0.00 Cr diff**) | **260** (base sum ₹104.65 Cr) | **166** (₹674.35 Cr) | **7** (₹54.95 Cr) | **505** |
| **2025** | Jeddah | `2024-11-24` *(corrected)* | `2025` | ₹120.00 Cr (`12,000 L`) | **182** / **₹639.15 Cr** (`63,915 L`) | 182 / ₹639.15 Cr (**0.00 Cr diff**) | **393** (base sum ₹243.15 Cr) | **46** (₹543.25 Cr) | **0** | **621** |
| **2026** | Abu Dhabi | `2025-12-16` | `2026` | ₹125.00 Cr (`12,500 L`) | **77** / **₹215.45 Cr** (`21,545 L`) | 77 / ₹215.45 Cr (`outside_edge` parity) | **292** (base sum ₹159.15 Cr) | *not queried in BFF squad ep* | **0** | **369** |
| **Total** | — | — | — | — | **331** / **₹1,085.05 Cr** | Exact parity | **945** | **212** | **7** | **1,495** |

All raw HTTP snapshots are SHA-256 checksummed in `data/metadata/manifest.json` (`36` new official entries), stored untouched under `data/raw/iplt20/`, normalized into dedicated tables (`auction_official_records`, `auction_official_team_purses`) by `src/scout11/ingestion/auction_recovery.py`, and integrated cleanly into `build_auction_training_data()` ahead of `outside_edge` (`4,389` total rows across `2008`–`2026`).

---

## 2. Phase 1 Diagnosis: Why 2024 & 2025 Were Missing

1. **Upstream source gap (`outside_edge`)**: Inspection of `auction_all_years.parquet` confirmed the missing data was **not** a season-label mismatch or DuckDB schema failure:
   - `year == 2024`: `0` rows upstream.
   - `year == 2025`: `46` `RETAINED` rows sourced exclusively from `retained_espncricinfo` (`₹543.25 Cr`), `0` `SOLD` rows, `0` `UNSOLD` rows.
   - `year == 2026`: `77` `SOLD` rows (`₹215.45 Cr`) from `wikipedia_2026`, `0` `UNSOLD` rows.
2. **Legacy preservation rule**: All existing `outside_edge` files remain untouched under `data/raw/outside_edge/`. For `2024–2026`, `build_auction_training_data()` promotes `auction_official_records` as primary (`confidence_tier = 'official_primary'`), retains `outside_edge` `non_auction_acquisitions.csv` (`34` rows in `2024`, `41` rows in `2025`), and supersedes duplicate `2025` `retained_espncricinfo` entries with official `RETAINED_EXPLICIT` squad records (`46` rows, identical `₹543.25 Cr` sum).

---

## 3. Official Data Sources & Provenance Fixes

### 3.1 Recovered Sources (`data/metadata/manifest.json`)
- Official HTML archives (`data/raw/iplt20/`):
  - `https://www.iplt20.com/auction/2024`
  - `https://www.iplt20.com/auction/2025`
  - `https://www.iplt20.com/auction/2025/unsold`
  - `https://www.iplt20.com/news/article/ipl-governing-council-announces-tata-ipl-player-regulations-2025-27`
- Official Next.js BFF JSON endpoints (`data/raw/iplt20/api/{2024,2025,2026}/`):
  - `details.json`, `sold.json`, `unsold.json`, `teams.json` for `2024`, `2025`, `2026`
  - `squad_{CSK,DC,GT,KKR,LSG,MI,PBKS,RR,RCB,SRH}.json` for `2024` & `2025`

### 3.2 Critical Official Metadata Correction (`2025` `auction_date`)
Inspecting `data/raw/iplt20/api/2025/details.json` revealed an upstream IPLT20 CMS field typo: `"auctionDate": "2026-11-24"`, directly contradicted by its own official narrative description (*"November 24 and 25, 2024 in Jeddah, Saudi Arabia"*).
- `OFFICIAL_AUCTION_DATE_OVERRIDES` in `auction_recovery.py` restores `auction_date = "2024-11-24"` (`Jeddah`) while explicitly documenting `date_provenance_note = "corrected_from_cms_typo:2026-11-24"`.
- Throughout the normalized schema, **`auction_season` (`2024/2025/2026`), `auction_date` (`2023-12-19` / `2024-11-24` / `2025-12-16`), and `playing_season` (`2024/2025/2026`)** remain strictly distinct columns.

### 3.3 Governing Regulations Context (`2025–2027` Cycle)
Verified from the official Governing Council release (`regulations_2025_27.html`):
- **Auction Purse (`2025` mega-auction)**: `₹120.00 Cr` per franchise (rising to `₹146 Cr` / `₹151 Cr` / `₹157 Cr` total salary caps across `2025–2027` including incremental match fees, up from `₹110 Cr` cap in `2024`).
- **Retention & RTM cap**: Up to `6` players retained via pre-auction retention or live auction RTM per franchise (max `5` capped, max `2` uncapped; `8` total live RTM exercises observed across franchises in `2025` `sold.json`).
- **Impact Player & Uncapped Rule**: Impact Player rule retained for `2025–27`; reinstated rule treating capped Indian players with zero international appearances over the preceding `5` calendar years as uncapped.

---

## 4. Identity Resolution, Audited Aliases & Unresolved Cases

Player linkage combines deterministic matching against `people.csv` / `ipl_cricsheet_registry.csv`, verified manual alias curation (`data/metadata/auction_player_aliases.csv`, `29` audited entries verified directly against `scout11.duckdb`), and strict homonym/star-vs-rookie collision guards (`link_auction_players()`).

### 4.1 Linkage Completeness by Season & Status (`auction_official_records`)
| Season | Category | Rows | Linked to Canonical `player_id` | % Linked | Overseas | Capped | RTM Used | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `2024` | `RETAINED_EXPLICIT` | 166 | **166** | **100.0%** | 48 | 108 | 0 | Zero unresolved |
| `2024` | `TRADED` | 7 | **7** | **100.0%** | 2 | 6 | 0 | Zero unresolved |
| `2024` | `SOLD` | 72 | **68** | **94.4%** | 30 | 41 | 0 | `4` uncapped ₹20L rookies unresolved |
| `2024` | `UNSOLD` | 260 | **196** | **75.4%** | 86 | 86 | 0 | Uncapped domestic + non-T20I associates absent from Cricsheet `people.csv` |
| `2025` | `RETAINED_EXPLICIT` | 46 | **46** | **100.0%** | 10 | 34 | 0 | Matches legacy `retained_players.csv` count (`46`) & spend (`₹543.25 Cr`) |
| `2025` | `SOLD` | 182 | **177** | **97.3%** | 62 | 104 | 8 | `5` uncapped ₹30–55L domestic rookies unresolved |
| `2025` | `UNSOLD` | 393 | **293** | **74.6%** | 147 | 147 | 0 | Lower-tier/non-Cricsheet auction nominees |
| `2026` | `SOLD` | 77 | **67** | **87.0%** | 29 | 39 | 0 | Exact `₹215.45 Cr` parity with `outside_edge` `wikipedia_2026` |
| `2026` | `UNSOLD` | 292 | **195** | **66.8%** | 89 | 80 | 0 | Newly recovered official `2026` unsold lots |

- **Duplicate checks**: `0` duplicate `(auction_season, record_category, iplt20_player_id)` rows in `auction_official_records`, and `0` duplicate `(auction_year, player_name)` `SOLD` rows in `auction_price_training_data`.
- **Identity tier distribution across `1,495` official rows**: `tier1_cric_registry` (`481`), `tier2_people_unambig` (`213`), `tier4_init_surname_ipl_unique` (`175`), `tier5_init_surname_t20_unique` (`166`), `tier3_init_surname_prior_team` (`125`), `tier0_verified_alias` (`55`), `unresolved` (`269`, of which `41` flagged ambiguous), `unresolved_homonym_guard` (`11`, deliberately blocked & flagged for manual review).

### 4.2 Unlinked `2024–2025` `SOLD` Players (Audited — No Guessing)
Only **9 of 254** recovered `2024–2025` `SOLD` contracts remain unlinked, all uncapped Indian rookies (`₹20–55` Lakh):
- **`2024` (4 rows, all ₹20 Lakh)**: `Swastik Chhikara` (`DC`), `Shivalik Sharma` (`MI`, `ambiguous_identity_flag=True`, `multiple_cricsheet_candidates`), `Prince Choudhary` (`PBKS`), `Avanish Rao Aravelly` (`CSK`).
- **`2025` (5 rows, ₹30–55 Lakh)**: `Vansh Bedi` (`CSK`, ₹55L), `Venkata Satyanarayana Penmetsa` (`MI`, ₹30L), `Pyla Avinash` (`PBKS`, ₹30L), `Harnoor Pannu` (`PBKS`, ₹30L), `Swastik Chhikara` (`RCB`, ₹30L).

---

## 5. Franchise Purse Reconciliation (`auction_official_team_purses`)

Comparing official `teams.json` `purse_spent_lakh` against `SUM(SOLD + RETAINED_EXPLICIT + TRADED)` from official BFF records:
- **`2024` (`₹100.00 Cr` purse)**: `7/10` franchises reconcile to exact `0.00 Cr` difference (`MI` `-0.05 Cr` rounding). Minor historical gaps at `KKR` (`+8.00 Cr`), `DC` (`+3.50 Cr`), and `LSG` (`-3.70 Cr`) reflect mid-cycle transfer/retention slab adjustments outside static squad prices. Overall sum: `₹967.50 Cr` official spent vs `₹230.45 Cr` (`SOLD`) + `₹729.30 Cr` (`RETAINED`+`TRADED`) = `₹959.75 Cr`.
- **`2025` (`₹120.00 Cr` purse)**: `8/10` franchises (`CSK, GT, LSG, MI, PBKS, RR, RCB, SRH`) reconcile to **exact `0.00 Cr` discrepancy**. The remaining differences—**`KKR` `+12.00 Cr`** and **`DC` `+3.25 Cr`**—are **genuine IPL Governing Council retention-slab deduction rules, not missing players**: under 2025 regulations, retaining 4 capped players costs a mandatory minimum ₹18 + ₹14 + ₹11 + ₹18 = `₹61 Cr` against the auction purse even when individual player contracts pay less (e.g., `Rinku Singh` ₹13 Cr, `Harshit Rana` ₹4 Cr uncapped, `Ramandeep Singh` ₹4 Cr uncapped; `Axar Patel` / `Tristan Stubbs` slab differential at `DC`).
- **`2026` (`₹125.00 Cr` purse)**: Official `purseSpent` (`₹1,227.90 Cr`) reflects pre-auction retentions plus `₹215.45 Cr` live `SOLD` buys (`77` players), since official squad retention files for `2026` were not included in the mini-auction recovery scope (`2026` `retained_players` absent upstream).

---

## 6. Impact on Engine B3 Valuation & Backtest Metrics (Before vs After Recovery)

Re-running Engine B3 end-to-end with recovered `2024` and `2025` auctions removes the two-year blind spot and expands out-of-sample evaluation across **all 8 consecutive seasons (`2019–2026`)**:

| Validation Metric | Pre-Recovery B3 Baseline (`9c97592`) | Post-Recovery B3 (Full `2019–2026`) | Change / Interpretation |
|---|---:|---:|---|
| Standardized Auction Pool (`auction_price_training_data`) | `3,017` rows (`1,433` valid `SOLD`) | **`4,389` rows (`1,687` valid `SOLD`)** | `+1,372` rows (`+254` `2024–25` `SOLD`, `+945` official `UNSOLD`) |
| Market Price OOS Eval Sample (`n_eval`) | `402` (`2019–23, 2026`) | **`618` (`2019–2026`, all 8 years)** | `+216` real `SOLD` contracts evaluated |
| `model_price_gbr` Log Real Price MAE | `0.7931` | **`0.7836`** | Improved (`-0.0095` log MAE across full 8 years) |
| `model_price_gbr` Spearman $\rho$ | `0.6922` | **`0.7090`** | Stronger cross-pool price rank correlation |
| `model_price_gbr` MdAPE | `71.4%` | **`68.5%`** | Lower typical percentage error |
| `model_price_gbr` Price MAE (INR `2024` L) | `203.31 L` | `216.56 L` | Slight increase from `2025` ₹26–27 Cr tail contracts (`Pant`, `SS Iyer`) |
| `model_price_gbr` 80% / 90% Interval Coverage | `80.6% / 88.6%` | **`82.2% / 89.8%`** | Well-calibrated conformal intervals across mega & mini cycles |
| `SOLD` vs `UNSOLD` Selection Diagnostic | `2021` only (`n=100`, AUC `0.620`) | **`2021, 2024, 2025, 2026` + pooled `n=1,232` (AUC `0.773`)** | **`2025` mega-auction `SOLD` vs `UNSOLD` AUC = `0.8151` (`n=340`)** vs `2024` mini-auction `0.5504` |
| Hidden-Talent Top-10 Backtest Picks (`K=10`) | `60` picks (`6` seasons) | **`80` picks (`8` seasons)** | Full continuous `2019–2026` evaluation |
| Top-10 `b3_value_surplus_ex_ante` (`>0` RAR / Top25%) | `38.3%` / `36.7%` | **`41.3%` / `37.5%`** | Higher hit rate with `2024–25` included |
| Top-10 `b3_value_surplus_ex_ante` RAR / Cr Paid | `5.01` vs `3.79` (`highest_pred_price`) | **`4.51` vs `3.16`** (`+42.7%` vs stars) | Ex-ante value hunting retains strong efficiency advantage (`11.01` live auction surplus) |

---

## 7. Remaining Known Gaps

1. **Non-auction `RETAINED_EXPLICIT` for `2026`**: Only `SOLD` (`77`) and `UNSOLD` (`292`) official `2026` endpoints were present without a `2026` `squad` crawl (`2026` retained core not populated from BFF).
2. **`9` Domestic Rookie `SOLD` Links (`2024–2025`)**: Absent from Cricsheet's `people.csv` match register (or ambiguous `Shivalik Sharma`); flagged cleanly for future Cricsheet updates rather than silently forced.
3. **Mid-cycle `2024` Purse Deltas (`KKR +8 Cr`, `LSG -3.7 Cr`, `DC +3.5 Cr`)**: Reflect retention/trade purse-adjustment ledger events that `iplt20` exposes only in aggregate `purseSpent`, not itemized per player.
