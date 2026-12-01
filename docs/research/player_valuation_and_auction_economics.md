# SCOUT//11 Research Report: Player Valuation & Auction Economics (Engine B3)

## 1. Research Question

> *Can we estimate the economic value of an IPL player from their expected future contribution, independently of what the auction market is willing to pay—and evaluate whether discrepancies between intrinsic value and market price uncover undervalued talent historically?*

SCOUT//11 strictly separates eight distinct analytical quantities so historical salaries never leak into intrinsic player value:

1. Historical player performance (`deliveries`, `matches`, `baselines.py`)
2. Estimated underlying ability (Engine A Empirical Bayes ratings)
3. Future performance projections (Engine B2 opportunity & conditional skill distributions)
4. Expected cricketing contribution above replacement (**B3 Layer A**: `RAR` decomposition)
5. Economic value relative to replacement (**B3 Layer B**: `WAR`, price-free `ContributionIndex`, and macro-scaled `intrinsic_value_2024_lakh`)
6. Historical auction market price (`auction_price_training_data`, CPI-normalized)
7. Independent predicted auction price (**B3 Layer C**: `model_price_gbr` / `model_price_ridge`, never consuming intrinsic valuation)
8. Market mispricing & hidden-talent discovery (**B3 Layer D**: surplus, ratios, `Pr(intrinsic > price)`, retrospective Top-K backtest)

---

## 2. Data Coverage Audit (`outside_edge` + Canonical Linkage)

Before fitting any economic or auction model, we audited `auction_all_years.parquet`, `retained_players.csv`, `non_auction_acquisitions.csv`, `india_cpi.csv`, `ipl_cricsheet_registry.csv`, `name_aliases.csv`, `player_registry.csv`, and `people.csv`:

| Category (`record_category`) | Total Rows | Linked to Canonical `player_id` | % Linked | Valid Paid Auction Prices (`is_valid_sold_price`) | Non-Null CPI-2024 Price Rows | Treatment in Engine B3 |
|---|---:|---:|---:|---:|---:|---|
| `SOLD` | 1,434 | 1,310 | 91.4% | **1,433** (`1` missing in 2011) | 1,433 | Used for chronological log-price regression |
| `RETAINED_INFERRED` | 990 | 987 | 99.7% | 0 | 708 | Excluded from `SOLD` price training (retention lag history only) |
| `RETAINED_EXPLICIT` | 133 | 130 | 97.7% | 0 | 133 | Explicit mega-cycle retention slabs (`2011, 2014, 2018, 2022, 2025`); excluded from auction clearing |
| `NON_AUCTION` | 389 | 389 | 100.0% | 0 | 0 | Injury/replacement/trade signings; excluded from auction clearing |
| `UNSOLD` (`2021` only) | 71 | 65 | 91.5% | **0** *(51 scrubbed)* | **0** | `51/71` carried spurious non-null `final_price_lakh` (`max = 1500`); **scrubbed to `NaN`** |
| **Combined Standardized Pool** | **3,017** | **2,881** | **95.5%** | **1,433** | **2,274** | Strict category isolation |

### Key Audit Findings & Corrections Applied
1. **Year coverage gaps**: `2024` has **zero** auction records in `auction_all_years.parquet`; `2025` contains **only `46` `RETAINED_EXPLICIT` rows (`0` SOLD)**; `2026` (`wikipedia_2026`) contains **`77` `SOLD` rows (`0` RETAINED)**. `UNSOLD` records appear **only in `2021` (`71` rows)**—absence from the table in any other year never implies unsold.
2. **Corrupted `UNSOLD` prices in `2021`**: `51` of `71` `UNSOLD` rows in `auction_2021` carried non-null `final_price_lakh` (`mean = 179.2`, `max = 1500.0`). `build_auction_training_data()` forcibly nullifies `nominal_price_lakh` whenever `record_category == "UNSOLD"`.
3. **Upstream homonym collisions fixed (`audit.py`)**: Inspecting early outputs caught false merges inside `player_registry.csv` (`P0035`: `AR Patel | Ansh Patel`, `P0661`: `Rinku Singh | Ravi Singh`) and naive initial-surname clashes (`Sanjay Yadav -> SA Yadav`, `Rahul Sharma -> RG Sharma`, `Fabian Allen -> Finn Allen`). Removing `player_registry.csv` merges and adding first-token length compatibility, star-vs-rookie team guards, and same-year homonym scrubbing cleanly separates `Axar Patel` (`900L` RETAINED DC) from `Ansh Patel` (`20L` SOLD PBKS), `SA Yadav` (`320L` MI) from `Sanjay Yadav` (`20L` SRH), and `Rinku Singh` (`RK Singh`) from `Ravi Singh` (`95L` RR).
4. **Inflation (`india_cpi.csv`)**: Prices are converted from nominal INR Lakhs to constant `2024` INR Lakhs via `india_cpi.csv` (`2008` factor `2.776` ... `2025` `0.963`; `2026` explicitly extrapolated from trailing `2024->2025` CPI growth of `+3.88%` -> factor `0.9266`, flagged `is_cpi_extrapolated=True`).
5. **Missing franchise/player metadata**: Date of birth (`age_at_cutoff`), official franchise salary caps/purses, pre-auction availability lists, and fielding/drop tracking remain unavailable (`fielding_rar = 0.0` with `fielding_note = 'excluded_unavailable_in_source'`).

---

## 3. Layer A — Ex-Ante Expected Cricketing Contribution (`contribution.py`)

To avoid post-season selection leakage (`player_season_projections` in B2 only populated `cond_*` for realized appearers reaching `>=20/24` balls), **Engine B3 proactively scores ALL `17,487` eligible candidates across `2019`–`2026` (`player_season_forecast_features`)** fitting Layer A1 (`model_opp_logistic`), Layer A2 (`model_opp_ridge` + OOF split-conformal intervals—deliberately avoiding the under-dispersed NB intervals noted in B2), and Layer B (`model_b2_parsimonious` for `bat_sr_diff`, `bat_dismissal_rate`, `bowl_econ_saved`; `model_engine_a_eb` for `bowl_wicket_rate`) strictly on seasons $< t$.

For each candidate $i$ at cutoff $t$, $N = 1{,}000$ seeded Monte Carlo draws propagate uncertainty across `appeared ~ Bernoulli(p_appear)`, `balls_faced`, `overs_bowled` (`0` if prior T20 career legal balls `< 6`), and rate skills relative to role replacement benchmarks $r(i)$:

$$\text{BatRAR}_i = B_i \cdot \left(\frac{\widehat{\text{SR\_diff}}_i - \mu^{\text{repl}}_{\text{sr},r(i)}}{100} + (\mu^{\text{repl}}_{\text{out},r(i)} - \hat{p}_{\text{out},i}) \cdot V_{\text{wkt},t}\right)$$

$$\text{BowlRAR}_i = O_i \cdot (\widehat{\text{EconSaved}}_i - \mu^{\text{repl}}_{\text{econ},r(i)}) + w_{\text{wkt}} \cdot 6 O_i \cdot (\hat{p}_{\text{wkt},i} - \mu^{\text{repl}}_{\text{wkt},r(i)}) \cdot V_{\text{wkt},t}$$

- **Marginal Wicket Cost ($V_{\text{wkt},t}$)**: Recomputed strictly on IPL 1st-innings matches with `match_date <= cutoff_date` (`5.37` runs/wkt in `2019` to `5.07` runs/wkt in `2026`).
- **Avoiding Wicket Double-Counting**: Because context-adjusted `econ_saved` already captures run suppression within match-state bands (`phase, innings, wickets`), primary `bowl_rar` sets **$w_{\text{wkt}} = 0.5$** (`0.0` pure economy-based and `1.0` full additive stored cleanly alongside for sensitivity analysis).
- **Fielding**: Explicitly excluded (`0.0`).

![Active Pool Contribution Distributions](figures/b3_contribution_distributions.png)

### Ex-Ante RAR Calibration (`2019–2026`)
| Scope | $n$ | MAE (RAR) | RMSE (RAR) | Spearman $\rho$ | Pearson $r$ | 80% Coverage | Mean Pred RAR | Mean Realized RAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_candidates` (`uncond`) | 17,487 | 6.98 | 14.25 | 0.109 | 0.404 | **98.2%** | 1.51 | 1.81 |
| `active_ipl_pool` (`uncond`) | 1,792 | 25.61 | 37.25 | **0.335** | **0.425** | **85.6%** | 18.56 | 16.65 |
| `appeared_in_season` (`cond`) | 1,379 | 31.90 | 43.33 | **0.360** | **0.404** | **78.0%** | 19.55 | 22.96 |

Active-pool predicted quintiles calibrate monotonically against subsequent realized IPL contribution: **Q1** (`pred -0.15 -> act +1.52 RAR`), **Q2** (`6.45 -> 5.18`), **Q3** (`13.07 -> 8.75`), **Q4** (`23.63 -> 22.55`), and **Q5** (**`49.76 -> 45.21 RAR` / `0.544 WAR`**).

---

## 4. Replacement-Level Methodology (`replacement_level_estimates`)

Three competing replacement benchmarks (`fringe_weighted_mean`, `role_p25`, `context_zero_avg`) are constructed strictly from pre-cutoff seasonal pools, shrunk toward the competition-wide replacement pool (`n/(n+15)`) for thin role buckets:

| Discipline | Role (`2026`) | `fringe_weighted_mean` | `role_p25` | `context_zero_avg` | Interpretation |
|---|---|---:|---:|---:|---|
| Batting (`bat_sr_diff`) | `opener` (`n=251`) | **-5.09** | -12.37 | 0.00 | Opening spots carry tighter replacement depth |
| Batting (`bat_sr_diff`) | `top_order` (`n=270`) | **-9.99** | -16.77 | 0.00 | Top-order fringe pool scores `-10` below league avg |
| Batting (`bat_sr_diff`) | `middle_order` (`n=253`) | **-10.49** | -17.51 | 0.00 | |
| Batting (`bat_sr_diff`) | `finisher` (`n=421`) | **-11.22** | -17.61 | 0.00 | Late-overs replacement depth sits well below starters |
| Batting (`bat_sr_diff`) | `lower_order` (`n=426`) | **-16.71** | -23.33 | 0.00 | Tailenders face high replacement penalty |
| Bowling (`bowl_econ_saved`) | `powerplay_specialist` (`n=434`) | **-0.522** | -0.748 | 0.000 | Powerplay replacement concedes `+0.52` runs/ov extra |
| Bowling (`bowl_econ_saved`) | `middle_overs_specialist` (`n=554`) | **-0.427** | -0.663 | 0.000 | Tightest bowling replacement pool |
| Bowling (`bowl_econ_saved`) | `death_specialist` (`n=73`) | **-0.644** | -0.800 | 0.000 | **High scarcity**: replacement death options are scarce |
| Bowling (`bowl_econ_saved`) | `general_purpose_bowler` (`n=177`) | **-0.594** | -0.830 | 0.000 | |

Using `fringe_weighted_mean` as the primary benchmark resolves why an IPL starter posting `~0` RAA above league starters still generates positive surplus over an available replacement bench option (`+5` to `+11` SR_diff / `+0.43` to `+0.64` econ saved).

![Replacement Levels by Role](figures/b3_replacement_levels_by_role.png)

---

## 5. Economic Conversion Assumptions (`valuation.py`)

1. **Chronological Runs-Per-Win (`runs_per_win`)**: Regressing `wins - 0.5*games` on `run_diff` strictly on IPL seasons $< t$ (`min_games >= 8`) empirically recovers **`81.96`–`84.17` runs per marginal season win** across `2019`–`2026` (`83.55` entering `2026`, $R^2 \approx 0.48$). Converting `RAR / RPW` gives **price-free `WAR`** alongside **`intrinsic_contribution_index`** (`50 + 15*z` over `active_ipl_pool`).
2. **Uniform Season-Wide Shadow Price (`implied_2024_lakh_per_war`)**: To express intrinsic value on the same constant-`2024` INR Lakh scale as auction prices **without letting any individual player's price enter their valuation**, Layer B computes the strictly uniform macro ratio of prior auctions' real league spend to league positive WAR (`median` over prior seasons `< t`), reaching **`1,000` Lakh/WAR in `2019`** (`11.94` Lakh/run) and **`1,200` Lakh/WAR (`14.36` Lakh/run) in `2020`–`2026`**. Every candidate in season $t$ is scaled by that exact same macro scalar $\lambda_t$.

![Intrinsic Valuation Distributions](figures/b3_intrinsic_valuation_distributions.png)

---

## 6. Intrinsic Valuation Results (`player_intrinsic_valuations`)

Across `active_ipl_pool` (`n = 1,792` over `2019`–`2026`), median expected unconditional surplus is `11.3–17.3 RAR` (`~0.14–0.21 WAR`), and the 90th percentile reaches `41.1–50.0 RAR` (`590–676` Lakh constant `2024` INR).

### Top 10 Ex-Ante Intrinsic Value Projections entering `2026` (Cutoff `2026-03-27`)
| Player | Discipline | Bat / Bowl RAR (Uncond) | Total RAR | Expected WAR | Contribution Index | Intrinsic Value (`2024` Lakh) `[p10, p90]` | Realized `2026` RAR |
|---|---|---:|---:|---:|---:|---|---:|
| **JJ Bumrah** | `bowler` | `-0.4` / `+102.6` | **102.2** | **1.223** | 100.0 | **1,467.6** `[414.2, 2,629.2]` | **+90.2** |
| **SA Yadav** | `batter` | `+92.8` / `+1.5` | **94.3** | **1.129** | 100.0 | **1,354.2** `[305.0, 2,512.3]` | +6.3 |
| **Tilak Varma** | `batter` | `+65.9` / `+5.3` | **71.2** | **0.852** | 95.8 | **1,022.3** `[34.3, 2,188.7]` | +34.7 |
| **JC Archer** | `bowler` | `+11.9` / `+57.8` | **69.8** | **0.835** | 94.6 | **1,001.9** `[137.8, 2,097.2]` | **+111.7** |
| **RR Pant** | `batter` | `+66.9` / `0.0` | **66.9** | **0.801** | 92.2 | **961.0** `[45.5, 1,982.0]` | -12.7 |
| **Rashid Khan** | `bowler` | `+17.8` / `+47.5` | **65.3** | **0.782** | 90.9 | **938.0** `[3.6, 1,900.9]` | +46.5 |
| **SP Narine** | `bowling_all_rounder` | `+3.1` / `+60.9` | **64.0** | **0.766** | 89.8 | **919.6** `[106.4, 1,830.7]` | **+159.1** |
| **H Klaasen** | `batter` | `+61.7` / `+0.2` | **62.0** | **0.742** | 88.1 | **890.3** `[-5.3, 1,941.6]` | **+126.3** |
| **N Pooran** | `batter` | `+59.5` / `0.0` | **59.5** | **0.712** | 86.0 | **854.0** `[-37.8, 1,766.5]` | -34.6 |
| **PD Salt** | `batter` | `+58.6` / `0.0` | **58.6** | **0.702** | 85.2 | **841.8** `[-149.4, 1,855.4]` | +6.4 |

Notice the genuine empirical uncertainty reflected in the intervals: single-season IPL performance is noisy enough that even top starters carry 80% intervals spanning roughly `0` to `2,000+` Lakhs, while **negative RAR projections** properly yield negative intrinsic surplus vs replacement.

---

## 7. Independent Market Price Model (`market_model.py`)

Evaluated chronologically across **6 auction cycles (`2019, 2020, 2021, 2022, 2023, 2026`, `n = 402` linked `SOLD` observations)** trained strictly on earlier `SOLD` rows (`2018+` seeded from `158` `2018` SOLD transactions):

| Model (`real_price_2024_lakh`) | $n$ | MAE ($\log$) | RMSE ($\log$) | MAE (Lakh) | MdAPE | Spearman $\rho$ | Cov 80% / 90% |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_role_exp_median` | 402 | 1.1082 | — | 260.40 | 72.9% | 0.3169 | 82.1% / 90.8% |
| `baseline_prior_price` | 402 | 1.0157 | — | 238.78 | **68.5%** | 0.4544 | 80.3% / 90.3% |
| `model_price_ridge` | 402 | 0.8280 | — | 210.59 | 74.8% | 0.6720 | **81.3% / 90.5%** |
| **`model_price_gbr`** *(selected)* | **402** | **0.7931** | — | **203.31** | 71.4% | **0.6922** | **80.6% / 88.6%** |

`model_price_gbr` outperforms linear Ridge across 5 of 6 auction cycles (`2019: 0.879 vs 0.890`, `2021: 0.868 vs 0.877`, `2022: 0.718 vs 0.772`, `2023: 0.943 vs 0.999`, **`2026: 0.606 vs 0.640`**, Spearman `0.67–0.78`), while delivering calibrated split-conformal intervals (`80.6%` / `88.6%`). Crucially, market price models never consume any B3 intrinsic value field.

![Predicted vs Actual Auction Prices](figures/b3_predicted_vs_actual_prices.png)

---

## 8. Selection Bias & Censored Observations (`SOLD` vs `UNSOLD` vs `RETAINED`)

1. **`SOLD` is a selected sample**: Running market price regression only on `SOLD` estimates $E[\log P \mid \text{SOLD}, X]$ rather than unconditional willingness-to-pay across un-bought candidates.
2. **Testing `2021` `SOLD` vs `UNSOLD` (`n = 99` linked)**: On the only season with observed `UNSOLD` records, 5-fold cross-validated logistic regression achieves **ROC-AUC = `0.5555`** (Brier `0.2736`), confirming that who clears a base price vs goes unsold depends heavily on unmeasured franchise purse room, team-role vacancies, and auction lot order rather than pre-auction player skill alone.
3. **`RETAINED` separation**: Retaining a player via mega-auction slabs (`RETAINED_EXPLICIT`, `990`-row `RETAINED_INFERRED`) reflects bilateral non-competitive contract slots, never marginal auction clearing price, and is strictly excluded from `SOLD` training (`0` rows mixed).

---

## 9. Historical Backtest & Hidden Talent Discovery (`backtest.py`)

Evaluating strictly pre-auction Top-K selection across all 6 linked `SOLD` auctions (`2019–2023, 2026`):

| $K$ / Yr | Strategy | Picks ($6 \times K$) | Precision (`>0 RAR`) | Precision (Top 25%) | Mean Realized RAR | Mean Paid (`2024` L) | **Realized RAR / Cr Paid** |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | `baseline_highest_pred_price` | 30 | **63.3%** | **60.0%** | **30.26** | 808.1 | 3.74 |
| 5 | `baseline_lowest_pred_price` | 30 | 16.7% | 13.3% | 2.26 | 86.7 | 2.61 |
| 5 | `baseline_intrinsic_only` | 30 | 50.0% | 43.3% | 17.08 | 688.8 | 2.48 |
| 5 | **`b3_value_surplus_ex_ante`** | 30 | 43.3% | 43.3% | 15.96 | 390.6 | **4.09** |
| 5 | **`b3_realized_price_surplus`** *(live room)* | 30 | 36.7% | 33.3% | 10.90 | 141.9 | **7.68** |
| 10 | `baseline_highest_pred_price` | 60 | **56.7%** | **53.3%** | **25.21** | 665.7 | 3.79 |
| 10 | `baseline_lowest_pred_price` | 60 | 15.0% | 13.3% | 2.76 | 78.9 | 3.49 |
| 10 | `baseline_intrinsic_only` | 60 | 50.0% | 46.7% | 17.75 | 561.6 | 3.16 |
| 10 | **`b3_value_surplus_ex_ante`** | 60 | 38.3% | 36.7% | 16.82 | 335.8 | **5.01** |
| 10 | **`b3_realized_price_surplus`** *(live room)* | 60 | 38.3% | 31.7% | 12.31 | 125.8 | **9.78** |
| 20 | `baseline_highest_pred_price` | 120 | **48.3%** | **45.0%** | **22.18** | 543.1 | 4.08 |
| 20 | `baseline_intrinsic_only` | 120 | 43.3% | 40.8% | 19.72 | 481.4 | **4.10** |
| 20 | `b3_value_surplus_ex_ante` | 120 | 35.0% | 28.3% | 10.22 | 292.6 | 3.49 |
| 20 | **`b3_realized_price_surplus`** *(live room)* | 120 | 28.3% | 20.8% | 6.67 | 103.8 | **6.42** |

![Valuation vs Market Price](figures/b3_valuation_vs_market_price.png)
![Hidden Talent Rankings](figures/b3_hidden_talent_rankings.png)
![Backtest Performance Over Time](figures/b3_backtest_over_time.png)

### Key Backtest Takeaways
1. **Top-10 capital efficiency win (`+32%` vs stars)**: Strictly pre-auction (`b3_value_surplus_ex_ante` = intrinsic value minus *predicted* price, zero auction-room hindsight), picking Top-10 positive-surplus targets cuts average real outlay by half (`335.8` vs `665.7` Lakh) while delivering **`5.01` RAR per Crore**, beating buying expensive stars (`3.79`), raw intrinsic ranking (`3.16`), and bargain-bin minimums (`3.49`, where hit rate is only `15%`).
2. **Real-time auction bidding edge (`2.6x` efficiency)**: Comparing ex-ante intrinsic value to actual live auction clearing price (`b3_realized_price_surplus`) delivers **`9.78` RAR per Crore** at Top-10 (`mean paid = 125.8` Lakh), demonstrating that true market inefficiency arises when quality starters slide below predicted value in dynamic bidding.
3. **Why `K=20` dilutes ex-ante edge**: In mini-auctions (`n = 43–55` linked buys/year), `Top-20` reaches ~40% of the entire bought pool, regressing toward mean efficiency (`3.49` vs `4.08`). Also notice **stars deliver higher hit rates (`56.7%` positive RAR)**—value hunting improves *runs per Rupee*, not absolute bust-avoidance.

---

## 10. Hidden Talent & Overpay Case Studies (Observed Realized Outcomes)

| Auction Year | Player | Ex-Ante Intrinsic (`2024` L) | Predicted Price (`2024` L) | Paid Price (`2024` L) | Realized Surplus | $\Pr(\text{Int} > \text{Paid})$ | Realized RAR | Category |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `2021` | Mustafizur Rahman | 660.7 | 525.8 | 117.5 | +543.2 | 0.772 | **+44.7** | Value Steal |
| `2022` | Mustafizur Rahman | 654.8 | 449.7 | 220.3 | +434.5 | 0.694 | **+64.1** | Value Steal |
| `2022` | DA Miller | 536.4 | 291.2 | 330.5 | +205.9 | 0.612 | **+99.8** | Value Steal |
| `2022` | AK Markram | 333.2 | 227.7 | 286.4 | +46.8 | 0.546 | **+65.5** | Value Steal |
| `2023` | M Markande | 95.8 | 95.2 | 52.2 | +43.5 | 0.542 | **+51.5** | Value Steal |
| `2026` | **DA Miller** | 589.8 | 419.9 | 185.3 | +404.5 | 0.719 | **+28.5** | `2026` Value |
| `2026` | **AJ Hosein** | 441.1 | 159.2 | 185.3 | +255.8 | 0.668 | **+52.6** | `2026` Value |
| `2026` | **L Ngidi** | 258.2 | 215.4 | 185.3 | +72.9 | 0.550 | **+93.5** | `2026` Value |
| `2021` | KA Jamieson | -131.8 | 151.6 | 1,762.7 | -1,894.5 | — | **-23.6** | Classic Overpay |
| `2021` | JA Richardson | 0.2 | 121.9 | 1,645.2 | -1,644.9 | — | **-26.9** | Classic Overpay |
| `2023` | SM Curran | 125.5 | 401.0 | 1,932.6 | -1,807.0 | — | **-12.4** | Classic Overpay |
| `2023` | BA Stokes | 317.6 | 490.7 | 1,697.5 | -1,379.9 | — | **-20.5** | Classic Overpay |
| `2026` | LS Livingstone | 393.5 | 730.1 | 1,204.6 | -811.1 | — | **-18.9** | `2026` Overpay |

---

## 11. Sensitivity & Uncertainty Analysis (`valuation_validation`)

Evaluated across all `17,487` candidate player-seasons (`2019–2026`):

| Sensitivity Assumption vs Baseline (`fringe_weighted_mean`, `RPW ~83`, `w_wkt=0.5`) | Spearman $\rho$ | Seasonal Top-20 Jaccard | Mean Abs Shift (`2024` L) |
|---|---:|---:|---:|
| `rpw_65_runs_per_win` | **1.0000** | **1.0000** | 24.20 |
| `rpw_95_runs_per_win` | **1.0000** | **1.0000** | 10.79 |
| `ipl_market_spend_index` (auction cap vs CPI) | **0.9993** | **1.0000** | 10.15 |
| `bowl_wicket_weight_0.0` (no wicket bonus) | **0.9977** | **0.9394** | 3.22 |
| `bowl_wicket_weight_1.0` (full wicket bonus) | **0.9983** | **0.9162** | 3.22 |
| `repl_role_p25` (25th-pct role baseline) | 0.7933 | 0.8391 | 65.23 |
| `repl_zero_context_avg` (`0.0` league avg) | 0.6219 | 0.5610 | 135.03 |

Rankings are **invariant** to `runs_per_win`, macro spend deflation (`CPI` vs `IPL spend`), and bowling wicket weight (`w=0` vs `w=1`, $\rho \ge 0.997$, Top-20 Jaccard $\ge 0.92$). Only shifting from marginal replacement (`fringe_weighted_mean` / `role_p25`) to **zero league-average (`0.0`)** materially reorders rankings ($\rho = 0.622$)—confirming why *how replacement level is defined* is the single substantive modeling choice in RAR valuation!

![Sensitivity Analysis](figures/b3_sensitivity_analysis.png)

---

## 12. Limitations

1. **Missing auction years & unsold censoring**: Zero `2024` data, zero `2025` sold prices, and `UNSOLD` records available solely in `2021` limit full-market censoring models (`sold_vs_unsold_2021` CV AUC = `0.556`).
2. **Macro shadow price assumption**: Converting `WAR` to INR Lakhs requires a macro `Lakh/WAR` multiplier (`~1,200` Lakh/WAR); individual rupee valuations shift linearly with that ratio, which is why **price-free `WAR` and `ContributionIndex` are always preserved**.
3. **Opportunity uncertainty outside auction rosters**: Ex-ante `prob_appear` reflects unconditional historical participation prior to knowing franchise retention/overseas-availability lists, widening prediction intervals for un-capped prospects (`PP Shaw`, `RA Tripathi` scored positive ex-ante intrinsic value in `2026` before playing `0` matches).
4. **No fielding runs**: Unavailable in source Cricsheet records (`0.0`).
5. **Franchise-agnostic by design**: B3 assigns identical intrinsic value regardless of buying team—ignoring marginal positional need, remaining purse, and the 4-overseas-XI slot constraint.

---

## 13. Recommended Next Milestone: **Engine C — Franchise Squad Optimisation & Auction Strategy**

Engine B3 deliberately stays **franchise-agnostic** (`measure ability -> forecast contribution -> estimate intrinsic value -> detect market inefficiency`). **Engine C** should layer **franchise-specific marginal value** onto `player_intrinsic_valuations` and `auction_price_predictions`:
- Construct **current squad state** (retained core, positional gaps, overseas slot ceiling `max 4` in XI / `max 8` in 25-man squad, remaining auction purse).
- Replace static league replacement level with **franchise marginal replacement** (starting a new opener on a team with two elite openers adds minimal marginal runs relative to solving a death-bowling deficit).
- Solve stochastic **knapsack / dynamic bidding policies** under purse constraints and auction-order uncertainty.
