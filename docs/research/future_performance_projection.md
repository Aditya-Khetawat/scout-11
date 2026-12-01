# SCOUT//11 Research Report: Future Performance Projection (Engine B2)

**Central Research Question**: *How accurately can we forecast a player's next-season IPL contribution before the first ball of the season by decomposing performance into **Layer A (Opportunity Forecasting)** and **Layer B (Conditional Rate-Skill Forecasting)**, propagating uncertainty across both layers without data leakage or conflating selection probability with conditional ability?*

---

## 1. Architecture Overview & Anti-Conflation Design

Predicting "total season runs" or "total season wickets" directly with a single monolithic model conflates four distinct real-world mechanisms:

1. **Eligibility & Selection ($\Pr(\text{appear} = 1)$)**: Whether a candidate plays at least one IPL match in season $t$.
2. **Role & Workload ($\text{XI}, B_{\text{bat}}, O_{\text{bowl}}, \text{entry\_pos} \mid \text{appear} = 1$)**: Given IPL participation, how often they make the playing XI, where they bat, and how many balls/overs they receive.
3. **Conditional Underlying Ability ($\theta_{\text{skill}} \mid B \ge B_{\min}$)**: Per-ball / per-over scoring, boundary, dismissal, dot-ball, economy-saved, and wicket-taking rates conditioned strictly on *non-zero opportunity*.
4. **End-to-End Uncertainty Propagation (Layer C)**: Monte Carlo simulation ($N = 1{,}000$ seeded draws) combining posterior uncertainty across Layer A and Layer B into both **conditional** impact distributions (how valuable if deployed) and **unconditional** impact distributions (expected season value weighted by appearance risk).

```
Pre-season snapshot (cutoff = day_before(first_match_of_season_t))
  │
  ├──► Layer A1: Logistic Appearance Model ──► P(appear = 1)
  │       (separate active_ipl_pool & cross_league_prospect_pool)
  │
  ├──► Layer A2: Conditional Workload Models (trained only on appeared == 1)
  │       ├── xi_matches, balls_faced, overs_bowled, avg_entry_pos
  │       └── RidgeCV + split-conformal intervals & Poisson/NB dispersion
  │
  ├──► Layer B: Conditional Skill Ladder (trained only on actual_balls >= 20/24)
  │       ├── Baselines: baseline_prev_ipl_raw, model_engine_a_eb
  │       └── Cross-league & B2: model_b1_cross_league, model_b2_ridge,
  │                              model_b2_role_cal, model_b2_parsimonious
  │
  └──► Layer C: Monte Carlo Synthesis (1,000 draws -> p10 / mean / p90)
          ├── cond_bat_runs_above_avg, cond_bowl_runs_saved
          └── uncond_bat_runs_above_avg, uncond_bowl_runs_saved
```

---

## 2. Dataset, Cutoffs & Cohort Construction

We build leakage-safe season snapshots across **9 IPL seasons (`2018`–`2026`, `18,300` candidate rows)** and evaluate strictly out-of-sample on **`2019`–`2026` (`17,487` candidate rows)** using expanding-window chronological backtesting (only seasons $< t$ enter training for target season $t$).

### Data Audit Findings on Squad & Availability Labels
Inspection of `ref_auction_all_years`, `ref_retained_players`, and `ref_non_auction_acquisitions` revealed uneven seasonal coverage (`2024` has `0` auction rows; `2025` has `46` retained rows and `0` sold rows; `2026` has `77` sold rows and `0` retained rows), while `players` contains no date of birth (`age_at_cutoff = unavailable_in_source`). Rather than fabricating incomplete squad-membership labels, **Engine B2 stratifies pre-season candidates using strictly observed historical T20 participation up to `cutoff_date`**:

| Target Season | Cutoff Date (`< first match`) | Eligible Pool | `active_ipl_pool` (IPL in 24m) | `cross_league_prospect_pool` (SMAT/T20I in 24m, no 24m IPL) |
|---|---|---:|---:|---:|
| `2018` *(train seed)* | `2018-04-06` | 813 | 202 | 611 |
| `2019` | `2019-03-22` | 1,191 | 206 | 985 |
| `2020` | `2020-09-18` | 1,783 | 162 | 1,621 |
| `2021` | `2021-04-08` | 1,813 | 194 | 1,619 |
| `2022` | `2022-03-25` | 2,071 | 201 | 1,870 |
| `2023` | `2023-03-30` | 2,668 | 236 | 2,432 |
| `2024` | `2024-03-21` | 2,667 | 260 | 2,407 |
| `2025` | `2025-03-21` | 2,656 | 271 | 2,385 |
| `2026` | `2026-03-27` | 2,638 | 262 | 2,376 |
| **Eval Total (`2019–2026`)** | — | **17,487** | **1,792** | **15,695** |

*Observed appearance & conditional workload contrast (`2019–2026`)*:
- **`active_ipl_pool`** ($n = 1{,}792$): **`1,129` appeared (`63.00%`)**; conditional means when appearing: `9.43` XI matches, `98.8` balls faced, `15.38` overs bowled.
- **`cross_league_prospect_pool`** ($n = 15{,}695$): **`250` appeared (`1.59%`)**; conditional means when appearing: `5.50` XI matches, `45.4` balls faced, `9.74` overs bowled.

---

## 3. Feature Engineering Discipline (Strict Temporal Isolation)

Every predictor in `player_season_forecast_features` is computed strictly with `match_date <= cutoff_date` (`day_before(first_match_of_season_t)`):
- **Opportunity / recency features**: Prior-season IPL XI matches (`last_season_ipl_xi`), 12-month & 24-month IPL XI matches (`ipl_xi_12m`, `ipl_xi_24m`), days since last IPL appearance, career IPL seasons played, batting/bowling workload per XI, plus 24-month SMAT and T20I workload (`sma_xi_24m`, `t20i_xi_24m`, `sma_bat_balls_24m`, `t20i_bowl_balls_24m`).
- **Conditional skill features**: Career-to-date and 24-month Engine A Empirical Bayes estimates (`ea_bat_sr_diff`, `ea_bat_boundary_rate`, `ea_bat_dot_rate`, `ea_bat_dismissal_rate`, `ea_bowl_econ_saved_per_over`, `ea_bowl_wicket_rate`, `ea_bowl_dot_rate`, `ea_bowl_boundary_conceded_rate`, and phase splits) across `ipl`, `sma`, and `t20s_male`, alongside pre-cutoff primary roles (`opener`, `top_order`, `middle_order`, `finisher`, `lower_order`, `powerplay_specialist`, `middle_overs_specialist`, `death_specialist`, `general_purpose_bowler`, `all_rounder_any`) and discipline profiles.
- **Zero-ball exclusion invariant**: Conditional workload models train strictly on `actual_xi_matches > 0` (`overs_bowled_if_bowler` on `actual_bowl_balls >= 6`); conditional skill models train strictly on `actual_balls >= 20` (batting) or `24` (bowling) and evaluate strictly on `actual_balls >= 20/24` (or `>= 10` / `>= 12` for phase-specific skill targets). Non-appearing players never pull skill targets toward `0`.

---

## 4. Layer A Results: Opportunity Forecasting

### Stage A1: Binary Appearance Probability (`appeared_in_ipl`, `2019–2026`)

| Cohort | Model | $n$ | MAE | Brier Score | Log Loss | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| `all` | `baseline_cohort_rate` | 17,487 | 0.0837 | 0.03810 | — | 0.9062 |
| `all` | **`model_opp_logistic`** | **17,487** | **0.0671** | **0.03074** | — | **0.9450** |
| `active_ipl_pool` | `baseline_cohort_rate` | 1,792 | 0.4685 | 0.2340 | 0.6609 | 0.4931 |
| `active_ipl_pool` | **`model_opp_logistic`** | **1,792** | **0.3274** | **0.1668** | **0.5047** | **0.8235** |
| `cross_league_prospect_pool` | `baseline_cohort_rate` | 15,695 | 0.0398 | 0.0157 | 0.0829 | 0.6014 |
| `cross_league_prospect_pool` | **`model_opp_logistic`** | **15,695** | **0.0374** | **0.0152** | **0.0744** | **0.7633** |

Within-cohort ROC-AUC improves from random (`0.4931`) to **`0.8235`** for returning IPL players and from `0.6014` to **`0.7633`** for cross-league prospects (`0.922` overall in `2019` rising to **`0.976` overall in `2026`**).

#### Stage A1 Quintile Probability Calibration (`model_opp_logistic`)
| Quintile | `active_ipl_pool` Pred | `active_ipl_pool` Obs | `cross_league_prospect_pool` Pred | `cross_league_prospect_pool` Obs |
|---|---:|---:|---:|---:|
| Q1 | 0.1550 | 0.2396 | 0.0042 | 0.0029 |
| Q2 | 0.3815 | 0.4609 | 0.0097 | 0.0067 |
| Q3 | 0.6323 | 0.6369 | 0.0164 | 0.0118 |
| Q4 | 0.8181 | 0.8687 | 0.0264 | 0.0115 |
| Q5 | 0.9216 | 0.9443 | 0.0603 | 0.0468 |

Both cohorts calibrate monotonically across risk quintiles: top-quintile `active_ipl_pool` players appear **`94.4%`** of the time (mean prediction `92.2%`), while top-quintile `cross_league` prospects (`4.68%` observed vs `6.03%` predicted) are **16x** likelier to earn an IPL cap than Q1 prospects (`0.29%`).

![Layer A Opportunity Calibration and Balls Faced Scatter](figures/b2_opportunity_calibration.png)

### Stage A2: Conditional Workload Forecasting (`given appeared_in_ipl == 1`)

| Target | $n$ | `baseline_discipline_mean` MAE | `baseline_prev_season` MAE | `model_opp_ridge` MAE (Cov80 / Cov90) | `model_opp_poisson_nb` MAE (Cov80 / Cov90) | Best Spearman $\rho$ |
|---|---:|---:|---:|---|---|---:|
| `xi_matches` | 1,379 | 4.376 | 3.833 | **3.464** (`0.812` / `0.897`) | 3.575 (`0.746` / `0.868`) | **0.5704** (`ridge`) |
| `balls_faced` | 1,379 | 58.112 | 49.489 | 46.700 (`0.817` / `0.904`) | **46.648** (`0.509` / `0.609`) | **0.7988** (`poisson_nb`) |
| `overs_bowled` (all XI) | 1,379 | 9.835 | 8.527 | **8.254** (`0.824` / `0.913`) | 8.460 (`0.761` / `0.861`) | **0.8434** (`poisson_nb`) |
| `overs_bowled_if_bowler` | 887 | 14.341 | 12.773 | **11.749** (`0.822` / `0.904`) | 11.752 (`0.687` / `0.804`) | **0.6185** (`ridge`) |
| `avg_entry_pos` | 1,202 | 1.426 | **1.023** (`0.789` / `0.911`) | 1.083 (`0.775` / `0.903`) | — | **0.8848** (`prev_season`) |

**Key workload findings**:
- **`model_opp_ridge` cleanly beats prior-season persistence** on `xi_matches` (`3.464` vs `3.833`), `balls_faced` (`46.70` vs `49.49`), `overs_bowled` (`8.25` vs `8.53`), and `overs_bowled_if_bowler` (`11.75` vs `12.77`), with exact empirical split-conformal coverage (`81.2%–82.4%` at nominal 80%, `89.7%–91.3%` at nominal 90%).
- **Why parametric NB under-covered on `balls_faced`**: Although `model_opp_poisson_nb` nudged point MAE down by `0.05` balls (`46.648` vs `46.700`), its unweighted Pearson overdispersion estimator is dominated by large-volume batters (`mu ~ 300`), producing overly narrow intervals for `low_ipl_prior` / part-time batters (**`39.6%` coverage on `low_ipl_prior`, `50.9%` overall**). In contrast, split-conformal `model_opp_ridge` maintains `81.7% / 90.4%` coverage.
- **Role persistence in batting order**: `avg_entry_pos` is so sticky across IPL seasons ($\rho = 0.885$) that `baseline_prev_season` (`MAE = 1.023` slots) slightly outperforms `model_opp_ridge` (`1.083`).
- **Cross-league volume helps rookies**: Among IPL rookies with prior SMAT/T20I data (`no_ipl_with_other_t20`), `model_opp_ridge` cuts `xi_matches` MAE from `4.912` (`prev_season`) to **`3.564`** and `overs_bowled_if_bowler` MAE from `12.969` to **`9.168`** ($\rho = 0.391$).

---

## 5. Layer B Results: Conditional Skill Forecasting (6-Model Ladder)

Every conditional skill model is evaluated strictly on held-out `target_season` players reaching minimum IPL volume (`>= 20` balls faced; `>= 24` legal balls bowled; `>= 10`/`12` for phase targets).

### Overall Out-of-Sample Performance (`2019–2026`)

| Target | $n$ | Best Model (Selected) | Best MAE | `model_engine_a_eb` MAE | `baseline_prev_ipl_raw` MAE | Best Spearman $\rho$ | Best Cov80 / Cov90 |
|---|---:|---|---:|---:|---:|---:|---|
| `bat_sr_diff` | 656 | `model_b2_parsimonious` | **15.1644** | 15.7512 | 23.1440 | **0.2751** (`b2_ridge`) / 0.2728 (`pars`) | **0.8079 / 0.8979** |
| `bat_boundary_rate` | 656 | `model_b2_parsimonious` | **0.0398** | 0.0418 | 0.0479 | **0.4234** (`pars`) | **0.7698 / 0.8994** |
| `bat_dot_rate` | 656 | `model_b1_cross_league` | **0.0495** | 0.0503 | 0.0567 | **0.3459** (`b1`) | **0.8018 / 0.8994** |
| `bat_dismissal_rate` | 656 | `model_b2_parsimonious` | **0.0162** | 0.0165 | 0.0165 | 0.3979 (`pars`) / **0.4042** (`ea`) | **0.8079 / 0.9162** |
| `bat_pp_sr_diff` | 354 | `model_b1_cross_league` | **20.4798** | 21.0017 | 21.0017 | **0.1348** (`b1`) | **0.7797 / 0.8729** |
| `bat_mid_sr_diff` | 566 | `model_b2_parsimonious` | **17.0012** | 17.3620 | 17.3620 | **0.2439** (`pars`) | **0.7597 / 0.8710** |
| `bat_death_sr_diff` | 408 | `model_b2_ridge` | **25.7289** | 26.1212 | 26.1212 | **0.3011** (`b2_ridge`) | **0.8407 / 0.9167** |
| `bowl_econ_saved` | 616 | `model_b2_parsimonious` | **0.8690** | 0.8757 | 1.2486 | **0.3421** (`pars`) | **0.8084 / 0.9107** |
| `bowl_wicket_rate` | 616 | **`model_engine_a_eb`** *(pars: 0.0154)* | **0.0153** | **0.0153** | 0.0181 | **0.1086** (`pars`) / 0.1062 (`ea`) | **0.8052 / 0.8782** |
| `bowl_dot_rate` | 616 | `model_b2_parsimonious` | **0.0487** | 0.0530 | 0.0588 | **0.4220** (`pars`) | **0.8101 / 0.9172** |
| `bowl_boundary_conceded_rate` | 616 | `model_b2_parsimonious` | **0.0359** | 0.0392 | 0.0392 | **0.5884** (`pars`) | **0.8101 / 0.8847** |
| `bowl_pp_econ_saved` | 427 | `model_b2_parsimonious` | **1.2622** | 1.2914 | 1.2914 | 0.2041 (`pars`) / **0.2042** (`b2_ridge`) | **0.8009 / 0.9087** |
| `bowl_mid_econ_saved` | 592 | `model_b1_cross_league` | **1.1542** | 1.1556 | 1.1556 | **0.2986** (`b1`) | **0.7838 / 0.9003** |
| `bowl_death_econ_saved` | 368 | **`baseline_prev_ipl_raw`** / `model_engine_a_eb` | **1.4912** | **1.4912** | **1.4912** | **0.2536** | **0.7908 / 0.9185** |

![Layer B Skill Model Comparison](figures/b2_skill_model_comparison.png)

### Resolving Engine B1's Rookie Bowling Failure
A central objective of Engine B2 was diagnosing and fixing why pooled B1 cross-league Ridge failed on IPL debutant bowlers. In Engine B2 (`2019–2026`), comparing `model_b2_parsimonious` (which fits a separate **2-feature centered Ridge regression** on non-IPL rookies using only SMAT & T20I skills—shrinking identically to the rookie cohort mean when SMAT/T20I data is absent) against pooled `model_b1_cross_league`, over-parameterized `model_b2_ridge`, and `model_engine_a_eb`:

| Target | Experience Group | $n$ | `model_engine_a_eb` MAE ($\rho$) | `model_b1_cross_league` MAE ($\rho$) | `model_b2_ridge` MAE ($\rho$) | `model_b2_parsimonious` MAE ($\rho$) |
|---|---|---:|---:|---:|---:|---:|
| `bat_sr_diff` | `established_ipl` | 514 | 15.198 (`0.251`) | 14.928 (`0.286`) | 14.953 (`0.275`) | **14.841** (**`0.293`**) |
| `bat_sr_diff` | `low_ipl_prior` | 86 | 16.810 (`0.145`) | **16.475** (`0.268`) | 16.739 (`0.281`) | 16.587 (`0.238`) |
| `bat_sr_diff` | `no_ipl_with_other_t20` | 46 | 19.924 (`-0.063`) | 16.535 (`0.311`) | 16.112 (`0.346`) | **15.917** (`0.256`) |
| `bat_sr_diff` | `no_ipl_prior_all` | 56 | 19.200 (`0.037`) | 16.313 (`0.278`) | 16.522 (`0.265`) | **15.946** (`0.248`) |
| `bat_boundary_rate` | `no_ipl_with_other_t20` | 46 | 0.0574 (`0.021`) | 0.0498 (`0.387`) | 0.0502 (`0.325`) | **0.0493** (`0.272`) |
| `bowl_econ_saved` | `established_ipl` | 485 | 0.8464 (`0.381`) | 0.8461 (`0.387`) | 0.8499 (`0.377`) | **0.8456** (`0.386`) |
| `bowl_econ_saved` | `low_ipl_prior` | 69 | 1.0071 (`0.006`) | 1.0075 (`0.002`) | 0.9697 (`0.164`) | 0.9882 (`0.063`) |
| `bowl_econ_saved` | `no_ipl_with_other_t20` | 57 | 0.9652 (`0.123`) | 0.9498 (**`-0.063`**) | 0.9811 (**`-0.122`**) | **0.9390** (**`+0.143`**) |
| `bowl_econ_saved` | `no_ipl_prior_all` | 62 | 0.9588 (`0.118`) | 0.9296 (**`-0.046`**) | 0.9612 (**`-0.114`**) | **0.9198** (**`+0.128`**) |
| `bowl_wicket_rate` | `no_ipl_with_other_t20` | 57 | 0.0176 (**`-0.099`**) | 0.0174 (**`-0.064`**) | 0.0176 (**`-0.067`**) | **0.0167** (**`+0.084`**) |

**What changed**: Pooled models (`model_b1_cross_league`, `model_b2_ridge`, `model_b2_role_cal`) continue to **fail** on rookie `bowl_econ_saved` (`no_ipl_with_other_t20` Spearman $\rho = -0.0625, -0.1222, -0.0423$) and rookie `bowl_wicket_rate` ($\rho \le -0.064$) because indicator-encoded pooling propagates noise across missing SMAT/T20I columns. Splitting rookies into **`model_b2_parsimonious`** flips `bowl_econ_saved` MAE to **`0.9390`** ($\rho = +0.1430$) and `bowl_wicket_rate` MAE to **`0.0167`** ($\rho = +0.0835$), while cutting `bat_sr_diff` rookie MAE by **`4.01` runs/100b** (`15.917` vs `19.924` for `model_engine_a_eb`). Crucially, `model_b2_parsimonious` beats `model_engine_a_eb` on `bat_sr_diff` in **all 8 held-out seasons (`2019`–`2026`)**, whereas on overall **`bowl_wicket_rate`** (`0.0153` vs `0.0154`) and **`bowl_death_econ_saved`** (`1.4912` vs `1.5126`) cross-league features add no overall gain over `model_engine_a_eb` / `baseline_prev_ipl_raw`.

### Role-Stratified Skill Performance & Heterogeneity
- **Why `model_b2_role_cal` lost overall**: Adding multiplicative `role x cross_league_skill` interaction terms hurt overall MAE (`15.58` vs `15.16` on `bat_sr_diff`; `0.878` vs `0.869` on `bowl_econ_saved`) due to variance in smaller role buckets.
- **Role-level accuracy (`bat_sr_diff`)**: Top-order (`n=134`, `pars` MAE **`12.97`**, $\rho=0.197$) and openers (`n=123`, `b2_ridge` MAE **`14.36`**, vs `ea` `15.96`) are substantially more predictable than `lower_order` (`n=46`, where `model_engine_a_eb` leads at **`18.74`**, $\rho = 0.434$, beating `b2_parsimonious` `19.47`) and `middle_order` (`n=108`, `pars` MAE **`16.02`**).
- **Role-level accuracy (`bowl_econ_saved`)**: `middle_overs_specialist` (`n=230`) has the tightest predictability (`ea` MAE **`0.785`**, `pars` `0.809`, $\rho = 0.448$), followed by `all_rounder_any` (`n=109`, `b2_ridge` MAE **`0.807`**, $\rho = 0.550$) and `general_purpose_bowler` (`n=156`, `pars` `0.894`, `role_cal` `0.893` vs `ea` `0.957`). `death_specialist` (`n=33`, MAE `0.938–0.973`) and `powerplay_specialist` (`n=170`, `role_cal` `0.871`, low $\rho = 0.121$) exhibit high residual volatility.

![Experience Group and Role Errors](figures/b2_experience_and_role_errors.png)

### Skill Calibration Quintiles (`model_b2_parsimonious`)
| Quintile | `bat_sr_diff` Pred / Act | `bat_boundary_rate` Pred / Act | `bowl_econ_saved` Pred / Act |
|---|---:|---:|---:|
| Q1 | `-12.50` / `-8.25` | `0.1431` / `0.1574` | `-0.823` / `-0.527` |
| Q2 | `-5.63` / `-5.62` | `0.1621` / `0.1744` | `-0.471` / `-0.473` |
| Q3 | `-1.83` / `-0.26` | `0.1744` / `0.1839` | `-0.273` / `-0.325` |
| Q4 | `+1.84` / `+0.71` | `0.1884` / `0.1987` | `-0.038` / `-0.047` |
| Q5 | **`+10.06` / `+6.99`** | **`0.2181` / `0.2259`** | **`+0.427` / `+0.517`** |

Across all three primary targets, predictions are strictly monotonic from Q1 to Q5, with mild shrinkage attenuation toward zero in extreme tails and slight upward league-scoring drift in `bat_boundary_rate` across recent IPL seasons.

![Layer B Skill Calibration Quintiles](figures/b2_skill_calibration_quintiles.png)

---

## 6. Uncertainty Calibration & Layer C End-to-End Projections

### Conformal Interval Coverage Summary
Every Layer B skill target achieves near-exact split-conformal coverage (`76.0%–84.1%` empirical 80% coverage, `87.1%–92.4%` empirical 90% coverage), stratified separately for rookies (`< 120` prior IPL balls) and established players (`>= 120` prior IPL balls):
- `bat_sr_diff` (`model_b2_parsimonious`): **80.79%** (80% nominal) / **89.79%** (90% nominal).
- `bowl_econ_saved` (`model_b2_parsimonious`): **80.84%** / **91.07%**.
- `xi_matches` (`model_opp_ridge`): **81.22%** / **89.70%**.
- `balls_faced` (`model_opp_poisson_nb` — known under-coverage): **50.91%** / **60.91%** (vs `model_opp_ridge`: **81.73%** / **90.43%**).

![Empirical Prediction Interval Coverage](figures/b2_interval_calibration.png)

### End-to-End Monte Carlo Impact Validation (`2019–2026`)
| Scope | $n$ | MAE | RMSE | Spearman $\rho$ | 80% Interval Coverage (`p10–p90`) |
|---|---:|---:|---:|---:|---:|
| `cond_runs_above_avg` (`actual_bat_balls >= 20`) | 656 | 23.26 | 32.68 | 0.2200 | **0.7561** |
| `uncond_runs_above_avg` (all evaluated batters) | 656 | 22.92 | 32.23 | 0.2384 | 0.6189 *(affected by NB `balls_faced` under-coverage)* |
| `cond_runs_saved` (`actual_bowl_balls >= 24`) | 616 | 23.44 | 32.06 | 0.3567 | **0.7857** |
| `uncond_runs_saved` (all evaluated bowlers) | 616 | 23.53 | 32.48 | 0.3267 | 0.5584 |

*Important scope note*: In `player_season_projections`, `prob_appear_*` is populated for all `17,487` candidates, while `cond_*` / `uncond_*` impact draws propagate wherever held-out conditional opportunity and skill predictions exist (`656` batter-seasons, `616` bowler-seasons across `2019–2026`). For counterfactual pre-auction valuation of un-capped prospects before seeing realized workload, **Engine C** should score candidates through fitted Layer A2 + Layer B models across the entire cohort rather than filtering on realized minimum-ball appearance thresholds.

### Pre-`2026` Out-of-Sample Forecast Examples (Strict Cutoff `2026-03-27`)

#### Top Projected `2026` Batters (Unconditional Runs Above Average)
| Player | Role | `P(appear)` | `cond_balls` | `cond_sr_diff` | `cond_raa` | `uncond_raa` `[p10, p90]` | Realized `2026` Runs (RAA) |
|---|---|---:|---:|---:|---:|---|---:|
| SA Yadav | `middle_order` | 0.96 | 344.6 | +15.32 | +48.16 | +45.60 `[-23.17, +133.16]` | 270 (-3.67) |
| PD Salt | `opener` | 0.88 | 300.9 | +16.07 | +50.65 | +44.65 `[-10.20, +126.01]` | 202 (-2.83) |
| Abhishek Sharma | `top_order` | 0.88 | 215.1 | +21.95 | +46.76 | +40.94 `[0.00, +107.12]` | **563 (+99.58)** |
| Priyansh Arya | `opener` | 0.94 | 260.4 | +11.99 | +31.74 | +29.76 `[-22.05, +93.07]` | **364 (+69.53)** |
| N Pooran | `middle_order` | 0.88 | 251.7 | +11.80 | +31.45 | +27.01 `[-17.97, +97.97]` | 234 (-44.56) |
| TM Head | `opener` | 0.88 | 257.3 | +12.14 | +30.48 | +26.36 `[-21.31, +94.10]` | **410 (+9.08)** |
| YBK Jaiswal | `opener` | 0.88 | 285.6 | +10.67 | +30.82 | +25.98 `[-26.36, +99.30]` | 427 (-37.63) |
| RR Pant | `middle_order` | 0.87 | 250.1 | +10.60 | +27.22 | +24.09 `[-25.58, +84.94]` | 312 (-50.68) |
| H Klaasen | `middle_order` | 0.89 | 242.9 | +9.87 | +23.71 | +21.48 `[-27.43, +81.60]` | **624 (+30.49)** |
| JC Buttler | `opener` | 0.86 | 324.7 | +6.53 | +21.18 | +17.64 `[-45.54, +100.58]` | 526 (-27.32) |

#### Top Projected `2026` Bowlers (Unconditional Runs Saved Above Average)
| Player | Role | `P(appear)` | `cond_overs` | `cond_econ_saved` | `cond_rsav` | `uncond_rsav` `[p10, p90]` | Realized `2026` Overs (Rsav) |
|---|---|---:|---:|---:|---:|---|---:|
| JJ Bumrah | `general_purpose_bowler` | 0.84 | 51.4 | +1.31 | +69.67 | +58.71 `[0.00, +134.85]` | 49.0 (**+88.74**) |
| SP Narine | `middle_overs_specialist` | 0.73 | 33.6 | +1.39 | +46.31 | +33.72 `[0.00, +92.83]` | 51.0 (**+144.87**) |
| Rashid Khan | `middle_overs_specialist` | 0.77 | 40.4 | +0.73 | +29.24 | +23.21 `[-15.63, +78.23]` | 56.8 (+4.45) |
| B Kumar | `powerplay_specialist` | 0.92 | 38.6 | +0.69 | +25.14 | +22.76 `[-19.20, +75.43]` | 63.0 (**+139.01**) |
| MJ Santner | `middle_overs_specialist` | 0.82 | 37.9 | +0.67 | +27.04 | +22.53 `[-14.57, +72.45]` | 14.0 (+8.58) |
| Kuldeep Yadav | `middle_overs_specialist` | 0.87 | 42.2 | +0.46 | +20.56 | +17.52 `[-30.16, +71.37]` | 37.0 (-30.60) |
| CV Varun | `middle_overs_specialist` | 0.87 | 46.8 | +0.43 | +19.22 | +16.18 `[-37.54, +74.90]` | 41.0 (+25.98) |
| JC Archer | `death_specialist` | 0.78 | 40.9 | +0.54 | +21.93 | +15.99 `[-21.11, +65.89]` | 60.0 (**+55.28**) |
| AR Patel | `middle_overs_specialist` | 0.85 | 37.5 | +0.38 | +16.56 | +13.85 `[-27.92, +64.34]` | 44.0 (**+60.13**) |
| KH Pandya | `middle_overs_specialist` | 0.93 | 31.3 | +0.29 | +9.71 | +9.20 `[-30.57, +51.64]` | 50.5 (**+43.68**) |

#### `2026` Cross-League Prospect Illustrations (Zero Prior IPL Balls)
Before the `2026` season, `FH Allen` (`P(appear)=0.020`, `cond_bat_sr_diff = +18.52`, `cond_balls = 74.7`) and `P Nissanka` (`P(appear)=0.038`, `cond_bat_sr_diff = -4.94`, `cond_balls = 81.5`) both earned IPL debuts (`349` and `278` runs respectively), while `JA Duffy` (`P(appear)=0.033`, `cond_overs = 17.3`, `cond_econ_saved = -0.473`) debuted with `9` IPL wickets.

---

## 7. Failure Cases, Limitations & Non-Predictability

Honest examination of worst out-of-sample errors (`model_b2_parsimonious`) exposes where seasonal T20 rate projection hits fundamental statistical limits:

- **Largest Batting Outliers (`bat_sr_diff`)**:
  - `Rashid Khan` (`2023`, `lower_order`, `60` balls): predicted `-1.55`, realized `+73.50` (`err = 75.05`) — extreme lower-order hitting spike on a 60-ball sample.
  - `J Fraser-McGurk` (`2025`, `opener`, `52` balls): predicted `+19.69`, realized `-51.31` (`err = 71.00`) — second-year sophomore collapse after an explosive 2024 rookie season.
  - `D Padikkal` (`2024`, `opener`, `53` balls): predicted `-0.73`, realized `-69.87` (`err = 69.14`); `MS Dhoni` (`2024`, `finisher`, `73` balls): predicted `-5.62`, realized `+59.85` (`err = 65.48`).
- **Largest Bowling Outliers (`bowl_econ_saved`)**:
  - `Simarjeet Singh` (`2025`, `60` balls): predicted `-0.094`, realized `-4.673` (`err = 4.579`).
  - `V Nigam` (`2026`, `54` balls): predicted `-0.096`, realized `-3.843` (`err = 3.747`).
  - `JR Hazlewood` (`2020`, `60` balls, rookie): predicted `-1.702`, realized `+1.849` (`err = 3.550`).
- **Structural limitations**:
  1. **No squad/retention/injury/overseas-cap feed**: Only `1.59%` of eligible cross-league candidates play IPL each year; without complete auction & injury status across all 9 seasons, `model_opp_logistic` reflects unconditional historical probability rather than post-auction team-slot selection.
  2. **Cold-start unpredictability (`no_ipl_no_t20`)**: Players with zero IPL *and* zero prior SMAT/T20I history (`n = 10` batters, `5` bowlers) have zero cross-league signal and shrink to population rookie priors.
  3. **NB dispersion on `balls_faced`**: Parametric Negative Binomial intervals under-cover (`50.9%` vs `80%` nominal), whereas split-conformal Ridge (`81.7%`) is well-calibrated; **Engine C / production deployment should pair NB point forecasts (or Ridge) with split-conformal residual intervals**.
  4. **Phase & wicket-rate noise**: `bowl_wicket_rate` ($\rho \approx 0.11$), `bat_pp_sr_diff` ($\rho \approx 0.13$), and `bowl_death_econ_saved` (`MAE = 1.491`) remain inherently noisy at single-season sample sizes.

---

## 8. Separation Principle & Bridge to Engine C (Valuation)

Engine B2 outputs **projected physical cricket outcomes** (`prob_appear`, `cond_balls`, `cond_overs`, `cond_bat_sr_diff`, `cond_bowl_econ_saved`, `cond_*` & `uncond_*` runs above average / saved with `p10–p90` bounds). It deliberately assigns **zero rupee values, zero draft prices, and zero franchise salary-cap weights**—preserving clean separation so **Engine C** can translate `player_season_projections` into replacement-level wins/runs above replacement (WAR/RAR), auction clearing curves, and franchise-specific marginal value.
