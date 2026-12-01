# SCOUT//11 Research Report: Cross-League Translation & Player Overlap (Engine B1)

**Central Research Question**: *Can performance in domestic Indian T20 cricket (Syed Mushtaq Ali Trophy, SMAT) and Men's T20 Internationals (T20I) predict future IPL performance—particularly for players with limited or no prior IPL experience?*

---

## 1. Dataset Coverage

| Competition | Code | Matches | Regulation + Super Over Deliveries | Date Range | Canonical Players |
|---|---|---:|---:|---|---:|
| Indian Premier League | `ipl` | 1,243 | 295,732 | 2008-04-18 to 2026-05-31 | 809 |
| Syed Mushtaq Ali Trophy | `sma` | 799 | 183,100 | 2016-01-02 to 2026-11-24 | 1,754 |
| Men's T20 Internationals | `t20s_male` | 3,657 | 822,646 | 2005-02-17 to 2026-11-24 | 4,838 |
| **Total Unique Universe** | — | **5,699** | **1,301,478** | — | **6,583** |

*Notes on data constraints*:
- Cricsheet `sma` coverage begins in January 2016 and is uneven across early seasons compared with IPL.
- `players` (`people.csv`) and match JSONs contain no date of birth, batting hand, or bowling arm/style metadata; `age_at_cutoff` is explicitly recorded as `unavailable_in_source`, while `career_tenure_years` tracks time since first recorded T20 appearance.

---

## 2. Canonical Player Overlap Statistics

All matching uses canonical Cricsheet `player_id` values (`info.registry.people` + `people.csv`), never raw player name strings.

![Canonical Player Overlap Matrix](figures/competition_overlap_matrix.png)

| Overlap Cohort | Players |
|---|---:|
| Total canonical players | 6,583 |
| IPL players | 809 |
| SMAT players | 1,754 |
| Men's T20I players | 4,838 |
| Both IPL & SMAT | 347 |
| Both IPL & T20I | 457 |
| Both SMAT & T20I | 129 |
| All three competitions | 115 |
| SMAT debut strictly before IPL debut | 137 |
| T20I debut strictly before IPL debut | 299 |
| Sufficient batting in both IPL & SMAT ($\ge 40$ balls each) | 165 |
| Sufficient bowling in both IPL & SMAT ($\ge 48$ balls each) | 157 |
| Sufficient batting in SMAT *before* IPL debut ($\ge 40$ balls each) | 44 |
| Sufficient bowling in SMAT *before* IPL debut ($\ge 48$ balls each) | 50 |
| Sufficient batting in both IPL & T20I ($\ge 40$ balls each) | 228 |
| Sufficient bowling in both IPL & T20I ($\ge 48$ balls each) | 249 |
| Sufficient batting in T20I *before* IPL debut ($\ge 40$ balls each) | 116 |
| Sufficient bowling in T20I *before* IPL debut ($\ge 48$ balls each) | 141 |

---

## 3. SMAT → IPL Transition Analysis

Using Engine A Empirical Bayes (EB) shrunk skill estimates rather than noisy raw rates materially strengthens cross-league signal:
- Batting `bat_sr_diff` correlation improves from Pearson $r = 0.408$ (raw) to **$r = 0.517$** ($\rho = 0.409$, $n = 165$).
- Bowling `bowl_econ_saved_per_over` correlation improves from $r = 0.171$ (raw) to **$r = 0.263$** ($\rho = 0.277$, $n = 157$).

![SMAT vs IPL Scatterplots](figures/smat_vs_ipl_scatter.png)

| Discipline | Metric (EB Shrunk) | $n$ | Mean Shift (IPL − SMAT) | Pearson $r$ | Spearman $\rho$ | OLS Slope | WLS Slope (95% CI) |
|---|---|---:|---:|---:|---:|---:|---|
| Batting | `bat_sr_diff` (runs/100b) | 165 | -11.60 | 0.517 | 0.409 | 0.461 | 0.327 (0.222, 0.432) |
| Batting | `bat_boundary_rate` | 165 | +0.0002 | 0.551 | 0.498 | 0.556 | 0.553 (0.430, 0.676) |
| Batting | `bat_dot_rate` | 165 | +0.0184 | 0.441 | 0.333 | 0.367 | 0.368 (0.252, 0.484) |
| Batting | `bat_death_sr_diff` | 120 | -13.33 | 0.519 | 0.459 | 0.467 | 0.387 (0.261, 0.513) |
| Batting | `bat_pp_sr_diff` | 82 | -10.68 | 0.456 | 0.470 | 0.318 | 0.251 (0.104, 0.399) |
| Bowling | `bowl_econ_saved_per_over` | 157 | -0.420 | 0.263 | 0.277 | 0.261 | 0.315 (0.155, 0.476) |
| Bowling | `bowl_dot_rate` | 157 | -0.0406 | 0.491 | 0.512 | 0.493 | 0.523 (0.374, 0.672) |
| Bowling | `bowl_wicket_rate` | 157 | -0.0047 | 0.313 | 0.363 | 0.186 | 0.232 (0.143, 0.322) |
| Bowling | `bowl_pp_econ_saved` | 114 | -0.383 | 0.342 | 0.307 | 0.384 | 0.513 (0.320, 0.706) |

**Key structural takeaways**:
1. **SMAT strike rates cannot be taken at face value**: moving from SMAT to IPL incurs a **`-11.6` runs/100b** scoring drop on average and a compression slope of **`0.33–0.46`**.
2. **Boundary rate and dot-ball rate travel best**: `bat_boundary_rate` has near-zero mean shift (`+0.0002`) and the highest correlation ($r = 0.551$); `bowl_dot_rate` ($r = 0.491$, $\rho = 0.512$) translates far more reliably than raw wickets or overall SMAT economy.
3. **Pre-IPL debut subset**: Restricting strictly to players with $\ge 40$ SMAT balls *before* IPL debut ($n = 44$), SMAT `bat_sr_diff` ($r = 0.474, \rho = 0.444$) and `bat_boundary_rate` ($r = 0.579, \rho = 0.559$) still hold strongly, whereas pre-debut SMAT bowling `bowl_econ_saved` ($n = 50$) is weak ($r = 0.174, \rho = 0.209$).

---

## 4. International T20 (T20I) → IPL Transition Analysis

| Discipline | Metric (EB Shrunk) | $n$ | Mean Shift (IPL − T20I) | Pearson $r$ | Spearman $\rho$ | WLS Slope (95% CI) |
|---|---|---:|---:|---:|---:|---|
| Batting | `bat_sr_diff` | 228 | -7.31 | 0.562 | 0.499 | 0.389 (0.308, 0.470) |
| Batting | `bat_boundary_rate` | 228 | +0.0108 | 0.674 | 0.662 | 0.657 (0.574, 0.741) |
| Batting | `bat_dot_rate` | 228 | -0.0019 | 0.626 | 0.605 | 0.609 (0.525, 0.692) |
| Bowling | `bowl_econ_saved_per_over` | 249 | -0.020 | 0.483 | 0.414 | 0.577 (0.490, 0.663) |
| Bowling | `bowl_dot_rate` | 249 | -0.0251 | 0.594 | 0.611 | 0.577 (0.494, 0.660) |
| Bowling | `bowl_wicket_rate` | 249 | -0.0074 | 0.344 | 0.373 | 0.404 (0.278, 0.529) |

T20I performance transfers more closely to IPL than SMAT (smaller scoring-rate gap `-7.31` vs `-11.60`, almost zero economy gap `-0.020` runs/over, and stronger correlations across boundary rate $r = 0.674$, dot rate $r = 0.626$, and bowling economy saved $r = 0.483$). Filtering to ICC Full Member T20Is ($n = 225$ batters, $246$ bowlers) nudges correlations slightly higher (`bat_boundary_rate` $r = 0.679$, `bowl_econ_saved` $r = 0.484$).

---

## 5. Performance Translation by Role

Cross-league conversion is **not uniform across roles**:

![Role-Specific Translation Slopes](figures/role_translation_effects.png)

- **SMAT → IPL Batting (`bat_sr_diff`)**: `middle_order` ($n = 13, r = 0.793$, WLS slope `0.403`) and `opener` ($n = 22, r = 0.482$, WLS slope `0.240`; `bat_boundary_rate` WLS slope `0.769`) show clear signal, whereas domestic **`finisher`s ($n = 59$)** show virtually **zero correlation** in `bat_sr_diff` ($r = 0.084$, slope `0.034`) and weaker boundary translation ($r = 0.303$) — likely reflecting weaker domestic death bowling and role shifts upon entering IPL squads.
- **SMAT → IPL Bowling**: `powerplay_specialist` ($n = 40$) translates cleanly in `bowl_wicket_rate` ($r = 0.412, \rho = 0.465$) and `bowl_econ_saved` (WLS slope `0.459`), whereas SMAT `middle_overs_specialist` wicket rates ($n = 65$) do not ($r = 0.018$).
- **T20I → IPL Bowling**: `middle_overs_specialist` ($n = 78$) shows strong translation in both `bowl_econ_saved` ($r = 0.614$) and `bowl_wicket_rate` ($r = 0.474$).

---

## 6. Selection Bias Investigation

Players who never entered the IPL have **unobserved** IPL performance—never zero. Comparing SMAT players who transitioned to IPL against those who never played IPL exposes substantial non-random selection:

![Selection Bias Comparison](figures/selection_bias_comparison.png)

| Pool | Group | $n$ | Median SMAT Balls | Mean SMAT EB Skill | Prior/Ever T20I % |
|---|---|---:|---:|---:|---:|
| Batting ($\ge 40$ SMAT balls) | `SMAT_non_IPL` (IPL unobserved) | 585 | 104.0 | `-4.75` SR diff | 1.4% |
| Batting ($\ge 40$ SMAT balls) | `SMAT_and_IPL` | 226 | 225.5 | `+2.77` SR diff | 33.2% |
| Bowling ($\ge 48$ SMAT balls) | `SMAT_non_IPL` (IPL unobserved) | 530 | 120.5 | `-0.050` econ saved | 1.1% |
| Bowling ($\ge 48$ SMAT balls) | `SMAT_and_IPL` | 211 | 289.0 | `+0.125` econ saved | 38.4% |

- **Logistic Selection Models**:
  - **Batting** ($n = 811$, base selection `27.9%`, pseudo-$R^2 = 0.252$, **ROC-AUC = `0.793`**): Selection is strongly driven by `has_t20i_flag` (OR `27.1`, $p < 10^{-6}$), `log_balls` (OR `1.63`, $p = 0.0048$), `seasons_played` (OR `1.26`, $p = 0.0017$), and negatively by `is_top_or_open` (OR `0.61`, $p = 0.0499$, reflecting top-order crowding).
  - **Bowling** ($n = 741$, base selection `28.5%`, pseudo-$R^2 = 0.291$, **ROC-AUC = `0.817`**): Even controlling for `has_t20i_flag` (OR `40.3`) and `seasons_played` (OR `1.42`, $p < 10^{-4}$), SMAT `econ_saved` (OR `1.93`, $p = 0.0059$) and `wicket_rate` ($p = 0.0103$) significantly predict IPL selection.
- **IPW Sensitivity Analysis**: Applying stabilized Inverse Probability Weights on the overlapping SMAT→IPL pool produces a negligible shift in batting slope (`0.4605` OLS → `0.4524` IPW, shift `-0.0081`), while shifting the bowling economy slope upward (`0.2613` OLS → `0.3209` IPW, shift `+0.0595`). Unmeasured confounders (bowling pace, age, auction demand, scouting reports) remain outside observed ball-by-ball data.

---

## 7. Model Comparisons & 8. Chronological Evaluation (2019–2026)

Expanding-window backtests trained strictly on seasons `< t` (using pre-season snapshots with `cutoff_date = day_before(season_t_start)`) and evaluated out-of-sample on IPL seasons `2019–2026` (`min_target_balls`: 40 bat / 48 bowl):

![Chronological Backtest Performance](figures/chronological_backtest_performance.png)

### All Qualified Player-Seasons
| Target | Model | $n$ | MAE | RMSE | Spearman $\rho$ | Pearson $r$ | 90% Cov |
|---|---|---:|---:|---:|---:|---:|---:|
| `bat_sr_diff` | `baseline_ipl_only` | 680 | 15.73 | 20.84 | 0.227 | 0.260 | 88.5% |
| `bat_sr_diff` | `baseline_naive_other_league` | 680 | 17.72 | 23.51 | 0.229 | 0.255 | 89.4% |
| `bat_sr_diff` | **`model_cross_league_ridge`** | 680 | **15.62** | **20.43** | **0.270** | **0.283** | 89.1% |
| `bat_sr_diff` | `model_cross_league_role_cal` | 680 | 15.92 | 20.82 | 0.227 | 0.243 | 88.1% |
| `bat_boundary_rate` | `baseline_ipl_only` | 680 | 0.0419 | 0.0542 | 0.372 | 0.404 | 87.2% |
| `bat_boundary_rate` | **`model_cross_league_ridge`** | 680 | **0.0409** | **0.0522** | **0.395** | **0.427** | 87.6% |
| `bowl_econ_saved` | **`baseline_ipl_only`** | 658 | **0.880** | **1.149** | **0.316** | **0.340** | 90.0% |
| `bowl_econ_saved` | `model_cross_league_ridge` | 658 | 0.890 | 1.151 | 0.276 | 0.310 | 89.8% |
| `bowl_wicket_rate` | `baseline_ipl_only` | 658 | 0.0154 | 0.0198 | 0.114 | 0.122 | 87.2% |
| `bowl_wicket_rate` | `model_cross_league_ridge` | 658 | 0.0155 | 0.0200 | 0.122 | 0.110 | 87.8% |

### Scouting Focus: True IPL Rookies (`zero_ipl_with_other_t20`, 0 Prior IPL Balls + $\ge 40$/$48$ SMAT/T20I Balls)
| Target | Model | $n$ | MAE | RMSE | Spearman $\rho$ | Pearson $r$ | 90% Cov |
|---|---|---:|---:|---:|---:|---:|---:|
| `bat_sr_diff` | `baseline_ipl_only` | 47 | 14.71 | 19.31 | -0.208 | -0.199 | 89.4% |
| `bat_sr_diff` | `baseline_naive_other_league` | 47 | 17.39 | 23.10 | 0.415 | **0.457** | 93.6% |
| `bat_sr_diff` | **`model_cross_league_no_ipl`** | 47 | **13.73** | **17.55** | **0.422** | 0.400 | 93.6% |
| `bat_boundary_rate` | `baseline_ipl_only` | 47 | 0.0464 | 0.0601 | 0.153 | 0.248 | 89.4% |
| `bat_boundary_rate` | **`model_cross_league_no_ipl`** | 47 | **0.0405** | **0.0521** | **0.467** | **0.557** | 91.5% |
| `bowl_econ_saved` | `baseline_ipl_only` | 63 | **0.946** | **1.208** | 0.072 | 0.034 | 82.5% |
| `bowl_econ_saved` | `baseline_naive_other_league` | 63 | 1.120 | 1.415 | **0.303** | **0.293** | 92.1% |
| `bowl_econ_saved` | `model_cross_league_ridge` | 63 | 0.987 | 1.231 | -0.058 | 0.007 | 84.1% |
| `bowl_wicket_rate` | `baseline_ipl_only` | 63 | **0.0169** | **0.0217** | -0.162 | -0.099 | 84.1% |

**What this proves (and disproves) out of sample**:
1. **Yes for rookie batting**: On true IPL debutants with SMAT/T20I data, calibrated cross-league models beat the IPL-only baseline cleanly (`bat_sr_diff` MAE `13.73` vs `14.71`, $\rho = +0.422$ vs `-0.208`; `bat_boundary_rate` MAE `0.0405` vs `0.0464`, $\rho = +0.467$ vs `+0.153`). In 2023–2025 overall, `model_cross_league_ridge` also outperformed `baseline_ipl_only` in every season.
2. **Naive uncalibrated domestic rates fail**: Passing raw SMAT/T20I rates directly (`baseline_naive_other_league`) destroys MAE (`17.39` on rookie batting, `1.120` on rookie bowling) because domestic rates sit well above IPL levels.
3. **Not yet for rookie bowling economy & wicket rate**: Pooled Ridge regression with `has_sma`/`has_t20i` missingness indicators overfit on early training sets for bowling economy (`0.987` vs `0.946`), even though raw/shrunk non-IPL economy retains positive rank ordering ($\rho = 0.303$). Single-season rookie bowling wicket rate over 48–200 balls is largely noise ($\rho \approx 0$).
4. **Role-slope interactions overfit in small windows**: `model_cross_league_role_cal` performed slightly worse out of sample than pooled `model_cross_league_ridge` due to limited per-role rookie counts.

---

## 9. Limitations
1. **No age/DOB or pace/spin metadata**: Domestic breakouts cannot yet separate pace bowlers from wrist/finger spinners or condition on player age.
2. **SMAT history starts in 2016**: Limits pre-IPL SMAT sample size (`n = 44` batters, `50` bowlers with `>= 40/48` pre-debut balls) and concentrates SMAT-only evaluation in 2019–2026.
3. **Small-sample single-season targets**: Evaluating on 40–100 balls in IPL season $t$ injects irreducible outcome variance, limiting theoretical $R^2$.
4. **Unobserved franchise selection & role shifts**: Teams assign debutants different batting positions and bowling overs than they held in SMAT.

---

## 10. Recommendations for Engine B2 (Performance Projection)
1. **Use discipline-asymmetric cross-league features**: Feed calibrated SMAT/T20I batting features (`bat_sr_diff`, `bat_boundary_rate`, `bat_dot_rate`) directly into Engine B2 batting projections, while using heavily shrunk, simple 1D calibrated cross-league economy/dot-rate priors (without high-dimensional role-interaction overfitting) for rookie bowlers.
2. **Model Opportunity Separately**: Predict expected `balls_faced` and `overs_bowled` / selection probability separately from per-ball rate skill.
3. **Expand Overseas Franchise Coverage**: Once Engine B2's opportunity framework is ready, ingest `bbl`, `sat`, `cpl`, and `psl` to broaden overseas rookie calibration beyond T20Is.
