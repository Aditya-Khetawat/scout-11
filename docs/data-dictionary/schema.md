# SCOUT//11 Canonical Data Dictionary (Phase 1)

## Core Tables (`data/processed/*.parquet` + `scout11.duckdb` views)

### `players`
- **Grain**: One row per canonical Cricsheet person (`player_id`).
- **Source**: `https://cricsheet.org/register/people.csv` (ODC-By).
- **Key columns**: `player_id` (8-char Cricsheet ID), `register_name`, `unique_name`, and external register IDs (`key_cricinfo`, `key_bcci`, `key_cricketarchive`, `key_cricbuzz`, `key_opta`, etc.) where available.

### `player_aliases`
- **Grain**: Unique `(player_id, alias_name, competition)`.
- **Purpose**: Preserves exact raw match-level name strings alongside canonical `player_id` from `info.registry.people` for auditability.

### `matches`
- **Grain**: One row per match (`match_id` = `<competition>_<cricsheet_file_stem>`).
- **Key columns**: `competition`, `season` (normalized year when `YYYY/YY`), `raw_season`, `match_date` (`YYYY-MM-DD`), `venue`, `city`, `team1`, `team2`, `canonical_team1`, `canonical_team2`, `winner`, `canonical_winner`, `outcome_type`, `outcome_margin`, `has_super_over`.

### `deliveries` (and `deliveries_regulation` view excluding `is_super_over`)
- **Grain**: One row per delivery (`match_id`, `innings`, `over_idx`, `ball_in_over`).
- **Cricket accounting rules**:
  - `is_legal_ball`: `wides == 0 AND noballs == 0`
  - `is_batter_ball`: `wides == 0` (no-balls count as balls faced by the batter; wides do not)
  - `is_bowler_ball`: `is_legal_ball`
  - `bowler_runs_conceded`: `runs_batter + wides + noballs` (byes, leg-byes, and penalty runs are excluded from bowler conceded runs)
  - `is_bowler_wicket`: excludes `run out`, `retired hurt`, `retired out`, `obstructing the field`, `handled the ball`, `hit the ball twice`, `timed out`
  - `phase`: `powerplay` (`over_idx` 0–5), `middle` (`over_idx` 6–14), `death` (`over_idx` 15–19), `super_over` (`is_super_over = true`)
- **Identity fallback**: Any player absent from `info.registry.people` receives `unreg_<sha1_8>` rather than being joined by raw name, making missing IDs explicitly auditable.

### `player_match_appearances`
- **Grain**: One row per `(match_id, player_id)` listed in `info.players`.
- **Flags**: `in_playing_xi`, `batted`, `bowled`, `fielded_dismissal`.

## Reference Auction Views (`ref_*`)
Loaded from `data/raw/outside_edge/` when available:
- `ref_auction_all_years`
- `ref_retained_players`
- `ref_non_auction_acquisitions`
- `ref_india_cpi`
- `ref_ipl_cricsheet_registry`

## Engine A Output Tables (`data/processed/*.parquet` + `scout11.duckdb` views)

### `player_roles`
- **Grain**: `(player_id, competition, cutoff_date)`
- **Key columns**: `discipline_profile`, `xi_matches`, `seasons_played`, `innings_batted`, `balls_faced`, `avg_entry_pos`, `std_entry_pos`, `pct_open`, `pct_matches_batted`, `balls_batted_per_xi`, `primary_batting_role`, `secondary_batting_role`, `batting_role_confidence`, `batting_position_stability`, `prob_opener`..`prob_lower_order`, `innings_bowled`, `legal_balls_bowled`, `pct_matches_bowled`, `balls_bowled_per_xi`, `pct_new_ball`, `primary_bowling_role`, `secondary_bowling_role`, `is_new_ball_bowler`, `bowling_role_confidence`, `pp_bowl_share`, `mid_bowl_share`, `death_bowl_share`, `bowling_style` (`unavailable_in_source`), `model_version`.

### `player_skill_estimates`
- **Grain**: `(player_id, competition, cutoff_date, window_label, metric_name)`
- **Key columns**: `discipline_scope`, `role_group`, `raw_estimate`, `posterior_mean`, `ci_lower_90`, `ci_upper_90`, `posterior_sd`, `prior_mean`, `prior_strength`, `shrinkage_weight`, `shrinkage_amount`, `sample_size`, `effective_sample_size`, `prior_scope`, `prior_n_players`, `model_version`.

### `player_ratings`
- **Grain**: `(player_id, competition, cutoff_date, window_label, rating_name)`
- **Key columns**: `discipline_scope`, `discipline_profile`, `primary_role`, `metric_name`, `status` (`ok` / `insufficient_sample`), `rating_0_100` (NULL if `insufficient_sample`), `rating_ci_lower_90`, `rating_ci_upper_90`, `role_percentile`, `raw_estimate`, `adjusted_estimate`, `sample_size`, `effective_sample_size`, `shrinkage_weight`, `reliability_tier`, `cumulative_contribution` (kept separate from per-opportunity rate), `raw_volume`, `ref_mean`, `ref_sd`, `model_version`.

### `player_rating_uncertainty`
- **Grain**: `(player_id, competition, cutoff_date, window_label, rating_name)`
- **Key columns**: `status`, `raw_estimate`, `adjusted_estimate`, `ci_lower_90`, `ci_upper_90`, `ci_width_90`, `rating_0_100`, `rating_ci_lower_90`, `rating_ci_upper_90`, `sample_size`, `effective_sample_size`, `prior_strength`, `shrinkage_weight`, `shrinkage_amount`, `reliability_tier` (`high`, `moderate`, `low`, `insufficient_sample`), `data_coverage_note`, `model_version`.

### `player_rating_history`
- **Grain**: `(player_id, competition, snapshot_season, cutoff_date, snapshot_type, rating_name)`
- **Snapshot types**: `career_to_date`, `season_only`, `last_12m`, `last_24m`, `recency_weighted` (with explicit `half_life_days`). Every snapshot strictly enforces `match_date <= cutoff_date`.

## Engine B1 Output Tables (`data/processed/*.parquet` + `scout11.duckdb` views)

### `player_competition_overlap`
- **Grain**: One row per canonical `player_id` (`6,583` players across `ipl`, `sma`, `t20s_male`).
- **Key columns**: `has_ipl`, `has_sma`, `has_t20i`, `competitions_played`, per-competition `first_date`, `last_date`, `matches_xi`, `seasons`, `balls_batted`, `runs_scored`, `balls_bowled`, `wickets`, `t20i_full_member_flag`, `sma_before_ipl`, `t20i_before_ipl`, `pre_ipl_sma_bat_balls`, `pre_ipl_sma_bowl_balls`, `pre_ipl_t20i_bat_balls`, `pre_ipl_t20i_bowl_balls`, `sufficient_*` flags, `model_version`.

### `player_competition_snapshots`
- **Grain**: `(player_id, competition, target_season, cutoff_date)` where `cutoff_date` is strictly 1 day before the first match of IPL `target_season`.
- **Key columns**: Raw/phase counts & rates, Engine A shrunk estimates (`ea_*`), uncertainty (`ea_*_sd`, `ea_*_w`), roles, `age_at_cutoff` (`unavailable_in_source`), `comp_tenure_years`, `career_tenure_years`, `model_version`.

### `cross_league_translation`
- **Grain**: `(source_competition, target_competition, discipline, metric_name, stratum_type, stratum_value)`.
- **Key columns**: `n_players`, `source_mean`, `target_mean`, `mean_diff_ipl_minus_src`, `median_diff_ipl_minus_src`, `pearson_r`, `spearman_rho`, `ols_intercept`, `ols_slope`, `wls_slope`, `wls_slope_ci_low`, `wls_slope_ci_high`, `ipw_intercept`, `ipw_slope`, `model_version`.

### `cross_league_predictions`
- **Grain**: `(player_id, target_season, target_metric, model_name)`.
- **Key columns**: `cutoff_date`, `pre_cutoff_role`, `ipl_experience_group`, `source_sample_bin`, `ipl_prior_balls`, `sma_balls`, `t20i_balls`, `target_balls`, `actual`, `predicted`, `pred_ci_lower_80`, `pred_ci_upper_80`, `pred_ci_lower_90`, `pred_ci_upper_90`, `model_version`.

### `cross_league_validation`
- **Grain**: `(target_metric, model_name, slice_type, slice_value)`.
- **Key columns**: `n_predictions`, `mae`, `rmse`, `pearson_r`, `spearman_rho`, `coverage_80`, `coverage_90`, `model_version`.

## Engine B2 Output Tables (`data/processed/*.parquet` + `scout11.duckdb` views)

### `player_season_forecast_features`
- **Grain**: `(player_id, target_season)` across IPL seasons `2018`–`2026` (`18,300` candidate rows). Strictly computed at `cutoff_date` (`day_before(first_match_of_season_t)`) with zero future target leakage.
- **Key columns**: `cutoff_date`, `eligibility_cohort` (`active_ipl_pool` / `cross_league_prospect_pool`), `bat_experience_group`, `bowl_experience_group`, `pre_cutoff_discipline`, `pre_cutoff_bat_role`, `pre_cutoff_bowl_role`, `last_season_ipl_xi`, `ipl_xi_12m`, `ipl_xi_24m`, `days_since_last_ipl`, `sma_xi_24m`, `t20i_xi_24m`, `ipl_balls_faced`, `ipl_legal_balls_bowled`, `sma_*`, `t20i_*`, Engine A EB estimates (`ipl_ea_*`, `sma_ea_*`, `t20i_ea_*`) & posterior SDs (`181` columns total), `model_version`.

### `opportunity_predictions`
- **Grain**: `(player_id, target_season, target_name, model_name)` (`58,676` OOS rows across `2019`–`2026`).
- **Key columns**: `cutoff_date`, `eligibility_cohort`, `bat_experience_group`, `pre_cutoff_discipline`, `target_name` (`appeared_in_ipl`, `xi_matches`, `balls_faced`, `overs_bowled`, `overs_bowled_if_bowler`, `avg_entry_pos`), `conditioning_scope`, `model_name`, `actual`, `predicted`, `pred_ci_lower_80`, `pred_ci_upper_80`, `pred_ci_lower_90`, `pred_ci_upper_90`, `prior_ipl_xi`, `model_version`.

### `conditional_skill_predictions`
- **Grain**: `(player_id, target_season, target_name, model_name)` (`46,818` OOS rows across `2019`–`2026`, strictly trained and evaluated on non-zero minimum sample balls).
- **Key columns**: `cutoff_date`, `discipline`, `experience_group`, `pre_cutoff_role`, `pre_cutoff_discipline`, `prior_ipl_balls`, `prior_sma_balls`, `prior_t20i_balls`, `actual_target_balls`, `actual`, `predicted`, `pred_ci_lower_80`, `pred_ci_upper_80`, `pred_ci_lower_90`, `pred_ci_upper_90`, `model_version`.

### `player_season_projections`
- **Grain**: `(player_id, target_season)` (`17,487` candidate rows across `2019`–`2026`).
- **Key columns**: `prob_appear_{mean,p10,p90}`, `cond_xi_{mean,p10,p90}`, `cond_balls_{mean,p10,p90}`, `cond_overs_{mean,p10,p90}`, `cond_bat_sr_diff_{mean,p10,p90}`, `cond_bat_bnd_{mean,p10,p90}`, `cond_bowl_econ_saved_{mean,p10,p90}`, `cond_bowl_wkt_rate_{mean,p10,p90}`, Monte Carlo impact columns `cond_bat_runs_above_avg_*`, `uncond_bat_runs_above_avg_*`, `cond_bowl_runs_saved_*`, `uncond_bowl_runs_saved_*`, selected model names, `model_version`.

### `projection_validation`
- **Grain**: `(layer, target_name, conditioning_scope, slice_type, slice_value, model_name)` (`2,075` metric rows).
- **Key columns**: `n_predictions`, `mae`, `rmse`, `brier_score`, `log_loss`, `roc_auc`, `spearman_rho`, `pearson_r`, `coverage_80`, `coverage_90`, `model_version`.

## Official Recovered Auction Tables (`data/processed/auction_official_*.parquet` + `scout11.duckdb`)

Recovered directly from SHA-256 checksummed `iplt20.com` Next.js BFF API snapshots (`data/raw/iplt20/api/{2024,2025,2026}/`):

### `auction_official_records`
- **Grain**: `(auction_season, record_category, iplt20_player_id)` (`3,299` rows across `2021`–`2026`).
- **Key columns**: `player_id` (canonical Cricsheet ID via `link_auction_players`), `identity_link_tier`, `ambiguous_identity_flag`, `manual_review_reason`, `iplt20_player_id`, `cricviz_id`, `player_name`, `age_at_auction`, `auction_season`, `playing_season`, `auction_date` (with `2025` CMS typo `"2026-11-24"` corrected to `"2024-11-24"` via `date_provenance_note`), `auction_venue`, `record_category` (`SOLD`, `UNSOLD`, `RETAINED_EXPLICIT`, `TRADED`), `acquisition_type`, `canonical_team` (`NULL` on `UNSOLD`), `nationality`, `nationality_country`, `is_overseas`, `capped_status`, `rtm_used`, `auction_role`, `base_price_lakh`, `final_price_lakh` (`SOLD` only), `retention_price_lakh` (`RETAINED_EXPLICIT`/`TRADED` only), `source`, `source_url`, `source_type`, `retrieved_at_utc`, `source_sha256`, `confidence_tier` (`official_primary`), `model_version`.

### `auction_official_team_purses`
- **Grain**: `(auction_season, canonical_team)` (`58` franchise-seasons across `2021`–`2026`, covering `8` franchises in `2021` and `10` in `2022–2026`).
- **Key columns**: `playing_season`, `auction_date`, `auction_venue`, `team_name`, `iplt20_team_id`, `purse_total_lakh`, `purse_spent_lakh`, `purse_remaining_lakh`, `total_players`, `players_bought`, `capped_players`, `uncapped_players`, `overseas_players`, provenance columns, `model_version`.

## Engine B3 Output Tables (`data/processed/*.parquet` + `scout11.duckdb` views)

### `replacement_level_estimates`
- **Grain**: `(target_season, discipline, role_group, metric_name, replacement_method)` (`624` rows across `2019`–`2026`).
- **Key columns**: `replacement_method` (`fringe_weighted_mean`, `role_p25`, `context_zero_avg`), `replacement_value`, `n_pool_players`, `marginal_wicket_runs`, `model_version`.

### `player_contribution_valuations`
- **Grain**: `(player_id, target_season)` (`17,487` ex-ante scored candidates across `2019`–`2026`).
- **Key columns**: `prob_appear_{mean,p10,p90}`, `cond_xi_{mean,sd}`, `cond_balls_faced_{mean,sd}`, `cond_overs_bowled_{mean,sd}`, `skill_*_{mean,sd}`, `cond_*_rar_{mean,sd,p10,p50,p90}` (`bat_scoring`, `bat_survival`, `bat`, `bowl_econ`, `bowl_wkt`, `bowl`, `total`), `uncond_*_rar_*`, alternative sensitivity RARs (`uncond_total_rar_p25_bench`, `uncond_total_rar_zero_bench`, `uncond_total_rar_wkt0`, `uncond_total_rar_wkt1`), `fielding_rar` (`0.0`), `fielding_note` (`excluded_unavailable_in_source`), `contribution_reliability`, realized evaluation outcomes `actual_*_rar`, `model_version`.

### `player_intrinsic_valuations`
- **Grain**: `(player_id, target_season)` (`17,487` rows across `2019`–`2026`). Strictly independent of individual historical/predicted auction prices.
- **Key columns**: `runs_per_win`, `implied_2024_lakh_per_war`, `implied_2024_lakh_per_run`, `conversion_source`, `cond_war_{mean,sd,p10,p50,p90}`, `uncond_war_{mean,sd,p10,p50,p90}`, `intrinsic_contribution_index`, `intrinsic_value_2024_lakh_{mean,sd,p10,p50,p90}`, `actual_total_war`, `model_version`.

### `auction_price_training_data`
- **Grain**: Standardized auction/retention/unsold/non-auction acquisition record (`4,562` rows across `2008`–`2026`, integrating primary `official_iplt20_bff_api` `2024`–`2026` records—including `2026` retentions & trades—ahead of legacy `outside_edge`, plus enriching `2021–2023` `capped_status` & missing `base_price_lakh`).
- **Key columns**: `player_id`, `oe_player_id`, `iplt20_player_id`, `cricviz_id`, `player_name`, `auction_year`, `auction_season`, `playing_season`, `auction_date`, `canonical_team`, `record_category` (`SOLD`, `UNSOLD`, `RETAINED_EXPLICIT`, `RETAINED_INFERRED`, `TRADED`, `NON_AUCTION`), `nominal_price_lakh`, `is_valid_sold_price`, `cpi`, `inflation_factor_2024`, `is_cpi_extrapolated`, `real_price_2024_lakh`, `log_real_price`, `market_index_to_2023`, `prior_real_price_2024_lakh`, `identity_link_tier`, `ambiguous_identity_flag`, `manual_review_reason`, `source`, `source_url`, `source_type`, `retrieved_at_utc`, `confidence_tier`, `model_version`.

### `auction_price_predictions`
- **Grain**: `(player_id, target_season, model_name)` (`122,409` OOS market predictions across `7` models over `2019`–`2026`).
- **Key columns**: `auction_year`, `record_category`, `nationality`, `model_name` (`baseline_role_exp_median`, `baseline_prior_price`, `model_price_ridge`, `model_price_gbr`, `model_price_regime_ridge`, `model_price_regime_gbr`, `model_price_regime_baseprice_gbr`), `actual_real_price_2024_lakh`, `actual_log_real_price`, `predicted_log_real_price`, `predicted_price_2024_lakh`, `pred_price_ci_lower_80`, `pred_price_ci_upper_80`, `pred_price_ci_lower_90`, `pred_price_ci_upper_90`, `model_version`.

### `player_market_mispricing`
- **Grain**: `(player_id, target_season)` (`17,487` rows across `2019`–`2026`).
- **Key columns**: `price_model_selected`, `intrinsic_value_2024_lakh_mean`, `predicted_price_2024_lakh`, `actual_real_price_2024_lakh`, `predicted_value_surplus_lakh`, `surplus_{p10,p50,p90}`, `realized_price_surplus_lakh`, `value_to_pred_price_ratio`, `value_to_actual_price_ratio`, `prob_undervalued_vs_pred`, `prob_undervalued_vs_actual`, `comparison_reliability`, `model_version`.

### `valuation_validation`
- **Grain**: Unified validation & sensitivity ledger (`360` rows across `layer_ab_contribution`, `layer_c_market_price`, `layer_c_market_price_b31`, `layer_c_sale_selection`, `layer_d_hidden_talent`, `layer_b_sensitivity`).

## B3.1 Financial Regimes, Monetary Models & Engine C Data Contracts

### `auction_financial_regimes`
- **Grain**: One row per `auction_year` (`8` rows across `2019`–`2026`).
- **Key columns**: `playing_season`, `auction_date`, `venue`, `auction_type` (`mega`/`mini`), `cycle_id`, `n_franchises`, `official_purse_per_team_lakh`, `total_league_purse_lakh`, `applicable_salary_cap_per_team_lakh` (kept `NULL` pre-2024; `11000` in 2024; `14600` in 2025; `15100` in 2026), `match_fee_per_match_lakh`, `includes_incremental_perf_pay`, `includes_match_fees`, `max_retention_count`, `rtm_enabled`, `retention_slab_rule`, `max_overseas_squad`, `max_overseas_xi`, `max_squad_size`, `impact_player_active`, `opening_league_purse_available_lakh`, `realized_auction_spend_nominal_lakh`, `opening_league_open_slots`, `opening_league_open_overseas_slots`, `franchises_reconciled_count`, `source_url`, `source_type`, `retrieved_at_utc`, `confidence_classification`, `notes_and_assumptions`.

### `franchise_purse_accounting`
- **Grain**: `(auction_year, canonical_team)` (`74` franchise-seasons across `2019`–`2026`).
- **Key columns**: `official_auction_purse_lakh`, `applicable_salary_cap_lakh`, `retained_actual_remuneration_lakh`, `traded_actual_remuneration_lakh`, `retention_slab_deduction_adjustment_lakh`, `total_retention_purse_deduction_lakh`, `opening_auction_purse_lakh`, `auction_sold_expenditure_lakh`, `rtm_expenditure_lakh`, `total_official_purse_spent_lakh`, `remaining_purse_lakh`, `unreconciled_purse_delta_lakh`, `reconciliation_status`, `retention_slab_note`, `remaining_squad_slots_pre_auction`, `remaining_overseas_slots_pre_auction`, `remaining_squad_slots_post_auction`, `remaining_overseas_slots_post_auction`, provenance columns.

### `monetary_regime_valuations` & `monetary_model_comparison`
- **`monetary_regime_valuations`** (`17,487` rows): Unchanged cricketing value (`uncond_total_rar_mean`, `uncond_war_mean`, `intrinsic_contribution_index`) paired with five explicit monetary conversions (`val_2024_lakh_model_{a..e}` and `val_nominal_lakh_model_{a..e}`) + conversion rates (`lpw_2024_model_{a..e}`).
- **`monetary_model_comparison`** (`51` rows): Seasonal conversion schedule (`2019–2026`), overall stability/ranking/backtest comparison across Models A–E, and Model D regime sensitivity matrix.

### `franchise_wtp_diagnostic`
- **Grain**: `(auction_year, model_scope)` (`12` rows across `2022–2026` + overall pooled summary) comparing preliminary buying-franchise pre-auction WTP against league-only market price predictions.

## Engine C Output Tables (`data/processed/franchise_*.parquet` + `scout11.duckdb`)

### `franchise_registry`
- **Grain**: One row per canonical IPL franchise (`10` rows covering `CSK`, `DC`, `GT`, `KKR`, `LSG`, `MI`, `PBKS`, `RCB`, `RR`, `SRH` with active seasons & historical aliases).

### `franchise_season_snapshots`
- **Grain**: `(franchise_id, playing_season, snapshot_type)` (`222` snapshot headers across `2019–2026` covering `pre_auction`, `post_auction`, and `final_season` with completeness & Engine C eligibility flags).

### `franchise_squad_members`
- **Grain**: `(franchise_id, playing_season, snapshot_type, player_key)` (`4,435` reconstructed squad memberships with canonical `player_id`, `identity_confidence`, `acquisition_method`, `is_overseas`, nominal & 2024 CPI-adjusted contract price, `approx_age_at_season`, `age_provenance`, and `snapshot_date`).

### `franchise_player_transactions`
- **Grain**: Inter-snapshot / year-over-year roster state change event (`2,465` rows across `RETAINED`, `TRADED_IN`, `TRADED_OUT`, `RELEASED`, `AUCTION_BOUGHT`, `RTM_ACQUIRED`, `MID_SEASON_APPEARED_UNLISTED`).

### `franchise_data_completeness`
- **Grain**: `(franchise_id, playing_season)` (`74` rows across `2019–2026`). `2021–2026` (`58/58`) carry `complete_official_bff` with exact official post-auction parity; `2019–2020` (`16/16`) are flagged `partial_secondary_only` and excluded from pre-auction intelligence.

### `franchise_role_composition`
- **Grain**: `(franchise_id, playing_season, role_name)` (`696` rows across `58` eligible pre-auction squads × `12` functional roles). Stores nominal count, soft continuous headcount, `availability_weighted_units`, `expected_role_rar`, `top1_incumbent_rar`, `top2_incumbent_rar`, `redundancy_ratio`, `backup_dropoff_rar`, and `bowling_style_note`.

### `franchise_squad_strength`
- **Grain**: `(franchise_id, playing_season)` (`58` eligible pre-auction squads). Summarizes squad/overseas slots, opening auction purse, `projected_pre_auction_xi_rar` (respecting 4-overseas XI limit), `bench_depth_rar`, retained batting/bowling phase overs coverage (`expected_pp/mid/death_overs_coverage`), `pace_spin_split_status` (`unavailable_in_source`), and `top_3_shortages`.

### `franchise_squad_gaps`
- **Grain**: `(franchise_id, playing_season, role_name)` (`696` rows). Jointly scores structural count deficits and starter/backup RAR quality deficits into `composite_shortage_score` and `gap_severity` (`critical_shortage`, `moderate_gap`, `adequate_or_surplus`).

### `franchise_replacement_levels`
- **Grain**: `(franchise_id, playing_season, role_name)` (`696` rows). Computes `internal_incumbent_bar_rar`, `b3_league_role_repl_rar`, `franchise_effective_replacement_rar`, domestic vs overseas feasible external candidate medians/75th percentiles, and `overseas_signing_feasible`.

### `franchise_player_marginal_value`
- **Grain**: `(franchise_id, playing_season, player_id)` (`18,618` feasible candidate × franchise evaluations across `2021–2026`, `N = 1,000` paired CRN draws). Separates `standalone_b3_uncond_rar`, `xi_upgrade_rar_mean`, `depth_insurance_rar_mean`, `scarcity_mitigation_rar_mean`, `overseas_crowding_drag_rar`, `marginal_rar_{mean,sd,p10,p50,p90}`, `marginal_war_*`, B3.1 `franchise_value_2024_lakh_model_{d,a}`, `predicted_league_price_2024_lakh`, `expected_value_surplus_model_{d,a}_lakh`, `cross_franchise_rar_spread`, and realized post-auction evaluation outcomes.

### `franchise_player_rankings`
- **Grain**: `(franchise_id, playing_season, player_id)` (`18,618` rows). Adds per-franchise ranking columns (`rank_marginal_rar`, `rank_surplus_model_d`, `rank_surplus_model_a`, `rank_auction_pool_surplus_d`) and structured audit-ready `ranking_explanation` text.

### `franchise_intelligence_validation`
- **Grain**: `(validation_layer, slice_type, slice_value)` (`66` validation rows across `squad_gap_role_demand`, `counterfactual_pool_spread`, `counterfactual_buyer_vs_others`, and `realized_selection_aware_fit`, sliced overall, by mega/mini cycle, season, role, nationality, and individual franchise).

## Engine D Output Tables (`data/processed/squad_*.parquet` + `optimised_*.parquet` + `scout11.duckdb`)

### `squad_optimisation_runs`
- **Grain**: `(playing_season, franchise_id, strategy_name)` (`248` rows across `2019–2026`: `232` strategy runs across `58` eligible `2021–2026` franchise-seasons plus `16` explicitly quarantined `2019–2020` `skipped_ineligible` audit rows). Preserves `decision_cutoff`, `constraints_version`, `model_version`, `seed`, `pool_mode`, excluded counts (`excluded_unresolved_identity`, `excluded_missing_projection`), `purse_reconciliation_status`, `solver_status`, `is_feasible`, `objective_rar`, `cvar_20_rar`, and `runtime_ms`.

### `optimised_squads`
- **Grain**: `(run_id)` (`232` rows). Summarizes squad composition (`squad_size`, `incumbents_count`, `new_signings_count`, `overseas_count`, `wicketkeeper_count`, `viable_bowlers_count`, `roles_covered_count`), auction expenditure & remaining purse, scenario team expectation/uncertainty (`expected_team_rar`, `expected_xi_rar`, `expected_depth_insurance_rar`, `rar_sd`, `rar_p10`, `rar_p50`, `rar_p90`, `cvar_20_rar`, `injury_downside_rar`), `role_balance_penalty`, `squad_weaknesses`, and `failure_reasons`.

### `optimised_squad_players`
- **Grain**: `(run_id, player_key)` (`5,365` rows). Selected squad roster per run separating `is_fixed_incumbent`, `selected_for_primary_xi`, `acquisition_source`, `projection_status`, ex-ante `decision_cost_nominal_lakh` / `cost_p80_nominal_lakh` / `cost_source`, B2 `prob_appear_mean`, B3 `cond_total_rar_mean`, and Engine C `ec_marginal_rar`.

### `xi_optimisation_runs` & `optimised_playing_xis` & `optimised_xi_players`
- **`xi_optimisation_runs`** (`232` rows): Independent Playing XI MILP audit per squad including `impact_player_active` and explicit `impact_player_status` (`unsupported_not_in_season_rules` for `2021–2022` vs `supported_12th_impact_sub_evaluated` for `2023–2026`).
- **`optimised_playing_xis`** (`232` rows): Validated `11`-player XI summary (`xi_size`, `xi_overseas_count`, `xi_wicketkeepers`, `xi_projected_overs_per_match`, `xi_viable_bowlers`, `xi_batting_units`, `xi_expected_rar`, `xi_cvar_20_rar`, optional `impact_sub_player_name` & `impact_sub_delta_rar`).
- **`optimised_xi_players`** (`2,552` rows): Ordered 11-player starter selections (`slot_order` `1..11`) with individual `xi_expected_contribution_rar`.

### `squad_alternative_comparison`
- **Grain**: `(playing_season, franchise_id, strategy_name)` (`232` rows). Side-by-side comparison across `expected_value`, `risk_adjusted`, `balanced_depth`, and `cost_efficient` with deltas vs EV (`delta_ev_rar_vs_ev_strategy`, `delta_cvar20_vs_ev_strategy`, `delta_spend_vs_ev_strategy_lakh`), `p80_purse_safe`, `jaccard_buys_vs_ev`, `excluded_candidates_notes`, `assumption_sensitivity_notes`, and `tradeoff_summary`.

### `squad_optimisation_validation`
- **Grain**: `(playing_season, franchise_id, method_name)` (`522` rows across `58` eligible franchise-seasons × `9` strategies/benchmarks: `4` Engine D alternatives, `actual_historical`, `baseline_greedy_intrinsic`, `baseline_greedy_marginal_c`, `baseline_greedy_cost_eff`, and `baseline_random_feasible`), recording ex-ante RAR/CVaR/spend, feasibility rate, role coverage, and strictly separated descriptive matched realized outcomes.

### `squad_optimisation_sensitivity`
- **Grain**: `(franchise_id, playing_season, perturbation_name)` (`88` rows across `11` representative mega/mini franchise-seasons × `8` systematic perturbations), tracking `is_feasible`, `solver_status`, `jaccard_buys_vs_baseline`, `ev_rar_delta_vs_baseline` (evaluated under fixed baseline scenarios), and `sensitive_dropped_players` / `sensitive_added_players`.






