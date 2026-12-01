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

