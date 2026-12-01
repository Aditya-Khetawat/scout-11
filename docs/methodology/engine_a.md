# Engine A Methodology: Role Classification, Empirical Bayes Shrinkage & Player Intelligence

## 1. Core Principle
Observed cricket statistics conflate underlying player skill with match context (season scoring environment, phase, innings state, venue) and sample-size noise. Engine A separates:
1. **Behavioral Role Classification** (what role the player actually performs in T20 matches)
2. **Context-Adjusted Delivery Residuals** (performance relative to expectation in that exact match state)
3. **Empirical Bayes Shrinkage** (pulling noisy/small samples toward role-specific or competition priors)
4. **Reference-Normalized Ratings & Uncertainty** (0–100 scale with explicit 90% credible intervals and reliability tiers)
5. **Chronological History** (leakage-free snapshots up to `cutoff_date`)

All regulation metrics exclude Super Overs (`NOT is_super_over`). Official batting dismissals exclude `retired hurt` and `retired not out`; official bowler wickets exclude `NON_BOWLER_WICKET_KINDS` (`run out`, `retired hurt`, `retired out`, `retired not out`, `obstructing the field`, `handled the ball`, `hit the ball twice`, `timed out`).

---

## 2. Role Classification (`roles.py`)
Roles are assigned purely from historical match behavior up to `cutoff_date` (no future data, no single-season cherry-picking):
- **Batting entry position** is reconstructed from chronological first appearance across both `batter_id` and `non_striker_id` in each innings (openers = `1.5`, subsequent batters = `3.0, 4.0, ...`).
- **Batting roles** (`opener`, `top_order`, `middle_order`, `finisher`, `lower_order`, or `insufficient_sample` when `< 40` balls or `< 5` innings): soft behavioral affinities normalized via softmax into probabilities. A `secondary_batting_role` is assigned whenever the second probability is $\ge 0.22$. Role confidence accounts for top probability, innings count (`min(1, innings / 15)`), and position spread penalty (`std_entry_pos`).
- **Bowling roles** (`powerplay_specialist`, `middle_overs_specialist`, `death_specialist`, `general_purpose_bowler`, `occasional_bowler`, or `insufficient_sample`): regular bowler classification requires `legal_balls >= 48`, `innings_bowled >= 5`, `pct_matches_bowled >= 0.22`, and `balls_bowled_per_xi >= 4.0` (preventing part-time batters who bowl <1 over/match over long careers from looking like frontline bowlers). Phase specialization normalizes phase ball shares against regulation T20 phase supply (`6/20 = 0.30` PP, `9/20 = 0.45` middle, `5/20 = 0.25` death). `is_new_ball_bowler` is flagged when `pct_new_ball >= 0.45` (bowled overs 0 or 1 in $\ge 45\%$ of spells).
- **Discipline profile** (`all_rounder`, `batting_all_rounder`, `bowling_all_rounder`, `batter`, `bowler`, `insufficient_sample`) separates batting and bowling opportunity via `player_match_appearances`. Batting and bowling ratings for all-rounders are **never averaged together**.

---

## 3. Context Expectation & Marginal Wicket Value (`features.py`)
For each delivery in `(competition, season, phase, innings_band, wickets_band)`:
- Expected runs per ball (`exp_rpb_state`) shrinks the exact state cell toward the `(competition, season, phase)` baseline with prior pseudo-count `100` deliveries.
- Venue scoring offset is added using shrunk venue residuals (`n_venue / (n_venue + 1200)`).
- **Empirical Marginal Wicket Cost**: Estimated directly from completed 1st-innings matches (`over_idx >= 18`) within the cutoff scope as the average difference in remaining runs between `w` and `w+1` wickets down at the same over (`5.02` runs/wicket in IPL 2008–2026; `5.23` in SMAT 2016–2026).

---

## 4. Empirical Bayes Shrinkage (`shrinkage.py`)
Priors are fit separately per primary role group when $\ge 12$ peers qualify, falling back to the competition-wide qualified prior otherwise.

### Beta-Binomial Empirical Bayes (Proportions)
Applied to `bat_boundary_rate`, `bat_dot_rate`, `bat_dismissal_rate`, `bowl_wicket_rate`, `bowl_dot_rate`, `bowl_boundary_conceded_rate`:
- Prior $(\alpha_0, \beta_0)$ estimated via trial-weighted method of moments over players meeting `min_prior_trials` (`60` balls).
- Posterior mean: $\hat{p}_i = \frac{\alpha_0 + k_i}{\alpha_0 + \beta_0 + n_i} = w_i \hat{p}_{\text{raw},i} + (1 - w_i)\mu_0$ with derived prior strength $M = \alpha_0 + \beta_0$ and shrinkage weight $w_i = \frac{n_i}{n_i + M}$.
- Exact 90% Beta credible intervals via `scipy.stats.beta.ppf([0.05, 0.95], alpha_post, beta_post)`.

### Normal-Normal DerSimonian-Laird Empirical Bayes (Continuous Context-Adjusted Rates)
Applied to `bat_sr_diff`, phase SR diffs (`pp`, `mid`, `death`), `bowl_econ_saved_per_over`, phase economy saved, and `bat_innings_sr_std`:
- Delivery-level residual variance $s^2$ measured directly from the scoped deliveries.
- Between-player true-talent variance $\tau^2$ estimated via DerSimonian-Laird random effects over qualified players (`>= 60` overall balls, `>= 30` phase balls, `>= 10` consistency innings).
- Derived prior strength: $k = s^2 / \tau^2$ (e.g., in IPL `bat_sr_diff` derives $k \approx 230$ balls; `bowl_econ_saved_per_over` derives $k \approx 256$ balls; `bowl_wicket_rate` derives $M \approx 1831$ balls).
- Posterior mean $\hat{\theta}_i = \frac{n_i}{n_i + k}\bar{y}_i + \frac{k}{n_i + k}\mu_0$, posterior variance $V_i = \left(\frac{1}{\tau^2} + \frac{n_i}{s^2}\right)^{-1}$, and 90% credible interval $\hat{\theta}_i \pm 1.6449\sqrt{V_i}$.

---

## 5. Rating Definitions, Normalization & Reliability (`ratings.py`)
- **Batting Overall (`bat_net_value_per_100b`)**: Context-adjusted net runs above role/context average per 100 balls:
  $$\text{NetValue}_{100b} = \widehat{\text{SR\_diff}} + (\mu_{\text{out}} - \hat{p}_{\text{out}}) \cdot \text{WicketRuns} \cdot 100$$
- **Bowling Overall (`bowl_net_value_per_4ov`)**: Context-adjusted net runs saved (economy + wicket value) per 4-over spell (24 balls):
  $$\text{NetValue}_{4ov} = 4 \cdot \widehat{\text{EconSaved}} + 24 \cdot (\hat{p}_{\text{wkt}} - \mu_{\text{wkt}}) \cdot \text{WicketRuns}$$
- **0–100 Normalization**: Using the qualified reference population ($\ge 120$ balls overall, $\ge 40$ phase balls, $\ge 10$ consistency innings) mean $\mu_{\text{ref}}$ and SD $\sigma_{\text{ref}}$:
  $$\text{Rating}_{0\text{–}100} = \text{clip}\!\left(50 + 15 \cdot \frac{\hat{\theta}_i - \mu_{\text{ref}}}{\sigma_{\text{ref}}},\ 0,\ 100\right)$$
  - **50** = qualified competition reference average
  - **65** = +1.0 SD above reference average
  - **80** = +2.0 SD above reference average (roughly top 2–3% of qualified peers)
- **Reliability Tiers** (defined explicitly by shrinkage weight $w_i = n_i / (n_i + k)$):
  - `high`: $w_i \ge 0.70$
  - `moderate`: $0.40 \le w_i < 0.70$
  - `low`: $w_i < 0.40$
  - `insufficient_sample`: below minimum evaluation balls (`40` bat overall, `20` bat phase, `48` bowl overall, `24` bowl phase, `8` consistency innings), returning `NULL` rating.

---

## 6. Chronological & Recency Windows (`history.py`)
`build_rating_history` computes snapshots strictly using `match_date <= cutoff_date`:
- `career_to_date`: unweighted history up to `cutoff_date`.
- `season_only`: single-season slice anchored to the player's career-to-date role at `cutoff_date`.
- `last_12m` (`365` days) and `last_24m` (`730` days): rolling windows ending at `cutoff_date`.
- `recency_weighted`: exponential decay $w_t = 0.5^{\Delta\text{days} / H}$ (default half-life $H = 365$ days) applied to effective sample size so older matches carry smoothly lower weight without discarding career baselines.

---

## 7. Real-Dataset Validation Summary (IPL 2008–2026)
Executed via `python scripts/validate_engine_a.py`:
- **Chronological Next-Season Prediction (IPL 2021–2026)**:
  - Batting next-season context-adjusted SR MAE (`n=344` player-seasons): **Raw `16.63` → EB Shrunk `14.66`** (`-11.8%` MAE).
  - Bowling next-season context-adjusted Econ Saved MAE (`n=347` player-seasons): **Raw `0.946` → EB Shrunk `0.808`** (`-14.6%` MAE).
- **Uncertainty Monotonicity**: Spearman correlation between sample size $n$ and 90% CI width is `-0.90` (batting overall) and `-0.98` (bowling overall / economy).
- **Cross-League Separation**: `ipl` and `sma` are stored and calibrated independently (competition-specific priors, reference distributions, and marginal wicket costs) so domestic and IPL numbers are never naively merged.

---

## 8. Known Limitations & Unavailable Fields
1. **No pace/spin or bowling-style metadata**: Cricsheet `people.csv` and match JSONs do not include bowling arm/style or batter handedness; `bowling_style` is explicitly marked `unavailable_in_source`.
2. **No fielding/catching skill ratings**: Scorecard dismissals lack missed-chance/fielding-position tracking, so fielding impact is not fabricated.
3. **No opponent-strength rating loop yet**: Context adjusts for `(competition, season, phase, innings, wickets_band, venue)`, not yet opponent batter/bowler quality (planned for later iterative refinement).
4. **Selection/opportunity bias**: Ratings measure *conditional per-ball ability given opportunity*; expected playing time and selection probability belong to Engine B.
