# SCOUT//11 — Engine E Stage 4 Research Note: Paired Evaluation of Four Auction Strategy Policies (`2025` Mega & `2026` Mini)

**Scope**: Stage 4 implementation and Common Random Numbers (CRN) paired multi-seed evaluation (`360` runs across `2025` Mega and `2026` Mini, `10` franchises, `3` seeds `[42, 101, 202]`, `6` policies/baselines), cleanly separated from Stage 5+ full dynamic continuation optimization and full chronological `2021–2026` historical backtesting. **No policy is declared globally optimal pending review.**

---

## 1. Strategic Architecture & Shared Policy Interface

Every strategic policy implements `evaluate_auction_policy()` and `PolicyAuctionAgent` ([policies.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/policies.py)) operating dynamically against live `FranchiseAuctionState` at every lot (`score_single_candidate_dynamic` matching Stage 2 `score_dynamic_franchise_wtp` to `0.01` precision), emitting an auditable `PolicyDecision` (`participate`, `recommended_action`, `maximum_bid_lakh`, `target_bid_lakh`, `decision_score`, `decision_reason`, `risk_adjustment`, `expected_marginal_rar`, `expected_cost_lakh`, `estimated_surplus`, `uncertainty_flag`, `constraint_flag`). Zero Stage 3 hard squad, overseas, budget-reserve, increment, or `2025` RTM constraints can be bypassed.

| Policy / Benchmark | Core Objective & Decision Formulation | Primary Economic / Uncertainty Mechanism |
| :--- | :--- | :--- |
| **`expected_value_maximiser`** *(Policy A)* | Maximises dynamic incremental team surplus ($\text{WTP}^{\text{central}}_{i \to f}(S_t) - \widehat{E}[\text{Cost}_i] + 4.0\,\Delta\text{RAR}(S_t)$). | Recomputes live XI hurdles ($H_{\text{xi,11}}, H_{\text{OVS},4}$), role gaps, and `calibrated_central_wtp`; rejects negative/low-EV picks unless late min-squad urgency triggers. |
| **`risk_adjusted_strategist`** *(Policy B)* | Maximises downside-adjusted portfolio value penalizing projection & appearance spread ($\Delta\text{RAR} - 0.30\,\sigma_{\text{mRAR}} - 2.5\,\Delta P_{\text{appear}}$). | Anchors on `wtp_conservative`, explicitly flags `projected_high_uncertainty` & `cold_start_explicit_fallback`, avoids expensive unranked/boom-bust gambles early. |
| **`balanced_squad_builder`** *(Policy C)* | Prioritises 8-role coverage & viable bowling depth (`>= 6` bowlers) while reserving purse for other unfilled structural gaps (`110L` Mega / `75L` Mini per gap unit). | Emits `WAIT` (`critical_gap_purse_reserve`) on already-saturated roles (`gap < 0.15`) while critical gaps (`>= 0.50`) remain, boosting ceiling up to `+30%` on scarce role needs. |
| **`cost_efficient_value_hunter`** *(Policy D)* | Maximises marginal RAR per ₹100L strictly anchored on B3.1 **Model E** marginal clearing economics + per-slot purse pacing. | Screens out both overpriced stars above `wtp_anchor_model_e` and cheap `₹30L` low-RAR flyers (`mrar < 1.5`) early, preserving purse across sets. |
| **`baseline_static_wtp`** *(Baseline 1)* | Bids strictly up to frozen pre-auction Stage 2 `calibrated_central_wtp` (`static_wtp_lookup`) without mid-auction dynamic updates. | Quantifies the direct cost of failing to lower hurdles and role valuations as a roster fills. |
| **`baseline_projected_value`** *(Baseline 2)* | Franchise-agnostic standalone `uncond_total_rar_mean` scaled by league `Model E LPW` (`1.35x` premium) + base price. | Ignores role gaps, XI hurdles, and overseas crowding beyond Stage 3 hard `can_bid` guards. |

- **Cold-Start Candidates (`is_rankable_cricketing = False`)**: Preserved inside `pool_df` and `lot_sequence` throughout every simulation, flagged explicitly (`uncertainty_flag = "cold_start_explicit_fallback"`) rather than dropped or zero-imputed.

---

## 2. Fair Paired CRN Experimental Design

Implemented in [policy_evaluation.py](file:///c:/Users/Aditya%20Vardhan%20Kheta/Desktop/ipl/src/scout11/engine_e/policy_evaluation.py):
- **Held Constant Across Policies within Every `(season, seed, franchise_id)` Tuple**: Starting `pre_auction` retained/traded roster and `opening_auction_purse_lakh`, exact `lot_sequence` (`approximate_ipl_tier_order(seed)`), full candidate pool (including cold-start entrants), season-specific IPL rules & increments (`2025` RTM enabled; `2026` RTM disabled), and **pre-drawn per-`(candidate_key, franchise_id)` competitor CRN noise `(u_enter, z_noise)`** for all 9 competing `StructuralProxyCompetitorBidder` teams.
- **What Differs**: Only the target franchise's bidding agent (`PolicyAuctionAgent`) switches across the 6 policies, allowing downstream competitor dynamic budgets/slots to respond cleanly while isolating strategic impact.
- **Team-Level Scoring**: All finalized squads are evaluated non-additively via Engine D's `evaluate_squad_scenarios` across a shared `S = 250` CRN `ScenarioPack` (`seed = 42`), strictly separating ex-ante expected/CVaR squad quality from descriptive realized target-season RAR.

---

## 3. Multi-Seed Paired Simulation Results (`360` Runs: `30` per Policy × Season)

Persisted to `data/processed/{auction_simulation_results,auction_strategy_comparison,auction_strategy_decisions}.parquet` and `scout11.duckdb` (`100.0%` invariant pass rate across all `360` runs):

| Season (`Type`) | Policy (`Category`) | Partic. Rate (`Bids`) | Wins (`Cold`) | Mean / Total Spend (₹L) | Rem. Purse (₹L) | Squad (`OVS`) | Roles (`/8`) | Crit Gaps | Expected Team RAR | Expected XI RAR | Depth Ins. | CVaR-20% RAR | RAR / ₹1 Cr |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2025`** (`Mega`) | `baseline_projected_value` *(Base)* | `25.3%` (`91.3`) | `19.9` (`0.0`) | `238` / `4,709` | `1,706` | `24.5` (`8.0`) | `6.83` | `0.43` | **357.63** | **358.20** | `6.98` | **229.33** | `7.76` |
| | **`balanced_squad_builder`** *(C)* | `12.1%` (`63.5`) | `14.9` (`1.9`) | `398` / `6,022` | `393` | `19.5` (`8.0`) | **7.53** | **0.03** | **337.15** | `337.64` | `4.30` | **198.98** | `6.14` |
| | **`expected_value_maximiser`** *(A)* | `19.2%` (`69.2`) | `20.4` (`0.0`) | `291` / `6,001` | `414` | `25.0` (`8.0`) | `6.97` | `0.20` | `327.75` | `329.08` | `7.65` | `197.52` | `6.00` |
| | **`cost_efficient_value_hunter`** *(D)* | `13.5%` (`54.3`) | `20.4` (`0.3`) | **118** / **2,415** | **4,000** | `25.0` (`7.2`) | `6.30` | `0.50` | `299.05` | `303.19` | **7.95** | `180.38` | **13.29** |
| | `baseline_static_wtp` *(Base)* | `17.1%` (`60.4`) | `13.5` (`3.4`) | `469` / `6,413` | `2` | `18.1` (`8.0`) | `5.87` | `1.03` | `275.70` | `295.16` | `2.69` | `142.92` | `4.82` |
| | **`risk_adjusted_strategist`** *(B)* | `13.9%` (`74.3`) | `18.6` (`0.9`) | `102` / `1,892` | `4,523` | `23.2` (`8.0`) | `5.07` | `0.57` | `221.96` | `235.99` | `2.65` | `115.13` | `12.68` |
| **`2026`** (`Mini`) | **`balanced_squad_builder`** *(C)* | `5.4%` (`14.7`) | `5.5` (`0.7`) | `251` / `1,466` | `910` | `22.8` (`8.0`) | **7.47** | **0.03** | **324.50** | **320.30** | **6.64** | **203.40** | `42.35` |
| | **`cost_efficient_value_hunter`** *(D)* | `6.9%` (`14.8`) | `7.5` (`0.0`) | **103** / **741** | **1,634** | `24.8` (`8.0`) | `7.30` | `0.13` | `312.99` | `310.66` | `6.23` | `191.15` | **56.27** |
| | `baseline_projected_value` *(Base)* | `11.8%` (`20.6`) | `7.0` (`0.0`) | `253` / `1,775` | `600` | `24.3` (`8.0`) | `6.63` | `0.17` | `310.39` | `310.74` | `6.04` | `189.07` | `31.68` |
| | **`expected_value_maximiser`** *(A)* | `10.4%` (`19.3`) | `7.5` (`0.0`) | `221` / `1,721` | `655` | `24.8` (`8.0`) | `6.73` | `0.17` | `307.37` | `308.40` | `5.19` | `185.13` | `36.44` |
| | `baseline_static_wtp` *(Base)* | `12.6%` (`21.4`) | `7.0` (`1.9`) | `283` / `1,998` | `377` | `24.3` (`7.9`) | `6.50` | `0.13` | `307.33` | `310.27` | `3.81` | `183.73` | `32.29` |
| | **`risk_adjusted_strategist`** *(B)* | `4.2%` (`7.7`) | `4.3` (`0.3`) | `149` / `654` | `1,722` | `21.6` (`7.9`) | `6.57` | `0.13` | `293.17` | `294.37` | `4.66` | `174.45` | `186.28` |

### Key Analytical Findings Across Seeds `42`, `101`, and `202`

1. **Dynamic Re-Evaluation Substantially Outperforms Static WTP in Mega-Auctions**:
   `expected_value_maximiser` beats frozen `baseline_static_wtp` by **`+52.05` Team RAR** (`327.75` vs `275.70`) and **`+54.60` CVaR-20%** (`197.52` vs `142.92`) in `2025` Mega, eliminating `141.30` average purse-reserve constraint blocks per franchise down to `0.00` while building `24.97`-player deep rosters (`vs 18.07`).
2. **Meaningful Strategic Divergence (`auction_strategy_comparison`)**:
   Pairwise acquisition Jaccard similarity across strategic policies averages **`0.053–0.194`** in `2025` Mega (`0.169–0.298` full squad) and **`0.079–0.227`** in `2026` Mini (`0.641–0.728` full squad due to `12–21` retained incumbents):
   - **`balanced_squad_builder`** leads structural balance in both cycles (**`7.53/8` & `7.47/8` roles**, **`0.03` critical gaps**) and ranks #1 in **`2026` Mini** across every seed (`322.50 / 321.31 / 329.69` Team RAR, **`203.40` CVaR-20%**).
   - **`cost_efficient_value_hunter`** delivers **`2.22x`** higher RAR/Cr than EV in `2025` (`13.29` vs `6.00`) and **`56.27`** RAR/Cr in `2026` (`1.54x` EV), saving `₹3,585L` in `2025` and `₹980L` in `2026` while still outscoring `expected_value_maximiser` in `2026` Mini (`312.99` vs `307.37`).
3. **Important Baseline & Calibration Diagnostics (Reported Honestly)**:
   - **`baseline_projected_value` Led `2025` Mega Raw Team RAR (`357.63` vs Balanced `337.15` & EV `327.75`)**: Consistent across all 3 seeds (`355.48 / 342.03 / 375.37`). Unlike `balanced_squad_builder` (which left bench thin at `19.53` squad size via gap-reserve blocking) and `expected_value_maximiser` (which over-bid early on immediate empty-roster `marginal_rar` hits, burning `₹6,001L`), `baseline_projected_value` spread `₹4,709L` steadily across `19.9` high-standalone signings (`₹238L` avg). This proves that myopic early-slot marginal bidding needs Stage 5's genuine forward-looking continuation-value pricing!
   - **`risk_adjusted_strategist` Under-Deployed Mega-Auction Capital (`221.96` Team RAR, `115.13` CVaR in `2025`)**: Anchoring tightly on `wtp_conservative` caused passes against `StructuralProxyCompetitorBidder` market bids (`top_pass_reason = excess_downside_variance_vs_risk_adjusted_wtp`), leaving **`₹4,523L` unspent** and only `5.07/8` roles covered in `2025`. Downside protection in an auction fails if excessive variance discounts cede reliable core players and force cheap emergency tail fills!

*(Descriptive Post-Hoc Check: Among acquired players who appeared in realized target matches, `expected_value_maximiser` and `balanced_squad_builder` logged mean matched realized RAR sums of `195.56` & `195.33` in `2025` vs `151.58` Static / `98.30` Projected-Value — strictly descriptive only, not causal validation.)*

---

## 4. Known Limitations & Stage 5 Handoff
1. **Heuristic Gap Reserves (`balanced_squad_builder`) vs. True Continuation Value**: Policy C's `110L` / `75L` gap buffers reduced bench acquisitions in `2025` (`14.93` wins vs `20.37` EV), confirming why Stage 5 needs Engine D portfolio continuation optimization rather than fixed reserve heuristics.
2. **Conservative Auction Clearing Gap (`risk_adjusted_strategist`)**: In mega-auctions with competitive bidders anchored on `calibrated_central_wtp`, bidding at `wtp_conservative` rarely wins prime assets (`13.9%` bids, `₹102L` mean cost), paradoxically worsening mega-auction portfolio CVaR.
3. **Approximate Lot Order & Competitor Proxy Assumptions**: Inherits `approximate_ipl_tier_order` and Stage 2 `p_compete_proxy` (`0.545` buyer AUC); counterfactuals remain strictly model-simulated.

---

## 5. Verification & Reproducibility
- Executed **8 Stage 3 & Stage 4 tests** (`python -m pytest tests/test_engine_e_stage3.py tests/test_engine_e_stage4.py -v`): **`8 passed, 0 failed, 0 skipped`** (`56.76s`).
- Executed `360` paired multi-seed simulations (`2025–2026`, `10` franchises, seeds `[42, 101, 202]`, `392.10s`), persisting `auction_simulation_results` (`360`), `auction_strategy_comparison` (`900`), and `auction_strategy_decisions` (`38,732` `seed=42` logs) to Parquet and `scout11.duckdb`.
