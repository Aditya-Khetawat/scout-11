# SCOUT//11

Local-first IPL & T20 cricket scouting, player valuation, auction intelligence, and franchise decision-support workbench.

## Principles
- **Free-first & local-first**: Runs completely locally on DuckDB + Parquet using open-source data.
- **No conflation of concepts**: Separates historical performance, estimated underlying ability, future projection, intrinsic value, auction price, and franchise-specific marginal value.
- **Chronological discipline**: Strict cutoff rules and explicit uncertainty/sample-size reporting.

## Implemented Modules
- **Data Foundation** (`src/scout11/ingestion/`, `src/scout11/warehouse/`): Reproducible Cricsheet + auction reference ingestion with SHA-256 provenance manifest, canonical `player_id` resolution, and DuckDB analytical views (`scout11.duckdb`).
- **Baseline Metrics** (`src/scout11/metrics/baselines.py`): Phase-adjusted runs above average and runs saved vs. season-phase benchmarks.
- **Engine A — Player Intelligence** (`src/scout11/engine_a/`):
  - Behavioral multi-attribute role classification (`roles.py`)
  - Context-adjusted delivery residuals & consistency features (`features.py`)
  - Role-stratified Beta-Binomial & Normal-Normal DerSimonian-Laird Empirical Bayes shrinkage (`shrinkage.py`)
  - Reference-normalized `0–100` ratings, 90% credible intervals, and reliability tiers (`ratings.py`)
  - Leakage-safe chronological history & recency-weighted form (`history.py`)
  - Methodology details in [docs/methodology/engine_a.md](docs/methodology/engine_a.md) and table schemas in [docs/data-dictionary/schema.md](docs/data-dictionary/schema.md).
- **Engine B1 — Cross-League Translation & Overlap Research** (`src/scout11/engine_b1/`):
  - Canonical competition overlap & pre-IPL transitions (`overlap.py`)
  - Pre-season leakage-free temporal snapshots (`snapshots.py`)
  - SMAT/T20I → IPL translation & logistic/IPW selection-bias analysis (`analysis.py`)
  - Statistical translation models & chronological expanding-window backtesting (`models.py`, `backtest.py`)
  - Research report & figures in [docs/research/cross_league_translation.md](docs/research/cross_league_translation.md).
- **Engine B2 — Future Performance Projection** (`src/scout11/engine_b2/`):
  - Pre-season candidate dataset & opportunity/experience cohorts (`dataset.py`)
  - Layer A two-stage opportunity forecasting: appearance probability + conditional workload (`opportunity.py`)
  - Layer B conditional rate-skill 6-model ladder with experience-split parsimonious rookie shrinkage & conformal intervals (`skill_models.py`)
  - Layer C Monte Carlo uncertainty propagation (`projections.py`) & expanding-window backtesting (`backtest.py`)
  - Research report & figures in [docs/research/future_performance_projection.md](docs/research/future_performance_projection.md).
- **Engine B3 & B3.1 — Player Valuation, Purse Regimes & Auction Economics** (`src/scout11/engine_b3/`):
  - Auction standardization, homonym-guarded identity resolution, CPI normalization & empirical runs-per-win (`audit.py`)
  - Historical 2019–2026 financial regimes, salary-cap vs purse separation & BCCI retention-slab accounting (`financial_regimes.py`)
  - Role-specific replacement benchmarks & ex-ante Monte Carlo RAR decomposition (`contribution.py`)
  - Price-free WAR, Contribution Index & comparative monetary regime models A–E (`valuation.py`, `monetary_models.py`)
  - Independent `SOLD`-only log-price & regime-aware models, `UNSOLD` selection checks, preliminary franchise WTP & hidden-talent backtesting (`market_model.py`, `backtest.py`)
  - Research reports in [docs/research/player_valuation_and_auction_economics.md](docs/research/player_valuation_and_auction_economics.md), [docs/research/auction_data_recovery_and_completeness.md](docs/research/auction_data_recovery_and_completeness.md), and [docs/research/auction_economics_and_purse_calibration.md](docs/research/auction_economics_and_purse_calibration.md).
- **Engine C — Franchise Intelligence** (`src/scout11/engine_c/`):
  - Multi-stage historical squad reconstruction (`pre_auction`, `post_auction`, `final_season` across `2019–2026` with official BFF parity checks and `2019–2020` incompleteness gating, `reconstruction.py`)
  - Pre-cutoff franchise role composition, squad strength, joint structural+quality role shortages & franchise-specific replacement levels (`intelligence.py`)
  - Paired-CRN Monte Carlo marginal player valuation (`E[Squad After - Before]`), `4-in-XI` / `8-in-squad` overseas constraint enforcement, B3.1 Model A/D valuation without price circularity & explainable per-franchise rankings (`valuation.py`)
  - Chronological squad-gap demand, counterfactual buyer-vs-other, and selection-aware validation (`validation.py`)
  - Research report & figures in [docs/research/franchise_intelligence.md](docs/research/franchise_intelligence.md).
- **Engine D — Squad Construction & Optimisation** (`src/scout11/engine_d/`):
  - Season-specific rule contracts (`2019–2026` completeness gating, Impact Player 2023+ provenance, `validate_squad_feasibility` / `validate_xi_feasibility`, `constraints.py`)
  - Pre-cutoff candidate pool loader & Common Random Numbers scenario generator (`scenarios.py`)
  - Non-double-counting scenario XI + diminishing-returns depth objective (`objective.py`)
  - Two-Tier HiGHS MILP Squad Constructor (`squad_optimizer.py`), separate Playing XI MILP (`xi_optimizer.py`), multi-strategy alternatives (`alternatives.py`), chronological backtesting & sensitivity analysis (`validation.py`)
  - Research report & figures in [docs/research/squad_optimisation.md](docs/research/squad_optimisation.md).

- **Data Sources & Attribution**:
  - **Ball-by-ball & People Register**: [Cricsheet](https://cricsheet.org/) (licensed under [ODC-By](https://cricsheet.org/about/)).
  - **Official Auction Records & Regulations (2024–2026)**: [IPLT20 Official Auction Archive & API](https://www.iplt20.com/auction/2025) (`auction_recovery.py`, SHA-256 verified in `manifest.json`; see [docs/research/auction_data_recovery_and_completeness.md](docs/research/auction_data_recovery_and_completeness.md)).
  - **Historical Auction & Retention Reference (2008–2023)**: [outside-edge/ipl_auction](https://github.com/outside-edge/ipl_auction) (cross-checked and provenance-tracked).

## Quickstart
```bash
# 1. Run foundation ingestion & DuckDB build
python scripts/run_pipeline.py --engine foundation --competitions ipl sma t20s_male

# 2. Run Engine A (Player Intelligence) on IPL and/or SMAT
python scripts/run_pipeline.py --engine player-intelligence --competition ipl --min-sample 120
python scripts/run_pipeline.py --engine player-intelligence --competition sma --min-sample 120

# 3. Inspect a specific player or historical cutoff
python scripts/run_pipeline.py --engine player-intelligence --competition ipl --player-id "RM Patidar" --no-save
python scripts/run_pipeline.py --engine player-intelligence --competition ipl --cutoff-date 2024-05-26 --no-save

# 4. Run Engine B1 (Cross-League Translation & Backtest)
python scripts/run_pipeline.py --engine cross-league

# 5. Run Engine B2 (Future Performance Projection & Backtest)
python scripts/run_pipeline.py --engine future-projection

# 5b. Recover & normalize official 2024-2026 IPL auction snapshots
python scripts/run_pipeline.py --engine recover-auctions --skip-download

# 6. Run Engine B3 (Player Valuation & Auction Economics)
python scripts/run_pipeline.py --engine valuation

# 7. Run Engine C (Franchise Intelligence & Marginal Valuation)
python scripts/run_pipeline.py --engine franchise-intelligence

# 8. Run Engine D (Squad Construction & Playing XI Optimisation)
python scripts/run_pipeline.py --engine squad-optimisation

# 9. Run tests & statistical validation
python -m pytest -v
python scripts/validate_engine_a.py
```
