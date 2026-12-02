"""Local DuckDB analytical warehouse and data quality audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from scout11.config import PROCESSED_DIR, RAW_DIR

CORE_PARQUET_TABLES = (
    "players",
    "matches",
    "deliveries",
    "player_match_appearances",
    "player_aliases",
)

ENGINE_A_PARQUET_TABLES = (
    "player_roles",
    "player_skill_estimates",
    "player_ratings",
    "player_rating_history",
    "player_rating_uncertainty",
)

ENGINE_B1_PARQUET_TABLES = (
    "player_competition_overlap",
    "player_competition_snapshots",
    "cross_league_translation",
    "cross_league_predictions",
    "cross_league_validation",
)

ENGINE_B2_PARQUET_TABLES = (
    "player_season_forecast_features",
    "opportunity_predictions",
    "conditional_skill_predictions",
    "player_season_projections",
    "projection_validation",
)

ENGINE_B3_PARQUET_TABLES = (
    "replacement_level_estimates",
    "player_contribution_valuations",
    "player_intrinsic_valuations",
    "auction_price_training_data",
    "auction_price_predictions",
    "player_market_mispricing",
    "valuation_validation",
    "auction_financial_regimes",
    "franchise_purse_accounting",
    "monetary_regime_valuations",
    "monetary_model_comparison",
    "franchise_wtp_diagnostic",
)

AUCTION_RECOVERY_PARQUET_TABLES = (
    "auction_official_records",
    "auction_official_team_purses",
)

ENGINE_C_PARQUET_TABLES = (
    "franchise_registry",
    "franchise_season_snapshots",
    "franchise_squad_members",
    "franchise_player_transactions",
    "franchise_data_completeness",
    "franchise_role_composition",
    "franchise_squad_strength",
    "franchise_squad_gaps",
    "franchise_replacement_levels",
    "franchise_player_marginal_value",
    "franchise_player_rankings",
    "franchise_intelligence_validation",
)

ENGINE_D_PARQUET_TABLES = (
    "squad_optimisation_runs",
    "optimised_squads",
    "optimised_squad_players",
    "xi_optimisation_runs",
    "optimised_playing_xis",
    "optimised_xi_players",
    "squad_alternative_comparison",
    "squad_optimisation_validation",
    "squad_optimisation_sensitivity",
)

ENGINE_E_RECONCILIATION_TABLES = (
    "auction_candidate_reconciliation",
    "auction_strategy_decisions",
    "auction_simulation_results",
    "auction_strategy_comparison",
    "auction_stage5_results",
    "auction_stage5_comparison",
    "auction_stage5_decisions",
    "auction_continuation_diagnostics",
    "auction_stage5_1_robustness",
)


def build_duckdb_warehouse(
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    db_path: Path | None = None,
) -> Path:
    """Create or refresh the local DuckDB warehouse pointing to Parquet/CSV snapshots."""
    p_dir = processed_dir or PROCESSED_DIR
    r_dir = raw_dir or RAW_DIR
    target_db = db_path or (p_dir / "scout11.duckdb")
    target_db.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(target_db))
    try:
        for table in (
            *CORE_PARQUET_TABLES,
            *ENGINE_A_PARQUET_TABLES,
            *ENGINE_B1_PARQUET_TABLES,
            *ENGINE_B2_PARQUET_TABLES,
            *ENGINE_B3_PARQUET_TABLES,
            *AUCTION_RECOVERY_PARQUET_TABLES,
        ):
            pq_path = p_dir / f"{table}.parquet"
            if pq_path.exists():
                escaped = str(pq_path).replace("'", "''")
                con.execute(
                    f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{escaped}');"
                )

        # Register Outside Edge auction reference tables if downloaded
        oe_dir = r_dir / "outside_edge"
        oe_parquet = oe_dir / "auction_all_years.parquet"
        if oe_parquet.exists():
            escaped = str(oe_parquet).replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE VIEW ref_auction_all_years AS SELECT * FROM read_parquet('{escaped}');"
            )
        for csv_name, view_name in [
            ("retained_players.csv", "ref_retained_players"),
            ("non_auction_acquisitions.csv", "ref_non_auction_acquisitions"),
            ("india_cpi.csv", "ref_india_cpi"),
            ("ipl_cricsheet_registry.csv", "ref_ipl_cricsheet_registry"),
        ]:
            csv_path = oe_dir / csv_name
            if csv_path.exists():
                escaped = str(csv_path).replace("'", "''")
                con.execute(
                    f"CREATE OR REPLACE VIEW {view_name} AS SELECT * FROM read_csv_auto('{escaped}');"
                )

        # Convenience view: IPL non-super-over deliveries
        if (p_dir / "deliveries.parquet").exists():
            con.execute(
                """
                CREATE OR REPLACE VIEW deliveries_regulation AS
                SELECT * FROM deliveries WHERE NOT is_super_over;
                """
            )
    finally:
        con.close()

    return target_db


def run_data_quality_checks(db_path: Path | None = None) -> dict[str, Any]:
    """Run foundational integrity and coverage checks on the DuckDB warehouse."""
    target_db = db_path or (PROCESSED_DIR / "scout11.duckdb")
    con = duckdb.connect(str(target_db), read_only=True)
    try:
        coverage = con.execute(
            """
            SELECT
                m.competition,
                COUNT(DISTINCT m.match_id) AS matches,
                MIN(m.season) AS first_season,
                MAX(m.season) AS last_season,
                MIN(m.match_date) AS first_date,
                MAX(m.match_date) AS last_date
            FROM matches m
            GROUP BY m.competition
            ORDER BY matches DESC;
            """
        ).fetchdf()

        delivery_counts = con.execute(
            """
            SELECT
                competition,
                COUNT(*) AS total_deliveries,
                SUM(CASE WHEN is_legal_ball THEN 1 ELSE 0 END) AS legal_balls,
                SUM(CASE WHEN is_super_over THEN 1 ELSE 0 END) AS super_over_deliveries,
                COUNT(DISTINCT batter_id) AS distinct_batters,
                COUNT(DISTINCT bowler_id) AS distinct_bowlers
            FROM deliveries
            GROUP BY competition
            ORDER BY total_deliveries DESC;
            """
        ).fetchdf()

        unregistered = con.execute(
            """
            SELECT
                SUM(CASE WHEN batter_id LIKE 'unreg_%' THEN 1 ELSE 0 END) AS unreg_batter_balls,
                SUM(CASE WHEN bowler_id LIKE 'unreg_%' THEN 1 ELSE 0 END) AS unreg_bowler_balls,
                SUM(CASE WHEN player_out_id LIKE 'unreg_%' THEN 1 ELSE 0 END) AS unreg_out_balls
            FROM deliveries;
            """
        ).fetchone()

        dup_matches = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT match_id FROM matches GROUP BY match_id HAVING COUNT(*) > 1
            );
            """
        ).fetchone()[0]

        missing_people_links = con.execute(
            """
            SELECT COUNT(DISTINCT a.player_id)
            FROM player_aliases a
            LEFT JOIN players p ON a.player_id = p.player_id
            WHERE p.player_id IS NULL;
            """
        ).fetchone()[0]

        return {
            "coverage": coverage.to_dict(orient="records"),
            "deliveries": delivery_counts.to_dict(orient="records"),
            "duplicate_match_ids": int(dup_matches),
            "unregistered_batter_balls": int(unregistered[0] or 0),
            "unregistered_bowler_balls": int(unregistered[1] or 0),
            "unregistered_out_balls": int(unregistered[2] or 0),
            "aliases_missing_in_people_csv": int(missing_people_links),
        }
    finally:
        con.close()


def write_engine_a_outputs(
    tables: dict[str, pd.DataFrame],
    competition: str,
    processed_dir: Path | None = None,
    db_path: Path | None = None,
    replace_competition: bool = True,
) -> dict[str, Path]:
    """Persist Engine A tables to Parquet (preserving other competitions) and refresh DuckDB views."""
    p_dir = processed_dir or PROCESSED_DIR
    p_dir.mkdir(parents=True, exist_ok=True)
    target_db = db_path or (p_dir / "scout11.duckdb")

    written: dict[str, Path] = {}
    for table_name, df in tables.items():
        if table_name not in ENGINE_A_PARQUET_TABLES or df.empty:
            continue
        pq_path = p_dir / f"{table_name}.parquet"
        if replace_competition and pq_path.exists():
            existing = pd.read_parquet(pq_path)
            if "competition" in existing.columns:
                existing = existing[existing["competition"] != competition]
            if not existing.empty:
                df_to_write = pd.concat([existing, df], ignore_index=True)
            else:
                df_to_write = df
        else:
            df_to_write = df
        df_to_write.to_parquet(pq_path, index=False)
        written[table_name] = pq_path

    con = duckdb.connect(str(target_db))
    try:
        for table_name, pq_path in written.items():
            escaped = str(pq_path).replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_parquet('{escaped}');"
            )
    finally:
        con.close()

    return written


def write_engine_b1_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine B1 Parquet outputs and refresh corresponding DuckDB views."""
    return _write_engine_parquet_views(tables, ENGINE_B1_PARQUET_TABLES, processed_dir, db_path)


def write_engine_b2_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine B2 Parquet outputs and refresh corresponding DuckDB views without overwriting A/B1."""
    return _write_engine_parquet_views(tables, ENGINE_B2_PARQUET_TABLES, processed_dir, db_path)


def write_engine_b3_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine B3 Parquet outputs and refresh corresponding DuckDB views without overwriting A/B1/B2."""
    return _write_engine_parquet_views(tables, ENGINE_B3_PARQUET_TABLES, processed_dir, db_path)


def write_auction_recovery_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist recovered official IPL auction Parquet tables and refresh DuckDB views."""
    return _write_engine_parquet_views(tables, AUCTION_RECOVERY_PARQUET_TABLES, processed_dir, db_path)


def write_engine_c_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine C (Franchise Intelligence) Parquet tables and refresh DuckDB views."""
    return _write_engine_parquet_views(tables, ENGINE_C_PARQUET_TABLES, processed_dir, db_path)


def write_engine_d_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine D (Squad Construction & Optimisation) Parquet tables and refresh DuckDB views."""
    return _write_engine_parquet_views(tables, ENGINE_D_PARQUET_TABLES, processed_dir, db_path)


def write_engine_e_outputs(
    tables: dict[str, pd.DataFrame],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    """Persist Engine E Parquet tables and refresh DuckDB views."""
    return _write_engine_parquet_views(tables, ENGINE_E_RECONCILIATION_TABLES, processed_dir, db_path)


def _write_engine_parquet_views(
    tables: dict[str, pd.DataFrame],
    allowed_tables: tuple[str, ...],
    processed_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Path]:
    p_dir = processed_dir or PROCESSED_DIR
    p_dir.mkdir(parents=True, exist_ok=True)
    target_db = db_path or (p_dir / "scout11.duckdb")

    written: dict[str, Path] = {}
    for table_name, df in tables.items():
        if table_name not in allowed_tables or df.empty:
            continue
        pq_path = p_dir / f"{table_name}.parquet"
        df.to_parquet(pq_path, index=False)
        written[table_name] = pq_path

    con = duckdb.connect(str(target_db))
    try:
        for table_name, pq_path in written.items():
            escaped = str(pq_path).replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_parquet('{escaped}');"
            )
    finally:
        con.close()

    return written

