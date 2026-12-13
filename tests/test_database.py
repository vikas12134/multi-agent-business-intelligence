"""Unit and integration tests for SQLite database integration."""

from pathlib import Path
import threading

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from database.db_manager import (
    create_tables,
    execute_read_only_query,
    get_engine,
    get_session,
    get_table_row_counts,
    get_table_schema,
    list_tables,
    load_processed_data_to_db,
)


@pytest.fixture()
def populated_db(tmp_path: Path):
    """Create a temporary SQLite DB, load processed datasets, and yield the engine."""
    db_path = tmp_path / "test_bi.db"
    engine = get_engine(db_path)
    create_tables(engine)
    load_processed_data_to_db(engine, verbose=False)
    try:
        yield engine
    finally:
        engine.dispose()


def test_all_tables_exist(populated_db) -> None:
    """Confirm customers, products, and sales tables are created."""
    tables = list_tables(populated_db)
    assert tables == ["customers", "products", "sales"]


def test_expected_records_inserted_and_idempotent(populated_db) -> None:
    """Confirm expected row counts and that re-loading does not duplicate rows."""
    counts = get_table_row_counts(populated_db)
    assert counts == {"customers": 100, "products": 30, "sales": 1000}

    # Re-run load to verify idempotency.
    load_processed_data_to_db(populated_db, verbose=False)
    counts_after = get_table_row_counts(populated_db)
    assert counts_after == {"customers": 100, "products": 30, "sales": 1000}


def test_foreign_key_relationships_and_enforcement(populated_db) -> None:
    """Verify foreign key metadata and runtime FK constraint enforcement."""
    sales_schema = get_table_schema(populated_db, "sales")
    fk_targets = {
        (tuple(fk["constrained_columns"]), fk["referred_table"], tuple(fk["referred_columns"]))
        for fk in sales_schema["foreign_keys"]
    }
    assert (("customer_id",), "customers", ("customer_id",)) in fk_targets
    assert (("product_id",), "products", ("product_id",)) in fk_targets

    orphan_df = execute_read_only_query(
        populated_db,
        """
        SELECT COUNT(*) AS orphan_count
        FROM sales s
        LEFT JOIN customers c ON s.customer_id = c.customer_id
        LEFT JOIN products p ON s.product_id = p.product_id
        WHERE c.customer_id IS NULL OR p.product_id IS NULL
        """,
    )
    assert int(orphan_df.loc[0, "orphan_count"]) == 0

    # Confirm inserting a sale with a non-existent customer_id fails FK enforcement.
    with pytest.raises((IntegrityError, RuntimeError)):
        with get_session(populated_db) as session:
            session.execute(
                text(
                    """
                    INSERT INTO sales (
                        transaction_id, customer_id, product_id, quantity,
                        transaction_date, region, payment_method, unit_price,
                        total_revenue, year, month, quarter, year_month,
                        day_of_week, is_weekend
                    ) VALUES (
                        'TXN-BAD', 'CUST-999', 'PROD-001', 1,
                        '2026-01-01', 'East', 'Credit Card', 10.0,
                        10.0, 2026, 1, 1, '2026-01', 'Thursday', 0
                    )
                    """
                )
            )


def test_read_only_select_queries_and_rejections(populated_db) -> None:
    """Verify safe SELECT queries return DataFrames and mutations are rejected."""
    df = execute_read_only_query(
        populated_db,
        """
        SELECT region, COUNT(*) AS txn_count, ROUND(SUM(total_revenue), 2) AS revenue
        FROM sales
        WHERE year = :year
        GROUP BY region
        ORDER BY revenue DESC
        """,
        params={"year": 2026},
    )
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert list(df.columns) == ["region", "txn_count", "revenue"]

    for unsafe_sql in (
        "INSERT INTO products VALUES ('PROD-999', 'Bad', 'Tech', 10.0)",
        "UPDATE products SET unit_price = 1.0",
        "DELETE FROM sales",
        "DROP TABLE sales",
        "SELECT * FROM products; DROP TABLE sales",
        "PRAGMA table_info(sales)",
        "SELECT * FROM products -- comment",
    ):
        with pytest.raises(ValueError):
            execute_read_only_query(populated_db, unsafe_sql)


def test_create_tables_idempotent_twice_and_concurrent(tmp_path: Path) -> None:
    """Confirm initializing DB twice and concurrently raises no errors and preserves rows."""
    db_path = tmp_path / "idempotent_bi.db"
    engine = get_engine(db_path)
    try:
        create_tables(engine)
        load_processed_data_to_db(engine, verbose=False)

        # Call create_tables a second and third time on an already-populated DB.
        create_tables(engine)
        create_tables(engine)

        assert list_tables(engine) == ["customers", "products", "sales"]
        assert get_table_row_counts(engine) == {
            "customers": 100,
            "products": 30,
            "sales": 1000,
        }
    finally:
        engine.dispose()

    # Concurrent table creation across multiple threads on a fresh SQLite DB.
    concurrent_db = tmp_path / "concurrent_bi.db"
    concurrent_engine = get_engine(concurrent_db)
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            create_tables(concurrent_engine)
        except Exception as exc:
            errors.append(exc)

    try:
        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert list_tables(concurrent_engine) == ["customers", "products", "sales"]
    finally:
        concurrent_engine.dispose()
