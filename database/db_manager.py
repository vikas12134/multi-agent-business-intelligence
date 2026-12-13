"""SQLite and SQLAlchemy database management and safe query utilities."""

from contextlib import contextmanager
from datetime import date
from pathlib import Path
import re
import threading
from typing import Any, Iterator, Mapping, Sequence

import pandas as pd
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    event,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from utils.data_loader import load_csv_dataset
from utils.data_processor import DEFAULT_PROCESSED_DATA_DIR, PROCESSED_FILENAMES


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "business_intelligence.db"

PROCESSED_SCHEMAS: dict[str, tuple[str, ...]] = {
    "customers": (
        "customer_id",
        "customer_name",
        "gender",
        "city",
        "signup_date",
        "signup_year",
    ),
    "products": (
        "product_id",
        "product_name",
        "category",
        "unit_price",
    ),
    "sales": (
        "transaction_id",
        "customer_id",
        "product_id",
        "quantity",
        "transaction_date",
        "region",
        "payment_method",
        "unit_price",
        "total_revenue",
        "year",
        "month",
        "quarter",
        "year_month",
        "day_of_week",
        "is_weekend",
    ),
}

FORBIDDEN_SQL_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
    }
)


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy ORM models."""


class Customer(Base):
    """Customer dimension table."""

    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_name: Mapped[str] = mapped_column(String(150), nullable=False)
    gender: Mapped[str] = mapped_column(String(32), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    signup_date: Mapped[date] = mapped_column(Date, nullable=False)
    signup_year: Mapped[int] = mapped_column(Integer, nullable=False)


class Product(Base):
    """Product catalog table."""

    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("unit_price > 0", name="ck_products_unit_price_positive"),
    )

    product_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(100), nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)


class Sale(Base):
    """Sales fact table linked to customers and products."""

    __tablename__ = "sales"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_sales_quantity_positive"),
        CheckConstraint("unit_price > 0", name="ck_sales_unit_price_positive"),
        CheckConstraint("total_revenue >= 0", name="ck_sales_total_revenue_non_negative"),
        CheckConstraint("month >= 1 AND month <= 12", name="ck_sales_month_valid"),
        CheckConstraint("quarter >= 1 AND quarter <= 4", name="ck_sales_quarter_valid"),
    )

    transaction_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("customers.customer_id", ondelete="RESTRICT", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    product_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("products.product_id", ondelete="RESTRICT", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    transaction_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    region: Mapped[str] = mapped_column(String(50), nullable=False)
    payment_method: Mapped[str] = mapped_column(String(50), nullable=False)
    unit_price: Mapped[float] = mapped_column(Float, nullable=False)
    total_revenue: Mapped[float] = mapped_column(Float, nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    month: Mapped[int] = mapped_column(Integer, nullable=False)
    quarter: Mapped[int] = mapped_column(Integer, nullable=False)
    year_month: Mapped[str] = mapped_column(String(7), nullable=False)
    day_of_week: Mapped[str] = mapped_column(String(16), nullable=False)
    is_weekend: Mapped[bool] = mapped_column(Boolean, nullable=False)


TABLE_MODELS: dict[str, type[Base]] = {
    "customers": Customer,
    "products": Product,
    "sales": Sale,
}

_DB_SCHEMA_LOCK = threading.Lock()


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine(db_path: Path | str | None = None) -> Engine:
    """Create and verify a SQLAlchemy SQLite engine."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if target_path.exists() and target_path.is_dir():
        raise IsADirectoryError(
            f"Database path points to a directory instead of a file: {target_path}"
        )

    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(
            f"sqlite:///{target_path.resolve()}",
            connect_args={"timeout": 30, "check_same_thread": False},
            future=True,
        )
        event.listen(engine, "connect", _enable_sqlite_foreign_keys)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except (OSError, SQLAlchemyError) as exc:
        raise RuntimeError(
            f"Failed to connect to SQLite database at '{target_path}': {exc}"
        ) from exc


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy session factory bound to ``engine``."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)


@contextmanager
def get_session(engine: Engine) -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session scope."""
    session_factory = get_session_factory(engine)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_tables(engine: Engine) -> None:
    """Idempotently create all relational BI tables without altering existing data."""
    with _DB_SCHEMA_LOCK:
        try:
            Base.metadata.create_all(bind=engine, checkfirst=True)
        except SQLAlchemyError as exc:
            if "already exists" not in str(exc).lower():
                raise RuntimeError(f"Failed to create database tables: {exc}") from exc

            # Handle cross-process creation races safely per table without dropping data.
            try:
                existing = set(inspect(engine).get_table_names())
                for table in Base.metadata.sorted_tables:
                    if table.name not in existing:
                        table.create(bind=engine, checkfirst=True)
            except SQLAlchemyError as retry_exc:
                if "already exists" not in str(retry_exc).lower():
                    raise RuntimeError(
                        f"Failed to create database tables: {retry_exc}"
                    ) from retry_exc


def _prepare_customers_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert customers DataFrame into typed dictionaries for insertion."""
    prepared = df.copy()
    prepared["signup_date"] = pd.to_datetime(prepared["signup_date"], errors="raise").dt.date
    prepared["signup_year"] = prepared["signup_year"].astype(int)
    for col in ("customer_id", "customer_name", "gender", "city"):
        prepared[col] = prepared[col].astype(str)
    return prepared.to_dict(orient="records")


def _prepare_products_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert products DataFrame into typed dictionaries for insertion."""
    prepared = df.copy()
    prepared["unit_price"] = prepared["unit_price"].astype(float)
    for col in ("product_id", "product_name", "category"):
        prepared[col] = prepared[col].astype(str)
    return prepared.to_dict(orient="records")


def _prepare_sales_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert sales DataFrame into typed dictionaries for insertion."""
    prepared = df.copy()
    prepared["transaction_date"] = pd.to_datetime(
        prepared["transaction_date"], errors="raise"
    ).dt.date
    for col in ("quantity", "year", "month", "quarter"):
        prepared[col] = prepared[col].astype(int)
    for col in ("unit_price", "total_revenue"):
        prepared[col] = prepared[col].astype(float)
    prepared["is_weekend"] = prepared["is_weekend"].astype(bool)
    for col in (
        "transaction_id",
        "customer_id",
        "product_id",
        "region",
        "payment_method",
        "year_month",
        "day_of_week",
    ):
        prepared[col] = prepared[col].astype(str)
    return prepared.to_dict(orient="records")


def _upsert_records_chunked(
    conn: Any,
    model: type[Base],
    records: Sequence[Mapping[str, Any]],
    chunk_size: int = 200,
) -> None:
    """Upsert rows into a SQLite table in chunks to prevent duplicate records."""
    if not records:
        return

    table = model.__table__
    pk_columns = [col.name for col in table.primary_key.columns]

    for start in range(0, len(records), chunk_size):
        chunk = list(records[start : start + chunk_size])
        stmt = sqlite_insert(table).values(chunk)
        update_columns = {
            col.name: getattr(stmt.excluded, col.name)
            for col in table.columns
            if col.name not in pk_columns
        }
        stmt = stmt.on_conflict_do_update(
            index_elements=pk_columns,
            set_=update_columns,
        )
        conn.execute(stmt)


def load_processed_data_to_db(
    engine: Engine,
    processed_dir: Path | str | None = None,
    filenames: Mapping[str, str] = PROCESSED_FILENAMES,
    chunk_size: int = 200,
    verbose: bool = True,
) -> dict[str, int]:
    """Load processed CSV datasets into SQLite tables idempotently in a transaction."""
    data_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DATA_DIR
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Processed data directory does not exist or is not a directory: {data_dir}"
        )

    customers_df = load_csv_dataset(
        data_dir / filenames["customers"], PROCESSED_SCHEMAS["customers"], "customers"
    )
    products_df = load_csv_dataset(
        data_dir / filenames["products"], PROCESSED_SCHEMAS["products"], "products"
    )
    sales_df = load_csv_dataset(
        data_dir / filenames["sales"], PROCESSED_SCHEMAS["sales"], "sales"
    )

    customers_records = _prepare_customers_records(customers_df)
    products_records = _prepare_products_records(products_df)
    sales_records = _prepare_sales_records(sales_df)

    try:
        with engine.begin() as conn:
            _upsert_records_chunked(conn, Customer, customers_records, chunk_size=chunk_size)
            _upsert_records_chunked(conn, Product, products_records, chunk_size=chunk_size)
            _upsert_records_chunked(conn, Sale, sales_records, chunk_size=chunk_size)
    except SQLAlchemyError as exc:
        raise RuntimeError(
            f"Database transaction failed while loading processed data: {exc}"
        ) from exc

    loaded_counts = {
        "customers": len(customers_records),
        "products": len(products_records),
        "sales": len(sales_records),
    }

    if verbose:
        print("\n==========================================")
        print("STEP 6: DATABASE LOAD SUMMARY")
        print("==========================================")
        for table_name, count in loaded_counts.items():
            print(f"  - Upserted {count} row(s) into '{table_name}'")

    return loaded_counts


def validate_read_only_sql(query: str) -> str:
    """Validate that a SQL query is a single read-only SELECT statement."""
    if not isinstance(query, str):
        raise ValueError("SQL query must be a string.")

    cleaned = query.strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not permitted in read-only queries.")

    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    # Strip quoted literals before checking for semicolons or forbidden keywords.
    unquoted = re.sub(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"", " ", cleaned)
    if ";" in unquoted:
        raise ValueError("Multiple SQL statements are not permitted.")

    tokens = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", unquoted.upper())
    if not tokens:
        raise ValueError("SQL query does not contain a valid SQL statement.")

    if tokens[0] not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Only SELECT queries are permitted in read-only mode (received '{tokens[0]}')."
        )

    if tokens[0] == "WITH" and "SELECT" not in tokens[1:]:
        raise ValueError("CTE queries must resolve to a SELECT statement.")

    forbidden_found = [tok for tok in tokens if tok in FORBIDDEN_SQL_KEYWORDS]
    if forbidden_found:
        raise ValueError(
            "Read-only query rejected due to forbidden keyword(s): "
            + ", ".join(sorted(set(forbidden_found)))
        )

    return cleaned


def execute_read_only_query(
    engine: Engine,
    query: str,
    params: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Execute a validated read-only SELECT query and return a Pandas DataFrame."""
    validated_query = validate_read_only_sql(query)

    try:
        with engine.connect() as conn:
            conn.execute(text("PRAGMA query_only = ON"))
            try:
                result = conn.execute(text(validated_query), dict(params or {}))
                rows = result.fetchall()
                columns = list(result.keys())
            finally:
                conn.execute(text("PRAGMA query_only = OFF"))
        return pd.DataFrame(rows, columns=columns)
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Read-only query execution failed: {exc}") from exc


def list_tables(engine: Engine) -> list[str]:
    """Return a sorted list of table names in the SQLite database."""
    try:
        return sorted(inspect(engine).get_table_names())
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Failed to list database tables: {exc}") from exc


def get_table_schema(engine: Engine, table_name: str) -> dict[str, Any]:
    """Retrieve column, primary-key, and foreign-key metadata for a table."""
    available_tables = set(list_tables(engine))
    if table_name not in available_tables:
        raise ValueError(
            f"Table '{table_name}' does not exist. Available tables: {sorted(available_tables)}"
        )

    try:
        inspector = inspect(engine)
        columns = [
            {
                "name": col["name"],
                "type": str(col["type"]),
                "nullable": bool(col["nullable"]),
                "default": col.get("default"),
            }
            for col in inspector.get_columns(table_name)
        ]
        pk = inspector.get_pk_constraint(table_name)
        fks = [
            {
                "constrained_columns": fk["constrained_columns"],
                "referred_table": fk["referred_table"],
                "referred_columns": fk["referred_columns"],
            }
            for fk in inspector.get_foreign_keys(table_name)
        ]
        return {
            "table_name": table_name,
            "columns": columns,
            "primary_key": pk.get("constrained_columns", []),
            "foreign_keys": fks,
        }
    except SQLAlchemyError as exc:
        raise RuntimeError(
            f"Failed to retrieve schema for table '{table_name}': {exc}"
        ) from exc


def get_table_row_counts(engine: Engine) -> dict[str, int]:
    """Return current row counts for all registered BI tables."""
    counts: dict[str, int] = {}
    try:
        with engine.connect() as conn:
            for table_name, model in TABLE_MODELS.items():
                count = conn.execute(select(func.count()).select_from(model)).scalar_one()
                counts[table_name] = int(count)
        return counts
    except SQLAlchemyError as exc:
        raise RuntimeError(f"Failed to retrieve table row counts: {exc}") from exc
