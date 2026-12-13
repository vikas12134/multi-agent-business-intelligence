"""SQL schema inspection, AST-based validation, and safe read-only query tools."""

import sqlite3
from typing import Any, Mapping

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from database.db_manager import get_table_schema, list_tables


DEFAULT_MAX_ROWS = 100
MAX_ALLOWED_ROWS = 1000

DISALLOWED_AST_NODES: tuple[type[exp.Expr], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Pragma,
    exp.Merge,
    exp.Cache,
    exp.LoadData,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
)

ALLOWED_SQLITE_AUTHORIZER_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)


class DatabaseSchemaInput(BaseModel):
    """Input schema for retrieving database tables and relationships."""

    table_names: list[str] | None = Field(
        default=None,
        description="Optional list of table names to inspect. Omit or pass None for all tables.",
    )


class SQLValidationInput(BaseModel):
    """Input schema for validating a SQLite read-only query."""

    query: str = Field(description="SQLite SELECT query to validate.")
    max_rows: int = Field(
        default=DEFAULT_MAX_ROWS,
        ge=1,
        le=MAX_ALLOWED_ROWS,
        description="Maximum number of rows allowed (1 to 1000).",
    )


class SQLQueryInput(BaseModel):
    """Input schema for validating and executing a read-only SQLite query."""

    query: str = Field(description="SQLite SELECT query to validate and execute.")
    max_rows: int = Field(
        default=DEFAULT_MAX_ROWS,
        ge=1,
        le=MAX_ALLOWED_ROWS,
        description="Maximum number of rows to return (1 to 1000).",
    )


def _load_schema_catalog(engine: Engine) -> dict[str, dict[str, Any]]:
    """Load schemas for all non-internal tables in the SQLite database."""
    tables = [
        name for name in list_tables(engine) if not name.lower().startswith("sqlite_")
    ]
    return {name: get_table_schema(engine, name) for name in tables}


def get_database_schema_data(
    engine: Engine,
    table_names: list[str] | None = None,
) -> dict[str, Any]:
    """Return available tables, column definitions, primary keys, and foreign keys."""
    catalog = _load_schema_catalog(engine)

    if table_names is not None:
        selected: dict[str, dict[str, Any]] = {}
        lower_lookup = {name.lower(): name for name in catalog}
        for requested in table_names:
            cleaned = requested.strip()
            if cleaned.lower().startswith("sqlite_"):
                raise ValueError(
                    f"Access to SQLite internal table '{requested}' is not permitted."
                )
            matched = lower_lookup.get(cleaned.lower())
            if matched is None:
                raise ValueError(
                    f"Table '{requested}' does not exist. Available tables: {sorted(catalog.keys())}"
                )
            selected[matched] = catalog[matched]
    else:
        selected = catalog

    relationships: list[str] = []
    for table_name, schema_info in selected.items():
        for fk in schema_info["foreign_keys"]:
            src_cols = ", ".join(fk["constrained_columns"])
            dst_cols = ", ".join(fk["referred_columns"])
            relationships.append(
                f"{table_name}.{src_cols} -> {fk['referred_table']}.{dst_cols}"
            )

    return {
        "available_tables": sorted(catalog.keys()),
        "tables": selected,
        "relationships": relationships,
    }


def _contains_sql_comments(query: str) -> bool:
    """Detect SQL comments outside single/double-quoted string literals."""
    in_single = False
    in_double = False
    idx = 0
    length = len(query)

    while idx < length:
        ch = query[idx]
        nxt = query[idx + 1] if idx + 1 < length else ""

        if ch == "'" and not in_double:
            if in_single and nxt == "'":
                idx += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            if in_double and nxt == '"':
                idx += 2
                continue
            in_double = not in_double
        elif not in_single and not in_double:
            if (ch == "-" and nxt == "-") or (ch == "/" and nxt == "*"):
                return True
        idx += 1

    return False


def _extract_projected_columns(select_expr: exp.Select) -> set[str]:
    """Extract output column names/aliases from a SELECT projection list."""
    projected: set[str] = set()
    for item in select_expr.expressions:
        if isinstance(item, exp.Alias):
            projected.add(item.alias.lower())
        elif isinstance(item, exp.Column):
            projected.add(item.name.lower())
    return projected


def _collect_cte_columns(tree: exp.Expr) -> dict[str, set[str]]:
    """Map CTE alias names (lowercase) to their projected column names (lowercase)."""
    cte_columns: dict[str, set[str]] = {}
    for cte in tree.find_all(exp.CTE):
        cte_name = cte.alias_or_name.lower()
        cols: set[str] = set()
        if isinstance(cte.this, exp.Select):
            cols.update(_extract_projected_columns(cte.this))
        elif isinstance(cte.this, exp.SetOperation):
            left = cte.this.left
            if isinstance(left, exp.Select):
                cols.update(_extract_projected_columns(left))
        cte_columns[cte_name] = cols
    return cte_columns


def _validate_ast_tables_and_columns(
    tree: exp.Expr,
    catalog: Mapping[str, dict[str, Any]],
) -> None:
    """Validate all referenced tables and columns against the real DB schema."""
    table_columns: dict[str, set[str]] = {
        table_name.lower(): {col["name"].lower() for col in info["columns"]}
        for table_name, info in catalog.items()
    }
    cte_columns = _collect_cte_columns(tree)
    cte_names = set(cte_columns.keys())

    # Reject pragma_* or sqlite_* table-valued functions.
    for func_node in tree.find_all(exp.Anonymous):
        func_name = func_node.name.lower()
        if func_name.startswith(("sqlite_", "pragma_")):
            raise ValueError(
                f"Access to SQLite internal function '{func_node.name}' is not permitted."
            )

    # Validate every table reference across the AST.
    for table_node in tree.find_all(exp.Table):
        raw_name = table_node.name
        schema_db = (table_node.db or "").lower()
        lowered_name = raw_name.lower()

        if lowered_name.startswith("sqlite_") or schema_db in {"sqlite_master", "sqlite_temp_master"}:
            raise ValueError(
                f"Access to SQLite internal table '{raw_name}' is not permitted."
            )
        if lowered_name.startswith("pragma_"):
            raise ValueError(
                f"Access to SQLite PRAGMA virtual table '{raw_name}' is not permitted."
            )
        if schema_db and schema_db != "main":
            raise ValueError(
                f"Cross-database or attached schema references ('{schema_db}') are not permitted."
            )

        if lowered_name not in cte_names and lowered_name not in table_columns:
            raise ValueError(
                f"Unknown table '{raw_name}'. Available tables: {sorted(catalog.keys())}"
            )

    # Validate column references per SELECT scope so aliases & CTEs resolve accurately.
    for select_node in tree.find_all(exp.Select):
        if not select_node.expressions:
            raise ValueError(
                "Invalid SQL syntax: SELECT clause must specify at least one column or expression."
            )
        alias_to_cols: dict[str, set[str]] = {}
        available_unqualified: set[str] = set()
        has_opaque_subquery = False

        # Collect tables/CTEs/subqueries visible in FROM and JOINs of this SELECT.
        sources: list[exp.Expr] = []
        from_clause = select_node.args.get("from_")
        if from_clause is not None and from_clause.this is not None:
            sources.append(from_clause.this)
        for join_clause in select_node.args.get("joins") or []:
            if join_clause.this is not None:
                sources.append(join_clause.this)

        for source in sources:
            if isinstance(source, exp.Table):
                src_name = source.name.lower()
                alias = (source.alias_or_name or src_name).lower()
                cols = table_columns.get(src_name) or cte_columns.get(src_name) or set()
                alias_to_cols[alias] = cols
                alias_to_cols[src_name] = cols
                available_unqualified.update(cols)
            elif isinstance(source, exp.Subquery):
                sub_alias = source.alias_or_name.lower() if source.alias_or_name else ""
                if isinstance(source.this, exp.Select):
                    sub_cols = _extract_projected_columns(source.this)
                    # If subquery uses SELECT *, defer wildcard column check to inner scope.
                    if any(isinstance(e, exp.Star) for e in source.this.expressions):
                        has_opaque_subquery = True
                else:
                    sub_cols = set()
                    has_opaque_subquery = True
                if sub_alias:
                    alias_to_cols[sub_alias] = sub_cols
                available_unqualified.update(sub_cols)

        # Include CTEs & outer-scope aliases when checking correlated or ORDER BY/GROUP BY expressions.
        select_aliases = {
            item.alias.lower()
            for item in select_node.expressions
            if isinstance(item, exp.Alias)
        }
        all_known_columns = set(available_unqualified) | select_aliases

        # Walk expressions directly belonging to this SELECT (excluding nested child SELECTs).
        for col_node in select_node.find_all(exp.Column):
            if col_node.find_ancestor(exp.Select) is not select_node:
                continue

            col_name = col_node.name.lower()
            qualifier = (col_node.table or "").lower()

            if qualifier:
                if qualifier not in alias_to_cols:
                    # Allow correlated references to an outer table alias if one exists.
                    parent_select = select_node.find_ancestor(exp.Select)
                    if parent_select is not None:
                        continue
                    raise ValueError(
                        f"Unknown table or alias '{col_node.table}' for column '{col_node.name}'."
                    )
                known_cols = alias_to_cols[qualifier]
                if known_cols and col_name not in known_cols and not has_opaque_subquery:
                    raise ValueError(
                        f"Column '{col_node.name}' does not exist in '{col_node.table}'. "
                        f"Available columns: {sorted(known_cols)}"
                    )
            else:
                if not has_opaque_subquery and available_unqualified and col_name not in all_known_columns:
                    # Check if column could belong to an enclosing query (correlated subquery).
                    if select_node.find_ancestor(exp.Select) is not None:
                        continue
                    raise ValueError(
                        f"Unknown column '{col_node.name}'. "
                        f"Available columns: {sorted(available_unqualified)}"
                    )


def _apply_result_limit(tree: exp.Expr, max_rows: int) -> exp.Expr:
    """Ensure the outermost query enforces a result limit <= ``max_rows``."""
    limited = tree.copy()
    existing_limit = limited.args.get("limit")
    if isinstance(existing_limit, exp.Limit) and isinstance(
        existing_limit.expression, exp.Literal
    ):
        try:
            requested_limit = int(existing_limit.expression.this)
            effective_limit = max(1, min(requested_limit, max_rows))
        except ValueError:
            effective_limit = max_rows
    else:
        effective_limit = max_rows

    limited.set("limit", exp.Limit(expression=exp.Literal.number(effective_limit)))
    return limited


def validate_sql_query_data(
    engine: Engine,
    query: str,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Parse, validate, and normalize a read-only SQLite SELECT query using sqlglot."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("SQL query must be a non-empty string.")

    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not (1 <= max_rows <= MAX_ALLOWED_ROWS):
        raise ValueError(
            f"max_rows must be an integer between 1 and {MAX_ALLOWED_ROWS} (got {max_rows})."
        )

    if _contains_sql_comments(query):
        raise ValueError("SQL comments (-- or /* */) are not permitted.")

    try:
        expressions = sqlglot.parse(
            query, read="sqlite", error_level=sqlglot.ErrorLevel.RAISE
        )
    except ParseError as exc:
        raise ValueError(f"Invalid SQL syntax: {exc}") from exc

    expressions = [expr for expr in expressions if expr is not None]
    if len(expressions) != 1:
        raise ValueError(
            f"Only a single SQL SELECT statement is permitted (found {len(expressions)})."
        )

    tree = expressions[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise ValueError(
            f"Only read-only SELECT queries are permitted (received {type(tree).__name__})."
        )

    for node in tree.walk():
        if isinstance(node, DISALLOWED_AST_NODES):
            raise ValueError(
                f"Unsafe SQL operation '{type(node).__name__}' is not permitted."
            )

    if isinstance(tree, exp.SetOperation):
        # Ensure all branches of UNION/INTERSECT/EXCEPT are SELECT statements.
        for select_or_set in (tree.left, tree.right):
            if not isinstance(select_or_set, (exp.Select, exp.SetOperation)):
                raise ValueError("Compound queries may only combine SELECT statements.")

    catalog = _load_schema_catalog(engine)
    _validate_ast_tables_and_columns(tree, catalog)

    bounded_tree = _apply_result_limit(tree, max_rows=max_rows)
    canonical_sql = bounded_tree.sql(dialect="sqlite")
    effective_limit = int(bounded_tree.args["limit"].expression.this)
    probe_sql = _apply_result_limit(tree, max_rows=effective_limit + 1).sql(
        dialect="sqlite"
    )

    return {
        "valid": True,
        "validated_sql": canonical_sql,
        "probe_sql": probe_sql,
        "effective_limit": effective_limit,
        "max_rows": max_rows,
        "referenced_tables": sorted(
            {
                t.name
                for t in bounded_tree.find_all(exp.Table)
                if t.name.lower() not in {c.alias_or_name.lower() for c in bounded_tree.find_all(exp.CTE)}
            }
        ),
    }


def _sqlite_read_only_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    _db_name: str | None,
    _trigger_name: str | None,
) -> int:
    """SQLite authorizer callback permitting only read-only SELECT operations."""
    if action_code not in ALLOWED_SQLITE_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_DENY

    if action_code == sqlite3.SQLITE_READ and arg1:
        if arg1.lower().startswith("sqlite_"):
            return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


def execute_sql_query_data(
    engine: Engine,
    query: str,
    params: Mapping[str, Any] | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict[str, Any]:
    """Validate and execute a read-only SQLite SELECT query safely."""
    validation = validate_sql_query_data(engine=engine, query=query, max_rows=max_rows)
    validated_sql = validation["validated_sql"]
    probe_sql = validation["probe_sql"]
    effective_limit = int(validation["effective_limit"])

    try:
        with engine.connect() as conn:
            conn.execute(text("PRAGMA query_only = ON"))
            raw_conn = getattr(conn.connection, "driver_connection", None)
            if raw_conn is not None and hasattr(raw_conn, "set_authorizer"):
                raw_conn.set_authorizer(_sqlite_read_only_authorizer)
            try:
                result = conn.execute(text(probe_sql), dict(params or {}))
                fetched_rows = result.fetchmany(effective_limit + 1)
                columns = list(result.keys())
            finally:
                if raw_conn is not None and hasattr(raw_conn, "set_authorizer"):
                    raw_conn.set_authorizer(None)
                conn.execute(text("PRAGMA query_only = OFF"))
    except SQLAlchemyError as exc:
        raise RuntimeError(f"SQL query execution failed: {exc}") from exc

    truncated = len(fetched_rows) > effective_limit
    bounded_rows = fetched_rows[:effective_limit]
    records = [dict(zip(columns, row)) for row in bounded_rows]

    return {
        "status": "success",
        "sql_query": validated_sql,
        "columns": columns,
        "row_count": len(records),
        "truncated": truncated,
        "rows": records,
    }


def _format_sql_tool_error(exc: Exception) -> str:
    """Format validation or execution errors cleanly without exposing system paths."""
    return f"SQL tool error: {exc}"


def create_sql_tools(
    engine: Engine,
    default_max_rows: int = DEFAULT_MAX_ROWS,
) -> list[BaseTool]:
    """Create LangChain tools for schema inspection, SQL validation, and query execution."""

    def _get_database_schema(table_names: list[str] | None = None) -> dict[str, Any]:
        return get_database_schema_data(engine=engine, table_names=table_names)

    def _validate_sql_query(
        query: str, max_rows: int = default_max_rows
    ) -> dict[str, Any]:
        return validate_sql_query_data(engine=engine, query=query, max_rows=max_rows)

    def _execute_sql_query(
        query: str, max_rows: int = default_max_rows
    ) -> dict[str, Any]:
        return execute_sql_query_data(engine=engine, query=query, max_rows=max_rows)

    return [
        StructuredTool.from_function(
            func=_get_database_schema,
            name="get_database_schema",
            description=(
                "Retrieve available SQLite tables, column names, data types, primary keys, "
                "and foreign key relationships. Always call this before writing SQL."
            ),
            args_schema=DatabaseSchemaInput,
            handle_tool_error=_format_sql_tool_error,
        ),
        StructuredTool.from_function(
            func=_validate_sql_query,
            name="validate_sql_query",
            description=(
                "Validate a SQLite read-only SELECT query against the actual database schema "
                "and security rules before executing it."
            ),
            args_schema=SQLValidationInput,
            handle_tool_error=_format_sql_tool_error,
        ),
        StructuredTool.from_function(
            func=_execute_sql_query,
            name="execute_sql_query",
            description=(
                "Validate and execute a read-only SQLite SELECT query with row-limit "
                "enforcement, returning structured rows and column metadata."
            ),
            args_schema=SQLQueryInput,
            handle_tool_error=_format_sql_tool_error,
        ),
    ]
