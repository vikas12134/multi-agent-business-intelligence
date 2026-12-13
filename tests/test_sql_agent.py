"""Unit and integration tests for SQL tools and the SQL Agent."""

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import pytest

from agents.sql_agent import SQLAgent, SQLAgentResult
from database.db_manager import create_tables, get_engine, load_processed_data_to_db
from tools.sql_tools import (
    execute_sql_query_data,
    get_database_schema_data,
    validate_sql_query_data,
)


class ScriptedSQLMockLLM(BaseChatModel):
    """Mocked BaseChatModel returning scripted tool calls and final SQL explanations."""

    scripted_responses: list[AIMessage]
    call_index: int = 0
    seen_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-sql-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_messages.append(list(messages))
        idx = min(self.call_index, len(self.scripted_responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.scripted_responses[idx])])

    def bind_tools(self, tools: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda msgs: self.invoke(msgs))


@pytest.fixture()
def populated_engine(tmp_path: Path):
    """Create a temporary SQLite database populated with processed BI datasets."""
    db_path = tmp_path / "sql_agent_test.db"
    engine = get_engine(db_path)
    create_tables(engine)
    load_processed_data_to_db(engine, verbose=False)
    try:
        yield engine
    finally:
        engine.dispose()


def test_database_schema_retrieval(populated_engine) -> None:
    """Verify schema retrieval returns tables, columns, PKs, and FK relationships."""
    schema = get_database_schema_data(populated_engine)
    assert schema["available_tables"] == ["customers", "products", "sales"]
    assert "sales.customer_id -> customers.customer_id" in schema["relationships"]
    assert "sales.product_id -> products.product_id" in schema["relationships"]

    sales_cols = {c["name"] for c in schema["tables"]["sales"]["columns"]}
    assert {"transaction_id", "customer_id", "product_id", "total_revenue"}.issubset(sales_cols)

    with pytest.raises(ValueError, match="internal table"):
        get_database_schema_data(populated_engine, table_names=["sqlite_master"])

    with pytest.raises(ValueError, match="does not exist"):
        get_database_schema_data(populated_engine, table_names=["orders"])


def test_valid_select_join_and_aggregate_queries(populated_engine) -> None:
    """Verify valid SELECT, JOIN, GROUP BY, CTE, and aggregate queries execute cleanly."""
    simple = execute_sql_query_data(
        populated_engine,
        "SELECT product_id, product_name, unit_price FROM products ORDER BY unit_price DESC",
        max_rows=5,
    )
    assert simple["status"] == "success"
    assert simple["row_count"] == 5
    assert simple["truncated"] is True

    joined = execute_sql_query_data(
        populated_engine,
        """
        SELECT p.category,
               COUNT(s.transaction_id) AS txn_count,
               ROUND(SUM(s.total_revenue), 2) AS category_revenue
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        JOIN customers c ON s.customer_id = c.customer_id
        GROUP BY p.category
        ORDER BY category_revenue DESC
        """,
    )
    assert joined["status"] == "success"
    assert joined["row_count"] == 5
    total_rev = round(sum(row["category_revenue"] for row in joined["rows"]), 2)
    assert total_rev == 184615.21

    cte_query = execute_sql_query_data(
        populated_engine,
        """
        WITH regional_totals AS (
            SELECT region, ROUND(SUM(total_revenue), 2) AS revenue
            FROM sales
            GROUP BY region
        )
        SELECT region, revenue FROM regional_totals ORDER BY revenue DESC
        """,
    )
    assert cte_query["status"] == "success"
    assert cte_query["row_count"] == 4


def test_invalid_sql_syntax_and_unknown_references(populated_engine) -> None:
    """Verify syntax errors, unknown tables, and unknown columns are rejected."""
    for bad_sql in (
        "",
        "   ",
        "SELECT FROM sales",
        "SELECT * FROM nonexistent_table",
        "SELECT nonexistent_col FROM sales",
        "SELECT c.missing_col FROM customers c",
    ):
        with pytest.raises(ValueError):
            validate_sql_query_data(populated_engine, bad_sql)


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "DELETE FROM sales",
        "UPDATE products SET unit_price = 1.0",
        "DROP TABLE sales",
        "INSERT INTO products (product_id, product_name, category, unit_price) VALUES ('P99', 'X', 'Y', 1.0)",
        "ALTER TABLE sales ADD COLUMN hack TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(sales)",
        "ATTACH DATABASE 'evil.db' AS evil",
        "SELECT * FROM sales; DROP TABLE sales",
        "SELECT * FROM sales /* DROP TABLE sales */",
        "SELECT * FROM sales -- comment injection",
        "SELECT name FROM sqlite_master",
        "SELECT * FROM sales UNION SELECT name, '', '', 1, '', '', '' FROM sqlite_schema",
        "SELECT * FROM pragma_table_info('sales')",
    ],
)
def test_unsafe_statements_and_sql_injection_rejected(
    populated_engine, unsafe_sql: str
) -> None:
    """Verify write statements, multi-statements, comments, and injection attempts fail."""
    with pytest.raises(ValueError):
        execute_sql_query_data(populated_engine, unsafe_sql)


def test_result_limit_enforcement(populated_engine) -> None:
    """Verify default and explicit query result limits cap returned rows."""
    bounded = execute_sql_query_data(
        populated_engine,
        "SELECT transaction_id FROM sales",
        max_rows=10,
    )
    assert bounded["row_count"] == 10
    assert "LIMIT 10" in bounded["sql_query"]

    oversized = execute_sql_query_data(
        populated_engine,
        "SELECT transaction_id FROM sales LIMIT 500",
        max_rows=15,
    )
    assert oversized["row_count"] == 15
    assert "LIMIT 15" in oversized["sql_query"]


def test_sql_agent_workflow_with_mocked_llm(populated_engine) -> None:
    """Verify SQLAgent retrieves schema, runs validated SQL, and explains results."""
    step1_schema = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "get_database_schema",
                "args": {},
                "id": "call_schema_1",
                "type": "tool_call",
            }
        ],
    )
    step2_execute = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute_sql_query",
                "args": {
                    "query": (
                        "SELECT region, ROUND(SUM(total_revenue), 2) AS revenue "
                        "FROM sales GROUP BY region ORDER BY revenue DESC"
                    ),
                    "max_rows": 10,
                },
                "id": "call_exec_1",
                "type": "tool_call",
            }
        ],
    )
    step3_final = AIMessage(
        content=json.dumps(
            {
                "result_summary": "Returned regional revenue totals across 4 regions.",
                "explanation": "Sales revenue across all four regions totaled $184,615.21.",
            }
        )
    )

    mock_llm = ScriptedSQLMockLLM(
        scripted_responses=[step1_schema, step2_execute, step3_final]
    )
    agent = SQLAgent(llm=mock_llm, engine=populated_engine, max_rows=50)

    result = agent.answer_question("What is total revenue by region?")
    assert isinstance(result, SQLAgentResult)
    assert result.original_question == "What is total revenue by region?"
    assert result.execution_status == "success"
    assert result.row_count == 4
    assert result.tools_used == ["get_database_schema", "execute_sql_query"]
    assert "SELECT" in (result.generated_sql or "")
    assert "$184,615.21" in result.explanation
    assert "Generated SQL query:" in result.format_response()


def test_sql_agent_retries_on_syntax_error_and_stops_on_unsafe_limit(
    populated_engine,
) -> None:
    """Verify SQLAgent retries bad SQL once and halts cleanly if retries are exhausted."""
    bad_col_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute_sql_query",
                "args": {"query": "SELECT wrong_column FROM sales"},
                "id": "call_bad_sql",
                "type": "tool_call",
            }
        ],
    )
    fixed_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute_sql_query",
                "args": {"query": "SELECT COUNT(*) AS total_txns FROM sales"},
                "id": "call_fixed_sql",
                "type": "tool_call",
            }
        ],
    )
    final_ok = AIMessage(
        content=json.dumps(
            {
                "result_summary": "Counted 1000 transactions.",
                "explanation": "There are 1,000 sales transactions in the database.",
            }
        )
    )

    retry_llm = ScriptedSQLMockLLM(
        scripted_responses=[bad_col_call, fixed_call, final_ok]
    )
    retry_agent = SQLAgent(llm=retry_llm, engine=populated_engine, max_sql_retries=2)
    recovered = retry_agent.answer_question("How many sales transactions exist?")
    assert recovered.execution_status == "success"
    assert recovered.row_count == 1
    assert any(
        isinstance(m, ToolMessage) and "wrong_column" in m.content
        for m in retry_llm.seen_messages[1]
    )

    # Now test hitting retry limit on unsafe SQL.
    unsafe_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "execute_sql_query",
                "args": {"query": "DROP TABLE sales"},
                "id": "call_drop",
                "type": "tool_call",
            }
        ],
    )
    blocked_llm = ScriptedSQLMockLLM(
        scripted_responses=[unsafe_call, unsafe_call, unsafe_call]
    )
    blocked_agent = SQLAgent(llm=blocked_llm, engine=populated_engine, max_sql_retries=1)
    rejected = blocked_agent.answer_question("Delete the sales table.")
    assert rejected.execution_status == "rejected"
    assert "retry limit" in rejected.explanation.lower()

    with pytest.raises(ValueError, match="non-empty"):
        blocked_agent.answer_question("   ")
