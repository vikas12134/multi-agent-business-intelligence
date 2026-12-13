"""Unit and integration tests for analytical tools and the Data Analyst Agent."""

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import pandas as pd
import pytest

from agents.data_analyst_agent import AnalysisResult, DataAnalystAgent
from tools.analysis_tools import (
    ANALYSIS_TOOLS,
    analyze_data_quality_data,
    analyze_monthly_trends_data,
    analyze_sales_performance_data,
    compute_statistical_analysis_data,
    create_analysis_tools,
    get_dataset_overview_data,
)


class ScriptedToolCallingLLM(BaseChatModel):
    """Minimal mocked BaseChatModel that returns scripted tool calls and responses."""

    scripted_responses: list[AIMessage]
    call_index: int = 0
    seen_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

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


def test_dataset_overview_tool() -> None:
    """Verify dataset overview returns shapes, columns, and dtypes."""
    overview = get_dataset_overview_data("all")
    assert set(overview["datasets"].keys()) == {"customers", "products", "sales"}
    assert overview["datasets"]["customers"]["rows"] == 100
    assert overview["datasets"]["products"]["rows"] == 30
    assert overview["datasets"]["sales"]["rows"] == 1000
    assert "total_revenue" in overview["datasets"]["sales"]["column_names"]


def test_data_quality_tool_clean_and_dirty(tmp_path: Path) -> None:
    """Verify data quality reporting on both clean and dirty datasets."""
    clean_report = analyze_data_quality_data("all")
    assert clean_report["overall_passed"] is True
    assert clean_report["total_issues"] == 0

    # Create temporary processed CSVs with intentional quality issues.
    pd.DataFrame(
        {
            "customer_id": ["CUST-001", "CUST-001"],
            "customer_name": ["Alice", "Alice Dup"],
            "gender": ["Female", None],
            "city": ["Austin", "Boston"],
            "signup_date": ["2024-01-01", "2024-02-01"],
            "signup_year": [2024, 2024],
        }
    ).to_csv(tmp_path / "customers_cleaned.csv", index=False)

    pd.DataFrame(
        {
            "product_id": ["PROD-001"],
            "product_name": ["Monitor"],
            "category": ["Electronics"],
            "unit_price": [0.0],
        }
    ).to_csv(tmp_path / "products_cleaned.csv", index=False)

    pd.DataFrame(
        {
            "transaction_id": ["TXN-1"],
            "customer_id": ["CUST-999"],
            "product_id": ["PROD-001"],
            "quantity": [-2],
            "transaction_date": ["2026-01-15"],
            "region": ["East"],
            "payment_method": ["Credit Card"],
            "unit_price": [0.0],
            "total_revenue": [0.0],
            "year": [2026],
            "month": [1],
            "quarter": [1],
            "year_month": ["2026-01"],
            "day_of_week": ["Thursday"],
            "is_weekend": [False],
        }
    ).to_csv(tmp_path / "sales_cleaned.csv", index=False)

    dirty_report = analyze_data_quality_data("all", processed_dir=tmp_path)
    assert dirty_report["overall_passed"] is False
    assert dirty_report["total_issues"] >= 4
    assert dirty_report["per_dataset_details"]["customers"]["business_key_duplicates"] == 1


def test_statistical_analysis_tool() -> None:
    """Verify descriptive statistics on numerical columns."""
    stats = compute_statistical_analysis_data("sales", "total_revenue")
    assert stats["count"] == 1000
    assert stats["sum"] == 184615.21
    assert stats["min"] > 0
    assert stats["max"] >= stats["median"] >= stats["min"]
    assert stats["std"] > 0


def test_sales_and_trend_analysis_tools() -> None:
    """Verify sales KPIs, category/region comparisons, and monthly trends."""
    sales_summary = analyze_sales_performance_data(top_n=3)
    assert sales_summary["total_revenue"] == 184615.21
    assert sales_summary["total_transactions"] == 1000
    assert sales_summary["total_units_sold"] > 1000
    assert len(sales_summary["top_products"]) == 3
    assert len(sales_summary["category_breakdown"]) == 5
    assert len(sales_summary["regional_comparison"]) == 4

    east_electronics = analyze_sales_performance_data(
        region="east", category="electronics", top_n=2
    )
    assert east_electronics["filters"] == {"region": "East", "category": "Electronics"}
    assert 0 < east_electronics["total_revenue"] < sales_summary["total_revenue"]

    trends = analyze_monthly_trends_data()
    assert trends["total_months"] == 12
    assert trends["monthly_trends"][0]["mom_revenue_change"] is None
    assert trends["highest_revenue_month"]["revenue"] >= trends["lowest_revenue_month"]["revenue"]


def test_invalid_tool_inputs() -> None:
    """Verify invalid tool parameters raise clear ValueErrors."""
    with pytest.raises(ValueError, match="Invalid dataset_name"):
        get_dataset_overview_data("orders")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="does not exist"):
        compute_statistical_analysis_data("sales", "nonexistent_col")

    with pytest.raises(ValueError, match="not numerical"):
        compute_statistical_analysis_data("sales", "region")

    with pytest.raises(ValueError, match="Invalid region"):
        analyze_sales_performance_data(region="Atlantis")

    with pytest.raises(ValueError, match="Invalid category"):
        analyze_sales_performance_data(category="Groceries")

    with pytest.raises(ValueError, match="top_n"):
        analyze_sales_performance_data(top_n=0)

    with pytest.raises(ValueError, match="Available years"):
        analyze_monthly_trends_data(year=1999)


def test_agent_tool_calling_integration_with_mock_llm() -> None:
    """Verify DataAnalystAgent executes real tools via mocked LLM tool calls."""
    first_ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "sales_analysis",
                "args": {"top_n": 3},
                "id": "call_sales_1",
                "type": "tool_call",
            },
            {
                "name": "trend_analysis",
                "args": {},
                "id": "call_trend_1",
                "type": "tool_call",
            },
        ],
    )
    final_ai = AIMessage(
        content=json.dumps(
            {
                "question_understood": "What are overall sales totals and monthly revenue extremes?",
                "key_findings": [
                    "Total revenue is $184,615.21 USD across 1,000 transactions.",
                    "12 months of sales data were analyzed.",
                ],
                "final_explanation": (
                    "Across all 1,000 transactions, total sales revenue reached $184,615.21 USD."
                ),
            }
        )
    )

    mock_llm = ScriptedToolCallingLLM(scripted_responses=[first_ai, final_ai])
    agent = DataAnalystAgent(llm=mock_llm, tools=ANALYSIS_TOOLS)

    result = agent.analyze("What is our total revenue and monthly trend?")
    assert isinstance(result, AnalysisResult)
    assert result.tools_used == ["sales_analysis", "trend_analysis"]
    assert "$184,615.21" in result.final_explanation
    assert "Question understood:" in result.format_response()

    # Confirm actual ToolMessages containing real computed tool output reached the LLM.
    second_turn_messages = mock_llm.seen_messages[1]
    tool_messages = [m for m in second_turn_messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    sales_payload = json.loads(tool_messages[0].content)
    assert sales_payload["total_revenue"] == 184615.21


def test_agent_handles_invalid_tool_call_and_empty_question() -> None:
    """Verify agent gracefully feeds tool errors back and rejects blank questions."""
    bad_tool_ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "statistical_analysis",
                "args": {"dataset_name": "sales", "column_name": "missing_col"},
                "id": "call_bad_1",
                "type": "tool_call",
            }
        ],
    )
    recovery_ai = AIMessage(
        content=json.dumps(
            {
                "question_understood": "Analyze missing_col in sales.",
                "key_findings": [
                    "The requested column 'missing_col' does not exist in the sales dataset."
                ],
                "final_explanation": (
                    "Insufficient data: column 'missing_col' is not present in 'sales'."
                ),
            }
        )
    )

    mock_llm = ScriptedToolCallingLLM(scripted_responses=[bad_tool_ai, recovery_ai])
    agent = DataAnalystAgent(llm=mock_llm, tools=create_analysis_tools())

    result = agent.analyze("Analyze missing_col in sales.")
    assert result.tools_used == ["statistical_analysis"]
    assert "missing_col" in result.final_explanation

    with pytest.raises(ValueError, match="non-empty"):
        agent.analyze("   ")
