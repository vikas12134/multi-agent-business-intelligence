"""Unit and integration tests for business insights tools and BusinessInsightsAgent."""

from datetime import date
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
import pytest

from agents.business_insights_agent import (
    BusinessInsightsAgent,
    BusinessInsightsReport,
)
from database.db_manager import (
    Customer,
    Product,
    Sale,
    create_tables,
    get_engine,
    get_session,
    load_processed_data_to_db,
)
from tools.insights_tools import (
    analyze_business_kpis_data,
    analyze_customer_performance_data,
    analyze_product_performance_data,
    analyze_revenue_performance_data,
    analyze_trends_and_anomalies_data,
)


class ScriptedInsightsMockLLM(BaseChatModel):
    """Mocked BaseChatModel returning scripted tool calls and structured JSON reports."""

    scripted_responses: list[AIMessage]
    call_index: int = 0
    seen_messages: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-insights-mock"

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
    db_path = tmp_path / "insights_test.db"
    engine = get_engine(db_path)
    create_tables(engine)
    load_processed_data_to_db(engine, verbose=False)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def empty_engine(tmp_path: Path):
    """Create an empty temporary SQLite database with tables but zero rows."""
    db_path = tmp_path / "empty_insights_test.db"
    engine = get_engine(db_path)
    create_tables(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def synthetic_anomaly_engine(tmp_path: Path):
    """Create a DB with an intentional monthly spike, declining customer, and zero-sale product."""
    db_path = tmp_path / "anomaly_test.db"
    engine = get_engine(db_path)
    create_tables(engine)

    with get_session(engine) as session:
        session.add_all(
            [
                Customer(
                    customer_id="C1",
                    customer_name="Alice Loyal",
                    gender="Female",
                    city="Boston",
                    signup_date=date(2025, 1, 1),
                    signup_year=2025,
                ),
                Customer(
                    customer_id="C2",
                    customer_name="Bob Declining",
                    gender="Male",
                    city="Austin",
                    signup_date=date(2025, 1, 1),
                    signup_year=2025,
                ),
                Product(
                    product_id="P1",
                    product_name="Core Laptop",
                    category="Electronics",
                    unit_price=1000.0,
                ),
                Product(
                    product_id="P2",
                    product_name="Unsold Desk",
                    category="Furniture",
                    unit_price=500.0,
                ),
            ]
        )
        session.flush()
        session.add_all(
            [
                # Early period: Bob buys twice ($2000), then stops in recent months.
                Sale(
                    transaction_id="T1",
                    customer_id="C2",
                    product_id="P1",
                    quantity=1,
                    transaction_date=date(2026, 1, 10),
                    region="South",
                    payment_method="Credit Card",
                    unit_price=1000.0,
                    total_revenue=1000.0,
                    year=2026,
                    month=1,
                    quarter=1,
                    year_month="2026-01",
                    day_of_week="Saturday",
                    is_weekend=True,
                ),
                Sale(
                    transaction_id="T2",
                    customer_id="C2",
                    product_id="P1",
                    quantity=1,
                    transaction_date=date(2026, 1, 20),
                    region="South",
                    payment_method="Credit Card",
                    unit_price=1000.0,
                    total_revenue=1000.0,
                    year=2026,
                    month=1,
                    quarter=1,
                    year_month="2026-01",
                    day_of_week="Tuesday",
                    is_weekend=False,
                ),
                Sale(
                    transaction_id="T3",
                    customer_id="C1",
                    product_id="P1",
                    quantity=2,
                    transaction_date=date(2026, 2, 15),
                    region="East",
                    payment_method="Credit Card",
                    unit_price=1000.0,
                    total_revenue=2000.0,
                    year=2026,
                    month=2,
                    quarter=1,
                    year_month="2026-02",
                    day_of_week="Sunday",
                    is_weekend=True,
                ),
                Sale(
                    transaction_id="T4",
                    customer_id="C1",
                    product_id="P1",
                    quantity=2,
                    transaction_date=date(2026, 3, 15),
                    region="East",
                    payment_method="Credit Card",
                    unit_price=1000.0,
                    total_revenue=2000.0,
                    year=2026,
                    month=3,
                    quarter=1,
                    year_month="2026-03",
                    day_of_week="Sunday",
                    is_weekend=True,
                ),
                # Month 4 spike: $10,000 vs $2,000 baseline
                Sale(
                    transaction_id="T5",
                    customer_id="C1",
                    product_id="P1",
                    quantity=10,
                    transaction_date=date(2026, 4, 15),
                    region="East",
                    payment_method="Bank Transfer",
                    unit_price=1000.0,
                    total_revenue=10000.0,
                    year=2026,
                    month=4,
                    quarter=2,
                    year_month="2026-04",
                    day_of_week="Wednesday",
                    is_weekend=False,
                ),
            ]
        )

    try:
        yield engine
    finally:
        engine.dispose()


def test_revenue_regional_and_kpi_analysis(populated_engine) -> None:
    """Verify revenue performance, regional/category shares, and KPI calculations."""
    rev = analyze_revenue_performance_data(populated_engine, top_n=5)
    assert rev["has_data"] is True
    assert rev["total_revenue"] == 184615.21
    assert rev["period_comparison"]["months_available"] == 12
    assert len(rev["regional_performance"]) == 4
    assert rev["high_performing_region"]["revenue"] >= rev["underperforming_region"]["revenue"]
    assert len(rev["category_performance"]) == 5
    assert rev["top_category"]["revenue"] >= rev["bottom_category"]["revenue"]

    kpis = analyze_business_kpis_data(populated_engine)
    assert kpis["has_data"] is True
    assert kpis["total_revenue"] == 184615.21
    assert kpis["total_transactions"] == 1000
    assert kpis["average_transaction_value"] == 184.62


def test_customer_and_product_performance_including_declines_and_unsold(
    populated_engine, synthetic_anomaly_engine
) -> None:
    """Verify customer spend/frequency, declining customers, and product rankings."""
    cust = analyze_customer_performance_data(populated_engine, top_n=5)
    assert cust["has_data"] is True
    assert cust["active_customers"] == 100
    assert cust["average_purchase_frequency"] == 10.0
    assert len(cust["high_value_customers"]) == 5
    assert cust["declining_activity_available"] is True

    prod = analyze_product_performance_data(populated_engine, top_n=5)
    assert prod["has_data"] is True
    assert prod["total_catalog_products"] == 30
    assert len(prod["best_selling_by_revenue"]) == 5
    assert len(prod["low_performing_products"]) == 5

    # Verify synthetic DB catches Bob Declining and Unsold Desk.
    syn_cust = analyze_customer_performance_data(synthetic_anomaly_engine, top_n=5)
    assert syn_cust["declining_customers_count"] == 1
    assert syn_cust["declining_customers"][0]["customer_id"] == "C2"

    syn_prod = analyze_product_performance_data(synthetic_anomaly_engine, top_n=5)
    assert len(syn_prod["zero_sale_products"]) == 1
    assert syn_prod["zero_sale_products"][0]["product_id"] == "P2"


def test_trend_and_anomaly_detection(
    populated_engine, synthetic_anomaly_engine
) -> None:
    """Verify monthly trend tracking and anomaly flagging on unusual fluctuations."""
    trends = analyze_trends_and_anomalies_data(populated_engine)
    assert trends["has_data"] is True
    assert trends["months_analyzed"] == 12
    assert trends["peak_month"]["revenue"] >= trends["trough_month"]["revenue"]

    syn_trends = analyze_trends_and_anomalies_data(
        synthetic_anomaly_engine, z_threshold=1.2, mom_pct_threshold=50.0
    )
    assert syn_trends["anomalies_detected"] >= 1
    anomaly_months = {a["year_month"]: a for a in syn_trends["anomalies"]}
    assert "2026-04" in anomaly_months
    assert anomaly_months["2026-04"]["direction"] == "spike"


def test_insufficient_data_handling(empty_engine, tmp_path: Path) -> None:
    """Verify tools and agent handle empty and single-month DBs gracefully."""
    assert analyze_business_kpis_data(empty_engine)["has_data"] is False
    assert analyze_revenue_performance_data(empty_engine)["has_data"] is False
    assert analyze_customer_performance_data(empty_engine)["has_data"] is False
    assert analyze_product_performance_data(empty_engine)["has_data"] is False
    assert analyze_trends_and_anomalies_data(empty_engine)["has_data"] is False

    # Empty DB should return an honest insufficient-data report without calling LLM.
    mock_llm = ScriptedInsightsMockLLM(scripted_responses=[])
    agent = BusinessInsightsAgent(llm=mock_llm, engine=empty_engine)
    report = agent.generate_insights("Why did revenue drop?")
    assert "Insufficient data" in report.sections["Executive Summary"]
    assert report.key_numerical_findings == [
        "Total transactions: 0",
        "Total revenue: $0.00 USD",
    ]
    assert mock_llm.call_index == 0

    # Single-month DB should note growth & anomaly limitations explicitly.
    single_month_db = tmp_path / "single_month.db"
    single_engine = get_engine(single_month_db)
    create_tables(single_engine)
    try:
        with get_session(single_engine) as session:
            session.add(
                Customer(
                    customer_id="C1",
                    customer_name="One Month",
                    gender="Female",
                    city="Boston",
                    signup_date=date(2026, 1, 1),
                    signup_year=2026,
                )
            )
            session.add(
                Product(
                    product_id="P1",
                    product_name="Item",
                    category="Electronics",
                    unit_price=100.0,
                )
            )
            session.flush()
            session.add(
                Sale(
                    transaction_id="T1",
                    customer_id="C1",
                    product_id="P1",
                    quantity=1,
                    transaction_date=date(2026, 5, 1),
                    region="East",
                    payment_method="Credit Card",
                    unit_price=100.0,
                    total_revenue=100.0,
                    year=2026,
                    month=5,
                    quarter=2,
                    year_month="2026-05",
                    day_of_week="Friday",
                    is_weekend=False,
                )
            )
        rev = analyze_revenue_performance_data(single_engine)
        assert rev["period_comparison"]["half_over_half_growth_pct"] is None
        assert rev["data_limitations"]
        anom = analyze_trends_and_anomalies_data(single_engine)
        assert anom["data_limitations"]
    finally:
        single_engine.dispose()


def test_business_insights_agent_and_export(populated_engine, tmp_path: Path) -> None:
    """Verify mocked-LLM tool calling, structured report sections, and Markdown/JSON export."""
    tool_step = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "business_kpi_analysis",
                "args": {},
                "id": "call_kpi_1",
                "type": "tool_call",
            },
            {
                "name": "trend_anomaly_analysis",
                "args": {},
                "id": "call_trend_1",
                "type": "tool_call",
            },
        ],
    )
    final_step = AIMessage(
        content=json.dumps(
            {
                "key_numerical_findings": [
                    "Total revenue is $184,615.21 USD across 1,000 transactions.",
                    "Average transaction value is $184.62 USD.",
                ],
                "observed_facts": [
                    "East and West/South/Midwest regions show clear revenue share differences in SQLite sales data.",
                ],
                "possible_factors_to_investigate": [
                    "Regional revenue variance may reflect customer distribution or product mix differences, which requires campaign and pricing data to confirm.",
                ],
                "recommendations": [
                    "Investigate top-performing categories in underperforming regions to test targeted promotions.",
                    "Monitor monthly revenue anomalies with marketing and inventory logs.",
                ],
                "data_limitations": [
                    "Cost of goods sold and marketing spend are unavailable in this dataset.",
                ],
                "sections": {
                    "Executive Summary": "Business generated $184,615.21 USD across 1,000 transactions over 12 months.",
                    "Overall Business Performance": "Total units sold and average transaction value ($184.62) were verified across all regions.",
                    "Revenue and Sales Trends": "Monthly trends across 12 months were evaluated for fluctuations.",
                    "Potential Risks": "Over-reliance on top categories could expose revenue if demand shifts.",
                    "Business Opportunities": "Expanding top-category adoption in lower-share regions offers upside.",
                    "Actionable Recommendations": "Audit regional mix and track marketing attribution.",
                },
            }
        )
    )

    mock_llm = ScriptedInsightsMockLLM(scripted_responses=[tool_step, final_step])
    agent = BusinessInsightsAgent(llm=mock_llm, engine=populated_engine)

    report = agent.generate_insights(
        "Provide an executive review of overall business performance and recommendations."
    )
    assert isinstance(report, BusinessInsightsReport)
    assert report.tools_used == ["business_kpi_analysis", "trend_anomaly_analysis"]
    assert "$184,615.21" in report.key_numerical_findings[0]
    assert report.interpretation["observed_facts"]
    assert report.interpretation["possible_factors_to_investigate"]
    assert len(report.recommendations) == 2
    assert len(report.data_limitations) >= 2
    # Unsupported sections (e.g., Customer Insights not generated here) are omitted cleanly.
    assert "Customer Insights" not in report.sections
    assert "Executive Summary" in report.sections

    # Confirm real tool outputs reached the LLM in ToolMessages.
    tool_msgs = [m for m in mock_llm.seen_messages[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert json.loads(tool_msgs[0].content)["total_revenue"] == 184615.21

    # Verify Markdown and JSON export.
    md_path = report.export_report(tmp_path / "reports" / "insights.md", fmt="markdown")
    json_path = report.export_report(tmp_path / "reports" / "insights.json", fmt="json")
    assert md_path.is_file()
    assert json_path.is_file()
    assert "# Business Insights Report" in md_path.read_text(encoding="utf-8")
    exported_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported_json["business_question"] == report.business_question

    with pytest.raises(ValueError, match="non-empty"):
        agent.generate_insights("   ")

    with pytest.raises(ValueError, match="Unsupported export format"):
        report.export_report(tmp_path / "bad.txt", fmt="txt")  # type: ignore[arg-type]
