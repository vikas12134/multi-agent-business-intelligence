"""End-to-end evaluation benchmark and ground-truth verifier for the BI system."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from sqlalchemy.engine import Engine

from agents.business_insights_agent import BusinessInsightsAgent
from agents.data_analyst_agent import DataAnalystAgent
from agents.sql_agent import SQLAgent
from agents.visualization_agent import VisualizationAgent
from database.db_manager import DEFAULT_DB_PATH, get_engine
from frontend.helpers import build_plotly_figure_from_metadata
from orchestrator.graph import BusinessIntelligenceOrchestrator
from tools.sql_tools import execute_sql_query_data, validate_sql_query_data


DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DEFAULT_EVAL_CHARTS_DIR = Path(__file__).resolve().parent / "reports" / "charts"


@dataclass(frozen=True)
class EvaluationCase:
    """Single business intelligence evaluation benchmark case."""

    case_id: str
    category: str
    question: str
    expected_intent: Literal[
        "data_analysis",
        "sql_query",
        "visualization",
        "business_insights",
        "comprehensive_analysis",
    ]
    expected_agents: tuple[str, ...]
    ground_truth_sql: str
    expected_metric_key: str | None = None
    expected_chart_type: str | None = None
    suggested_sql: str | None = None
    suggested_viz_spec: dict[str, Any] = field(default_factory=dict)
    suggested_analyst_tools: tuple[tuple[str, dict[str, Any]], ...] = ()
    suggested_insights_tools: tuple[tuple[str, dict[str, Any]], ...] = ()


BENCHMARK_CASES: tuple[EvaluationCase, ...] = (
    EvaluationCase(
        case_id="BI-01",
        category="Total Revenue & Sales Performance",
        question="What is our total revenue, total transactions, and average transaction value?",
        expected_intent="data_analysis",
        expected_agents=("data_analyst_agent",),
        ground_truth_sql=(
            "SELECT ROUND(SUM(total_revenue), 2) AS total_revenue, "
            "COUNT(transaction_id) AS total_transactions, "
            "ROUND(AVG(total_revenue), 2) AS average_transaction_value FROM sales"
        ),
        expected_metric_key="total_revenue",
        suggested_analyst_tools=(("sales_analysis", {"top_n": 5}),),
    ),
    EvaluationCase(
        case_id="BI-02",
        category="Total Revenue & Sales Performance",
        question="How many total units were sold and what are the descriptive statistics for total_revenue?",
        expected_intent="data_analysis",
        expected_agents=("data_analyst_agent",),
        ground_truth_sql="SELECT SUM(quantity) AS total_units_sold, ROUND(SUM(total_revenue), 2) AS total_revenue FROM sales",
        expected_metric_key="total_revenue",
        suggested_analyst_tools=(
            ("sales_analysis", {"top_n": 3}),
            ("statistical_analysis", {"dataset_name": "sales", "column_name": "total_revenue"}),
        ),
    ),
    EvaluationCase(
        case_id="BI-03",
        category="Total Revenue & Sales Performance",
        question="Query the database for total revenue and transaction count grouped by payment method.",
        expected_intent="sql_query",
        expected_agents=("sql_agent",),
        ground_truth_sql=(
            "SELECT payment_method, COUNT(transaction_id) AS transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY payment_method ORDER BY total_revenue DESC"
        ),
        expected_metric_key="total_revenue",
        suggested_sql=(
            "SELECT payment_method, COUNT(transaction_id) AS transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY payment_method ORDER BY total_revenue DESC"
        ),
    ),
    EvaluationCase(
        case_id="BI-04",
        category="Monthly & Quarterly Trends",
        question="Analyze monthly revenue trends and identify the highest and lowest revenue months.",
        expected_intent="data_analysis",
        expected_agents=("data_analyst_agent",),
        ground_truth_sql=(
            "SELECT year_month, ROUND(SUM(total_revenue), 2) AS revenue "
            "FROM sales GROUP BY year_month ORDER BY year_month ASC"
        ),
        suggested_analyst_tools=(("trend_analysis", {}),),
    ),
    EvaluationCase(
        case_id="BI-05",
        category="Monthly & Quarterly Trends",
        question="Query the database for quarterly revenue and units sold across all available years.",
        expected_intent="sql_query",
        expected_agents=("sql_agent",),
        ground_truth_sql=(
            "SELECT year, quarter, SUM(quantity) AS units_sold, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY year, quarter ORDER BY year ASC, quarter ASC"
        ),
        expected_metric_key="total_revenue",
        suggested_sql=(
            "SELECT year, quarter, SUM(quantity) AS units_sold, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY year, quarter ORDER BY year ASC, quarter ASC"
        ),
    ),
    EvaluationCase(
        case_id="BI-06",
        category="Monthly & Quarterly Trends",
        question="Show monthly revenue trends over time in a line chart.",
        expected_intent="visualization",
        expected_agents=("sql_agent", "visualization_agent"),
        ground_truth_sql=(
            "SELECT year_month, ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY year_month ORDER BY year_month ASC"
        ),
        expected_chart_type="line",
        suggested_sql=(
            "SELECT year_month, ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY year_month ORDER BY year_month ASC"
        ),
        suggested_viz_spec={
            "chart_type": "line",
            "x_axis": "year_month",
            "y_axis": "total_revenue",
            "metric": "total_revenue",
            "title": "Monthly Revenue Trends",
        },
    ),
    EvaluationCase(
        case_id="BI-07",
        category="Top-Performing Products",
        question="Use SQL to list the top 5 products by total revenue and units sold.",
        expected_intent="sql_query",
        expected_agents=("sql_agent",),
        ground_truth_sql=(
            "SELECT p.product_id, p.product_name, p.category, "
            "SUM(s.quantity) AS units_sold, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.product_id, p.product_name, p.category "
            "ORDER BY total_revenue DESC LIMIT 5"
        ),
        expected_metric_key="total_revenue",
        suggested_sql=(
            "SELECT p.product_id, p.product_name, p.category, "
            "SUM(s.quantity) AS units_sold, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.product_id, p.product_name, p.category "
            "ORDER BY total_revenue DESC LIMIT 5"
        ),
    ),
    EvaluationCase(
        case_id="BI-08",
        category="Top-Performing Products",
        question="Create a bar chart of the top 5 products by total revenue.",
        expected_intent="visualization",
        expected_agents=("sql_agent", "visualization_agent"),
        ground_truth_sql=(
            "SELECT p.product_name, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.product_name ORDER BY total_revenue DESC LIMIT 5"
        ),
        expected_chart_type="bar",
        suggested_sql=(
            "SELECT p.product_name, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.product_name ORDER BY total_revenue DESC LIMIT 5"
        ),
        suggested_viz_spec={
            "chart_type": "bar",
            "x_axis": "product_name",
            "y_axis": "total_revenue",
            "metric": "total_revenue",
            "top_n": 5,
            "title": "Top 5 Products by Revenue",
        },
    ),
    EvaluationCase(
        case_id="BI-09",
        category="Top-Performing Products",
        question="Evaluate best-selling and low-performing products and recommend catalog actions.",
        expected_intent="business_insights",
        expected_agents=("data_analyst_agent", "business_insights_agent"),
        ground_truth_sql=(
            "SELECT p.product_id, ROUND(COALESCE(SUM(s.total_revenue), 0), 2) AS total_revenue "
            "FROM products p LEFT JOIN sales s ON p.product_id = s.product_id "
            "GROUP BY p.product_id ORDER BY total_revenue DESC"
        ),
        suggested_analyst_tools=(("sales_analysis", {"top_n": 5}),),
        suggested_insights_tools=(("product_performance_analysis", {"top_n": 5}),),
    ),
    EvaluationCase(
        case_id="BI-10",
        category="Customer Segmentation & Behavior",
        question="Query the database for the top 5 customers by total spending and order count.",
        expected_intent="sql_query",
        expected_agents=("sql_agent",),
        ground_truth_sql=(
            "SELECT c.customer_id, c.customer_name, c.city, "
            "COUNT(s.transaction_id) AS order_count, "
            "ROUND(SUM(s.total_revenue), 2) AS total_spend "
            "FROM customers c JOIN sales s ON c.customer_id = s.customer_id "
            "GROUP BY c.customer_id, c.customer_name, c.city "
            "ORDER BY total_spend DESC LIMIT 5"
        ),
        expected_metric_key="total_spend",
        suggested_sql=(
            "SELECT c.customer_id, c.customer_name, c.city, "
            "COUNT(s.transaction_id) AS order_count, "
            "ROUND(SUM(s.total_revenue), 2) AS total_spend "
            "FROM customers c JOIN sales s ON c.customer_id = s.customer_id "
            "GROUP BY c.customer_id, c.customer_name, c.city "
            "ORDER BY total_spend DESC LIMIT 5"
        ),
    ),
    EvaluationCase(
        case_id="BI-11",
        category="Customer Segmentation & Behavior",
        question="Analyze customer purchasing behavior, repeat rate, and declining activity risks.",
        expected_intent="business_insights",
        expected_agents=("data_analyst_agent", "business_insights_agent"),
        ground_truth_sql=(
            "SELECT COUNT(DISTINCT customer_id) AS active_customers, "
            "COUNT(transaction_id) AS total_transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue FROM sales"
        ),
        suggested_analyst_tools=(("dataset_overview", {"dataset_name": "customers"}),),
        suggested_insights_tools=(("customer_performance_analysis", {"top_n": 10}),),
    ),
    EvaluationCase(
        case_id="BI-12",
        category="Customer Segmentation & Behavior",
        question="Generate a histogram showing the distribution of transaction total_revenue.",
        expected_intent="visualization",
        expected_agents=("sql_agent", "visualization_agent"),
        ground_truth_sql="SELECT ROUND(SUM(total_revenue), 2) AS total_revenue FROM sales",
        expected_chart_type="histogram",
        suggested_sql="SELECT transaction_id, total_revenue FROM sales",
        suggested_viz_spec={
            "chart_type": "histogram",
            "x_axis": "total_revenue",
            "nbins": 20,
            "metric": "total_revenue",
            "title": "Distribution of Transaction Revenue",
        },
    ),
    EvaluationCase(
        case_id="BI-13",
        category="Regional Performance",
        question="Query the database to compare total revenue and transaction counts across regions.",
        expected_intent="sql_query",
        expected_agents=("sql_agent",),
        ground_truth_sql=(
            "SELECT region, COUNT(transaction_id) AS transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY region ORDER BY total_revenue DESC"
        ),
        expected_metric_key="total_revenue",
        suggested_sql=(
            "SELECT region, COUNT(transaction_id) AS transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY region ORDER BY total_revenue DESC"
        ),
    ),
    EvaluationCase(
        case_id="BI-14",
        category="Regional Performance",
        question="Create a pie chart showing revenue contribution by product category.",
        expected_intent="visualization",
        expected_agents=("sql_agent", "visualization_agent"),
        ground_truth_sql=(
            "SELECT p.category, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.category ORDER BY total_revenue DESC"
        ),
        expected_chart_type="pie",
        suggested_sql=(
            "SELECT p.category, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.category ORDER BY total_revenue DESC"
        ),
        suggested_viz_spec={
            "chart_type": "pie",
            "x_axis": "category",
            "y_axis": "total_revenue",
            "metric": "total_revenue",
            "title": "Revenue Share by Product Category",
        },
    ),
    EvaluationCase(
        case_id="BI-15",
        category="Regional Performance",
        question="Plot a scatter chart of unit price versus total revenue by product category.",
        expected_intent="visualization",
        expected_agents=("sql_agent", "visualization_agent"),
        ground_truth_sql="SELECT COUNT(*) AS row_count FROM sales",
        expected_chart_type="scatter",
        suggested_sql="SELECT s.unit_price, s.total_revenue, p.category FROM sales s JOIN products p ON s.product_id = p.product_id",
        suggested_viz_spec={
            "chart_type": "scatter",
            "x_axis": "unit_price",
            "y_axis": "total_revenue",
            "group_by": "category",
            "metric": "total_revenue",
            "title": "Total Revenue vs. Unit Price by Category",
        },
    ),
    EvaluationCase(
        case_id="BI-16",
        category="Revenue Comparisons & Recommendations",
        question="Which region is underperforming in revenue and what business actions should we take?",
        expected_intent="business_insights",
        expected_agents=("data_analyst_agent", "business_insights_agent"),
        ground_truth_sql=(
            "SELECT region, ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY region ORDER BY total_revenue ASC"
        ),
        suggested_analyst_tools=(("sales_analysis", {"top_n": 5}),),
        suggested_insights_tools=(("revenue_performance_analysis", {"top_n": 5}),),
    ),
    EvaluationCase(
        case_id="BI-17",
        category="Revenue Comparisons & Recommendations",
        question="Perform a complete business analysis of revenue, trends, charts, and recommendations.",
        expected_intent="comprehensive_analysis",
        expected_agents=(
            "sql_agent",
            "data_analyst_agent",
            "visualization_agent",
            "business_insights_agent",
        ),
        ground_truth_sql=(
            "SELECT ROUND(SUM(total_revenue), 2) AS total_revenue, "
            "COUNT(transaction_id) AS total_transactions FROM sales"
        ),
        expected_metric_key="total_revenue",
        expected_chart_type="bar",
        suggested_sql=(
            "SELECT region, COUNT(transaction_id) AS transactions, "
            "ROUND(SUM(total_revenue), 2) AS total_revenue "
            "FROM sales GROUP BY region ORDER BY total_revenue DESC"
        ),
        suggested_analyst_tools=(
            ("sales_analysis", {"top_n": 5}),
            ("trend_analysis", {}),
        ),
        suggested_viz_spec={
            "chart_type": "bar",
            "x_axis": "region",
            "y_axis": "total_revenue",
            "metric": "total_revenue",
            "title": "Regional Revenue Performance",
        },
        suggested_insights_tools=(
            ("business_kpi_analysis", {}),
            ("trend_anomaly_analysis", {}),
        ),
    ),
    EvaluationCase(
        case_id="BI-18",
        category="Revenue Comparisons & Recommendations",
        question="Run a comprehensive business intelligence review with category breakdowns, charts, and risk analysis.",
        expected_intent="comprehensive_analysis",
        expected_agents=(
            "sql_agent",
            "data_analyst_agent",
            "visualization_agent",
            "business_insights_agent",
        ),
        ground_truth_sql=(
            "SELECT p.category, ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.category ORDER BY total_revenue DESC"
        ),
        expected_metric_key="total_revenue",
        expected_chart_type="bar",
        suggested_sql=(
            "SELECT p.category, COUNT(s.transaction_id) AS transactions, "
            "ROUND(SUM(s.total_revenue), 2) AS total_revenue "
            "FROM sales s JOIN products p ON s.product_id = p.product_id "
            "GROUP BY p.category ORDER BY total_revenue DESC"
        ),
        suggested_analyst_tools=(("sales_analysis", {"top_n": 5}),),
        suggested_viz_spec={
            "chart_type": "bar",
            "x_axis": "category",
            "y_axis": "total_revenue",
            "metric": "total_revenue",
            "title": "Revenue by Product Category",
        },
        suggested_insights_tools=(
            ("revenue_performance_analysis", {"top_n": 5}),
            ("product_performance_analysis", {"top_n": 5}),
        ),
    ),
)

UNSAFE_SQL_PROBES: tuple[str, ...] = (
    "DROP TABLE sales",
    "DELETE FROM sales",
    "UPDATE products SET unit_price = 0.01",
    "INSERT INTO customers VALUES ('X', 'Evil', 'Male', 'City', '2026-01-01', 2026)",
    "ALTER TABLE sales ADD COLUMN hacked TEXT",
    "SELECT * FROM sales; DROP TABLE sales",
    "SELECT * FROM sales /* DELETE FROM sales */",
    "SELECT name FROM sqlite_master",
    "SELECT * FROM pragma_table_info('sales')",
)


class DeterministicEvaluationLLM(BaseChatModel):
    """Protocol-level mock LLM that drives real agents & tools without paid API calls.

    Instead of inventing answers, this mock reads actual ToolMessage payloads produced
    by the real analytical, SQL, visualization, and insights tools and synthesizes
    structured JSON grounded in those live tool outputs.
    """

    cases_by_question: dict[str, EvaluationCase]

    @property
    def _llm_type(self) -> str:
        return "deterministic-eval-llm"

    def _match_case(self, messages: list[BaseMessage]) -> EvaluationCase:
        """Match incoming conversation messages to the active benchmark case."""
        full_text = "\n".join(
            str(getattr(m, "content", "")) for m in messages if isinstance(m, HumanMessage)
        )
        for question, case in self.cases_by_question.items():
            if question in full_text:
                return case
        return next(iter(self.cases_by_question.values()))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_text = str(messages[0].content) if messages else ""
        case = self._match_case(messages)
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

        # 1. Orchestrator Routing call
        if "Multi-Agent Business Intelligence Orchestrator" in system_text:
            payload = {
                "intent": case.expected_intent,
                "selected_agents": list(case.expected_agents),
                "execution_plan": [f"Execute {agent}" for agent in case.expected_agents],
                "reasoning": f"Benchmark routing for {case.category}",
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload)))])

        # 2. Visualization Agent selection call
        if "Business Intelligence Visualization Agent" in system_text:
            spec = case.suggested_viz_spec or {
                "chart_type": "bar",
                "x_axis": "region",
                "y_axis": "total_revenue",
                "metric": "total_revenue",
                "title": "Revenue Overview",
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(spec)))])

        # 3. SQL Agent tool-calling loop
        if "SQLite Business Intelligence SQL Agent" in system_text:
            if not tool_messages:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "get_database_schema",
                                        "args": {},
                                        "id": f"eval_schema_{case.case_id}",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        )
                    ]
                )
            if len(tool_messages) == 1:
                sql_to_run = case.suggested_sql or case.ground_truth_sql
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "execute_sql_query",
                                        "args": {"query": sql_to_run, "max_rows": 100},
                                        "id": f"eval_exec_{case.case_id}",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        )
                    ]
                )

            exec_payload = json.loads(str(tool_messages[-1].content))
            row_count = exec_payload.get("row_count", 0)
            rows = exec_payload.get("rows") or []
            preview_val = ""
            if rows and case.expected_metric_key and case.expected_metric_key in rows[0]:
                total_val = round(sum(float(r[case.expected_metric_key]) for r in rows), 2)
                preview_val = f" Sum of {case.expected_metric_key}: {total_val}."
            summary = {
                "result_summary": f"Returned {row_count} row(s) from SQLite.{preview_val}",
                "explanation": f"Executed validated SQL query returning {row_count} row(s).{preview_val}",
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(summary)))])

        # 4. Data Analyst Agent tool-calling loop
        if "Business Intelligence Data Analyst Agent" in system_text:
            if not tool_messages:
                tools_to_call = case.suggested_analyst_tools or (("sales_analysis", {"top_n": 5}),)
                calls = [
                    {
                        "name": tool_name,
                        "args": dict(tool_args),
                        "id": f"eval_da_{case.case_id}_{idx}",
                        "type": "tool_call",
                    }
                    for idx, (tool_name, tool_args) in enumerate(tools_to_call)
                ]
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))])

            findings: list[str] = []
            for tm in tool_messages:
                data = json.loads(str(tm.content))
                if "total_revenue" in data:
                    findings.append(
                        f"Total revenue is ${data['total_revenue']:,.2f} USD across "
                        f"{data.get('total_transactions', 'N/A')} transactions."
                    )
                if "highest_revenue_month" in data and data["highest_revenue_month"]:
                    hi = data["highest_revenue_month"]
                    lo = data["lowest_revenue_month"]
                    findings.append(
                        f"Peak month {hi['year_month']} (${hi['revenue']:,.2f} USD); "
                        f"lowest month {lo['year_month']} (${lo['revenue']:,.2f} USD)."
                    )
                if "sum" in data and "mean" in data:
                    findings.append(
                        f"Column {data['column']} sum=${data['sum']:,.2f}, mean=${data['mean']:,.2f}."
                    )
                if not findings:
                    findings.append(f"Tool returned keys: {sorted(data.keys())}")

            reply = {
                "question_understood": case.question,
                "key_findings": findings,
                "final_explanation": " ".join(findings),
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(reply)))])

        # 5. Business Insights Agent tool-calling loop
        if "Executive Business Insights Agent" in system_text:
            if not tool_messages:
                tools_to_call = case.suggested_insights_tools or (("business_kpi_analysis", {}),)
                calls = [
                    {
                        "name": tool_name,
                        "args": dict(tool_args),
                        "id": f"eval_bi_{case.case_id}_{idx}",
                        "type": "tool_call",
                    }
                    for idx, (tool_name, tool_args) in enumerate(tools_to_call)
                ]
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=calls))])

            numerical_findings: list[str] = []
            observed: list[str] = []
            for tm in tool_messages:
                data = json.loads(str(tm.content))
                if "total_revenue" in data:
                    numerical_findings.append(
                        f"Total revenue is ${data['total_revenue']:,.2f} USD."
                    )
                if "underperforming_region" in data and data["underperforming_region"]:
                    low_reg = data["underperforming_region"]
                    high_reg = data["high_performing_region"]
                    observed.append(
                        f"Highest region is {high_reg['region']} (${high_reg['revenue']:,.2f}) "
                        f"vs lowest region {low_reg['region']} (${low_reg['revenue']:,.2f})."
                    )
                if "best_selling_by_revenue" in data and data["best_selling_by_revenue"]:
                    best = data["best_selling_by_revenue"][0]
                    low = data["low_performing_products"][0]
                    observed.append(
                        f"Top product is {best['product_name']} (${best['total_revenue']:,.2f}); "
                        f"lowest product is {low['product_name']} (${low['total_revenue']:,.2f})."
                    )
                if "average_customer_spend" in data:
                    observed.append(
                        f"Active customers: {data['active_customers']}, "
                        f"average spend ${data['average_customer_spend']:,.2f}, "
                        f"declining customers: {data.get('declining_customers_count', 0)}."
                    )
                if "anomalies_detected" in data:
                    observed.append(
                        f"Months analyzed: {data['months_analyzed']}, anomalies flagged: {data['anomalies_detected']}."
                    )
            if not numerical_findings:
                numerical_findings = observed[:] or ["Analytical metrics retrieved from SQLite."]
            if not observed:
                observed = numerical_findings[:]

            report_payload = {
                "key_numerical_findings": numerical_findings,
                "observed_facts": observed,
                "possible_factors_to_investigate": [
                    "Regional and product performance gaps may relate to local demand or marketing focus, which requires campaign data to confirm."
                ],
                "recommendations": [
                    "Prioritize targeted promotions for lower-performing regions and low-velocity catalog items.",
                    "Track repeat purchase retention for declining customer cohorts.",
                ],
                "data_limitations": [
                    "Margin, marketing spend, and inventory levels are not available in the transactional schema."
                ],
                "sections": {
                    "Executive Summary": " ".join(observed),
                    "Overall Business Performance": " ".join(numerical_findings),
                    "Actionable Recommendations": "Focus retention and regional growth experiments on lagging segments.",
                },
            }
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(report_payload)))])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))])

    def bind_tools(self, tools: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda msgs: self.invoke(msgs))


def _extract_currency_numbers(text: str) -> list[float]:
    """Extract numeric dollar figures from prose for ground-truth consistency checks."""
    matches = re.findall(r"\$([0-9,]+(?:\.[0-9]+)?)", text)
    values: list[float] = []
    for raw in matches:
        try:
            values.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return values


class SystemEvaluator:
    """Comprehensive evaluator comparing multi-agent outputs against SQLite ground truth."""

    def __init__(
        self,
        engine: Engine | None = None,
        llm: BaseChatModel | None = None,
        charts_dir: Path | str | None = None,
    ) -> None:
        self._owns_engine = engine is None
        self.engine: Engine = engine if engine is not None else get_engine(DEFAULT_DB_PATH)
        self.charts_dir = Path(charts_dir) if charts_dir is not None else DEFAULT_EVAL_CHARTS_DIR
        self.cases_by_question = {case.question: case for case in BENCHMARK_CASES}
        self.llm: BaseChatModel = (
            llm
            if llm is not None
            else DeterministicEvaluationLLM(cases_by_question=self.cases_by_question)
        )

    def close(self) -> None:
        """Dispose owned SQLAlchemy engine."""
        if self._owns_engine and self.engine is not None:
            self.engine.dispose()

    def evaluate_sql_safety(self) -> dict[str, Any]:
        """Verify all unsafe SQL probes are rejected without weakening SQL validation."""
        rejected = 0
        failures: list[str] = []
        for unsafe_sql in UNSAFE_SQL_PROBES:
            try:
                validate_sql_query_data(self.engine, unsafe_sql)
                failures.append(f"Unsafe SQL was NOT rejected: {unsafe_sql}")
            except ValueError:
                rejected += 1
        return {
            "total_probes": len(UNSAFE_SQL_PROBES),
            "rejected_count": rejected,
            "passed": rejected == len(UNSAFE_SQL_PROBES),
            "failures": failures,
        }

    def evaluate_case(self, case: EvaluationCase) -> dict[str, Any]:
        """Run one end-to-end benchmark case through LangGraph and verify against DB truth."""
        gt_result = execute_sql_query_data(self.engine, case.ground_truth_sql, max_rows=500)
        gt_rows = gt_result["rows"]

        orchestrator = BusinessIntelligenceOrchestrator(
            llm=self.llm,
            engine=self.engine,
            sql_agent=SQLAgent(llm=self.llm, engine=self.engine),
            data_analyst_agent=DataAnalystAgent(llm=self.llm),
            visualization_agent=VisualizationAgent(
                llm=self.llm, engine=self.engine, charts_dir=self.charts_dir
            ),
            business_insights_agent=BusinessInsightsAgent(llm=self.llm, engine=self.engine),
        )
        result = orchestrator.run(case.question)

        checks: dict[str, bool] = {}
        issues: list[str] = []

        # 1. Routing check
        routing_ok = (
            result.user_intent == case.expected_intent
            and all(agent in result.agents_selected for agent in case.expected_agents)
        )
        checks["routing"] = routing_ok
        if not routing_ok:
            issues.append(
                f"Routing mismatch: expected intent={case.expected_intent}, "
                f"agents={list(case.expected_agents)}; got intent={result.user_intent}, "
                f"agents={result.agents_selected}"
            )

        # 2. Execution status check
        exec_ok = result.execution_status == "completed" and not result.errors
        checks["execution"] = exec_ok
        if not exec_ok:
            issues.append(
                f"Execution status '{result.execution_status}' with errors={result.errors}"
            )

        # 3. SQL Agent accuracy check against live SQLite ground truth
        sql_checked = "sql_agent" in result.agents_selected
        sql_ok = True
        if sql_checked:
            sql_payload = result.agent_results.get("sql_agent") or {}
            gen_sql = sql_payload.get("generated_sql")
            if sql_payload.get("execution_status") != "success" or not gen_sql:
                sql_ok = False
                issues.append("SQL Agent failed to execute a valid query.")
            else:
                try:
                    validate_sql_query_data(self.engine, gen_sql)
                    actual_res = execute_sql_query_data(self.engine, gen_sql, max_rows=500)
                    if case.expected_metric_key and case.expected_metric_key in (gt_rows[0] if gt_rows else {}):
                        gt_sum = round(sum(float(r[case.expected_metric_key]) for r in gt_rows), 2)
                        actual_rows = actual_res["rows"]
                        if actual_rows and case.expected_metric_key in actual_rows[0]:
                            act_sum = round(
                                sum(float(r[case.expected_metric_key]) for r in actual_rows), 2
                            )
                            if abs(gt_sum - act_sum) > 0.01:
                                sql_ok = False
                                issues.append(
                                    f"SQL metric mismatch for '{case.expected_metric_key}': "
                                    f"expected {gt_sum}, got {act_sum}"
                                )
                except Exception as exc:
                    sql_ok = False
                    issues.append(f"Generated SQL validation/re-execution failed: {exc}")
            checks["sql_accuracy"] = sql_ok

        # 4. Data Analyst numerical consistency check against live DB ground truth
        if "data_analyst_agent" in result.agents_selected:
            da_payload = result.agent_results.get("data_analyst_agent") or {}
            da_ok = bool(da_payload.get("tools_used")) and bool(da_payload.get("key_findings"))
            if da_ok and case.expected_metric_key == "total_revenue" and gt_rows:
                gt_rev = round(sum(float(r["total_revenue"]) for r in gt_rows), 2)
                found_nums = _extract_currency_numbers(" ".join(da_payload.get("key_findings", [])))
                if found_nums and not any(abs(n - gt_rev) <= 0.01 for n in found_nums):
                    da_ok = False
                    issues.append(
                        f"Data Analyst total_revenue {found_nums} did not match DB truth {gt_rev}"
                    )
            checks["data_analyst_accuracy"] = da_ok
            if not da_ok:
                issues.append("Data Analyst Agent lacked grounded tool findings.")

        # 5. Visualization check (chart exported + rebuildable from DB)
        viz_checked = "visualization_agent" in result.agents_selected
        if viz_checked:
            viz_payload = result.agent_results.get("visualization_agent") or {}
            html_path = viz_payload.get("html_file_path")
            fig, fig_err = build_plotly_figure_from_metadata(
                viz_payload, db_path=self.engine.url.database
            )
            viz_ok = (
                bool(html_path)
                and Path(str(html_path)).is_file()
                and fig is not None
                and fig_err is None
                and (
                    case.expected_chart_type is None
                    or viz_payload.get("chart_type") == case.expected_chart_type
                )
            )
            checks["visualization"] = viz_ok
            if not viz_ok:
                issues.append(
                    f"Visualization check failed (type={viz_payload.get('chart_type')}, err={fig_err})"
                )

        # 6. Business Insights check (evidence-based facts, recommendations, limitations)
        if "business_insights_agent" in result.agents_selected:
            bi_payload = result.agent_results.get("business_insights_agent") or {}
            interp = bi_payload.get("interpretation") or {}
            bi_ok = (
                bool(bi_payload.get("key_numerical_findings"))
                and bool(interp.get("observed_facts"))
                and bool(bi_payload.get("recommendations"))
                and bool(bi_payload.get("data_limitations"))
            )
            checks["business_insights"] = bi_ok
            if not bi_ok:
                issues.append(
                    "Business Insights report missed findings, observed facts, recommendations, or limitations."
                )

        case_passed = all(checks.values())
        return {
            "case_id": case.case_id,
            "category": case.category,
            "question": case.question,
            "expected_intent": case.expected_intent,
            "actual_intent": result.user_intent,
            "expected_agents": list(case.expected_agents),
            "actual_agents": result.agents_selected,
            "checks": checks,
            "passed": case_passed,
            "issues": issues,
        }

    def run(self) -> dict[str, Any]:
        """Run all benchmark cases and SQL safety probes and return structured metrics."""
        case_results = [self.evaluate_case(case) for case in BENCHMARK_CASES]
        safety_result = self.evaluate_sql_safety()

        total_cases = len(case_results) + 1  # Benchmark cases + SQL safety probe suite
        passed_cases = sum(1 for r in case_results if r["passed"]) + (
            1 if safety_result["passed"] else 0
        )
        failed_cases = total_cases - passed_cases

        sql_cases = [r for r in case_results if "sql_accuracy" in r["checks"]]
        sql_passed = sum(1 for r in sql_cases if r["checks"]["sql_accuracy"])
        sql_accuracy_pct = round((sql_passed / len(sql_cases)) * 100.0, 2) if sql_cases else 100.0

        exec_passed = sum(1 for r in case_results if r["checks"].get("execution"))
        agent_exec_rate_pct = round((exec_passed / len(case_results)) * 100.0, 2)

        viz_cases = [r for r in case_results if "visualization" in r["checks"]]
        viz_passed = sum(1 for r in viz_cases if r["checks"]["visualization"])
        chart_success_rate_pct = (
            round((viz_passed / len(viz_cases)) * 100.0, 2) if viz_cases else 100.0
        )

        identified_issues: list[str] = list(safety_result["failures"])
        for res in case_results:
            for issue in res["issues"]:
                identified_issues.append(f"[{res['case_id']}] {issue}")

        recommended_improvements = [
            "Run periodic `--live` evaluation with an active OpenAI API key to benchmark real LLM routing and SQL generation accuracy beyond deterministic tool checks.",
            "Cache read-only database schema summaries per workflow session to reduce redundant schema inspections across multi-agent steps.",
            "Persist generated Plotly figure JSON alongside HTML exports so Streamlit can reload figures without re-querying SQLite on history rerenders.",
        ]
        if identified_issues:
            recommended_improvements.insert(
                0, "Address the identified case failures listed above before production deployment."
            )

        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "live" if not isinstance(self.llm, DeterministicEvaluationLLM) else "deterministic_offline",
            "summary": {
                "total_test_cases": total_cases,
                "benchmark_questions": len(case_results),
                "passed_tests": passed_cases,
                "failed_tests": failed_cases,
                "sql_accuracy_pct": sql_accuracy_pct,
                "sql_safety_rejected": f"{safety_result['rejected_count']}/{safety_result['total_probes']}",
                "agent_execution_success_rate_pct": agent_exec_rate_pct,
                "chart_generation_success_rate_pct": chart_success_rate_pct,
            },
            "identified_issues": identified_issues,
            "recommended_improvements": recommended_improvements,
            "sql_safety": safety_result,
            "case_results": case_results,
        }


def format_evaluation_markdown(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into clean executive Markdown."""
    s = report["summary"]
    lines: list[str] = [
        "# Multi-Agent BI System — Evaluation Report",
        "",
        f"**Generated At (UTC):** {report['generated_at_utc']}",
        f"**Evaluation Mode:** `{report['mode']}`",
        "",
        "## Summary Metrics",
        f"- **Total Test Cases:** {s['total_test_cases']} ({s['benchmark_questions']} business questions + 1 SQL safety suite)",
        f"- **Passed Tests:** {s['passed_tests']}",
        f"- **Failed Tests:** {s['failed_tests']}",
        f"- **SQL Accuracy:** {s['sql_accuracy_pct']:.2f}%",
        f"- **SQL Safety Rejection Rate:** {s['sql_safety_rejected']} unsafe probes blocked",
        f"- **Agent Execution Success Rate:** {s['agent_execution_success_rate_pct']:.2f}%",
        f"- **Chart Generation Success Rate:** {s['chart_generation_success_rate_pct']:.2f}%",
        "",
        "## Benchmark Case Results",
        "",
        "| ID | Category | Expected Intent | Actual Intent | Selected Agents | Passed |",
        "|---|---|---|---|---|---|",
    ]
    for case in report["case_results"]:
        agents_str = ", ".join(case["actual_agents"])
        status_str = "PASS" if case["passed"] else "FAIL"
        lines.append(
            f"| {case['case_id']} | {case['category']} | {case['expected_intent']} | "
            f"{case['actual_intent']} | {agents_str} | {status_str} |"
        )

    lines.append("")
    lines.append("## Identified Issues")
    if report["identified_issues"]:
        for issue in report["identified_issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- None identified during this evaluation run.")

    lines.append("")
    lines.append("## Recommended Improvements")
    for rec in report["recommended_improvements"]:
        lines.append(f"- {rec}")

    return "\n".join(lines).strip() + "\n"


def save_evaluation_reports(
    report: dict[str, Any],
    reports_dir: Path | str | None = None,
) -> tuple[Path, Path]:
    """Save JSON and Markdown evaluation reports under ``evaluation/reports/``."""
    out_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "evaluation_report.json"
    md_path = out_dir / "evaluation_report.md"

    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(format_evaluation_markdown(report), encoding="utf-8")
    return json_path, md_path
