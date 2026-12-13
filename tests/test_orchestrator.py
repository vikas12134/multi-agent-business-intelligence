"""Unit and integration tests for the LangGraph multi-agent BI orchestrator."""

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from agents.business_insights_agent import BusinessInsightsReport
from agents.data_analyst_agent import AnalysisResult
from agents.sql_agent import SQLAgentResult
from agents.visualization_agent import VisualizationResult
from orchestrator.graph import (
    BusinessIntelligenceOrchestrator,
    OrchestratorResult,
)


class ScriptedRouterLLM(BaseChatModel):
    """Mocked BaseChatModel returning scripted JSON RoutingPlan decisions."""

    routing_payloads: list[dict[str, Any]]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-router-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.routing_payloads) - 1)
        self.call_index += 1
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage(content=json.dumps(self.routing_payloads[idx])))
            ]
        )


class StubSQLAgent:
    """Stub SQLAgent recording calls and returning deterministic SQLAgentResult."""

    def __init__(self, fail_times: int = 0, always_fail: bool = False, empty: bool = False):
        self.calls: list[str] = []
        self.fail_times = fail_times
        self.always_fail = always_fail
        self.empty = empty

    def answer_question(self, question: str) -> Any:
        self.calls.append(question)
        if self.always_fail or len(self.calls) <= self.fail_times:
            raise RuntimeError("Transient SQL connection hiccup")
        if self.empty:
            return {}
        return SQLAgentResult(
            original_question=question,
            generated_sql="SELECT region, ROUND(SUM(total_revenue), 2) AS revenue FROM sales GROUP BY region",
            execution_status="success",
            result_summary="East led with $50,000.00 across 4 regions.",
            explanation="SQL query returned regional totals across 4 regions.",
            tools_used=["get_database_schema", "execute_sql_query"],
            row_count=4,
        )


class StubDataAnalystAgent:
    """Stub DataAnalystAgent recording prompts and returning AnalysisResult."""

    def __init__(self, empty: bool = False, always_fail: bool = False):
        self.calls: list[str] = []
        self.empty = empty
        self.always_fail = always_fail

    def analyze(self, question: str) -> Any:
        self.calls.append(question)
        if self.always_fail:
            raise RuntimeError("Data analyst tool failure")
        if self.empty:
            return {}
        return AnalysisResult(
            question_understood=question,
            tools_used=["sales_analysis"],
            key_findings=[
                "Total revenue is $184,615.21 USD across 1,000 transactions.",
                "East led with $50,000.00 across 4 regions.",
            ],
            final_explanation="Sales performance is led by Electronics and East region.",
        )


class StubVisualizationAgent:
    """Stub VisualizationAgent recording requests and returning VisualizationResult."""

    def __init__(self, always_fail: bool = False):
        self.calls: list[str] = []
        self.always_fail = always_fail

    def create_visualization(self, request: str) -> VisualizationResult:
        self.calls.append(request)
        if self.always_fail:
            raise ValueError("Unsupported chart configuration")
        return VisualizationResult(
            original_request=request,
            chart_type="bar",
            data_source="SQLite database (sales, products, customers)",
            metrics_used=["total_revenue"],
            chart_title="Total Revenue by Region",
            html_file_path="outputs/charts/bar_revenue_by_region.html",
            explanation="Bar chart comparing revenue across all four regions.",
            x_axis="region",
            y_axis="total_revenue",
            row_count=4,
        )


class StubBusinessInsightsAgent:
    """Stub BusinessInsightsAgent recording prompts and returning BusinessInsightsReport."""

    def __init__(self):
        self.calls: list[str] = []

    def generate_insights(self, question: str) -> BusinessInsightsReport:
        self.calls.append(question)
        return BusinessInsightsReport(
            business_question=question,
            data_sources=["SQLite database (customers, products, sales)"],
            tools_used=["business_kpi_analysis", "revenue_performance_analysis"],
            key_numerical_findings=[
                "Total revenue is $184,615.21 USD across 1,000 transactions.",
            ],
            interpretation={
                "observed_facts": [
                    "Lowest-performing region trails the top region in total revenue."
                ],
                "possible_factors_to_investigate": [
                    "Lower regional awareness or product-mix differences may explain the gap."
                ],
            },
            recommendations=[
                "Run targeted regional promotions in the lowest-performing region."
            ],
            data_limitations=["Marketing spend data is not present in the dataset."],
            sections={
                "Executive Summary": "Business generated $184,615.21 USD over 12 months.",
                "Actionable Recommendations": "Target underperforming regions with category bundles.",
            },
        )


def _build_orchestrator(
    routing_payloads: list[dict[str, Any]],
    *,
    sql_agent: Any = None,
    analyst_agent: Any = None,
    viz_agent: Any = None,
    insights_agent: Any = None,
    max_steps: int = 10,
    max_agent_retries: int = 1,
) -> BusinessIntelligenceOrchestrator:
    """Helper constructing an orchestrator with mocked router LLM and stub agents."""
    return BusinessIntelligenceOrchestrator(
        llm=ScriptedRouterLLM(routing_payloads=routing_payloads),
        sql_agent=sql_agent if sql_agent is not None else StubSQLAgent(),
        data_analyst_agent=analyst_agent if analyst_agent is not None else StubDataAnalystAgent(),
        visualization_agent=viz_agent if viz_agent is not None else StubVisualizationAgent(),
        business_insights_agent=insights_agent if insights_agent is not None else StubBusinessInsightsAgent(),
        max_steps=max_steps,
        max_agent_retries=max_agent_retries,
    )


def test_simple_data_analysis_routing() -> None:
    """Scenario 1: Simple analytical question routes only to DataAnalystAgent."""
    sql = StubSQLAgent()
    analyst = StubDataAnalystAgent()
    viz = StubVisualizationAgent()
    insights = StubBusinessInsightsAgent()

    orch = _build_orchestrator(
        [
            {
                "intent": "data_analysis",
                "selected_agents": ["data_analyst_agent"],
                "execution_plan": ["Analyze revenue statistics with Data Analyst Agent."],
            }
        ],
        sql_agent=sql,
        analyst_agent=analyst,
        viz_agent=viz,
        insights_agent=insights,
    )

    result = orch.run("What is our total revenue?")
    assert isinstance(result, OrchestratorResult)
    assert result.user_intent == "data_analysis"
    assert result.agents_selected == ["data_analyst_agent"]
    assert result.execution_status == "completed"
    assert len(analyst.calls) == 1
    assert len(sql.calls) == 0
    assert len(viz.calls) == 0
    assert len(insights.calls) == 0
    assert "$184,615.21" in result.final_response


def test_sql_query_routing() -> None:
    """SQL question routes only to SQLAgent."""
    sql = StubSQLAgent()
    analyst = StubDataAnalystAgent()
    orch = _build_orchestrator(
        [
            {
                "intent": "sql_query",
                "selected_agents": ["sql_agent"],
                "execution_plan": ["Run validated SQL query on SQLite."],
            }
        ],
        sql_agent=sql,
        analyst_agent=analyst,
    )

    result = orch.run("Query regional revenue totals from the database.")
    assert result.user_intent == "sql_query"
    assert result.agents_selected == ["sql_agent"]
    assert result.execution_status == "completed"
    assert len(sql.calls) == 1
    assert len(analyst.calls) == 0
    assert "SELECT region" in result.final_response


def test_visualization_routing_and_collaboration() -> None:
    """Scenario 2: Visualization request routes to SQL + Visualization and shares context."""
    sql = StubSQLAgent()
    viz = StubVisualizationAgent()
    orch = _build_orchestrator(
        [
            {
                "intent": "visualization",
                "selected_agents": ["sql_agent", "visualization_agent"],
                "execution_plan": ["Retrieve data via SQL", "Render Plotly chart"],
            }
        ],
        sql_agent=sql,
        viz_agent=viz,
    )

    result = orch.run("Show monthly revenue in a line chart.")
    assert result.agents_selected == ["sql_agent", "visualization_agent"]
    assert result.generated_chart_paths == ["outputs/charts/bar_revenue_by_region.html"]
    assert "Upstream analytical context" in viz.calls[0]
    assert "East led with $50,000.00" in viz.calls[0]


def test_business_insights_routing() -> None:
    """Scenario 3: Diagnostic question routes to DataAnalyst + BusinessInsights."""
    analyst = StubDataAnalystAgent()
    insights = StubBusinessInsightsAgent()
    orch = _build_orchestrator(
        [
            {
                "intent": "business_insights",
                "selected_agents": ["data_analyst_agent", "business_insights_agent"],
                "execution_plan": ["Compute regional metrics", "Generate recommendations"],
            }
        ],
        analyst_agent=analyst,
        insights_agent=insights,
    )

    result = orch.run("Which region is underperforming and what should we do?")
    assert result.agents_selected == ["data_analyst_agent", "business_insights_agent"]
    assert result.business_insights is not None
    assert "Data Analyst verified findings" in insights.calls[0]
    assert "Business Recommendations" in result.final_response


def test_comprehensive_multi_agent_workflow_and_deduplication() -> None:
    """Scenario 4: Comprehensive request runs all 4 agents in order, shares context, and deduplicates."""
    sql = StubSQLAgent()
    analyst = StubDataAnalystAgent()
    viz = StubVisualizationAgent()
    insights = StubBusinessInsightsAgent()

    # Deliberately pass reversed agent order from LLM to confirm canonical collaboration sorting.
    orch = _build_orchestrator(
        [
            {
                "intent": "comprehensive_analysis",
                "selected_agents": [
                    "business_insights_agent",
                    "visualization_agent",
                    "data_analyst_agent",
                    "sql_agent",
                ],
                "execution_plan": ["Run all four BI agents"],
            }
        ],
        sql_agent=sql,
        analyst_agent=analyst,
        viz_agent=viz,
        insights_agent=insights,
    )

    result = orch.run("Perform a complete business analysis with charts and recommendations.")
    assert result.agents_selected == [
        "sql_agent",
        "data_analyst_agent",
        "visualization_agent",
        "business_insights_agent",
    ]
    assert result.execution_status == "completed"
    # Verify upstream outputs flowed downstream.
    assert "Verified upstream SQL context" in analyst.calls[0]
    assert "Upstream analytical context" in viz.calls[0]
    assert "SQL Agent summary" in insights.calls[0]
    assert "Generated charts" in insights.calls[0]
    # Verify deduplication of identical finding "$184,615.21..." across DataAnalyst and BusinessInsights.
    assert result.final_response.count("Total revenue is $184,615.21 USD across 1,000 transactions.") == 1
    assert "## Verified Numerical Findings" in result.final_response
    assert "## AI-Generated Interpretation" in result.final_response
    assert result.to_dict()["execution_status"] == "completed"


def test_agent_retry_and_partial_failure_handling() -> None:
    """Verify transient errors retry cleanly and persistent failures do not crash workflow."""
    # Transient SQL error succeeds on retry #1.
    flaky_sql = StubSQLAgent(fail_times=1)
    orch_retry = _build_orchestrator(
        [
            {
                "intent": "sql_query",
                "selected_agents": ["sql_agent"],
                "execution_plan": ["Query SQLite"],
            }
        ],
        sql_agent=flaky_sql,
        max_agent_retries=1,
    )
    res_ok = orch_retry.run("Get regional revenue.")
    assert res_ok.execution_status == "completed"
    assert len(flaky_sql.calls) == 2

    # Persistent Visualization failure still preserves upstream Data Analyst findings.
    analyst = StubDataAnalystAgent()
    failing_viz = StubVisualizationAgent(always_fail=True)
    orch_partial = _build_orchestrator(
        [
            {
                "intent": "visualization",
                "selected_agents": ["data_analyst_agent", "visualization_agent"],
                "execution_plan": ["Analyze", "Visualize"],
            }
        ],
        analyst_agent=analyst,
        viz_agent=failing_viz,
        max_agent_retries=0,
    )
    res_partial = orch_partial.run("Analyze and chart revenue.")
    assert res_partial.execution_status == "completed_with_warnings"
    assert res_partial.errors
    assert "$184,615.21" in res_partial.final_response


def test_unavailable_agent_empty_results_and_step_limit() -> None:
    """Verify unavailable agents, empty results, max_steps enforcement, and blank input checks."""
    # 1. Unavailable agent (None) and empty analyst return.
    orch_unavail = BusinessIntelligenceOrchestrator(
        llm=ScriptedRouterLLM(
            routing_payloads=[
                {
                    "intent": "comprehensive_analysis",
                    "selected_agents": ["sql_agent", "data_analyst_agent"],
                    "execution_plan": ["SQL", "Analyze"],
                }
            ]
        ),
        sql_agent=None,
        data_analyst_agent=StubDataAnalystAgent(empty=True),
        visualization_agent=None,
        business_insights_agent=None,
    )
    res_unavail = orch_unavail.run("Run analysis.")
    assert res_unavail.execution_status == "failed"
    assert any("unavailable" in err.lower() for err in res_unavail.errors)
    assert any("empty result" in err.lower() for err in res_unavail.errors)

    # 2. Maximum workflow step limit (max_steps=2 allows orchestrator + 1 agent, then aggregates).
    sql = StubSQLAgent()
    analyst = StubDataAnalystAgent()
    viz = StubVisualizationAgent()
    orch_capped = _build_orchestrator(
        [
            {
                "intent": "comprehensive_analysis",
                "selected_agents": ["sql_agent", "data_analyst_agent", "visualization_agent"],
                "execution_plan": ["SQL", "Analyze", "Visualize"],
            }
        ],
        sql_agent=sql,
        analyst_agent=analyst,
        viz_agent=viz,
        max_steps=2,
    )
    res_capped = orch_capped.run("Run everything.")
    assert len(sql.calls) == 1
    assert len(analyst.calls) == 0
    assert len(viz.calls) == 0
    assert any("step limit" in err.lower() for err in res_capped.errors)

    with pytest.raises(ValueError, match="non-empty"):
        orch_capped.run("   ")
