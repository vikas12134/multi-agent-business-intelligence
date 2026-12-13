"""Shared state definitions and routing schemas for the LangGraph BI orchestrator."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


AgentName = Literal[
    "sql_agent",
    "data_analyst_agent",
    "visualization_agent",
    "business_insights_agent",
]

UserIntent = Literal[
    "data_analysis",
    "sql_query",
    "visualization",
    "business_insights",
    "comprehensive_analysis",
]

CANONICAL_AGENT_ORDER: tuple[AgentName, ...] = (
    "sql_agent",
    "data_analyst_agent",
    "visualization_agent",
    "business_insights_agent",
)


class RoutingPlan(BaseModel):
    """Structured routing decision produced by the orchestrator LLM."""

    intent: UserIntent = Field(
        default="data_analysis",
        description="Classified business intelligence intent category.",
    )
    selected_agents: list[AgentName] = Field(
        default_factory=lambda: ["data_analyst_agent"],
        description="Ordered list of specialist agents needed to answer the request.",
    )
    execution_plan: list[str] = Field(
        default_factory=list,
        description="Step-by-step execution plan describing each selected agent's role.",
    )
    reasoning: str = Field(
        default="",
        description="Brief justification for the chosen agents and execution order.",
    )


class BIWorkflowState(TypedDict, total=False):
    """Shared LangGraph state passed across orchestrator, agent, and aggregation nodes."""

    user_question: str
    user_intent: str
    execution_plan: list[str]
    selected_agents: list[str]
    pending_agents: list[str]
    completed_agents: list[str]
    agent_results: dict[str, dict[str, Any]]
    analytical_findings: list[str]
    sql_results: dict[str, Any] | None
    charts: list[dict[str, Any]]
    business_insights: dict[str, Any] | None
    errors: list[str]
    final_response: str
    workflow_status: str
    step_count: int
    max_steps: int


def create_initial_state(question: str, max_steps: int = 10) -> BIWorkflowState:
    """Create a clean initial shared state dictionary for a BI workflow run."""
    return BIWorkflowState(
        user_question=question.strip(),
        user_intent="",
        execution_plan=[],
        selected_agents=[],
        pending_agents=[],
        completed_agents=[],
        agent_results={},
        analytical_findings=[],
        sql_results=None,
        charts=[],
        business_insights=None,
        errors=[],
        final_response="",
        workflow_status="initialized",
        step_count=0,
        max_steps=max_steps,
    )
