"""LangGraph multi-agent orchestration for the Business Intelligence system."""

from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Sequence
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from sqlalchemy.engine import Engine

from agents.business_insights_agent import BusinessInsightsAgent
from agents.data_analyst_agent import DataAnalystAgent
from agents.sql_agent import SQLAgent
from agents.visualization_agent import VisualizationAgent
from database.db_manager import DEFAULT_DB_PATH, get_engine
from orchestrator.state import (
    CANONICAL_AGENT_ORDER,
    BIWorkflowState,
    RoutingPlan,
    create_initial_state,
)
from utils.llm_config import initialize_llm


ORCHESTRATOR_SYSTEM_PROMPT = """You are the central Multi-Agent Business Intelligence Orchestrator.

Classify the user's request into one intent category and select ONLY the specialist agents required:

Available specialist agents:
- "sql_agent": Translates questions into safe read-only SQLite SELECT queries against customers, products, and sales tables.
- "data_analyst_agent": Performs statistical analysis, KPI summaries, data quality audits, and monthly trend calculations.
- "visualization_agent": Generates interactive Plotly charts (bar, line, pie, scatter, histogram) exported as HTML files.
- "business_insights_agent": Interprets analytical findings, identifies risks/opportunities/anomalies, and writes executive recommendations.

Intent categories and routing rules:
1. "data_analysis": Simple metrics, overview, quality checks, or statistical summaries -> ["data_analyst_agent"]
2. "sql_query": Explicit database/SQL/table queries or custom joins/rankings -> ["sql_agent"]
3. "visualization": Chart/plot requests -> ["sql_agent", "visualization_agent"] (or ["visualization_agent"] if simple)
4. "business_insights": Performance diagnosis, risks, opportunities, or strategic recommendations -> ["data_analyst_agent", "business_insights_agent"]
5. "comprehensive_analysis": Complete multi-step BI analysis requesting data + charts + insights/recommendations -> ["sql_agent", "data_analyst_agent", "visualization_agent", "business_insights_agent"]

Do NOT blindly select all agents for simple single-purpose questions.
Respond ONLY with valid JSON matching:
{
  "intent": "data_analysis|sql_query|visualization|business_insights|comprehensive_analysis",
  "selected_agents": ["..."],
  "execution_plan": ["Step 1: ...", "Step 2: ..."],
  "reasoning": "Brief explanation of agent selection."
}
"""

DEFAULT_AGENTS_BY_INTENT: dict[str, list[str]] = {
    "data_analysis": ["data_analyst_agent"],
    "sql_query": ["sql_agent"],
    "visualization": ["sql_agent", "visualization_agent"],
    "business_insights": ["data_analyst_agent", "business_insights_agent"],
    "comprehensive_analysis": list(CANONICAL_AGENT_ORDER),
}


@dataclass(frozen=True)
class OrchestratorResult:
    """Structured result returned by the LangGraph multi-agent BI workflow."""

    user_question: str
    user_intent: str
    execution_plan: list[str]
    agents_selected: list[str]
    agent_results: dict[str, dict[str, Any]]
    generated_chart_paths: list[str]
    business_insights: dict[str, Any] | None
    final_response: str
    execution_status: str
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "user_question": self.user_question,
            "user_intent": self.user_intent,
            "execution_plan": list(self.execution_plan),
            "agents_selected": list(self.agents_selected),
            "agent_results": dict(self.agent_results),
            "generated_chart_paths": list(self.generated_chart_paths),
            "business_insights": self.business_insights,
            "final_response": self.final_response,
            "execution_status": self.execution_status,
            "errors": list(self.errors),
        }

    def format_response(self) -> str:
        """Render the complete orchestrated BI report for display."""
        return self.final_response


def _strip_code_fence(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown wrappers."""
    cleaned = raw_text.strip()
    match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return cleaned


def _deduplicate_preserving_order(items: Sequence[str]) -> list[str]:
    """Deduplicate non-empty strings while preserving original order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = str(item).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def normalize_routing_plan(plan: RoutingPlan) -> RoutingPlan:
    """Ensure selected agents are valid, deduplicated, and ordered for collaboration."""
    valid_set = set(CANONICAL_AGENT_ORDER)
    requested = [agent for agent in plan.selected_agents if agent in valid_set]
    if not requested:
        requested = list(
            DEFAULT_AGENTS_BY_INTENT.get(plan.intent, ["data_analyst_agent"])
        )

    ordered_agents = [
        agent for agent in CANONICAL_AGENT_ORDER if agent in requested
    ]
    execution_plan = [step.strip() for step in plan.execution_plan if step.strip()]
    if not execution_plan:
        execution_plan = [f"Run {agent}" for agent in ordered_agents]

    return RoutingPlan(
        intent=plan.intent,
        selected_agents=ordered_agents,
        execution_plan=execution_plan,
        reasoning=plan.reasoning.strip(),
    )


def _select_routing_plan(llm: BaseChatModel, question: str) -> RoutingPlan:
    """Invoke the orchestrator LLM using structured output with JSON fallback."""
    messages = [
        SystemMessage(content=ORCHESTRATOR_SYSTEM_PROMPT),
        HumanMessage(content=f"User business request: {question}"),
    ]

    try:
        structured_llm = llm.with_structured_output(RoutingPlan)
        selected = structured_llm.invoke(messages)
        if isinstance(selected, RoutingPlan):
            return normalize_routing_plan(selected)
        if isinstance(selected, dict):
            return normalize_routing_plan(RoutingPlan(**selected))
    except NotImplementedError:
        pass
    except Exception:
        pass

    raw_response = llm.invoke(messages)
    content = getattr(raw_response, "content", raw_response)
    text_content = content if isinstance(content, str) else json.dumps(content)
    cleaned = _strip_code_fence(text_content)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Orchestrator could not parse routing plan JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Orchestrator routing output must be a JSON object.")

    return normalize_routing_plan(RoutingPlan(**parsed))


def _invoke_with_retry(
    operation: Callable[[], Any],
    max_retries: int,
) -> Any:
    """Execute a callable with bounded retries for recoverable failures."""
    last_exc: Exception | None = None
    for _ in range(max_retries + 1):
        try:
            return operation()
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _build_analyst_prompt(state: BIWorkflowState) -> str:
    """Enrich the Data Analyst question with verified upstream SQL findings if present."""
    question = state.get("user_question", "")
    sql_results = state.get("sql_results")
    if sql_results and sql_results.get("execution_status") == "success":
        return (
            f"{question}\n\n"
            "Verified upstream SQL context (use analytical tools to verify or expand):\n"
            f"- SQL executed: {sql_results.get('generated_sql')}\n"
            f"- Summary: {sql_results.get('result_summary')}"
        )
    return question


def _build_visualization_prompt(state: BIWorkflowState) -> str:
    """Enrich the Visualization request with verified upstream metric focus if available."""
    question = state.get("user_question", "")
    context_notes: list[str] = []
    sql_results = state.get("sql_results")
    if sql_results and sql_results.get("execution_status") == "success":
        context_notes.append(f"SQL summary: {sql_results.get('result_summary')}")
    findings = state.get("analytical_findings") or []
    if findings:
        context_notes.append(f"Analytical findings: {'; '.join(findings[:3])}")
    if not context_notes:
        return question
    return f"{question}\n\nUpstream analytical context: {' | '.join(context_notes)}"


def _build_insights_prompt(state: BIWorkflowState) -> str:
    """Pass verified upstream SQL, analytical, and chart context to BusinessInsightsAgent."""
    question = state.get("user_question", "")
    parts: list[str] = [question]
    upstream_blocks: list[str] = []

    sql_results = state.get("sql_results")
    if sql_results and sql_results.get("execution_status") == "success":
        upstream_blocks.append(
            f"SQL Agent summary ({sql_results.get('row_count')} rows): "
            f"{sql_results.get('result_summary')}"
        )

    findings = state.get("analytical_findings") or []
    if findings:
        upstream_blocks.append(
            "Data Analyst verified findings: " + "; ".join(findings)
        )

    charts = state.get("charts") or []
    if charts:
        chart_desc = ", ".join(
            f"{c.get('chart_type')} ('{c.get('chart_title')}')" for c in charts
        )
        upstream_blocks.append(f"Generated charts: {chart_desc}")

    if upstream_blocks:
        parts.append(
            "\nUpstream multi-agent context (verify via your insights tools before citing):\n- "
            + "\n- ".join(upstream_blocks)
        )
    return "\n".join(parts)


class BusinessIntelligenceOrchestrator:
    """Central LangGraph orchestrator coordinating all four BI specialist agents."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        engine: Engine | None = None,
        *,
        sql_agent: Any = ...,
        data_analyst_agent: Any = ...,
        visualization_agent: Any = ...,
        business_insights_agent: Any = ...,
        max_steps: int = 10,
        max_agent_retries: int = 1,
        use_checkpointer: bool = True,
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2.")
        if max_agent_retries < 0:
            raise ValueError("max_agent_retries cannot be negative.")

        self._owns_engine = engine is None and any(
            arg is ... for arg in (sql_agent, visualization_agent, business_insights_agent)
        )
        self.engine: Engine | None = (
            engine
            if engine is not None
            else (get_engine(DEFAULT_DB_PATH) if self._owns_engine else None)
        )
        self.llm: BaseChatModel = llm if llm is not None else initialize_llm()
        self.max_steps = max_steps
        self.max_agent_retries = max_agent_retries

        # Sentinel `...` creates the default specialist agent; passing `None` marks it unavailable.
        self._owns_sql = sql_agent is ...
        self.sql_agent = (
            SQLAgent(llm=self.llm, engine=self.engine)
            if sql_agent is ...
            else sql_agent
        )
        self.data_analyst_agent = (
            DataAnalystAgent(llm=self.llm)
            if data_analyst_agent is ...
            else data_analyst_agent
        )
        self._owns_viz = visualization_agent is ...
        self.visualization_agent = (
            VisualizationAgent(llm=self.llm, engine=self.engine)
            if visualization_agent is ...
            else visualization_agent
        )
        self._owns_insights = business_insights_agent is ...
        self.business_insights_agent = (
            BusinessInsightsAgent(llm=self.llm, engine=self.engine)
            if business_insights_agent is ...
            else business_insights_agent
        )

        self.checkpointer = MemorySaver() if use_checkpointer else None
        self.graph = self._build_graph()

    def close(self) -> None:
        """Cleanly dispose owned agent/engine resources."""
        if self._owns_sql and self.sql_agent is not None and hasattr(self.sql_agent, "close"):
            self.sql_agent.close()
        if self._owns_viz and self.visualization_agent is not None and hasattr(self.visualization_agent, "close"):
            self.visualization_agent.close()
        if self._owns_insights and self.business_insights_agent is not None and hasattr(self.business_insights_agent, "close"):
            self.business_insights_agent.close()
        if self._owns_engine and self.engine is not None:
            self.engine.dispose()

    def _orchestrator_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Classify user intent, select agents, and build the execution plan."""
        question = state.get("user_question", "")
        step_count = int(state.get("step_count", 0)) + 1
        errors = list(state.get("errors") or [])

        try:
            plan = _select_routing_plan(self.llm, question)
        except Exception as exc:
            errors.append(f"Orchestrator routing failed: {exc}")
            return {
                "user_intent": "unknown",
                "execution_plan": [],
                "selected_agents": [],
                "pending_agents": [],
                "errors": errors,
                "workflow_status": "failed",
                "step_count": step_count,
            }

        return {
            "user_intent": plan.intent,
            "execution_plan": plan.execution_plan,
            "selected_agents": list(plan.selected_agents),
            "pending_agents": list(plan.selected_agents),
            "workflow_status": "running",
            "step_count": step_count,
        }

    def _advance_queue(
        self, state: BIWorkflowState, agent_name: str
    ) -> tuple[list[str], list[str], int]:
        """Pop ``agent_name`` from pending_agents and record completion + step count."""
        pending = [a for a in (state.get("pending_agents") or []) if a != agent_name]
        completed = list(state.get("completed_agents") or [])
        if agent_name not in completed:
            completed.append(agent_name)
        step_count = int(state.get("step_count", 0)) + 1
        return pending, completed, step_count

    def _sql_agent_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Execute SQLAgent and store SQL query results in shared state."""
        pending, completed, step_count = self._advance_queue(state, "sql_agent")
        agent_results = dict(state.get("agent_results") or {})
        errors = list(state.get("errors") or [])

        if self.sql_agent is None:
            errors.append("SQL Agent is unavailable.")
            return {
                "pending_agents": pending,
                "completed_agents": completed,
                "errors": errors,
                "step_count": step_count,
            }

        try:
            result = _invoke_with_retry(
                lambda: self.sql_agent.answer_question(state.get("user_question", "")),
                self.max_agent_retries,
            )
            payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
            if not payload:
                errors.append("SQL Agent returned an empty result.")
            else:
                agent_results["sql_agent"] = payload
                if payload.get("execution_status") in {"rejected", "failed"}:
                    errors.append(
                        f"SQL Agent execution status '{payload.get('execution_status')}': "
                        f"{payload.get('explanation', 'Query failed.')}"
                    )
                return {
                    "pending_agents": pending,
                    "completed_agents": completed,
                    "agent_results": agent_results,
                    "sql_results": payload,
                    "errors": errors,
                    "step_count": step_count,
                }
        except Exception as exc:
            errors.append(f"SQL Agent failed: {exc}")

        return {
            "pending_agents": pending,
            "completed_agents": completed,
            "agent_results": agent_results,
            "errors": errors,
            "step_count": step_count,
        }

    def _data_analyst_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Execute DataAnalystAgent with optional upstream SQL context."""
        pending, completed, step_count = self._advance_queue(state, "data_analyst_agent")
        agent_results = dict(state.get("agent_results") or {})
        findings = list(state.get("analytical_findings") or [])
        errors = list(state.get("errors") or [])

        if self.data_analyst_agent is None:
            errors.append("Data Analyst Agent is unavailable.")
            return {
                "pending_agents": pending,
                "completed_agents": completed,
                "errors": errors,
                "step_count": step_count,
            }

        prompt = _build_analyst_prompt(state)
        try:
            result = _invoke_with_retry(
                lambda: self.data_analyst_agent.analyze(prompt),
                self.max_agent_retries,
            )
            payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
            if not payload:
                errors.append("Data Analyst Agent returned an empty result.")
            else:
                agent_results["data_analyst_agent"] = payload
                new_findings = payload.get("key_findings") or []
                findings = _deduplicate_preserving_order(findings + list(new_findings))
        except Exception as exc:
            errors.append(f"Data Analyst Agent failed: {exc}")

        return {
            "pending_agents": pending,
            "completed_agents": completed,
            "agent_results": agent_results,
            "analytical_findings": findings,
            "errors": errors,
            "step_count": step_count,
        }

    def _visualization_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Execute VisualizationAgent and record chart metadata & file paths."""
        pending, completed, step_count = self._advance_queue(state, "visualization_agent")
        agent_results = dict(state.get("agent_results") or {})
        charts = list(state.get("charts") or [])
        errors = list(state.get("errors") or [])

        if self.visualization_agent is None:
            errors.append("Visualization Agent is unavailable.")
            return {
                "pending_agents": pending,
                "completed_agents": completed,
                "errors": errors,
                "step_count": step_count,
            }

        prompt = _build_visualization_prompt(state)
        try:
            result = _invoke_with_retry(
                lambda: self.visualization_agent.create_visualization(prompt),
                self.max_agent_retries,
            )
            payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
            if not payload:
                errors.append("Visualization Agent returned an empty result.")
            else:
                agent_results["visualization_agent"] = payload
                charts.append(payload)
        except Exception as exc:
            errors.append(f"Visualization Agent failed: {exc}")

        return {
            "pending_agents": pending,
            "completed_agents": completed,
            "agent_results": agent_results,
            "charts": charts,
            "errors": errors,
            "step_count": step_count,
        }

    def _business_insights_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Execute BusinessInsightsAgent using combined upstream findings."""
        pending, completed, step_count = self._advance_queue(
            state, "business_insights_agent"
        )
        agent_results = dict(state.get("agent_results") or {})
        errors = list(state.get("errors") or [])

        if self.business_insights_agent is None:
            errors.append("Business Insights Agent is unavailable.")
            return {
                "pending_agents": pending,
                "completed_agents": completed,
                "errors": errors,
                "step_count": step_count,
            }

        prompt = _build_insights_prompt(state)
        try:
            result = _invoke_with_retry(
                lambda: self.business_insights_agent.generate_insights(prompt),
                self.max_agent_retries,
            )
            payload = result.to_dict() if hasattr(result, "to_dict") else dict(result)
            if not payload:
                errors.append("Business Insights Agent returned an empty result.")
            else:
                agent_results["business_insights_agent"] = payload
                return {
                    "pending_agents": pending,
                    "completed_agents": completed,
                    "agent_results": agent_results,
                    "business_insights": payload,
                    "errors": errors,
                    "step_count": step_count,
                }
        except Exception as exc:
            errors.append(f"Business Insights Agent failed: {exc}")

        return {
            "pending_agents": pending,
            "completed_agents": completed,
            "agent_results": agent_results,
            "errors": errors,
            "step_count": step_count,
        }

    def _route_next_node(self, state: BIWorkflowState) -> str:
        """Conditionally route to the next pending specialist agent or aggregator."""
        step_count = int(state.get("step_count", 0))
        max_steps = int(state.get("max_steps", self.max_steps))
        if step_count >= max_steps:
            return "aggregator"

        completed = set(state.get("completed_agents") or [])
        for candidate in state.get("pending_agents") or []:
            if candidate in CANONICAL_AGENT_ORDER and candidate not in completed:
                return candidate
        return "aggregator"

    def _aggregate_results_node(self, state: BIWorkflowState) -> dict[str, Any]:
        """Combine all agent outputs into a unified, clearly attributed final response."""
        step_count = int(state.get("step_count", 0)) + 1
        max_steps = int(state.get("max_steps", self.max_steps))
        errors = list(state.get("errors") or [])
        pending = list(state.get("pending_agents") or [])

        if pending and step_count - 1 >= max_steps:
            errors.append(
                f"Workflow step limit ({max_steps}) reached before completing: {', '.join(pending)}."
            )

        agent_results = state.get("agent_results") or {}
        sql_results = state.get("sql_results")
        analytical_findings = list(state.get("analytical_findings") or [])
        charts = list(state.get("charts") or [])
        insights = state.get("business_insights")

        # Gather verified numerical findings without duplicating identical statements.
        verified_facts: list[str] = list(analytical_findings)
        if sql_results and sql_results.get("execution_status") == "success":
            if sql_results.get("result_summary"):
                verified_facts.append(str(sql_results["result_summary"]))
        if insights:
            verified_facts.extend(insights.get("key_numerical_findings") or [])
            interp = insights.get("interpretation") or {}
            verified_facts.extend(interp.get("observed_facts") or [])
        verified_facts = _deduplicate_preserving_order(verified_facts)

        # Separate AI interpretations and hypotheses from verified numbers.
        ai_interpretations: list[str] = []
        analyst_payload = agent_results.get("data_analyst_agent")
        if analyst_payload and analyst_payload.get("final_explanation"):
            ai_interpretations.append(str(analyst_payload["final_explanation"]))
        if sql_results and sql_results.get("explanation"):
            ai_interpretations.append(str(sql_results["explanation"]))
        if insights:
            interp = insights.get("interpretation") or {}
            for hyp in interp.get("possible_factors_to_investigate") or []:
                ai_interpretations.append(f"Possible factor (requires investigation): {hyp}")
            exec_summary = (insights.get("sections") or {}).get("Executive Summary")
            if exec_summary:
                ai_interpretations.append(str(exec_summary))
        ai_interpretations = _deduplicate_preserving_order(ai_interpretations)

        recommendations = _deduplicate_preserving_order(
            (insights.get("recommendations") or []) if insights else []
        )
        limitations = _deduplicate_preserving_order(
            (insights.get("data_limitations") or []) if insights else []
        )

        # Determine final workflow status.
        has_successful_output = bool(
            (sql_results and sql_results.get("execution_status") == "success")
            or analyst_payload
            or charts
            or insights
        )
        if not has_successful_output and errors:
            workflow_status = "failed"
        elif errors:
            workflow_status = "completed_with_warnings"
        elif not agent_results:
            workflow_status = "completed_with_warnings"
        else:
            workflow_status = "completed"

        lines: list[str] = [
            "# Multi-Agent Business Intelligence Report",
            "",
            f"**Question:** {state.get('user_question', '')}",
            f"**Identified Intent:** {state.get('user_intent', 'unknown')}",
            f"**Agents Executed:** {', '.join(state.get('completed_agents') or []) or 'None'}",
            f"**Workflow Status:** {workflow_status}",
            "",
        ]

        if verified_facts:
            lines.append("## Verified Numerical Findings")
            for fact in verified_facts:
                lines.append(f"- {fact}")
            lines.append("")

        if sql_results and sql_results.get("generated_sql"):
            lines.append("## SQL Query Executed")
            lines.append(f"- **Status:** {sql_results.get('execution_status')}")
            lines.append(f"- **SQL:** `{sql_results.get('generated_sql')}`")
            lines.append("")

        if charts:
            lines.append("## Generated Visualizations")
            for chart in charts:
                lines.append(
                    f"- **{chart.get('chart_title')}** ({chart.get('chart_type')}): "
                    f"`{chart.get('html_file_path')}`"
                )
                if chart.get("explanation"):
                    lines.append(f"  - {chart['explanation']}")
            lines.append("")

        if ai_interpretations:
            lines.append("## AI-Generated Interpretation")
            for note in ai_interpretations:
                lines.append(f"- {note}")
            lines.append("")

        if recommendations:
            lines.append("## Business Recommendations")
            for idx, rec in enumerate(recommendations, start=1):
                lines.append(f"{idx}. {rec}")
            lines.append("")

        if limitations:
            lines.append("## Data Limitations")
            for lim in limitations:
                lines.append(f"- {lim}")
            lines.append("")

        if errors:
            lines.append("## Execution Notes & Errors")
            for err in errors:
                lines.append(f"- {err}")
            lines.append("")

        if not (verified_facts or charts or ai_interpretations or errors):
            lines.append(
                "No analytical results were returned by the selected agents for this request."
            )

        return {
            "errors": errors,
            "final_response": "\n".join(lines).strip(),
            "workflow_status": workflow_status,
            "step_count": step_count,
        }

    def _build_graph(self):
        """Construct and compile the LangGraph StateGraph workflow."""
        builder = StateGraph(BIWorkflowState)

        builder.add_node("orchestrator", self._orchestrator_node)
        builder.add_node("sql_agent", self._sql_agent_node)
        builder.add_node("data_analyst_agent", self._data_analyst_node)
        builder.add_node("visualization_agent", self._visualization_node)
        builder.add_node("business_insights_agent", self._business_insights_node)
        builder.add_node("aggregator", self._aggregate_results_node)

        routing_targets = {
            "sql_agent": "sql_agent",
            "data_analyst_agent": "data_analyst_agent",
            "visualization_agent": "visualization_agent",
            "business_insights_agent": "business_insights_agent",
            "aggregator": "aggregator",
        }

        builder.add_edge(START, "orchestrator")
        builder.add_conditional_edges(
            "orchestrator", self._route_next_node, routing_targets
        )
        for agent_node in CANONICAL_AGENT_ORDER:
            builder.add_conditional_edges(
                agent_node, self._route_next_node, routing_targets
            )
        builder.add_edge("aggregator", END)

        return builder.compile(checkpointer=self.checkpointer)

    def run(
        self,
        question: str,
        *,
        recursion_limit: int = 25,
        max_steps: int | None = None,
        thread_id: str | None = None,
    ) -> OrchestratorResult:
        """Execute the compiled LangGraph workflow for a natural-language question."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question must be a non-empty string.")
        if recursion_limit < 2:
            raise ValueError("recursion_limit must be at least 2.")

        effective_max_steps = max_steps if max_steps is not None else self.max_steps
        if effective_max_steps < 2:
            raise ValueError("max_steps must be at least 2.")

        initial_state = create_initial_state(question, max_steps=effective_max_steps)
        run_config: dict[str, Any] = {"recursion_limit": recursion_limit}
        if self.checkpointer is not None:
            run_config["configurable"] = {
                "thread_id": thread_id or str(uuid.uuid4())
            }

        final_state = self.graph.invoke(initial_state, config=run_config)

        chart_paths = [
            str(chart["html_file_path"])
            for chart in (final_state.get("charts") or [])
            if chart.get("html_file_path")
        ]

        return OrchestratorResult(
            user_question=final_state.get("user_question", question.strip()),
            user_intent=final_state.get("user_intent", ""),
            execution_plan=list(final_state.get("execution_plan") or []),
            agents_selected=list(final_state.get("selected_agents") or []),
            agent_results=dict(final_state.get("agent_results") or {}),
            generated_chart_paths=chart_paths,
            business_insights=final_state.get("business_insights"),
            final_response=final_state.get("final_response", ""),
            execution_status=final_state.get("workflow_status", "unknown"),
            errors=list(final_state.get("errors") or []),
        )


def run_bi_workflow(
    question: str,
    *,
    llm: BaseChatModel | None = None,
    engine: Engine | None = None,
    recursion_limit: int = 25,
    max_steps: int = 10,
    max_agent_retries: int = 1,
    use_checkpointer: bool = True,
    thread_id: str | None = None,
) -> OrchestratorResult:
    """Convenience entry point to execute the full LangGraph BI workflow."""
    orchestrator = BusinessIntelligenceOrchestrator(
        llm=llm,
        engine=engine,
        max_steps=max_steps,
        max_agent_retries=max_agent_retries,
        use_checkpointer=use_checkpointer,
    )
    try:
        return orchestrator.run(
            question,
            recursion_limit=recursion_limit,
            max_steps=max_steps,
            thread_id=thread_id,
        )
    finally:
        orchestrator.close()
