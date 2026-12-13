"""Independent AI-powered Business Insights Agent for executive analysis and reporting."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from sqlalchemy.engine import Engine

from database.db_manager import DEFAULT_DB_PATH, get_engine
from tools.insights_tools import analyze_business_kpis_data, create_insights_tools
from utils.llm_config import initialize_llm


DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "reports"

REPORT_SECTION_ORDER: tuple[str, ...] = (
    "Executive Summary",
    "Overall Business Performance",
    "Revenue and Sales Trends",
    "Regional Performance",
    "Product and Category Performance",
    "Customer Insights",
    "Potential Risks",
    "Business Opportunities",
    "Actionable Recommendations",
)

INSIGHTS_SYSTEM_PROMPT = """You are an expert Executive Business Insights Agent.

Your role is to analyze real business data using ONLY the provided analytical tools and produce evidence-based insights, risk assessments, opportunities, and actionable recommendations.

Strict reasoning rules:
1. Always invoke the relevant analytical tools before drawing conclusions.
2. Never invent numbers, growth rates, correlations, or causal claims not directly supported by tool outputs.
3. Explicitly separate:
   - observed_facts: quantitative facts directly measured in tool outputs (include exact values and units).
   - possible_factors_to_investigate: plausible hypotheses that CANNOT be proven from the current dataset alone and require further investigation.
   - recommendations: concrete, actionable next steps grounded in the observed findings.
4. Always note data_limitations (for example: missing marketing spend, margin/cost data, inventory levels, competitor pricing, customer feedback, or limited historical depth).
5. Include ONLY report sections supported by retrieved data; omit sections if supporting data was not retrieved or is insufficient.

Valid section keys (use exact spelling, omit unsupported ones):
- "Executive Summary"
- "Overall Business Performance"
- "Revenue and Sales Trends"
- "Regional Performance"
- "Product and Category Performance"
- "Customer Insights"
- "Potential Risks"
- "Business Opportunities"
- "Actionable Recommendations"

Once tool analysis is complete, respond ONLY with valid JSON using this exact schema:
{
  "key_numerical_findings": ["Fact 1 with exact figures and units", "..."],
  "observed_facts": ["Observed data-backed fact 1", "..."],
  "possible_factors_to_investigate": ["Unverified hypothesis 1 needing investigation", "..."],
  "recommendations": ["Actionable recommendation 1", "..."],
  "data_limitations": ["Limitation 1", "..."],
  "sections": {
    "Executive Summary": "...",
    "Overall Business Performance": "..."
  }
}
"""


@dataclass(frozen=True)
class BusinessInsightsReport:
    """Structured business insights report supporting Markdown and JSON export."""

    business_question: str
    data_sources: list[str]
    tools_used: list[str]
    key_numerical_findings: list[str]
    interpretation: dict[str, list[str]]
    recommendations: list[str]
    data_limitations: list[str]
    sections: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "business_question": self.business_question,
            "data_sources": list(self.data_sources),
            "tools_used": list(self.tools_used),
            "key_numerical_findings": list(self.key_numerical_findings),
            "interpretation": {
                "observed_facts": list(self.interpretation.get("observed_facts", [])),
                "possible_factors_to_investigate": list(
                    self.interpretation.get("possible_factors_to_investigate", [])
                ),
            },
            "recommendations": list(self.recommendations),
            "data_limitations": list(self.data_limitations),
            "sections": dict(self.sections),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize the structured report as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render the report in clean, executive Markdown format."""
        lines: list[str] = [
            "# Business Insights Report",
            "",
            f"**Business Question:** {self.business_question}",
            f"**Data Sources:** {', '.join(self.data_sources)}",
            f"**Analytical Tools Used:** {', '.join(self.tools_used) if self.tools_used else 'None'}",
            "",
        ]

        if self.key_numerical_findings:
            lines.append("## Key Numerical Findings")
            for item in self.key_numerical_findings:
                lines.append(f"- {item}")
            lines.append("")

        observed = self.interpretation.get("observed_facts", [])
        hypotheses = self.interpretation.get("possible_factors_to_investigate", [])
        if observed or hypotheses:
            lines.append("## Interpretation")
            if observed:
                lines.append("### Observed Facts (Data-Backed)")
                for item in observed:
                    lines.append(f"- {item}")
                lines.append("")
            if hypotheses:
                lines.append("### Possible Contributing Factors (Require Further Investigation)")
                for item in hypotheses:
                    lines.append(f"- {item}")
                lines.append("")

        for section_name in REPORT_SECTION_ORDER:
            content = self.sections.get(section_name)
            if content:
                lines.append(f"## {section_name}")
                lines.append(content.strip())
                lines.append("")

        if self.recommendations:
            lines.append("## Recommendations Summary")
            for idx, rec in enumerate(self.recommendations, start=1):
                lines.append(f"{idx}. {rec}")
            lines.append("")

        if self.data_limitations:
            lines.append("## Data Limitations")
            for lim in self.data_limitations:
                lines.append(f"- {lim}")
            lines.append("")

        return "\n".join(lines).strip()

    def export_report(
        self,
        output_path: Path | str,
        fmt: Literal["markdown", "json"] = "markdown",
    ) -> Path:
        """Export the report as a Markdown or JSON file."""
        normalized_fmt = fmt.strip().lower()
        if normalized_fmt not in {"markdown", "json"}:
            raise ValueError(
                f"Unsupported export format '{fmt}'. Choose 'markdown' or 'json'."
            )

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_markdown() if normalized_fmt == "markdown" else self.to_json()
        target.write_text(content, encoding="utf-8")
        return target

    def format_response(self) -> str:
        """Render the report for CLI or application display."""
        return self.to_markdown()


def _strip_code_fence(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown wrappers."""
    cleaned = raw_text.strip()
    match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return cleaned


def _coerce_str_list(value: Any) -> list[str]:
    """Normalize list/scalar JSON fields into a clean list of non-empty strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is not None and str(value).strip():
        return [str(value).strip()]
    return []


def _parse_report_payload(
    raw_content: Any,
    collected_limitations: list[str],
) -> dict[str, Any]:
    """Parse JSON report fields from the LLM with safe fallback for plain text."""
    raw_text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
    cleaned = _strip_code_fence(raw_text)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            raw_sections = parsed.get("sections") or {}
            ordered_sections: dict[str, str] = {}
            if isinstance(raw_sections, dict):
                for section_name in REPORT_SECTION_ORDER:
                    val = raw_sections.get(section_name)
                    if val is not None and str(val).strip():
                        ordered_sections[section_name] = str(val).strip()

            limitations = _coerce_str_list(parsed.get("data_limitations"))
            for item in collected_limitations:
                if item not in limitations:
                    limitations.append(item)

            return {
                "key_numerical_findings": _coerce_str_list(
                    parsed.get("key_numerical_findings")
                ),
                "observed_facts": _coerce_str_list(parsed.get("observed_facts")),
                "possible_factors_to_investigate": _coerce_str_list(
                    parsed.get("possible_factors_to_investigate")
                ),
                "recommendations": _coerce_str_list(parsed.get("recommendations")),
                "data_limitations": limitations,
                "sections": ordered_sections,
            }
    except (json.JSONDecodeError, TypeError):
        pass

    return {
        "key_numerical_findings": [],
        "observed_facts": [cleaned] if cleaned else [],
        "possible_factors_to_investigate": [],
        "recommendations": [],
        "data_limitations": list(collected_limitations),
        "sections": {"Executive Summary": cleaned} if cleaned else {},
    }


class BusinessInsightsAgent:
    """AI Business Insights Agent synthesizing analytical findings into executive reports."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        engine: Engine | None = None,
        max_iterations: int = 8,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self._owns_engine = engine is None
        self.engine: Engine = engine if engine is not None else get_engine(DEFAULT_DB_PATH)
        self.llm: BaseChatModel = llm if llm is not None else initialize_llm()
        self.max_iterations = max_iterations

        self.tools: list[BaseTool] = create_insights_tools(engine=self.engine)
        self._tool_map: dict[str, BaseTool] = {tool.name: tool for tool in self.tools}
        self._llm_with_tools = self.llm.bind_tools(self.tools)

    def close(self) -> None:
        """Dispose the SQLAlchemy engine if owned by this agent instance."""
        if self._owns_engine and self.engine is not None:
            self.engine.dispose()

    def _execute_tool_call(
        self, tool_call: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Invoke an analytical insights tool safely."""
        tool_name = str(tool_call.get("name", ""))
        tool_args = tool_call.get("args") or {}

        if tool_name not in self._tool_map:
            return tool_name, {
                "error": (
                    f"Unknown insights tool '{tool_name}'. "
                    f"Available tools: {sorted(self._tool_map.keys())}"
                )
            }

        tool = self._tool_map[tool_name]
        try:
            output = tool.invoke(tool_args)
            if isinstance(output, dict):
                return tool_name, output
            return tool_name, {"result": output}
        except Exception as exc:
            return tool_name, {"error": f"Insights tool '{tool_name}' failed: {exc}"}

    def generate_insights(self, question: str) -> BusinessInsightsReport:
        """Analyze a natural-language business request and produce a structured report."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business analysis request must be a non-empty string.")

        cleaned_question = question.strip()
        data_sources = ["SQLite database (customers, products, sales)"]

        # Fail gracefully without fabricating insights if no sales data exists.
        kpi_snapshot = analyze_business_kpis_data(self.engine)
        if not kpi_snapshot.get("has_data"):
            limitations = kpi_snapshot.get("data_limitations") or [
                "No sales transactions are available in the database."
            ]
            return BusinessInsightsReport(
                business_question=cleaned_question,
                data_sources=data_sources,
                tools_used=["business_kpi_analysis"],
                key_numerical_findings=[
                    "Total transactions: 0",
                    "Total revenue: $0.00 USD",
                ],
                interpretation={
                    "observed_facts": [
                        "The sales table contains zero transactions, so performance trends and customer/product drivers cannot be evaluated."
                    ],
                    "possible_factors_to_investigate": [],
                },
                recommendations=[
                    "Load processed business datasets into the SQLite database before running insights generation."
                ],
                data_limitations=list(limitations),
                sections={
                    "Executive Summary": (
                        "Insufficient data: no sales records were found in the database to answer this request."
                    )
                },
            )

        messages: list[BaseMessage] = [
            SystemMessage(content=INSIGHTS_SYSTEM_PROMPT),
            HumanMessage(content=cleaned_question),
        ]
        tools_used: list[str] = []
        collected_limitations: list[str] = [
            "Dataset covers transactional sales only; external factors such as marketing spend, profit margins, inventory stockouts, and competitor pricing are not included."
        ]

        for _ in range(self.max_iterations):
            ai_response: AIMessage = self._llm_with_tools.invoke(messages)
            messages.append(ai_response)

            tool_calls = getattr(ai_response, "tool_calls", None) or []
            if not tool_calls:
                parsed = _parse_report_payload(
                    ai_response.content, collected_limitations
                )
                return BusinessInsightsReport(
                    business_question=cleaned_question,
                    data_sources=data_sources,
                    tools_used=tools_used,
                    key_numerical_findings=parsed["key_numerical_findings"],
                    interpretation={
                        "observed_facts": parsed["observed_facts"],
                        "possible_factors_to_investigate": parsed[
                            "possible_factors_to_investigate"
                        ],
                    },
                    recommendations=parsed["recommendations"],
                    data_limitations=parsed["data_limitations"],
                    sections=parsed["sections"],
                )

            for call in tool_calls:
                tool_name, payload = self._execute_tool_call(call)
                if tool_name and tool_name not in tools_used:
                    tools_used.append(tool_name)

                for lim in payload.get("data_limitations", []) if isinstance(payload, dict) else []:
                    if lim not in collected_limitations:
                        collected_limitations.append(str(lim))

                call_id = str(call.get("id") or f"insights_call_{len(messages)}")
                messages.append(
                    ToolMessage(
                        content=json.dumps(payload, default=str),
                        tool_call_id=call_id,
                    )
                )

        return BusinessInsightsReport(
            business_question=cleaned_question,
            data_sources=data_sources,
            tools_used=tools_used,
            key_numerical_findings=[],
            interpretation={
                "observed_facts": [
                    "Analysis reached the maximum tool-calling iteration limit before final synthesis."
                ],
                "possible_factors_to_investigate": [],
            },
            recommendations=[
                "Narrow the scope of the business analysis request and try again."
            ],
            data_limitations=collected_limitations,
            sections={
                "Executive Summary": (
                    "The Business Insights Agent reached the maximum reasoning step limit before completing synthesis."
                )
            },
        )
