"""Independent AI-powered Data Analyst Agent using LangChain tool calling."""

from dataclasses import dataclass
import json
import re
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from tools.analysis_tools import ANALYSIS_TOOLS
from utils.llm_config import initialize_llm


SYSTEM_PROMPT = """You are an expert Business Intelligence Data Analyst Agent.

Your responsibility is to answer business questions accurately using ONLY the provided analytical tools.

Strict operating rules:
1. Always call one or more relevant analytical tools before answering data questions.
2. Never invent, guess, or manually extrapolate numerical values—report only facts returned by the tools, including units (e.g., USD, rows, units, %).
3. If the available datasets or tools cannot answer part or all of the user's question, clearly state that limitation instead of guessing.
4. Once you have gathered enough tool outputs, respond ONLY with valid JSON matching this exact structure:
{
  "question_understood": "Brief restatement of the user's question.",
  "key_findings": [
    "Key quantitative finding 1 with exact units",
    "Key quantitative finding 2 with exact units"
  ],
  "final_explanation": "Clear, concise executive explanation grounded strictly in the tool outputs."
}
"""


@dataclass(frozen=True)
class AnalysisResult:
    """Structured output returned by the Data Analyst Agent."""

    question_understood: str
    tools_used: list[str]
    key_findings: list[str]
    final_explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "question_understood": self.question_understood,
            "tools_used": list(self.tools_used),
            "key_findings": list(self.key_findings),
            "final_explanation": self.final_explanation,
        }

    def format_response(self) -> str:
        """Render the structured result in a clean human-readable report."""
        tools_text = ", ".join(self.tools_used) if self.tools_used else "None"
        findings_lines = "\n".join(f"  - {item}" for item in self.key_findings)
        return (
            f"Question understood:\n  {self.question_understood}\n\n"
            f"Tools used:\n  {tools_text}\n\n"
            f"Key findings:\n{findings_lines}\n\n"
            f"Final explanation:\n  {self.final_explanation}"
        )


def _strip_markdown_code_fence(raw_text: str) -> str:
    """Remove optional ```json ... ``` wrappers around JSON responses."""
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _extract_structured_fields(raw_content: Any, original_question: str) -> tuple[str, list[str], str]:
    """Parse JSON or fallback plain-text LLM output into structured response fields."""
    text_content = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
    cleaned = _strip_markdown_code_fence(text_content)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            question_understood = str(
                parsed.get("question_understood") or original_question
            ).strip()
            raw_findings = parsed.get("key_findings")
            if isinstance(raw_findings, list):
                key_findings = [str(item).strip() for item in raw_findings if str(item).strip()]
            elif raw_findings:
                key_findings = [str(raw_findings).strip()]
            else:
                key_findings = []
            final_explanation = str(
                parsed.get("final_explanation") or cleaned
            ).strip()
            if not key_findings and final_explanation:
                key_findings = [final_explanation]
            return question_understood, key_findings, final_explanation
    except (json.JSONDecodeError, TypeError):
        pass

    bullet_findings = [
        line.lstrip("-*• ").strip()
        for line in cleaned.splitlines()
        if line.strip().startswith(("-", "*", "•"))
    ]
    key_findings = bullet_findings if bullet_findings else ([cleaned] if cleaned else ["No findings returned."])
    return original_question, key_findings, cleaned or "No explanation was generated."


class DataAnalystAgent:
    """AI Data Analyst Agent that answers business questions via LangChain tool calling."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        tools: Sequence[BaseTool] | None = None,
        max_iterations: int = 6,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self.llm: BaseChatModel = llm if llm is not None else initialize_llm()
        self.tools: list[BaseTool] = list(tools) if tools is not None else list(ANALYSIS_TOOLS)
        if not self.tools:
            raise ValueError("At least one analytical tool must be provided.")

        self._tool_map: dict[str, BaseTool] = {tool.name: tool for tool in self.tools}
        self._llm_with_tools = self.llm.bind_tools(self.tools)
        self.max_iterations = max_iterations

    def _execute_tool_call(self, tool_call: dict[str, Any]) -> tuple[str, str]:
        """Validate and invoke a single tool call requested by the LLM."""
        tool_name = str(tool_call.get("name", ""))
        tool_args = tool_call.get("args") or {}

        if tool_name not in self._tool_map:
            payload = {
                "error": (
                    f"Unknown tool '{tool_name}'. "
                    f"Available tools: {sorted(self._tool_map.keys())}"
                )
            }
            return tool_name, json.dumps(payload)

        tool = self._tool_map[tool_name]
        try:
            output = tool.invoke(tool_args)
            if isinstance(output, str):
                return tool_name, output
            return tool_name, json.dumps(output, default=str)
        except Exception as exc:
            return tool_name, json.dumps({"error": f"Tool '{tool_name}' failed: {exc}"})

    def analyze(self, question: str) -> AnalysisResult:
        """Analyze a natural-language business question using tool calling."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question must be a non-empty string.")

        cleaned_question = question.strip()
        messages: list[BaseMessage] = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=cleaned_question),
        ]
        tools_used: list[str] = []

        for _ in range(self.max_iterations):
            ai_response: AIMessage = self._llm_with_tools.invoke(messages)
            messages.append(ai_response)

            tool_calls = getattr(ai_response, "tool_calls", None) or []
            if not tool_calls:
                question_understood, key_findings, final_explanation = _extract_structured_fields(
                    ai_response.content, cleaned_question
                )
                return AnalysisResult(
                    question_understood=question_understood,
                    tools_used=tools_used,
                    key_findings=key_findings,
                    final_explanation=final_explanation,
                )

            for call in tool_calls:
                tool_name, serialized_output = self._execute_tool_call(call)
                if tool_name and tool_name not in tools_used:
                    tools_used.append(tool_name)
                call_id = str(call.get("id") or f"call_{len(messages)}")
                messages.append(
                    ToolMessage(content=serialized_output, tool_call_id=call_id)
                )

        return AnalysisResult(
            question_understood=cleaned_question,
            tools_used=tools_used,
            key_findings=[
                "Data analysis reached the maximum tool-calling iteration limit before producing a final summary."
            ],
            final_explanation=(
                "The agent could not complete synthesis within the configured iteration limit. "
                "Please narrow or rephrase the question."
            ),
        )
