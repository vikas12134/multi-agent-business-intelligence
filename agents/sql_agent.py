"""Independent AI-powered SQL Agent using LangChain tool calling and AST validation."""

from dataclasses import dataclass
import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from sqlalchemy.engine import Engine

from database.db_manager import DEFAULT_DB_PATH, get_engine
from tools.sql_tools import DEFAULT_MAX_ROWS, create_sql_tools
from utils.llm_config import initialize_llm


SQL_AGENT_SYSTEM_PROMPT = """You are an expert SQLite Business Intelligence SQL Agent.

Your job is to translate natural-language business questions into safe, accurate SQLite SELECT queries using ONLY the provided SQL tools.

Strict rules:
1. Always call `get_database_schema` first so your SQL uses actual table names, column names, and foreign-key relationships.
2. Generate SQLite-compatible read-only SELECT queries only. Never write INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, or multi-statement SQL.
3. Validate the query with `validate_sql_query` or execute it directly with `execute_sql_query` (which enforces validation and row limits).
4. If a SQL query fails validation or syntax/schema checks, inspect the returned error, fix the SQL, and retry.
5. Never invent query results or numbers not returned by `execute_sql_query`.
6. Once finished, respond ONLY with valid JSON using this exact schema:
{
  "result_summary": "Concise factual summary of rows/metrics returned (or why no query succeeded).",
  "explanation": "Clear natural-language explanation answering the user's business question based strictly on the query results."
}
"""


@dataclass(frozen=True)
class SQLAgentResult:
    """Structured response returned by the SQL Agent."""

    original_question: str
    generated_sql: str | None
    execution_status: str
    result_summary: str
    explanation: str
    tools_used: list[str]
    row_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "original_question": self.original_question,
            "generated_sql": self.generated_sql,
            "execution_status": self.execution_status,
            "result_summary": self.result_summary,
            "explanation": self.explanation,
            "tools_used": list(self.tools_used),
            "row_count": self.row_count,
        }

    def format_response(self) -> str:
        """Render the SQL Agent result in a clear, structured report."""
        tools_text = ", ".join(self.tools_used) if self.tools_used else "None"
        sql_text = self.generated_sql or "None"
        return (
            f"Original business question:\n  {self.original_question}\n\n"
            f"Generated SQL query:\n  {sql_text}\n\n"
            f"Query execution status:\n  {self.execution_status}\n\n"
            f"Tools used:\n  {tools_text}\n\n"
            f"Result summary:\n  {self.result_summary}\n\n"
            f"Natural-language explanation:\n  {self.explanation}"
        )


def _strip_code_fence(text_value: str) -> str:
    """Remove optional ```json ... ``` markdown wrappers."""
    cleaned = text_value.strip()
    match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return cleaned


def _sanitize_error_for_user(message: str) -> str:
    """Strip filesystem paths or internal connection details from error messages."""
    sanitized = re.sub(r"[A-Za-z]:\\[^\s'\"]+", "[path]", message)
    sanitized = re.sub(r"sqlite:///[^\s'\"]+", "sqlite:///[redacted]", sanitized)
    return sanitized.strip()


def _parse_final_explanation(raw_content: Any, fallback_summary: str) -> tuple[str, str]:
    """Parse JSON or fallback text from the final LLM response."""
    raw_text = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
    cleaned = _strip_code_fence(raw_text)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            summary = str(parsed.get("result_summary") or fallback_summary).strip()
            explanation = str(parsed.get("explanation") or cleaned).strip()
            return summary, explanation
    except (json.JSONDecodeError, TypeError):
        pass

    return fallback_summary, (cleaned or fallback_summary)


class SQLAgent:
    """AI SQL Agent converting natural-language questions into validated SQLite queries."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        engine: Engine | None = None,
        max_rows: int = DEFAULT_MAX_ROWS,
        max_sql_retries: int = 2,
        max_iterations: int = 8,
    ) -> None:
        if max_sql_retries < 0:
            raise ValueError("max_sql_retries cannot be negative.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        self._owns_engine = engine is None
        self.engine: Engine = engine if engine is not None else get_engine(DEFAULT_DB_PATH)
        self.llm: BaseChatModel = llm if llm is not None else initialize_llm()
        self.max_rows = max_rows
        self.max_sql_retries = max_sql_retries
        self.max_iterations = max_iterations

        self.tools: list[BaseTool] = create_sql_tools(
            engine=self.engine, default_max_rows=max_rows
        )
        self._tool_map: dict[str, BaseTool] = {tool.name: tool for tool in self.tools}
        self._llm_with_tools = self.llm.bind_tools(self.tools)

    def close(self) -> None:
        """Dispose the SQLAlchemy engine if owned by this agent instance."""
        if self._owns_engine and self.engine is not None:
            self.engine.dispose()

    def _execute_tool_call(
        self, tool_call: dict[str, Any]
    ) -> tuple[str, dict[str, Any], bool]:
        """Execute a tool call through the validation layer and return structured state."""
        tool_name = str(tool_call.get("name", ""))
        tool_args = tool_call.get("args") or {}

        if tool_name not in self._tool_map:
            return (
                tool_name,
                {
                    "status": "rejected",
                    "error": (
                        f"Unknown tool '{tool_name}'. "
                        f"Available tools: {sorted(self._tool_map.keys())}"
                    ),
                },
                False,
            )

        tool = self._tool_map[tool_name]
        try:
            output = tool.invoke(tool_args)
            if isinstance(output, str):
                # LangChain handle_tool_error returns formatted error strings on failure.
                if output.startswith("SQL tool error:"):
                    return (
                        tool_name,
                        {
                            "status": "rejected",
                            "error": _sanitize_error_for_user(output),
                        },
                        False,
                    )
                return tool_name, {"status": "success", "output": output}, True
            if isinstance(output, dict):
                return tool_name, output, True
            return tool_name, {"status": "success", "output": output}, True
        except ValueError as exc:
            return (
                tool_name,
                {
                    "status": "rejected",
                    "error": _sanitize_error_for_user(str(exc)),
                },
                False,
            )
        except Exception as exc:
            return (
                tool_name,
                {
                    "status": "failed",
                    "error": _sanitize_error_for_user(str(exc)),
                },
                False,
            )

    def answer_question(self, question: str) -> SQLAgentResult:
        """Convert a natural-language business question to validated SQL and explain results."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Business question must be a non-empty string.")

        cleaned_question = question.strip()
        messages: list[BaseMessage] = [
            SystemMessage(content=SQL_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=cleaned_question),
        ]

        tools_used: list[str] = []
        last_sql: str | None = None
        execution_status = "no_query_executed"
        last_row_count: int | None = None
        last_error: str | None = None
        sql_failures = 0

        for _ in range(self.max_iterations):
            ai_response: AIMessage = self._llm_with_tools.invoke(messages)
            messages.append(ai_response)

            tool_calls = getattr(ai_response, "tool_calls", None) or []
            if not tool_calls:
                fallback_summary = (
                    f"Executed SQL query and returned {last_row_count} row(s)."
                    if execution_status == "success" and last_row_count is not None
                    else (
                        f"Query {execution_status}: {last_error}"
                        if last_error
                        else "No SQL query was executed."
                    )
                )
                result_summary, explanation = _parse_final_explanation(
                    ai_response.content, fallback_summary
                )
                return SQLAgentResult(
                    original_question=cleaned_question,
                    generated_sql=last_sql,
                    execution_status=execution_status,
                    result_summary=result_summary,
                    explanation=explanation,
                    tools_used=tools_used,
                    row_count=last_row_count,
                )

            retry_limit_hit = False
            for call in tool_calls:
                tool_name = str(call.get("name", ""))
                tool_args = call.get("args") or {}
                if tool_name in {"validate_sql_query", "execute_sql_query"} and "query" in tool_args:
                    last_sql = str(tool_args["query"]).strip()

                executed_name, payload, ok = self._execute_tool_call(call)
                if executed_name and executed_name not in tools_used:
                    tools_used.append(executed_name)

                if executed_name == "execute_sql_query":
                    if ok and payload.get("status") == "success":
                        last_sql = str(payload.get("sql_query") or last_sql)
                        execution_status = "success"
                        last_row_count = int(payload.get("row_count", 0))
                        last_error = None
                    else:
                        execution_status = str(payload.get("status") or "failed")
                        last_error = str(payload.get("error") or "SQL execution failed.")
                        sql_failures += 1
                elif executed_name == "validate_sql_query":
                    if ok and payload.get("valid"):
                        last_sql = str(payload.get("validated_sql") or last_sql)
                    else:
                        execution_status = "rejected"
                        last_error = str(payload.get("error") or "SQL validation failed.")
                        sql_failures += 1

                call_id = str(call.get("id") or f"sql_call_{len(messages)}")
                messages.append(
                    ToolMessage(
                        content=json.dumps(payload, default=str),
                        tool_call_id=call_id,
                    )
                )

                if sql_failures > self.max_sql_retries:
                    retry_limit_hit = True
                    break

            if retry_limit_hit:
                return SQLAgentResult(
                    original_question=cleaned_question,
                    generated_sql=last_sql,
                    execution_status=execution_status,
                    result_summary=(
                        f"Query {execution_status} after {sql_failures} failed SQL attempt(s)."
                    ),
                    explanation=(
                        "The SQL query could not be validated or executed safely within the "
                        f"allowed retry limit ({self.max_sql_retries}). "
                        f"Reason: {last_error or 'Invalid or unsafe SQL query.'}"
                    ),
                    tools_used=tools_used,
                    row_count=last_row_count,
                )

        return SQLAgentResult(
            original_question=cleaned_question,
            generated_sql=last_sql,
            execution_status=execution_status,
            result_summary="SQL Agent reached the maximum reasoning iteration limit.",
            explanation=(
                "Unable to complete query generation and explanation within the allowed steps. "
                + (f"Last error: {last_error}" if last_error else "Please rephrase the question.")
            ),
            tools_used=tools_used,
            row_count=last_row_count,
        )
