"""Independent AI-powered Visualization Agent generating interactive Plotly charts."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from database.db_manager import DEFAULT_DB_PATH, get_engine
from tools.sql_tools import get_database_schema_data
from tools.visualization_tools import (
    DEFAULT_CHARTS_DIR,
    DIMENSION_EXPRESSIONS,
    METRIC_EXPRESSIONS,
    RAW_NUMERIC_EXPRESSIONS,
    SUPPORTED_CHART_TYPES,
    create_visualization_tools,
)
from utils.llm_config import initialize_llm


VISUALIZATION_SYSTEM_PROMPT = """You are an expert Business Intelligence Visualization Agent.

Given a user's visualization request and the SQLite database schema, select the best Plotly chart configuration.

Allowed chart types: bar, line, pie, scatter, histogram.
Allowed categorical/time dimensions (x_axis / group_by):
  region, category, product_name, city, payment_method, gender, day_of_week, year_month, transaction_date, quarter, year
Allowed aggregated metrics (y_axis / metric):
  total_revenue, total_transactions, total_units_sold, average_transaction_value, unit_price, quantity
Allowed raw numerical axes for scatter/histogram:
  total_revenue, unit_price, quantity (scatter y_axis also supports aggregated metrics when x_axis='unit_price')

Selection guidelines:
- Compare categories/regions/top products -> 'bar'
- Trends or changes over time -> 'line' with x_axis='year_month' (or 'transaction_date', 'quarter')
- Share/contribution breakdown -> 'pie'
- Relationship between two numerical variables -> 'scatter'
- Distribution of a numerical metric -> 'histogram' (set y_axis=null)
- If a request is ambiguous, choose sensible defaults (e.g., bar chart of total_revenue by region).

Respond ONLY with valid JSON matching:
{
  "chart_type": "bar|line|pie|scatter|histogram",
  "x_axis": "column_name",
  "y_axis": "metric_or_null",
  "group_by": "optional_dimension_or_null",
  "metric": "primary_business_metric",
  "top_n": null,
  "nbins": null,
  "title": "Meaningful chart title",
  "explanation": "Brief explanation of what the chart displays."
}
"""


class ChartSpecification(BaseModel):
    """Validated structured chart specification selected by the LLM."""

    chart_type: Literal["bar", "line", "pie", "scatter", "histogram"] = Field(
        default="bar", description="Chart type to render."
    )
    x_axis: str | None = Field(
        default=None, description="Dimension or numerical column for X-axis / slice names."
    )
    y_axis: str | None = Field(
        default=None, description="Metric or numerical column for Y-axis / slice values."
    )
    group_by: str | None = Field(
        default=None, description="Optional categorical grouping column for color/series."
    )
    metric: str | None = Field(
        default="total_revenue", description="Primary business metric represented."
    )
    top_n: int | None = Field(
        default=None, ge=1, le=50, description="Optional top N limit for bar/pie charts."
    )
    nbins: int | None = Field(
        default=None, ge=2, le=100, description="Optional bin count for histograms."
    )
    title: str | None = Field(default=None, description="Meaningful chart title.")
    explanation: str | None = Field(
        default=None, description="Brief explanation of what the chart represents."
    )


@dataclass(frozen=True)
class VisualizationResult:
    """Structured response returned by the Visualization Agent."""

    original_request: str
    chart_type: str
    data_source: str
    metrics_used: list[str]
    chart_title: str
    html_file_path: str
    explanation: str
    x_axis: str
    y_axis: str | None = None
    group_by: str | None = None
    row_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "original_request": self.original_request,
            "chart_type": self.chart_type,
            "data_source": self.data_source,
            "metrics_used": list(self.metrics_used),
            "chart_title": self.chart_title,
            "html_file_path": self.html_file_path,
            "explanation": self.explanation,
            "x_axis": self.x_axis,
            "y_axis": self.y_axis,
            "group_by": self.group_by,
            "row_count": self.row_count,
        }

    def format_response(self) -> str:
        """Render the visualization result in a clean human-readable format."""
        metrics_text = ", ".join(self.metrics_used) if self.metrics_used else "None"
        return (
            f"Original visualization request:\n  {self.original_request}\n\n"
            f"Selected chart type:\n  {self.chart_type}\n\n"
            f"Data source & metrics used:\n  {self.data_source} | metrics: {metrics_text}\n\n"
            f"Chart title:\n  {self.chart_title}\n\n"
            f"Generated HTML file path:\n  {self.html_file_path}\n\n"
            f"Explanation:\n  {self.explanation}"
        )


def _strip_code_fence(raw_text: str) -> str:
    """Remove optional ```json ... ``` markdown wrappers."""
    cleaned = raw_text.strip()
    match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if match:
        return match.group(1).strip()
    return cleaned


def _clean_optional_field(value: str | None) -> str | None:
    """Normalize optional string fields, converting empty/null strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"none", "null", "n/a"}:
        return None
    return cleaned


def apply_chart_defaults_and_validate(spec: ChartSpecification) -> ChartSpecification:
    """Apply sensible defaults for ambiguous selections and validate fields."""
    chart_type = spec.chart_type.strip().lower()
    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ValueError(
            f"Unsupported chart type '{spec.chart_type}'. Supported types: {SUPPORTED_CHART_TYPES}"
        )

    x_axis = _clean_optional_field(spec.x_axis)
    y_axis = _clean_optional_field(spec.y_axis)
    group_by = _clean_optional_field(spec.group_by)
    metric = _clean_optional_field(spec.metric) or y_axis or "total_revenue"

    if chart_type == "bar":
        x_axis = x_axis or "region"
        y_axis = y_axis or metric
    elif chart_type == "line":
        x_axis = x_axis or "year_month"
        y_axis = y_axis or metric
    elif chart_type == "pie":
        x_axis = x_axis or "category"
        y_axis = y_axis or metric
        group_by = None
    elif chart_type == "scatter":
        x_axis = x_axis or "unit_price"
        y_axis = y_axis or (metric if metric != x_axis else "total_revenue")
        group_by = group_by if group_by is not None else "category"
    elif chart_type == "histogram":
        x_axis = x_axis or (
            metric if metric in RAW_NUMERIC_EXPRESSIONS else "total_revenue"
        )
        y_axis = None
        metric = x_axis

    if group_by is not None and group_by not in DIMENSION_EXPRESSIONS:
        raise ValueError(
            f"Invalid group_by dimension '{group_by}'. "
            f"Supported dimensions: {sorted(DIMENSION_EXPRESSIONS.keys())}"
        )

    return ChartSpecification(
        chart_type=chart_type,  # type: ignore[arg-type]
        x_axis=x_axis,
        y_axis=y_axis,
        group_by=group_by,
        metric=metric,
        top_n=spec.top_n,
        nbins=spec.nbins or (20 if chart_type == "histogram" else None),
        title=_clean_optional_field(spec.title),
        explanation=_clean_optional_field(spec.explanation),
    )


class VisualizationAgent:
    """AI Visualization Agent converting requests into validated interactive Plotly charts."""

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        engine: Engine | None = None,
        charts_dir: Path | str | None = None,
    ) -> None:
        self._owns_engine = engine is None
        self.engine: Engine = engine if engine is not None else get_engine(DEFAULT_DB_PATH)
        self.llm: BaseChatModel = llm if llm is not None else initialize_llm()
        self.charts_dir: Path = (
            Path(charts_dir) if charts_dir is not None else DEFAULT_CHARTS_DIR
        )

        self.tools: list[BaseTool] = create_visualization_tools(
            engine=self.engine, charts_dir=self.charts_dir
        )
        self._tool_map: dict[str, BaseTool] = {tool.name: tool for tool in self.tools}

    def close(self) -> None:
        """Dispose the SQLAlchemy engine if owned by this agent instance."""
        if self._owns_engine and self.engine is not None:
            self.engine.dispose()

    def _select_chart_specification(
        self, request: str, schema_info: dict[str, Any]
    ) -> ChartSpecification:
        """Use the LLM (structured output with JSON fallback) to choose chart parameters."""
        schema_summary = {
            table: [col["name"] for col in details["columns"]]
            for table, details in schema_info["tables"].items()
        }
        messages = [
            SystemMessage(content=VISUALIZATION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Database tables and columns: {json.dumps(schema_summary)}\n"
                    f"Relationships: {schema_info['relationships']}\n\n"
                    f"User visualization request: {request}"
                )
            ),
        ]

        try:
            structured_llm = self.llm.with_structured_output(ChartSpecification)
            selected = structured_llm.invoke(messages)
            if isinstance(selected, ChartSpecification):
                return selected
            if isinstance(selected, dict):
                return ChartSpecification(**selected)
        except NotImplementedError:
            pass
        except Exception:
            # Fall back to raw invoke + JSON parsing if a mock or provider fails structured wrapper.
            pass

        raw_response = self.llm.invoke(messages)
        content = getattr(raw_response, "content", raw_response)
        text_content = content if isinstance(content, str) else json.dumps(content)
        cleaned = _strip_code_fence(text_content)

        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Unable to parse chart selection from LLM response: {exc}"
            ) from exc

        if not isinstance(parsed, dict):
            raise ValueError("LLM chart selection must be a JSON object.")

        return ChartSpecification(**parsed)

    def _execute_chart_tool(self, spec: ChartSpecification) -> dict[str, Any]:
        """Invoke the validated LangChain visualization tool for ``spec``."""
        tool_dispatch: dict[str, tuple[str, dict[str, Any]]] = {
            "bar": (
                "generate_bar_chart",
                {
                    "x": spec.x_axis,
                    "y": spec.y_axis,
                    "color": spec.group_by,
                    "top_n": spec.top_n,
                    "title": spec.title,
                },
            ),
            "line": (
                "generate_line_chart",
                {
                    "x": spec.x_axis,
                    "y": spec.y_axis,
                    "color": spec.group_by,
                    "title": spec.title,
                },
            ),
            "pie": (
                "generate_pie_chart",
                {
                    "names": spec.x_axis,
                    "values": spec.y_axis,
                    "top_n": spec.top_n,
                    "title": spec.title,
                },
            ),
            "scatter": (
                "generate_scatter_plot",
                {
                    "x": spec.x_axis,
                    "y": spec.y_axis,
                    "color": spec.group_by,
                    "title": spec.title,
                },
            ),
            "histogram": (
                "generate_histogram",
                {
                    "x": spec.x_axis,
                    "nbins": spec.nbins or 20,
                    "color": spec.group_by,
                    "title": spec.title,
                },
            ),
        }

        tool_name, tool_args = tool_dispatch[spec.chart_type]
        tool = self._tool_map[tool_name]
        output = tool.invoke(tool_args)

        if isinstance(output, str) and output.startswith("Visualization tool error:"):
            raise ValueError(output.removeprefix("Visualization tool error:").strip())
        if not isinstance(output, dict):
            raise RuntimeError(f"Unexpected output type from '{tool_name}': {type(output)}")
        return output

    def create_visualization(self, request: str) -> VisualizationResult:
        """Interpret a visualization request, query SQLite data, and export a Plotly chart."""
        if not isinstance(request, str) or not request.strip():
            raise ValueError("Visualization request must be a non-empty string.")

        cleaned_request = request.strip()
        schema_info = get_database_schema_data(self.engine)
        raw_spec = self._select_chart_specification(cleaned_request, schema_info)
        validated_spec = apply_chart_defaults_and_validate(raw_spec)

        chart_output = self._execute_chart_tool(validated_spec)

        metrics_used: list[str] = []
        if validated_spec.chart_type == "scatter":
            for axis_metric in (validated_spec.x_axis, validated_spec.y_axis):
                if axis_metric and axis_metric not in metrics_used:
                    metrics_used.append(axis_metric)
        elif validated_spec.chart_type == "histogram":
            if validated_spec.x_axis:
                metrics_used.append(validated_spec.x_axis)
        else:
            if validated_spec.y_axis:
                metrics_used.append(validated_spec.y_axis)

        default_explanation = (
            f"Interactive {validated_spec.chart_type} chart showing "
            f"{', '.join(metrics_used) or 'metrics'} across {chart_output['row_count']} "
            "record(s) from the SQLite business database."
        )

        return VisualizationResult(
            original_request=cleaned_request,
            chart_type=str(chart_output["chart_type"]),
            data_source="SQLite database (sales, products, customers)",
            metrics_used=metrics_used,
            chart_title=str(chart_output["title"]),
            html_file_path=str(chart_output["html_file_path"]),
            explanation=validated_spec.explanation or default_explanation,
            x_axis=str(chart_output["x_axis"]),
            y_axis=chart_output.get("y_axis"),
            group_by=chart_output.get("group_by"),
            row_count=int(chart_output["row_count"]),
        )
