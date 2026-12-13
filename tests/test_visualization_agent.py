"""Unit and integration tests for Plotly visualization tools and VisualizationAgent."""

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pandas as pd
import plotly.graph_objects as go
import pytest

from agents.visualization_agent import VisualizationAgent, VisualizationResult
from database.db_manager import create_tables, get_engine, load_processed_data_to_db
from tools.visualization_tools import (
    build_bar_chart,
    build_histogram,
    build_line_chart,
    build_pie_chart,
    build_scatter_plot,
    export_chart_to_html,
    generate_bar_chart_data,
    generate_histogram_data,
    generate_line_chart_data,
    generate_pie_chart_data,
    generate_scatter_plot_data,
)


class ScriptedVizMockLLM(BaseChatModel):
    """Minimal mocked BaseChatModel returning scripted JSON chart specifications."""

    scripted_responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-viz-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.scripted_responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.scripted_responses[idx])])


@pytest.fixture()
def populated_engine(tmp_path: Path):
    """Create a temporary SQLite database populated with processed BI datasets."""
    db_path = tmp_path / "viz_test.db"
    engine = get_engine(db_path)
    create_tables(engine)
    load_processed_data_to_db(engine, verbose=False)
    try:
        yield engine
    finally:
        engine.dispose()


def test_bar_line_pie_scatter_histogram_from_db(
    populated_engine, tmp_path: Path
) -> None:
    """Verify all five chart generators query SQLite and export standalone HTML."""
    charts_dir = tmp_path / "charts"

    bar_res = generate_bar_chart_data(
        populated_engine,
        x="region",
        y="total_revenue",
        title="Revenue by Region",
        charts_dir=charts_dir,
    )
    assert bar_res["chart_type"] == "bar"
    assert bar_res["row_count"] == 4
    assert Path(bar_res["html_file_path"]).is_file()

    line_res = generate_line_chart_data(
        populated_engine,
        x="year_month",
        y="total_revenue",
        charts_dir=charts_dir,
    )
    assert line_res["chart_type"] == "line"
    assert line_res["row_count"] == 12
    assert Path(line_res["html_file_path"]).is_file()

    pie_res = generate_pie_chart_data(
        populated_engine,
        names="category",
        values="total_revenue",
        charts_dir=charts_dir,
    )
    assert pie_res["chart_type"] == "pie"
    assert pie_res["row_count"] == 5
    assert Path(pie_res["html_file_path"]).is_file()

    scatter_res = generate_scatter_plot_data(
        populated_engine,
        x="unit_price",
        y="total_revenue",
        color="category",
        charts_dir=charts_dir,
    )
    assert scatter_res["chart_type"] == "scatter"
    assert scatter_res["row_count"] == 1000
    assert Path(scatter_res["html_file_path"]).is_file()

    hist_res = generate_histogram_data(
        populated_engine,
        x="total_revenue",
        nbins=15,
        charts_dir=charts_dir,
    )
    assert hist_res["chart_type"] == "histogram"
    assert hist_res["row_count"] == 1000
    html_file = Path(hist_res["html_file_path"])
    assert html_file.is_file()
    html_content = html_file.read_text(encoding="utf-8")
    assert "plotly" in html_content.lower()


def test_html_chart_export_creates_directory_and_file(tmp_path: Path) -> None:
    """Confirm export_chart_to_html auto-creates nested output directories."""
    nested_dir = tmp_path / "outputs" / "charts"
    df = pd.DataFrame({"region": ["East", "West"], "total_revenue": [1000.0, 2000.0]})
    fig = build_bar_chart(df, x="region", y="total_revenue")
    assert isinstance(fig, go.Figure)

    exported = export_chart_to_html(
        fig,
        chart_type="bar",
        title="Test Export",
        charts_dir=nested_dir,
        filename="custom_bar_chart.html",
    )
    assert exported.exists()
    assert exported.parent == nested_dir
    assert exported.name == "custom_bar_chart.html"


def test_empty_datasets_and_invalid_chart_configurations(
    populated_engine, tmp_path: Path
) -> None:
    """Verify graceful errors for empty DataFrames, bad columns, and invalid configs."""
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        build_bar_chart(empty_df, x="region", y="total_revenue")
    with pytest.raises(ValueError, match="empty"):
        build_line_chart(empty_df, x="year_month", y="total_revenue")
    with pytest.raises(ValueError, match="empty"):
        build_pie_chart(empty_df, names="category", values="total_revenue")
    with pytest.raises(ValueError, match="empty"):
        build_scatter_plot(empty_df, x="unit_price", y="total_revenue")
    with pytest.raises(ValueError, match="empty"):
        build_histogram(empty_df, x="total_revenue")

    bad_df = pd.DataFrame({"region": ["East"], "total_revenue": ["not-a-number"]})
    with pytest.raises(ValueError, match="valid numerical"):
        build_bar_chart(bad_df, x="region", y="total_revenue")

    with pytest.raises(ValueError, match="Missing required column"):
        build_bar_chart(
            pd.DataFrame({"region": ["East"]}), x="region", y="total_revenue"
        )

    with pytest.raises(ValueError, match="nbins"):
        build_histogram(pd.DataFrame({"total_revenue": [10.0, 20.0]}), x="total_revenue", nbins=1)

    with pytest.raises(ValueError, match="Unsupported chart type"):
        export_chart_to_html(
            go.Figure(), chart_type="radar", title="Unsupported", charts_dir=tmp_path
        )

    with pytest.raises(ValueError, match="Invalid dimension"):
        generate_bar_chart_data(
            populated_engine, x="nonexistent_dim", y="total_revenue", charts_dir=tmp_path
        )

    with pytest.raises(ValueError, match="Invalid metric"):
        generate_bar_chart_data(
            populated_engine, x="region", y="nonexistent_metric", charts_dir=tmp_path
        )


def test_visualization_agent_with_mocked_llm(
    populated_engine, tmp_path: Path
) -> None:
    """Verify VisualizationAgent interprets requests, selects charts, and exports HTML."""
    charts_dir = tmp_path / "agent_charts"

    # 1. Explicit line chart request
    line_spec = AIMessage(
        content=json.dumps(
            {
                "chart_type": "line",
                "x_axis": "year_month",
                "y_axis": "total_revenue",
                "group_by": None,
                "metric": "total_revenue",
                "title": "Monthly Revenue Trend",
                "explanation": "Tracks total monthly revenue across the 12-month period.",
            }
        )
    )
    # 2. Ambiguous request with minimal fields -> defaults should fill x_axis/y_axis
    ambiguous_bar_spec = AIMessage(
        content=json.dumps(
            {
                "chart_type": "bar",
                "metric": "total_revenue",
            }
        )
    )
    # 3. Invalid metric selected by LLM -> raises ValueError cleanly
    invalid_spec = AIMessage(
        content=json.dumps(
            {
                "chart_type": "bar",
                "x_axis": "region",
                "y_axis": "fake_metric",
                "metric": "fake_metric",
            }
        )
    )

    mock_llm = ScriptedVizMockLLM(
        scripted_responses=[line_spec, ambiguous_bar_spec, invalid_spec]
    )
    agent = VisualizationAgent(
        llm=mock_llm, engine=populated_engine, charts_dir=charts_dir
    )

    res1 = agent.create_visualization("Show me monthly revenue trends over time.")
    assert isinstance(res1, VisualizationResult)
    assert res1.chart_type == "line"
    assert res1.chart_title == "Monthly Revenue Trend"
    assert res1.metrics_used == ["total_revenue"]
    assert res1.row_count == 12
    assert Path(res1.html_file_path).is_file()
    assert "Generated HTML file path:" in res1.format_response()

    res2 = agent.create_visualization("Visualize our sales performance.")
    assert res2.chart_type == "bar"
    assert res2.x_axis == "region"
    assert res2.y_axis == "total_revenue"
    assert Path(res2.html_file_path).is_file()

    with pytest.raises(ValueError, match="Invalid metric"):
        agent.create_visualization("Plot fake metric by region.")

    with pytest.raises(ValueError, match="non-empty"):
        agent.create_visualization("   ")
