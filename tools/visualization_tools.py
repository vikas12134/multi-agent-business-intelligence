"""Reusable Plotly visualization builders, HTML export, and LangChain tools."""

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from tools.sql_tools import execute_sql_query_data


DEFAULT_CHARTS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "charts"

SUPPORTED_CHART_TYPES: tuple[str, ...] = (
    "bar",
    "line",
    "pie",
    "scatter",
    "histogram",
)

ChartType = Literal["bar", "line", "pie", "scatter", "histogram"]

DIMENSION_EXPRESSIONS: dict[str, str] = {
    "region": "s.region",
    "category": "p.category",
    "product_name": "p.product_name",
    "city": "c.city",
    "payment_method": "s.payment_method",
    "gender": "c.gender",
    "day_of_week": "s.day_of_week",
    "year_month": "s.year_month",
    "transaction_date": "s.transaction_date",
    "quarter": "s.quarter",
    "year": "s.year",
}

TIME_DIMENSIONS: frozenset[str] = frozenset(
    {"year_month", "transaction_date", "quarter", "year"}
)

METRIC_EXPRESSIONS: dict[str, str] = {
    "total_revenue": "ROUND(SUM(s.total_revenue), 2)",
    "total_transactions": "COUNT(s.transaction_id)",
    "total_units_sold": "SUM(s.quantity)",
    "average_transaction_value": "ROUND(AVG(s.total_revenue), 2)",
    "unit_price": "ROUND(AVG(s.unit_price), 2)",
    "quantity": "SUM(s.quantity)",
}

RAW_NUMERIC_EXPRESSIONS: dict[str, str] = {
    "total_revenue": "s.total_revenue",
    "unit_price": "s.unit_price",
    "quantity": "s.quantity",
}

CURRENCY_FIELDS: frozenset[str] = frozenset(
    {"total_revenue", "average_transaction_value", "unit_price"}
)

FIELD_LABELS: dict[str, str] = {
    "region": "Region",
    "category": "Product Category",
    "product_name": "Product Name",
    "city": "City",
    "payment_method": "Payment Method",
    "gender": "Gender",
    "day_of_week": "Day of Week",
    "year_month": "Month",
    "transaction_date": "Transaction Date",
    "quarter": "Quarter",
    "year": "Year",
    "total_revenue": "Total Revenue (USD)",
    "total_transactions": "Total Transactions",
    "total_units_sold": "Total Units Sold",
    "average_transaction_value": "Average Transaction Value (USD)",
    "unit_price": "Unit Price (USD)",
    "quantity": "Quantity (Units)",
}


class BarChartInput(BaseModel):
    """Input schema for generating a bar chart."""

    x: str = Field(
        default="region",
        description="Categorical dimension for X-axis (e.g., 'region', 'category', 'product_name').",
    )
    y: str = Field(
        default="total_revenue",
        description="Business metric for Y-axis (e.g., 'total_revenue', 'total_transactions', 'total_units_sold').",
    )
    color: str | None = Field(
        default=None,
        description="Optional grouping dimension (e.g., 'category', 'region').",
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional limit to show top N categories/products by metric.",
    )
    title: str | None = Field(default=None, description="Optional chart title.")


class LineChartInput(BaseModel):
    """Input schema for generating a line chart."""

    x: str = Field(
        default="year_month",
        description="Time dimension for X-axis (e.g., 'year_month', 'transaction_date', 'quarter').",
    )
    y: str = Field(
        default="total_revenue",
        description="Business metric for Y-axis (e.g., 'total_revenue', 'total_transactions').",
    )
    color: str | None = Field(
        default=None,
        description="Optional series grouping dimension (e.g., 'region', 'category').",
    )
    title: str | None = Field(default=None, description="Optional chart title.")


class PieChartInput(BaseModel):
    """Input schema for generating a pie chart."""

    names: str = Field(
        default="category",
        description="Category dimension for slice labels (e.g., 'category', 'region', 'payment_method').",
    )
    values: str = Field(
        default="total_revenue",
        description="Numerical metric for slice sizes (e.g., 'total_revenue', 'total_transactions').",
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        le=30,
        description="Optional limit to top N slices.",
    )
    title: str | None = Field(default=None, description="Optional chart title.")


class ScatterPlotInput(BaseModel):
    """Input schema for generating a scatter plot."""

    x: str = Field(
        default="unit_price",
        description="Numerical metric for X-axis (e.g., 'unit_price', 'quantity').",
    )
    y: str = Field(
        default="total_revenue",
        description="Numerical metric for Y-axis (e.g., 'total_revenue', 'total_units_sold').",
    )
    color: str | None = Field(
        default="category",
        description="Optional categorical grouping for point colors (e.g., 'category', 'region').",
    )
    title: str | None = Field(default=None, description="Optional chart title.")


class HistogramInput(BaseModel):
    """Input schema for generating a histogram."""

    x: str = Field(
        default="total_revenue",
        description="Numerical column to inspect distribution (e.g., 'total_revenue', 'unit_price', 'quantity').",
    )
    nbins: int = Field(
        default=20,
        ge=2,
        le=100,
        description="Number of histogram bins (2 to 100).",
    )
    color: str | None = Field(
        default=None,
        description="Optional categorical grouping dimension (e.g., 'region', 'category').",
    )
    title: str | None = Field(default=None, description="Optional chart title.")


def _label_for(field: str) -> str:
    """Return a readable display label for a column or metric name."""
    return FIELD_LABELS.get(field, field.replace("_", " ").title())


def _validate_non_empty_df(df: pd.DataFrame) -> None:
    """Ensure a DataFrame exists and contains at least one row."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot generate visualization: dataset is empty.")


def _validate_columns_present(df: pd.DataFrame, columns: list[str]) -> None:
    """Ensure all required columns are present in the DataFrame."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s) for chart: {', '.join(missing)}. "
            f"Available columns: {list(df.columns)}"
        )


def _validate_numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    """Validate and coerce a DataFrame column to non-empty numeric values."""
    _validate_columns_present(df, [column])
    numeric = pd.to_numeric(df[column], errors="coerce")
    if numeric.isna().all():
        raise ValueError(
            f"Column '{column}' does not contain valid numerical values."
        )
    return numeric


def _slugify_filename(text_value: str) -> str:
    """Create a filesystem-safe slug for chart output filenames."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text_value.strip().lower()).strip("_")
    return slug[:60] or "chart"


def export_chart_to_html(
    fig: go.Figure,
    chart_type: str,
    title: str,
    charts_dir: Path | str | None = None,
    filename: str | None = None,
) -> Path:
    """Save a Plotly figure as a standalone HTML file and return its path."""
    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ValueError(
            f"Unsupported chart type '{chart_type}'. Supported types: {SUPPORTED_CHART_TYPES}"
        )

    output_dir = Path(charts_dir) if charts_dir is not None else DEFAULT_CHARTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if filename:
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".html"):
            safe_name = f"{safe_name}.html"
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_name = f"{chart_type}_{_slugify_filename(title)}_{timestamp}.html"

    output_path = output_dir / safe_name
    fig.write_html(str(output_path), full_html=True, include_plotlyjs=True)
    return output_path


def _apply_standard_layout(
    fig: go.Figure,
    title: str,
    *,
    x_label: str | None = None,
    y_label: str | None = None,
    y_is_currency: bool = False,
    x_is_currency: bool = False,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent readable styling, labels, formatting, and hover layout."""
    fig.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        showlegend=show_legend,
        hovermode="closest",
        margin={"l": 60, "r": 30, "t": 65, "b": 60},
    )
    if x_label is not None:
        fig.update_xaxes(title_text=x_label)
    if y_label is not None:
        fig.update_yaxes(title_text=y_label)
    if y_is_currency:
        fig.update_yaxes(tickprefix="$", tickformat=",.2f")
    if x_is_currency:
        fig.update_xaxes(tickprefix="$", tickformat=",.2f")
    return fig


def fetch_aggregated_chart_data(
    engine: Engine,
    x: str,
    y: str,
    *,
    color: str | None = None,
    top_n: int | None = None,
    sort_chronological: bool = False,
    max_rows: int = 500,
) -> tuple[pd.DataFrame, str]:
    """Query aggregated metrics from SQLite using the validated read-only SQL layer."""
    if x not in DIMENSION_EXPRESSIONS:
        raise ValueError(
            f"Invalid dimension '{x}'. Supported dimensions: {sorted(DIMENSION_EXPRESSIONS.keys())}"
        )
    if y not in METRIC_EXPRESSIONS:
        raise ValueError(
            f"Invalid metric '{y}'. Supported metrics: {sorted(METRIC_EXPRESSIONS.keys())}"
        )
    if color is not None:
        if color not in DIMENSION_EXPRESSIONS:
            raise ValueError(
                f"Invalid grouping dimension '{color}'. "
                f"Supported dimensions: {sorted(DIMENSION_EXPRESSIONS.keys())}"
            )
        if color == x:
            color = None

    x_expr = DIMENSION_EXPRESSIONS[x]
    y_expr = METRIC_EXPRESSIONS[y]

    select_parts = [f"{x_expr} AS {x}"]
    group_parts = [x_expr]
    if color is not None:
        c_expr = DIMENSION_EXPRESSIONS[color]
        select_parts.append(f"{c_expr} AS {color}")
        group_parts.append(c_expr)
    select_parts.append(f"{y_expr} AS {y}")

    order_clause = f"{x} ASC" if sort_chronological else f"{y} DESC"
    limit_value = top_n if top_n is not None else max_rows
    if color is not None and top_n is not None:
        limit_value = min(max_rows, top_n * 10)

    sql = (
        f"SELECT {', '.join(select_parts)} "
        "FROM sales s "
        "JOIN products p ON s.product_id = p.product_id "
        "JOIN customers c ON s.customer_id = c.customer_id "
        f"GROUP BY {', '.join(group_parts)} "
        f"ORDER BY {order_clause} "
        f"LIMIT {limit_value}"
    )
    result = execute_sql_query_data(engine=engine, query=sql, max_rows=max_rows)
    return pd.DataFrame(result["rows"]), result["sql_query"]


def fetch_scatter_chart_data(
    engine: Engine,
    x: str,
    y: str,
    *,
    color: str | None = None,
    max_rows: int = 1000,
) -> tuple[pd.DataFrame, str]:
    """Query numerical variable pairs from SQLite safely for scatter analysis."""
    if color is not None and color not in DIMENSION_EXPRESSIONS:
        raise ValueError(
            f"Invalid grouping dimension '{color}'. "
            f"Supported dimensions: {sorted(DIMENSION_EXPRESSIONS.keys())}"
        )

    if x in RAW_NUMERIC_EXPRESSIONS and y in RAW_NUMERIC_EXPRESSIONS:
        if x == y:
            raise ValueError("Scatter plot x and y axes must be different numerical columns.")
        select_parts = [
            f"{RAW_NUMERIC_EXPRESSIONS[x]} AS {x}",
            f"{RAW_NUMERIC_EXPRESSIONS[y]} AS {y}",
            "p.product_name AS product_name",
        ]
        if color is not None:
            select_parts.append(f"{DIMENSION_EXPRESSIONS[color]} AS {color}")
        sql = (
            f"SELECT {', '.join(select_parts)} "
            "FROM sales s "
            "JOIN products p ON s.product_id = p.product_id "
            "JOIN customers c ON s.customer_id = c.customer_id "
            f"LIMIT {max_rows}"
        )
    elif x in {"unit_price"} and y in METRIC_EXPRESSIONS:
        select_parts = [
            "p.product_name AS product_name",
            "p.unit_price AS unit_price",
            f"{METRIC_EXPRESSIONS[y]} AS {y}",
        ]
        group_parts = ["p.product_id", "p.product_name", "p.unit_price"]
        if color is not None and color in {"category"}:
            select_parts.append(f"{DIMENSION_EXPRESSIONS[color]} AS {color}")
            group_parts.append(DIMENSION_EXPRESSIONS[color])
        sql = (
            f"SELECT {', '.join(select_parts)} "
            "FROM sales s "
            "JOIN products p ON s.product_id = p.product_id "
            f"GROUP BY {', '.join(group_parts)} "
            f"LIMIT {max_rows}"
        )
    else:
        supported = sorted(RAW_NUMERIC_EXPRESSIONS.keys())
        raise ValueError(
            f"Unsupported scatter axis combination (x='{x}', y='{y}'). "
            f"Supported numerical axes: {supported} (or x='unit_price' with any aggregated metric)."
        )

    result = execute_sql_query_data(engine=engine, query=sql, max_rows=max_rows)
    return pd.DataFrame(result["rows"]), result["sql_query"]


def fetch_histogram_chart_data(
    engine: Engine,
    x: str,
    *,
    color: str | None = None,
    max_rows: int = 1000,
) -> tuple[pd.DataFrame, str]:
    """Query numerical metric values from SQLite for histogram distribution plots."""
    if x not in RAW_NUMERIC_EXPRESSIONS:
        raise ValueError(
            f"Invalid histogram metric '{x}'. "
            f"Supported numerical columns: {sorted(RAW_NUMERIC_EXPRESSIONS.keys())}"
        )
    if color is not None and color not in DIMENSION_EXPRESSIONS:
        raise ValueError(
            f"Invalid grouping dimension '{color}'. "
            f"Supported dimensions: {sorted(DIMENSION_EXPRESSIONS.keys())}"
        )

    select_parts = [f"{RAW_NUMERIC_EXPRESSIONS[x]} AS {x}"]
    if color is not None:
        select_parts.append(f"{DIMENSION_EXPRESSIONS[color]} AS {color}")

    sql = (
        f"SELECT {', '.join(select_parts)} "
        "FROM sales s "
        "JOIN products p ON s.product_id = p.product_id "
        "JOIN customers c ON s.customer_id = c.customer_id "
        f"LIMIT {max_rows}"
    )
    result = execute_sql_query_data(engine=engine, query=sql, max_rows=max_rows)
    return pd.DataFrame(result["rows"]), result["sql_query"]


def build_bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    title: str | None = None,
    top_n: int | None = None,
) -> go.Figure:
    """Create a styled Plotly bar chart from a validated DataFrame."""
    _validate_non_empty_df(df)
    required = [x, y] + ([color] if color else [])
    _validate_columns_present(df, required)

    plot_df = df.copy()
    plot_df[y] = _validate_numeric_column(plot_df, y)
    plot_df = plot_df.dropna(subset=[x, y])
    _validate_non_empty_df(plot_df)

    if top_n is not None and color is None:
        plot_df = plot_df.sort_values(y, ascending=False).head(top_n)

    chart_title = title or f"{_label_for(y)} by {_label_for(x)}"
    fig = px.bar(
        plot_df,
        x=x,
        y=y,
        color=color,
        barmode="group" if color else "relative",
        labels={x: _label_for(x), y: _label_for(y), **({color: _label_for(color)} if color else {})},
        title=chart_title,
    )
    return _apply_standard_layout(
        fig,
        chart_title,
        x_label=_label_for(x),
        y_label=_label_for(y),
        y_is_currency=y in CURRENCY_FIELDS,
        show_legend=bool(color),
    )


def build_line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    title: str | None = None,
) -> go.Figure:
    """Create a styled Plotly line chart from a validated DataFrame."""
    _validate_non_empty_df(df)
    required = [x, y] + ([color] if color else [])
    _validate_columns_present(df, required)

    plot_df = df.copy()
    plot_df[y] = _validate_numeric_column(plot_df, y)
    plot_df = plot_df.dropna(subset=[x, y]).sort_values(x)
    _validate_non_empty_df(plot_df)

    chart_title = title or f"{_label_for(y)} Over {_label_for(x)}"
    fig = px.line(
        plot_df,
        x=x,
        y=y,
        color=color,
        markers=True,
        labels={x: _label_for(x), y: _label_for(y), **({color: _label_for(color)} if color else {})},
        title=chart_title,
    )
    return _apply_standard_layout(
        fig,
        chart_title,
        x_label=_label_for(x),
        y_label=_label_for(y),
        y_is_currency=y in CURRENCY_FIELDS,
        show_legend=bool(color),
    )


def build_pie_chart(
    df: pd.DataFrame,
    names: str,
    values: str,
    *,
    title: str | None = None,
    top_n: int | None = None,
) -> go.Figure:
    """Create a styled Plotly pie chart from a validated DataFrame."""
    _validate_non_empty_df(df)
    _validate_columns_present(df, [names, values])

    plot_df = df.copy()
    plot_df[values] = _validate_numeric_column(plot_df, values)
    plot_df = plot_df.dropna(subset=[names, values])
    plot_df = plot_df.loc[plot_df[values] >= 0]
    _validate_non_empty_df(plot_df)

    if top_n is not None:
        plot_df = plot_df.sort_values(values, ascending=False).head(top_n)

    chart_title = title or f"{_label_for(values)} Share by {_label_for(names)}"
    fig = px.pie(
        plot_df,
        names=names,
        values=values,
        labels={names: _label_for(names), values: _label_for(values)},
        title=chart_title,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_standard_layout(fig, chart_title, show_legend=True)


def build_scatter_plot(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    color: str | None = None,
    hover_name: str | None = None,
    title: str | None = None,
) -> go.Figure:
    """Create a styled Plotly scatter plot from a validated DataFrame."""
    _validate_non_empty_df(df)
    required = [x, y] + ([color] if color else [])
    _validate_columns_present(df, required)

    plot_df = df.copy()
    plot_df[x] = _validate_numeric_column(plot_df, x)
    plot_df[y] = _validate_numeric_column(plot_df, y)
    plot_df = plot_df.dropna(subset=[x, y])
    _validate_non_empty_df(plot_df)

    chart_title = title or f"{_label_for(y)} vs. {_label_for(x)}"
    fig = px.scatter(
        plot_df,
        x=x,
        y=y,
        color=color,
        hover_name=hover_name if hover_name and hover_name in plot_df.columns else None,
        labels={x: _label_for(x), y: _label_for(y), **({color: _label_for(color)} if color else {})},
        title=chart_title,
    )
    return _apply_standard_layout(
        fig,
        chart_title,
        x_label=_label_for(x),
        y_label=_label_for(y),
        x_is_currency=x in CURRENCY_FIELDS,
        y_is_currency=y in CURRENCY_FIELDS,
        show_legend=bool(color),
    )


def build_histogram(
    df: pd.DataFrame,
    x: str,
    *,
    nbins: int = 20,
    color: str | None = None,
    title: str | None = None,
) -> go.Figure:
    """Create a styled Plotly histogram from a validated DataFrame."""
    if not isinstance(nbins, int) or isinstance(nbins, bool) or not (2 <= nbins <= 100):
        raise ValueError(f"nbins must be an integer between 2 and 100 (got {nbins}).")

    _validate_non_empty_df(df)
    required = [x] + ([color] if color else [])
    _validate_columns_present(df, required)

    plot_df = df.copy()
    plot_df[x] = _validate_numeric_column(plot_df, x)
    plot_df = plot_df.dropna(subset=[x])
    _validate_non_empty_df(plot_df)

    chart_title = title or f"Distribution of {_label_for(x)}"
    fig = px.histogram(
        plot_df,
        x=x,
        nbins=nbins,
        color=color,
        labels={x: _label_for(x), **({color: _label_for(color)} if color else {})},
        title=chart_title,
    )
    return _apply_standard_layout(
        fig,
        chart_title,
        x_label=_label_for(x),
        y_label="Count",
        x_is_currency=x in CURRENCY_FIELDS,
        show_legend=bool(color),
    )


def generate_bar_chart_data(
    engine: Engine,
    x: str = "region",
    y: str = "total_revenue",
    *,
    color: str | None = None,
    top_n: int | None = None,
    title: str | None = None,
    charts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query SQLite data, render a bar chart, and export it as standalone HTML."""
    df, sql_query = fetch_aggregated_chart_data(
        engine, x=x, y=y, color=color, top_n=top_n, sort_chronological=False
    )
    resolved_title = title or f"{_label_for(y)} by {_label_for(x)}"
    fig = build_bar_chart(df, x=x, y=y, color=color, title=resolved_title, top_n=top_n)
    html_path = export_chart_to_html(
        fig, chart_type="bar", title=resolved_title, charts_dir=charts_dir
    )
    return {
        "chart_type": "bar",
        "title": resolved_title,
        "x_axis": x,
        "y_axis": y,
        "group_by": color,
        "row_count": len(df),
        "sql_query": sql_query,
        "html_file_path": str(html_path),
    }


def generate_line_chart_data(
    engine: Engine,
    x: str = "year_month",
    y: str = "total_revenue",
    *,
    color: str | None = None,
    title: str | None = None,
    charts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query SQLite data, render a line chart, and export it as standalone HTML."""
    df, sql_query = fetch_aggregated_chart_data(
        engine, x=x, y=y, color=color, sort_chronological=True
    )
    resolved_title = title or f"{_label_for(y)} Over {_label_for(x)}"
    fig = build_line_chart(df, x=x, y=y, color=color, title=resolved_title)
    html_path = export_chart_to_html(
        fig, chart_type="line", title=resolved_title, charts_dir=charts_dir
    )
    return {
        "chart_type": "line",
        "title": resolved_title,
        "x_axis": x,
        "y_axis": y,
        "group_by": color,
        "row_count": len(df),
        "sql_query": sql_query,
        "html_file_path": str(html_path),
    }


def generate_pie_chart_data(
    engine: Engine,
    names: str = "category",
    values: str = "total_revenue",
    *,
    top_n: int | None = None,
    title: str | None = None,
    charts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query SQLite data, render a pie chart, and export it as standalone HTML."""
    df, sql_query = fetch_aggregated_chart_data(
        engine, x=names, y=values, top_n=top_n, sort_chronological=False
    )
    resolved_title = title or f"{_label_for(values)} Share by {_label_for(names)}"
    fig = build_pie_chart(df, names=names, values=values, title=resolved_title, top_n=top_n)
    html_path = export_chart_to_html(
        fig, chart_type="pie", title=resolved_title, charts_dir=charts_dir
    )
    return {
        "chart_type": "pie",
        "title": resolved_title,
        "x_axis": names,
        "y_axis": values,
        "group_by": None,
        "row_count": len(df),
        "sql_query": sql_query,
        "html_file_path": str(html_path),
    }


def generate_scatter_plot_data(
    engine: Engine,
    x: str = "unit_price",
    y: str = "total_revenue",
    *,
    color: str | None = "category",
    title: str | None = None,
    charts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query SQLite data, render a scatter plot, and export it as standalone HTML."""
    df, sql_query = fetch_scatter_chart_data(engine, x=x, y=y, color=color)
    resolved_title = title or f"{_label_for(y)} vs. {_label_for(x)}"
    fig = build_scatter_plot(
        df,
        x=x,
        y=y,
        color=color if color and color in df.columns else None,
        hover_name="product_name" if "product_name" in df.columns else None,
        title=resolved_title,
    )
    html_path = export_chart_to_html(
        fig, chart_type="scatter", title=resolved_title, charts_dir=charts_dir
    )
    return {
        "chart_type": "scatter",
        "title": resolved_title,
        "x_axis": x,
        "y_axis": y,
        "group_by": color if color and color in df.columns else None,
        "row_count": len(df),
        "sql_query": sql_query,
        "html_file_path": str(html_path),
    }


def generate_histogram_data(
    engine: Engine,
    x: str = "total_revenue",
    *,
    nbins: int = 20,
    color: str | None = None,
    title: str | None = None,
    charts_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Query SQLite data, render a histogram, and export it as standalone HTML."""
    df, sql_query = fetch_histogram_chart_data(engine, x=x, color=color)
    resolved_title = title or f"Distribution of {_label_for(x)}"
    fig = build_histogram(df, x=x, nbins=nbins, color=color, title=resolved_title)
    html_path = export_chart_to_html(
        fig, chart_type="histogram", title=resolved_title, charts_dir=charts_dir
    )
    return {
        "chart_type": "histogram",
        "title": resolved_title,
        "x_axis": x,
        "y_axis": None,
        "group_by": color,
        "row_count": len(df),
        "sql_query": sql_query,
        "html_file_path": str(html_path),
    }


def _format_viz_tool_error(exc: Exception) -> str:
    """Format visualization errors cleanly for agent tool messages."""
    return f"Visualization tool error: {exc}"


def create_visualization_tools(
    engine: Engine,
    charts_dir: Path | str | None = None,
) -> list[BaseTool]:
    """Create LangChain visualization tools bound to ``engine`` and ``charts_dir``."""

    def _bar_chart(
        x: str = "region",
        y: str = "total_revenue",
        color: str | None = None,
        top_n: int | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        return generate_bar_chart_data(
            engine,
            x=x,
            y=y,
            color=color,
            top_n=top_n,
            title=title,
            charts_dir=charts_dir,
        )

    def _line_chart(
        x: str = "year_month",
        y: str = "total_revenue",
        color: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        return generate_line_chart_data(
            engine, x=x, y=y, color=color, title=title, charts_dir=charts_dir
        )

    def _pie_chart(
        names: str = "category",
        values: str = "total_revenue",
        top_n: int | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        return generate_pie_chart_data(
            engine,
            names=names,
            values=values,
            top_n=top_n,
            title=title,
            charts_dir=charts_dir,
        )

    def _scatter_plot(
        x: str = "unit_price",
        y: str = "total_revenue",
        color: str | None = "category",
        title: str | None = None,
    ) -> dict[str, Any]:
        return generate_scatter_plot_data(
            engine, x=x, y=y, color=color, title=title, charts_dir=charts_dir
        )

    def _histogram(
        x: str = "total_revenue",
        nbins: int = 20,
        color: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        return generate_histogram_data(
            engine, x=x, nbins=nbins, color=color, title=title, charts_dir=charts_dir
        )

    return [
        StructuredTool.from_function(
            func=_bar_chart,
            name="generate_bar_chart",
            description="Generate an interactive Plotly bar chart comparing business categories, regions, or top products.",
            args_schema=BarChartInput,
            handle_tool_error=_format_viz_tool_error,
        ),
        StructuredTool.from_function(
            func=_line_chart,
            name="generate_line_chart",
            description="Generate an interactive Plotly line chart showing monthly revenue or sales trends over time.",
            args_schema=LineChartInput,
            handle_tool_error=_format_viz_tool_error,
        ),
        StructuredTool.from_function(
            func=_pie_chart,
            name="generate_pie_chart",
            description="Generate an interactive Plotly pie chart showing revenue or sales share across categories or regions.",
            args_schema=PieChartInput,
            handle_tool_error=_format_viz_tool_error,
        ),
        StructuredTool.from_function(
            func=_scatter_plot,
            name="generate_scatter_plot",
            description="Generate an interactive Plotly scatter plot exploring relationships between numerical business metrics.",
            args_schema=ScatterPlotInput,
            handle_tool_error=_format_viz_tool_error,
        ),
        StructuredTool.from_function(
            func=_histogram,
            name="generate_histogram",
            description="Generate an interactive Plotly histogram showing the distribution of a numerical business metric.",
            args_schema=HistogramInput,
            handle_tool_error=_format_viz_tool_error,
        ),
    ]
