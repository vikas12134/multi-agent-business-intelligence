"""Reusable analytical tools for the Data Analyst Agent."""

from pathlib import Path
from typing import Any, Literal

import pandas as pd
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from database.db_manager import PROCESSED_SCHEMAS
from utils.data_loader import load_csv_dataset
from utils.data_processor import (
    DEFAULT_PROCESSED_DATA_DIR,
    PROCESSED_FILENAMES,
    profile_dataset,
    run_data_quality_checks,
)


DatasetChoice = Literal["all", "customers", "products", "sales"]
SingleDatasetChoice = Literal["customers", "products", "sales"]


class DatasetOverviewInput(BaseModel):
    """Input schema for dataset overview."""

    dataset_name: DatasetChoice = Field(
        default="all",
        description="Dataset to inspect: 'all', 'customers', 'products', or 'sales'.",
    )


class DataQualityInput(BaseModel):
    """Input schema for data quality inspection."""

    dataset_name: DatasetChoice = Field(
        default="all",
        description="Dataset to check: 'all', 'customers', 'products', or 'sales'.",
    )


class StatisticalAnalysisInput(BaseModel):
    """Input schema for numerical statistical summary."""

    dataset_name: SingleDatasetChoice = Field(
        description="Target dataset: 'customers', 'products', or 'sales'."
    )
    column_name: str = Field(
        description="Numerical column name to analyze (e.g., 'total_revenue', 'quantity', 'unit_price')."
    )


class SalesAnalysisInput(BaseModel):
    """Input schema for sales performance analysis."""

    region: str | None = Field(
        default=None,
        description="Optional region filter (e.g., 'East', 'West', 'South', 'Midwest').",
    )
    category: str | None = Field(
        default=None,
        description="Optional product category filter (e.g., 'Electronics', 'Furniture').",
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Number of top-performing products to return (1 to 30).",
    )


class TrendAnalysisInput(BaseModel):
    """Input schema for monthly revenue trend analysis."""

    year: int | None = Field(
        default=None,
        description="Optional 4-digit year filter (e.g., 2026).",
    )
    region: str | None = Field(
        default=None,
        description="Optional region filter (e.g., 'East', 'West').",
    )


def _load_processed_datasets(
    processed_dir: Path | str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the three cleaned datasets from ``data/processed/`` using ``data_loader``."""
    data_dir = Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DATA_DIR
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Processed data directory not found: {data_dir}. Run main.py first."
        )

    datasets: dict[str, pd.DataFrame] = {}
    for key in ("customers", "products", "sales"):
        datasets[key] = load_csv_dataset(
            file_path=data_dir / PROCESSED_FILENAMES[key],
            required_columns=PROCESSED_SCHEMAS[key],
            dataset_name=key,
        )
    return datasets


def _resolve_case_insensitive_value(
    value: str, valid_values: set[str], field_label: str
) -> str:
    """Match a string filter case-insensitively against known dataset values."""
    cleaned = value.strip()
    lookup = {item.lower(): item for item in valid_values}
    matched = lookup.get(cleaned.lower())
    if matched is None:
        raise ValueError(
            f"Invalid {field_label} '{value}'. Available options: {sorted(valid_values)}"
        )
    return matched


def _format_tool_error(exc: Exception) -> str:
    """Format tool exceptions cleanly so an LLM receives actionable error details."""
    return f"Tool execution error: {exc}"


def get_dataset_overview_data(
    dataset_name: DatasetChoice = "all",
    *,
    processed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Return row counts, column names, and data types for processed datasets."""
    valid_choices = {"all", "customers", "products", "sales"}
    if dataset_name not in valid_choices:
        raise ValueError(
            f"Invalid dataset_name '{dataset_name}'. Choose from {sorted(valid_choices)}."
        )

    datasets = _load_processed_datasets(processed_dir)
    selected_keys = (
        ("customers", "products", "sales")
        if dataset_name == "all"
        else (dataset_name,)
    )

    overview: dict[str, Any] = {}
    for key in selected_keys:
        profile = profile_dataset(datasets[key], key, verbose=False)
        overview[key] = {
            "rows": profile["rows"],
            "columns": profile["columns"],
            "column_names": profile["column_names"],
            "dtypes": profile["dtypes"],
        }

    return {
        "requested_dataset": dataset_name,
        "datasets": overview,
    }


def analyze_data_quality_data(
    dataset_name: DatasetChoice = "all",
    *,
    processed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Report missing values, duplicates, and relational/value quality checks."""
    valid_choices = {"all", "customers", "products", "sales"}
    if dataset_name not in valid_choices:
        raise ValueError(
            f"Invalid dataset_name '{dataset_name}'. Choose from {sorted(valid_choices)}."
        )

    datasets = _load_processed_datasets(processed_dir)
    quality_report = run_data_quality_checks(
        datasets["customers"],
        datasets["products"],
        datasets["sales"],
        verbose=False,
    )

    selected_keys = (
        ("customers", "products", "sales")
        if dataset_name == "all"
        else (dataset_name,)
    )
    per_dataset: dict[str, Any] = {}
    for key in selected_keys:
        profile = profile_dataset(datasets[key], key, verbose=False)
        per_dataset[key] = {
            "rows": profile["rows"],
            "missing_values": profile["missing_values"],
            "exact_duplicates": profile["exact_duplicates"],
            "business_key": profile["business_key"],
            "business_key_duplicates": profile["business_key_duplicates"],
        }

    return {
        "requested_dataset": dataset_name,
        "overall_passed": quality_report["all_passed"],
        "total_issues": quality_report["total_issues"],
        "quality_checks": quality_report["checks"],
        "per_dataset_details": per_dataset,
    }


def compute_statistical_analysis_data(
    dataset_name: SingleDatasetChoice,
    column_name: str,
    *,
    processed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics for a numerical column in a dataset."""
    datasets = _load_processed_datasets(processed_dir)
    if dataset_name not in datasets:
        raise ValueError(
            f"Invalid dataset_name '{dataset_name}'. Choose from ['customers', 'products', 'sales']."
        )

    df = datasets[dataset_name]
    numeric_columns = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]

    if column_name not in df.columns:
        raise ValueError(
            f"Column '{column_name}' does not exist in '{dataset_name}'. "
            f"Available numerical columns: {numeric_columns}"
        )

    if column_name not in numeric_columns:
        raise ValueError(
            f"Column '{column_name}' in '{dataset_name}' is not numerical "
            f"(dtype: {df[column_name].dtype}). Available numerical columns: {numeric_columns}"
        )

    series = df[column_name].dropna()
    if series.empty:
        raise ValueError(
            f"Column '{column_name}' in '{dataset_name}' has no non-null numerical values."
        )

    std_val = float(series.std()) if len(series) > 1 else 0.0
    return {
        "dataset": dataset_name,
        "column": column_name,
        "count": int(series.count()),
        "sum": round(float(series.sum()), 2),
        "mean": round(float(series.mean()), 2),
        "median": round(float(series.median()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
        "std": round(std_val, 2),
    }


def analyze_sales_performance_data(
    region: str | None = None,
    category: str | None = None,
    top_n: int = 5,
    *,
    processed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze sales KPIs, top products, category performance, and regional comparisons."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (1 <= top_n <= 30):
        raise ValueError(f"top_n must be an integer between 1 and 30 (got {top_n}).")

    datasets = _load_processed_datasets(processed_dir)
    sales_df = datasets["sales"]
    products_df = datasets["products"][["product_id", "product_name", "category"]]
    merged = sales_df.merge(products_df, on="product_id", how="left")

    applied_region: str | None = None
    if region is not None and region.strip():
        valid_regions = set(merged["region"].dropna().astype(str).unique())
        applied_region = _resolve_case_insensitive_value(region, valid_regions, "region")
        merged = merged.loc[merged["region"] == applied_region]

    applied_category: str | None = None
    if category is not None and category.strip():
        valid_categories = set(merged["category"].dropna().astype(str).unique())
        applied_category = _resolve_case_insensitive_value(
            category, valid_categories, "category"
        )
        merged = merged.loc[merged["category"] == applied_category]

    if merged.empty:
        return {
            "filters": {"region": applied_region, "category": applied_category},
            "total_revenue": 0.0,
            "total_transactions": 0,
            "total_units_sold": 0,
            "average_transaction_value": 0.0,
            "top_products": [],
            "category_breakdown": [],
            "regional_comparison": [],
            "note": "No sales records match the requested filters.",
        }

    total_revenue = round(float(merged["total_revenue"].sum()), 2)
    total_transactions = int(len(merged))
    total_units_sold = int(merged["quantity"].sum())
    avg_txn_value = round(total_revenue / total_transactions, 2)

    top_products_df = (
        merged.groupby(["product_id", "product_name", "category"], as_index=False)
        .agg(
            revenue=("total_revenue", "sum"),
            units_sold=("quantity", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("revenue", ascending=False)
        .head(top_n)
    )
    top_products = [
        {
            "product_id": str(row["product_id"]),
            "product_name": str(row["product_name"]),
            "category": str(row["category"]),
            "revenue": round(float(row["revenue"]), 2),
            "units_sold": int(row["units_sold"]),
            "transactions": int(row["transactions"]),
        }
        for _, row in top_products_df.iterrows()
    ]

    cat_df = (
        merged.groupby("category", as_index=False)
        .agg(
            revenue=("total_revenue", "sum"),
            units_sold=("quantity", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("revenue", ascending=False)
    )
    category_breakdown = [
        {
            "category": str(row["category"]),
            "revenue": round(float(row["revenue"]), 2),
            "units_sold": int(row["units_sold"]),
            "transactions": int(row["transactions"]),
            "revenue_share_pct": round((float(row["revenue"]) / total_revenue) * 100, 2)
            if total_revenue > 0
            else 0.0,
        }
        for _, row in cat_df.iterrows()
    ]

    reg_df = (
        merged.groupby("region", as_index=False)
        .agg(
            revenue=("total_revenue", "sum"),
            units_sold=("quantity", "sum"),
            transactions=("transaction_id", "count"),
        )
        .sort_values("revenue", ascending=False)
    )
    regional_comparison = [
        {
            "region": str(row["region"]),
            "revenue": round(float(row["revenue"]), 2),
            "units_sold": int(row["units_sold"]),
            "transactions": int(row["transactions"]),
            "revenue_share_pct": round((float(row["revenue"]) / total_revenue) * 100, 2)
            if total_revenue > 0
            else 0.0,
        }
        for _, row in reg_df.iterrows()
    ]

    return {
        "filters": {"region": applied_region, "category": applied_category},
        "currency": "USD",
        "total_revenue": total_revenue,
        "total_transactions": total_transactions,
        "total_units_sold": total_units_sold,
        "average_transaction_value": avg_txn_value,
        "top_products": top_products,
        "category_breakdown": category_breakdown,
        "regional_comparison": regional_comparison,
    }


def analyze_monthly_trends_data(
    year: int | None = None,
    region: str | None = None,
    *,
    processed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Analyze monthly revenue trends, peaks/troughs, and month-over-month changes."""
    datasets = _load_processed_datasets(processed_dir)
    sales_df = datasets["sales"].copy()

    if year is not None:
        valid_years = sorted(int(y) for y in sales_df["year"].dropna().unique())
        if year not in valid_years:
            raise ValueError(
                f"No sales records found for year {year}. Available years: {valid_years}"
            )
        sales_df = sales_df.loc[sales_df["year"] == year]

    applied_region: str | None = None
    if region is not None and region.strip():
        valid_regions = set(sales_df["region"].dropna().astype(str).unique())
        applied_region = _resolve_case_insensitive_value(region, valid_regions, "region")
        sales_df = sales_df.loc[sales_df["region"] == applied_region]

    if sales_df.empty:
        return {
            "filters": {"year": year, "region": applied_region},
            "total_months": 0,
            "monthly_trends": [],
            "highest_revenue_month": None,
            "lowest_revenue_month": None,
            "note": "No sales records match the requested trend filters.",
        }

    monthly_df = (
        sales_df.groupby("year_month", as_index=False)
        .agg(
            revenue=("total_revenue", "sum"),
            transactions=("transaction_id", "count"),
            units_sold=("quantity", "sum"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )

    monthly_df["mom_revenue_change"] = monthly_df["revenue"].diff()
    monthly_df["mom_revenue_pct_change"] = monthly_df["revenue"].pct_change() * 100

    monthly_trends: list[dict[str, Any]] = []
    for _, row in monthly_df.iterrows():
        change = row["mom_revenue_change"]
        pct_change = row["mom_revenue_pct_change"]
        monthly_trends.append(
            {
                "year_month": str(row["year_month"]),
                "revenue": round(float(row["revenue"]), 2),
                "transactions": int(row["transactions"]),
                "units_sold": int(row["units_sold"]),
                "mom_revenue_change": None
                if pd.isna(change)
                else round(float(change), 2),
                "mom_revenue_pct_change": None
                if pd.isna(pct_change)
                else round(float(pct_change), 2),
            }
        )

    best_row = monthly_df.loc[monthly_df["revenue"].idxmax()]
    worst_row = monthly_df.loc[monthly_df["revenue"].idxmin()]

    return {
        "filters": {"year": year, "region": applied_region},
        "currency": "USD",
        "total_months": len(monthly_trends),
        "highest_revenue_month": {
            "year_month": str(best_row["year_month"]),
            "revenue": round(float(best_row["revenue"]), 2),
        },
        "lowest_revenue_month": {
            "year_month": str(worst_row["year_month"]),
            "revenue": round(float(worst_row["revenue"]), 2),
        },
        "monthly_trends": monthly_trends,
    }


def create_analysis_tools(
    processed_dir: Path | str | None = None,
) -> list[BaseTool]:
    """Create the five LangChain analytical tools bound to ``processed_dir``."""

    def _dataset_overview(dataset_name: DatasetChoice = "all") -> dict[str, Any]:
        return get_dataset_overview_data(
            dataset_name=dataset_name, processed_dir=processed_dir
        )

    def _data_quality_check(dataset_name: DatasetChoice = "all") -> dict[str, Any]:
        return analyze_data_quality_data(
            dataset_name=dataset_name, processed_dir=processed_dir
        )

    def _statistical_analysis(
        dataset_name: SingleDatasetChoice, column_name: str
    ) -> dict[str, Any]:
        return compute_statistical_analysis_data(
            dataset_name=dataset_name,
            column_name=column_name,
            processed_dir=processed_dir,
        )

    def _sales_analysis(
        region: str | None = None,
        category: str | None = None,
        top_n: int = 5,
    ) -> dict[str, Any]:
        return analyze_sales_performance_data(
            region=region,
            category=category,
            top_n=top_n,
            processed_dir=processed_dir,
        )

    def _trend_analysis(
        year: int | None = None, region: str | None = None
    ) -> dict[str, Any]:
        return analyze_monthly_trends_data(
            year=year, region=region, processed_dir=processed_dir
        )

    return [
        StructuredTool.from_function(
            func=_dataset_overview,
            name="dataset_overview",
            description=(
                "Inspect available business datasets ('customers', 'products', 'sales', or 'all') "
                "to get row counts, column names, and data types."
            ),
            args_schema=DatasetOverviewInput,
            handle_tool_error=_format_tool_error,
        ),
        StructuredTool.from_function(
            func=_data_quality_check,
            name="data_quality_check",
            description=(
                "Inspect missing values, duplicate records, and data quality validation checks "
                "across customers, products, and sales datasets."
            ),
            args_schema=DataQualityInput,
            handle_tool_error=_format_tool_error,
        ),
        StructuredTool.from_function(
            func=_statistical_analysis,
            name="statistical_analysis",
            description=(
                "Calculate sum, mean, median, min, max, and standard deviation for a numerical "
                "column in 'customers', 'products', or 'sales'."
            ),
            args_schema=StatisticalAnalysisInput,
            handle_tool_error=_format_tool_error,
        ),
        StructuredTool.from_function(
            func=_sales_analysis,
            name="sales_analysis",
            description=(
                "Calculate total revenue, total transactions, total units sold, average transaction "
                "value, top-performing products, category breakdown, and regional sales comparisons. "
                "Supports optional region, category, and top_n filters."
            ),
            args_schema=SalesAnalysisInput,
            handle_tool_error=_format_tool_error,
        ),
        StructuredTool.from_function(
            func=_trend_analysis,
            name="trend_analysis",
            description=(
                "Analyze monthly revenue trends, highest and lowest revenue months, and "
                "month-over-month revenue changes. Supports optional year and region filters."
            ),
            args_schema=TrendAnalysisInput,
            handle_tool_error=_format_tool_error,
        ),
    ]


ANALYSIS_TOOLS: list[BaseTool] = create_analysis_tools()
