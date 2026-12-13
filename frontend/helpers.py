"""Reusable helper functions for the Streamlit Multi-Agent BI frontend."""

import json
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping

import pandas as pd
import plotly.graph_objects as go

from agents.business_insights_agent import BusinessInsightsReport, DEFAULT_REPORTS_DIR
from agents.data_analyst_agent import DataAnalystAgent
from agents.visualization_agent import VisualizationAgent
from database.db_manager import (
    DEFAULT_DB_PATH,
    create_tables,
    get_engine,
    get_table_row_counts,
    list_tables,
    load_processed_data_to_db,
)
from orchestrator.graph import BusinessIntelligenceOrchestrator
from tools.analysis_tools import create_analysis_tools
from tools.sql_tools import execute_sql_query_data
from tools.visualization_tools import (
    DEFAULT_CHARTS_DIR,
    build_bar_chart,
    build_histogram,
    build_line_chart,
    build_pie_chart,
    build_scatter_plot,
    fetch_aggregated_chart_data,
    fetch_histogram_chart_data,
    fetch_scatter_chart_data,
)
from utils.data_loader import (
    DATASET_SCHEMAS,
    DEFAULT_RAW_DATA_DIR,
    load_all_datasets,
    validate_required_columns,
)
from utils.data_processor import (
    DEFAULT_PROCESSED_DATA_DIR,
    PROCESSED_FILENAMES,
    clean_all_datasets,
    engineer_features,
    run_data_quality_checks,
    save_processed_datasets,
)
from utils.llm_config import DEFAULT_ENV_PATH, load_llm_config


STREAMLIT_SECRET_KEYS: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT",
    "LLM_MAX_RETRIES",
)

_DEMO_DB_INIT_LOCK = threading.Lock()


def ensure_output_directories(
    charts_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Ensure chart and report output directories exist in the runtime environment."""
    target_charts = Path(charts_dir) if charts_dir is not None else DEFAULT_CHARTS_DIR
    target_reports = Path(reports_dir) if reports_dir is not None else DEFAULT_REPORTS_DIR
    target_charts.mkdir(parents=True, exist_ok=True)
    target_reports.mkdir(parents=True, exist_ok=True)
    return {"charts_dir": target_charts, "reports_dir": target_reports}


def sync_streamlit_secrets_to_env(secrets_mapping: Mapping[str, Any] | None) -> list[str]:
    """Copy supported LLM configuration keys from Streamlit secrets to os.environ."""
    if secrets_mapping is None:
        return []

    loaded_keys: list[str] = []
    for key in STREAMLIT_SECRET_KEYS:
        if os.getenv(key):
            continue
        try:
            if key in secrets_mapping:
                val = secrets_mapping[key]
                if val is not None and str(val).strip():
                    os.environ[key] = str(val).strip()
                    loaded_keys.append(key)
        except Exception:
            # Missing secrets.toml in local development should never crash startup.
            continue
    return loaded_keys


def ensure_demo_database_initialized(
    raw_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Idempotently initialize demo processed CSVs and SQLite DB once across threads."""
    target_raw = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DATA_DIR
    target_processed = (
        Path(processed_dir) if processed_dir is not None else DEFAULT_PROCESSED_DATA_DIR
    )
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH

    with _DEMO_DB_INIT_LOCK:
        current_status = get_database_status(target_db)
        counts = current_status.get("row_counts") or {}
        if (
            current_status["available"]
            and counts.get("customers", 0) > 0
            and counts.get("products", 0) > 0
            and counts.get("sales", 0) > 0
        ):
            return {
                "initialized": True,
                "created": False,
                "row_counts": counts,
                "error": None,
            }

        try:
            processed_files_exist = all(
                (target_processed / filename).is_file()
                for filename in PROCESSED_FILENAMES.values()
            )
            if not processed_files_exist:
                customers_raw, products_raw, sales_raw = load_all_datasets(
                    raw_data_dir=target_raw, verbose=False
                )
                c_clean, p_clean, s_clean, _ = clean_all_datasets(
                    customers_raw, products_raw, sales_raw, verbose=False
                )
                c_final, p_final, s_final = engineer_features(
                    c_clean, p_clean, s_clean, verbose=False
                )
                save_processed_datasets(
                    c_final,
                    p_final,
                    s_final,
                    processed_dir=target_processed,
                    verbose=False,
                )

            engine = get_engine(target_db)
            try:
                create_tables(engine)
                loaded_counts = load_processed_data_to_db(
                    engine, processed_dir=target_processed, verbose=False
                )
            finally:
                engine.dispose()

            return {
                "initialized": True,
                "created": True,
                "row_counts": loaded_counts,
                "error": None,
            }
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return {
                "initialized": False,
                "created": False,
                "row_counts": {},
                "error": str(exc),
            }


def check_llm_configuration_status(
    env_path: Path | str | None = None,
) -> dict[str, Any]:
    """Check whether LLM credentials and configuration are valid without calling the API."""
    target_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    try:
        config = load_llm_config(env_path=target_env)
        return {
            "configured": True,
            "provider": config.provider,
            "model": config.model,
            "temperature": config.temperature,
            "message": f"Configured ({config.provider} / {config.model})",
        }
    except ValueError as exc:
        return {
            "configured": False,
            "provider": None,
            "model": None,
            "temperature": None,
            "message": str(exc),
        }


def get_database_status(db_path: Path | str | None = None) -> dict[str, Any]:
    """Inspect SQLite database availability, tables, and row counts safely."""
    target_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not target_path.exists():
        return {
            "available": False,
            "db_path": str(target_path),
            "tables": [],
            "row_counts": {},
            "error": f"Database file not found: {target_path}. Run `python main.py` first.",
        }

    engine = None
    try:
        engine = get_engine(target_path)
        tables = list_tables(engine)
        row_counts = get_table_row_counts(engine) if set(["customers", "products", "sales"]).issubset(tables) else {}
        return {
            "available": bool(tables),
            "db_path": str(target_path),
            "tables": tables,
            "row_counts": row_counts,
            "error": None if tables else "Database exists but contains no tables.",
        }
    except (OSError, RuntimeError, IsADirectoryError) as exc:
        return {
            "available": False,
            "db_path": str(target_path),
            "tables": [],
            "row_counts": {},
            "error": str(exc),
        }
    finally:
        if engine is not None:
            engine.dispose()


def validate_uploaded_csv(
    file_obj: Any, dataset_key: str
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate an uploaded CSV against the expected schema for ``dataset_key``."""
    if dataset_key not in DATASET_SCHEMAS:
        return None, f"Unknown dataset key '{dataset_key}'."

    try:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        df = pd.read_csv(file_obj)
    except pd.errors.EmptyDataError:
        return None, f"Uploaded '{dataset_key}' CSV file is empty."
    except pd.errors.ParserError as exc:
        return None, f"Could not parse '{dataset_key}' CSV file: {exc}"
    except Exception as exc:
        return None, f"Failed to read '{dataset_key}' CSV file: {exc}"

    if df.empty:
        return None, f"Uploaded '{dataset_key}' CSV contains headers but 0 data rows."

    try:
        validate_required_columns(df, DATASET_SCHEMAS[dataset_key], dataset_key)
    except ValueError as exc:
        return None, str(exc)

    return df, None


def prepare_session_dataset_workspace(
    customers_df: pd.DataFrame,
    products_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    workspace_dir: Path | str,
) -> dict[str, Any]:
    """Validate, preprocess, and load uploaded CSVs into an isolated session DB.

    This keeps the existing demo datasets and ``database/business_intelligence.db`` untouched.
    """
    workspace = Path(workspace_dir)
    processed_dir = workspace / "processed"
    db_path = workspace / "session_bi.db"

    quality_report = run_data_quality_checks(
        customers_df, products_df, sales_df, verbose=False
    )
    customers_clean, products_clean, sales_clean, audit_log = clean_all_datasets(
        customers_df, products_df, sales_df, verbose=False
    )
    if customers_clean.empty or products_clean.empty or sales_clean.empty:
        raise ValueError(
            "After cleaning invalid/unmatched rows, one or more uploaded datasets became empty. "
            "Check foreign-key IDs, dates, prices, and quantities."
        )

    customers_final, products_final, sales_final = engineer_features(
        customers_clean, products_clean, sales_clean, verbose=False
    )
    save_processed_datasets(
        customers_final,
        products_final,
        sales_final,
        processed_dir=processed_dir,
        verbose=False,
    )

    engine = get_engine(db_path)
    try:
        create_tables(engine)
        row_counts = load_processed_data_to_db(
            engine, processed_dir=processed_dir, verbose=False
        )
    finally:
        engine.dispose()

    return {
        "db_path": str(db_path),
        "processed_dir": str(processed_dir),
        "quality_issues": quality_report["total_issues"],
        "audit_log": audit_log,
        "row_counts": row_counts,
    }


def fetch_sql_preview_dataframe(
    sql_query: str,
    db_path: Path | str | None = None,
    max_rows: int = 100,
) -> tuple[pd.DataFrame | None, str | None]:
    """Safely run a validated read-only SQL query to display tabular results in UI."""
    if not sql_query or not sql_query.strip():
        return None, None

    engine = None
    try:
        engine = get_engine(db_path)
        result = execute_sql_query_data(engine, sql_query, max_rows=max_rows)
        return pd.DataFrame(result["rows"], columns=result["columns"]), None
    except (ValueError, RuntimeError, OSError) as exc:
        return None, str(exc)
    finally:
        if engine is not None:
            engine.dispose()


def build_plotly_figure_from_metadata(
    chart_meta: dict[str, Any],
    db_path: Path | str | None = None,
) -> tuple[go.Figure | None, str | None]:
    """Rebuild an interactive Plotly Figure from chart metadata using real SQLite data."""
    chart_type = str(chart_meta.get("chart_type") or "").strip().lower()
    x_axis = chart_meta.get("x_axis")
    y_axis = chart_meta.get("y_axis")
    group_by = chart_meta.get("group_by")
    title = chart_meta.get("chart_title")

    engine = None
    try:
        engine = get_engine(db_path)
        if chart_type == "bar":
            df, _ = fetch_aggregated_chart_data(
                engine, x=x_axis, y=y_axis, color=group_by, sort_chronological=False
            )
            return build_bar_chart(df, x=x_axis, y=y_axis, color=group_by, title=title), None
        if chart_type == "line":
            df, _ = fetch_aggregated_chart_data(
                engine, x=x_axis, y=y_axis, color=group_by, sort_chronological=True
            )
            return build_line_chart(df, x=x_axis, y=y_axis, color=group_by, title=title), None
        if chart_type == "pie":
            df, _ = fetch_aggregated_chart_data(
                engine, x=x_axis, y=y_axis, sort_chronological=False
            )
            return build_pie_chart(df, names=x_axis, values=y_axis, title=title), None
        if chart_type == "scatter":
            df, _ = fetch_scatter_chart_data(engine, x=x_axis, y=y_axis, color=group_by)
            return (
                build_scatter_plot(
                    df,
                    x=x_axis,
                    y=y_axis,
                    color=group_by if group_by and group_by in df.columns else None,
                    hover_name="product_name" if "product_name" in df.columns else None,
                    title=title,
                ),
                None,
            )
        if chart_type == "histogram":
            df, _ = fetch_histogram_chart_data(engine, x=x_axis, color=group_by)
            return build_histogram(df, x=x_axis, color=group_by, title=title), None
        return None, f"Unsupported chart type '{chart_type}'."
    except (ValueError, RuntimeError, OSError) as exc:
        return None, str(exc)
    finally:
        if engine is not None:
            engine.dispose()


def build_report_downloads(result_dict: dict[str, Any]) -> tuple[str, str]:
    """Generate Markdown and JSON downloadable strings for an orchestrated result."""
    insights_dict = result_dict.get("business_insights")
    if isinstance(insights_dict, dict) and insights_dict:
        report = BusinessInsightsReport(
            business_question=str(
                insights_dict.get("business_question")
                or result_dict.get("user_question", "")
            ),
            data_sources=list(insights_dict.get("data_sources") or []),
            tools_used=list(insights_dict.get("tools_used") or []),
            key_numerical_findings=list(
                insights_dict.get("key_numerical_findings") or []
            ),
            interpretation=dict(insights_dict.get("interpretation") or {}),
            recommendations=list(insights_dict.get("recommendations") or []),
            data_limitations=list(insights_dict.get("data_limitations") or []),
            sections=dict(insights_dict.get("sections") or {}),
        )
        return report.to_markdown(), json.dumps(result_dict, indent=2, default=str)

    markdown_content = str(result_dict.get("final_response") or "")
    json_content = json.dumps(result_dict, indent=2, default=str)
    return markdown_content, json_content


def execute_user_question(
    question: str,
    *,
    active_db_path: Path | str | None = None,
    active_processed_dir: Path | str | None = None,
    active_charts_dir: Path | str | None = None,
    runner: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Execute the LangGraph orchestrator on a user question with clean error handling."""
    if not isinstance(question, str) or not question.strip():
        return {
            "ok": False,
            "error": "Please enter a non-empty business question.",
            "result": None,
        }

    cleaned_question = question.strip()

    if runner is not None:
        try:
            res = runner(cleaned_question)
            payload = res.to_dict() if hasattr(res, "to_dict") else dict(res)
            return {"ok": True, "error": None, "result": payload}
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
            return {"ok": False, "error": str(exc), "result": None}

    engine = None
    orchestrator = None
    try:
        target_db = Path(active_db_path) if active_db_path is not None else DEFAULT_DB_PATH
        if not target_db.exists():
            return {
                "ok": False,
                "error": (
                    f"Database not found at '{target_db}'. "
                    "Run `python main.py` or load an uploaded CSV workspace first."
                ),
                "result": None,
            }

        engine = get_engine(target_db)
        analyst_agent = (
            DataAnalystAgent(
                tools=create_analysis_tools(processed_dir=active_processed_dir)
            )
            if active_processed_dir is not None
            else ...
        )
        viz_agent = (
            VisualizationAgent(engine=engine, charts_dir=active_charts_dir)
            if active_charts_dir is not None
            else ...
        )

        orchestrator = BusinessIntelligenceOrchestrator(
            engine=engine,
            data_analyst_agent=analyst_agent,
            visualization_agent=viz_agent,
        )
        result = orchestrator.run(cleaned_question)
        payload = result.to_dict()

        # Enrich SQL section with actual table preview rows for immediate UI display.
        sql_results = payload.get("sql_results")
        if (
            isinstance(sql_results, dict)
            and sql_results.get("execution_status") == "success"
            and sql_results.get("generated_sql")
        ):
            preview_df, preview_err = fetch_sql_preview_dataframe(
                sql_results["generated_sql"], db_path=target_db
            )
            if preview_df is not None:
                sql_results["preview_rows"] = preview_df.to_dict(orient="records")
                sql_results["preview_columns"] = list(preview_df.columns)
            elif preview_err:
                sql_results["preview_error"] = preview_err

        return {"ok": True, "error": None, "result": payload}
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        return {"ok": False, "error": str(exc), "result": None}
    finally:
        if orchestrator is not None:
            orchestrator.close()
        if engine is not None:
            engine.dispose()
