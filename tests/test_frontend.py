"""Unit and UI tests for Streamlit frontend helpers and app startup."""

import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from database.db_manager import DEFAULT_DB_PATH
from frontend.helpers import (
    build_plotly_figure_from_metadata,
    build_report_downloads,
    check_llm_configuration_status,
    ensure_demo_database_initialized,
    ensure_output_directories,
    execute_user_question,
    fetch_sql_preview_dataframe,
    get_database_status,
    prepare_session_dataset_workspace,
    sync_streamlit_secrets_to_env,
    validate_uploaded_csv,
)


def test_check_llm_configuration_status_without_api_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LLM status checks .env safely without calling external APIs."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    missing_env = tmp_path / ".env"
    status_missing = check_llm_configuration_status(env_path=missing_env)
    assert status_missing["configured"] is False
    assert "OPENAI_API_KEY" in status_missing["message"]

    valid_env = tmp_path / ".env"
    valid_env.write_text(
        "LLM_PROVIDER=openai\nLLM_MODEL=gpt-4o-mini\nOPENAI_API_KEY=sk-test-fake-key-1234567890\n",
        encoding="utf-8",
    )
    status_ok = check_llm_configuration_status(env_path=valid_env)
    assert status_ok["configured"] is True
    assert status_ok["provider"] == "openai"
    assert status_ok["model"] == "gpt-4o-mini"


def test_get_database_status_valid_and_missing(tmp_path: Path) -> None:
    """Verify database status inspection reports tables/counts and handles missing DB."""
    demo_status = get_database_status(DEFAULT_DB_PATH)
    assert demo_status["available"] is True
    assert set(demo_status["tables"]) == {"customers", "products", "sales"}
    assert demo_status["row_counts"] == {
        "customers": 100,
        "products": 30,
        "sales": 1000,
    }

    missing_status = get_database_status(tmp_path / "does_not_exist.db")
    assert missing_status["available"] is False
    assert missing_status["error"]


def test_validate_uploaded_csv_and_isolated_session_workspace(tmp_path: Path) -> None:
    """Verify CSV schema validation and isolated session DB loading."""
    valid_customers = io.StringIO(
        "customer_id,customer_name,gender,city,signup_date\n"
        "CUST-1,Alice Smith,Female,Austin,2025-01-10\n"
    )
    cust_df, cust_err = validate_uploaded_csv(valid_customers, "customers")
    assert cust_err is None
    assert cust_df is not None and len(cust_df) == 1

    valid_products = io.StringIO(
        "product_id,product_name,category,unit_price\n"
        "PROD-1,Laptop,Electronics,999.99\n"
    )
    prod_df, prod_err = validate_uploaded_csv(valid_products, "products")
    assert prod_err is None

    valid_sales = io.StringIO(
        "transaction_id,customer_id,product_id,quantity,transaction_date,region,payment_method\n"
        "TXN-1,CUST-1,PROD-1,2,2026-02-01,South,Credit Card\n"
    )
    sales_df, sales_err = validate_uploaded_csv(valid_sales, "sales")
    assert sales_err is None

    # Invalid CSV cases: missing column and empty file.
    bad_csv = io.StringIO("customer_id,customer_name\nCUST-1,Alice\n")
    bad_df, bad_err = validate_uploaded_csv(bad_csv, "customers")
    assert bad_df is None
    assert "missing required column" in (bad_err or "").lower()

    empty_csv = io.StringIO("")
    empty_df, empty_err = validate_uploaded_csv(empty_csv, "sales")
    assert empty_df is None
    assert "empty" in (empty_err or "").lower()

    # Load into isolated session workspace without touching demo DB.
    workspace_dir = tmp_path / "session_ws"
    summary = prepare_session_dataset_workspace(
        cust_df, prod_df, sales_df, workspace_dir=workspace_dir
    )
    assert Path(summary["db_path"]).is_file()
    assert summary["row_counts"] == {"customers": 1, "products": 1, "sales": 1}
    assert get_database_status(DEFAULT_DB_PATH)["row_counts"]["sales"] == 1000


def test_plotly_rebuild_sql_preview_and_report_downloads() -> None:
    """Verify Plotly rebuild, read-only SQL preview, and Markdown/JSON report helpers."""
    fig, err = build_plotly_figure_from_metadata(
        {
            "chart_type": "bar",
            "x_axis": "region",
            "y_axis": "total_revenue",
            "chart_title": "Revenue by Region",
        },
        db_path=DEFAULT_DB_PATH,
    )
    assert err is None
    assert isinstance(fig, go.Figure)

    preview_df, preview_err = fetch_sql_preview_dataframe(
        "SELECT region, ROUND(SUM(total_revenue), 2) AS revenue FROM sales GROUP BY region",
        db_path=DEFAULT_DB_PATH,
    )
    assert preview_err is None
    assert preview_df is not None and len(preview_df) == 4

    # Unsafe SQL must still be rejected by read-only SQL validation.
    unsafe_df, unsafe_err = fetch_sql_preview_dataframe(
        "DROP TABLE sales", db_path=DEFAULT_DB_PATH
    )
    assert unsafe_df is None
    assert unsafe_err is not None

    md_text, json_text = build_report_downloads(
        {
            "user_question": "Executive overview",
            "final_response": "Fallback summary",
            "business_insights": {
                "business_question": "Executive overview",
                "data_sources": ["SQLite"],
                "tools_used": ["business_kpi_analysis"],
                "key_numerical_findings": ["Total revenue: $184,615.21"],
                "interpretation": {
                    "observed_facts": ["East leads in revenue."],
                    "possible_factors_to_investigate": ["Higher order density."],
                },
                "recommendations": ["Expand top products."],
                "data_limitations": ["No marketing data."],
                "sections": {"Executive Summary": "Strong revenue performance."},
            },
        }
    )
    assert "# Business Insights Report" in md_text
    assert json.loads(json_text)["user_question"] == "Executive overview"


def test_execute_user_question_handles_errors_and_mocked_runner(tmp_path: Path) -> None:
    """Verify clean error handling for blank questions, missing DB, and mocked execution."""
    blank_res = execute_user_question("   ")
    assert blank_res["ok"] is False
    assert "non-empty" in blank_res["error"]

    missing_db_res = execute_user_question(
        "What is total revenue?", active_db_path=tmp_path / "missing.db"
    )
    assert missing_db_res["ok"] is False
    assert "not found" in missing_db_res["error"].lower()

    mock_runner = lambda q: SimpleNamespace(
        to_dict=lambda: {
            "user_question": q,
            "user_intent": "data_analysis",
            "execution_plan": ["Run Data Analyst Agent"],
            "agents_selected": ["data_analyst_agent"],
            "agent_results": {},
            "generated_chart_paths": [],
            "business_insights": None,
            "final_response": "Total revenue is $184,615.21.",
            "execution_status": "completed",
            "errors": [],
        }
    )
    ok_res = execute_user_question("What is total revenue?", runner=mock_runner)
    assert ok_res["ok"] is True
    assert ok_res["result"]["execution_status"] == "completed"


def test_streamlit_app_renders_without_calling_llm() -> None:
    """Smoke-test Streamlit app startup using AppTest without any OpenAI API calls."""
    app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Multi-Agent Business Intelligence System" in at.title[0].value
    assert at.session_state["chat_history"] == []
    assert at.session_state["demo_db_initialized"] is True

    # Simulate a Streamlit UI rerun and confirm no warnings or exceptions appear.
    at.run()
    assert not at.exception
    assert not at.warning


def test_deployment_startup_helpers_and_secrets_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify automatic output dir creation, fresh DB initialization, and secrets syncing."""
    dirs = ensure_output_directories(
        charts_dir=tmp_path / "outputs" / "charts",
        reports_dir=tmp_path / "outputs" / "reports",
    )
    assert dirs["charts_dir"].is_dir()
    assert dirs["reports_dir"].is_dir()

    for key in ("OPENAI_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "LLM_TEMPERATURE"):
        monkeypatch.delenv(key, raising=False)

    assert sync_streamlit_secrets_to_env(None) == []
    loaded = sync_streamlit_secrets_to_env(
        {
            "OPENAI_API_KEY": "sk-test-cloud-secret-12345",
            "LLM_PROVIDER": "openai",
            "LLM_MODEL": "gpt-4o-mini",
            "LLM_TEMPERATURE": "0.0",
        }
    )
    assert set(loaded) == {
        "OPENAI_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "LLM_TEMPERATURE",
    }

    # Simulate fresh GitHub clone where processed CSVs and SQLite DB do not exist yet.
    fresh_processed = tmp_path / "processed"
    fresh_db = tmp_path / "database" / "business_intelligence.db"
    first_init = ensure_demo_database_initialized(
        processed_dir=fresh_processed, db_path=fresh_db
    )
    assert first_init["initialized"] is True
    assert first_init["created"] is True
    assert first_init["row_counts"] == {"customers": 100, "products": 30, "sales": 1000}
    assert fresh_db.is_file()

    # Subsequent startup detects existing DB and skips re-creation.
    second_init = ensure_demo_database_initialized(
        processed_dir=fresh_processed, db_path=fresh_db
    )
    assert second_init["initialized"] is True
    assert second_init["created"] is False

    # Concurrent cold-start initializations must not hit "table customers already exists".
    concurrent_processed = tmp_path / "concurrent_processed"
    concurrent_db = tmp_path / "concurrent_db" / "business_intelligence.db"
    results: list[dict] = []
    lock = threading.Lock()

    def _init_worker() -> None:
        res = ensure_demo_database_initialized(
            processed_dir=concurrent_processed, db_path=concurrent_db
        )
        with lock:
            results.append(res)

    threads = [threading.Thread(target=_init_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == 4
    assert all(r["initialized"] and r["error"] is None for r in results)

    # Confirm business queries run cleanly on the initialized demo DB.
    df, query_err = fetch_sql_preview_dataframe(
        "SELECT region, ROUND(SUM(total_revenue), 2) AS revenue FROM sales GROUP BY region",
        db_path=concurrent_db,
    )
    assert query_err is None
    assert df is not None and len(df) == 4
