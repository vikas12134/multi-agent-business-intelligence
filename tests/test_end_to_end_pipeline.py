"""End-to-end integration tests for the complete data pipeline, frontend helpers, and evaluation suite."""

import io
from pathlib import Path

import pytest

from database.db_manager import (
    create_tables,
    execute_read_only_query,
    get_engine,
    get_table_row_counts,
    list_tables,
    load_processed_data_to_db,
)
from evaluation.benchmark import (
    BENCHMARK_CASES,
    SystemEvaluator,
    save_evaluation_reports,
)
from frontend.helpers import (
    build_plotly_figure_from_metadata,
    build_report_downloads,
    check_llm_configuration_status,
    execute_user_question,
    get_database_status,
    prepare_session_dataset_workspace,
    validate_uploaded_csv,
)
from utils.data_loader import load_all_datasets
from utils.data_processor import (
    clean_all_datasets,
    engineer_features,
    profile_all_datasets,
    run_data_quality_checks,
    save_processed_datasets,
)


def test_complete_data_pipeline_and_database_integration(tmp_path: Path) -> None:
    """Verify raw ingestion -> profiling -> cleaning -> features -> SQLite DB end to end."""
    customers_raw, products_raw, sales_raw = load_all_datasets(verbose=False)
    profiles = profile_all_datasets(customers_raw, products_raw, sales_raw, verbose=False)
    assert profiles["customers"]["rows"] == 100
    assert profiles["products"]["rows"] == 30
    assert profiles["sales"]["rows"] == 1000

    quality_report = run_data_quality_checks(
        customers_raw, products_raw, sales_raw, verbose=False
    )
    assert quality_report["all_passed"] is True

    c_clean, p_clean, s_clean, audit_log = clean_all_datasets(
        customers_raw, products_raw, sales_raw, verbose=False
    )
    assert audit_log == []

    c_final, p_final, s_final = engineer_features(
        c_clean, p_clean, s_clean, verbose=False
    )
    assert round(float(s_final["total_revenue"].sum()), 2) == 184615.21

    processed_dir = tmp_path / "processed"
    save_processed_datasets(
        c_final, p_final, s_final, processed_dir=processed_dir, verbose=False
    )

    db_path = tmp_path / "e2e_bi.db"
    engine = get_engine(db_path)
    try:
        create_tables(engine)
        load_processed_data_to_db(engine, processed_dir=processed_dir, verbose=False)
        assert list_tables(engine) == ["customers", "products", "sales"]
        assert get_table_row_counts(engine) == {
            "customers": 100,
            "products": 30,
            "sales": 1000,
        }
        rev_df = execute_read_only_query(
            engine, "SELECT ROUND(SUM(total_revenue), 2) AS total_revenue FROM sales"
        )
        assert float(rev_df.loc[0, "total_revenue"]) == 184615.21
    finally:
        engine.dispose()


def test_frontend_helper_end_to_end_workflow(tmp_path: Path) -> None:
    """Verify CSV validation, isolated session workspace, chart rebuild, and report export."""
    cust_csv = io.StringIO(
        "customer_id,customer_name,gender,city,signup_date\n"
        "C-1,Ava Lee,Female,Austin,2025-01-01\n"
        "C-2,Noah Kim,Male,Seattle,2025-02-01\n"
    )
    prod_csv = io.StringIO(
        "product_id,product_name,category,unit_price\n"
        "P-1,Laptop,Electronics,1000.00\n"
        "P-2,Desk,Furniture,500.00\n"
    )
    sales_csv = io.StringIO(
        "transaction_id,customer_id,product_id,quantity,transaction_date,region,payment_method\n"
        "T-1,C-1,P-1,1,2026-01-10,South,Credit Card\n"
        "T-2,C-2,P-2,2,2026-02-15,West,Debit Card\n"
    )

    c_df, c_err = validate_uploaded_csv(cust_csv, "customers")
    p_df, p_err = validate_uploaded_csv(prod_csv, "products")
    s_df, s_err = validate_uploaded_csv(sales_csv, "sales")
    assert not (c_err or p_err or s_err)
    assert c_df is not None and p_df is not None and s_df is not None

    workspace = tmp_path / "ws"
    ws_summary = prepare_session_dataset_workspace(
        c_df, p_df, s_df, workspace_dir=workspace
    )
    session_db = Path(ws_summary["db_path"])
    status = get_database_status(session_db)
    assert status["available"] is True
    assert status["row_counts"] == {"customers": 2, "products": 2, "sales": 2}

    fig, fig_err = build_plotly_figure_from_metadata(
        {
            "chart_type": "bar",
            "x_axis": "region",
            "y_axis": "total_revenue",
            "chart_title": "Session Revenue by Region",
        },
        db_path=session_db,
    )
    assert fig_err is None and fig is not None

    # Empty question and unconfigured env check without paid API calls.
    bad_q = execute_user_question("", active_db_path=session_db)
    assert bad_q["ok"] is False
    env_check = check_llm_configuration_status(env_path=tmp_path / "nonexistent.env")
    assert env_check["configured"] is False

    md_text, json_text = build_report_downloads(
        {"user_question": "Test", "final_response": "Summary", "business_insights": None}
    )
    assert md_text == "Summary"
    assert '"user_question": "Test"' in json_text


def test_system_evaluator_benchmark_and_reports(tmp_path: Path) -> None:
    """Verify >=15 benchmark questions, SQL safety probes, ground-truth checks, and report files."""
    assert len(BENCHMARK_CASES) >= 15

    evaluator = SystemEvaluator(charts_dir=tmp_path / "eval_charts")
    try:
        report = evaluator.run()
    finally:
        evaluator.close()

    summary = report["summary"]
    assert summary["benchmark_questions"] == len(BENCHMARK_CASES)
    assert summary["total_test_cases"] == len(BENCHMARK_CASES) + 1
    assert summary["passed_tests"] == summary["total_test_cases"]
    assert summary["failed_tests"] == 0
    assert summary["sql_accuracy_pct"] == 100.0
    assert summary["agent_execution_success_rate_pct"] == 100.0
    assert summary["chart_generation_success_rate_pct"] == 100.0
    assert report["sql_safety"]["passed"] is True

    json_path, md_path = save_evaluation_reports(
        report, reports_dir=tmp_path / "eval_reports"
    )
    assert json_path.is_file()
    assert md_path.is_file()
    md_content = md_path.read_text(encoding="utf-8")
    assert "# Multi-Agent BI System — Evaluation Report" in md_content
    assert "SQL Accuracy" in md_content
    assert "Chart Generation Success Rate" in md_content
