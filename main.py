"""Application entry point for the Multi-Agent Business Intelligence System."""

import argparse
import sys

from database.db_manager import (
    DEFAULT_DB_PATH,
    create_tables,
    get_engine,
    get_table_row_counts,
    list_tables,
    load_processed_data_to_db,
)
from utils.data_loader import load_all_datasets
from utils.data_processor import (
    clean_all_datasets,
    engineer_features,
    profile_all_datasets,
    run_data_quality_checks,
    save_processed_datasets,
)


def run_data_pipeline() -> int:
    """Run ingestion, preprocessing, and SQLite database loading end to end."""
    print("Starting Multi-Agent Business Intelligence pipeline...")
    engine = None
    try:
        customers_raw, products_raw, sales_raw = load_all_datasets(verbose=False)
        print(
            f"Loaded raw datasets: {len(customers_raw)} customers, "
            f"{len(products_raw)} products, {len(sales_raw)} sales transactions."
        )

        profile_all_datasets(customers_raw, products_raw, sales_raw, verbose=True)
        quality_report = run_data_quality_checks(
            customers_raw, products_raw, sales_raw, verbose=True
        )

        customers_clean, products_clean, sales_clean, audit_log = clean_all_datasets(
            customers_raw, products_raw, sales_raw, verbose=True
        )
        customers_final, products_final, sales_final = engineer_features(
            customers_clean, products_clean, sales_clean, verbose=True
        )
        saved_paths = save_processed_datasets(
            customers_final, products_final, sales_final, verbose=True
        )

        engine = get_engine(DEFAULT_DB_PATH)
        create_tables(engine)
        load_processed_data_to_db(engine, verbose=True)

        db_tables = list_tables(engine)
        db_row_counts = get_table_row_counts(engine)
    except (FileNotFoundError, ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"\nPipeline execution failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            engine.dispose()

    print("\n==========================================")
    print("FINAL PIPELINE SUMMARY")
    print("==========================================")
    print(f"Quality issues detected in raw data : {quality_report['total_issues']}")
    print(f"Cleaning actions logged             : {len(audit_log)}")
    print(
        f"Total revenue engineered            : ${sales_final['total_revenue'].sum():,.2f}"
    )
    print("Processed files written             :")
    for key, path in saved_paths.items():
        print(f"  - {key}: {path}")
    print(f"SQLite database                     : {DEFAULT_DB_PATH}")
    print("Database tables & row counts        :")
    for table_name in db_tables:
        print(f"  - {table_name}: {db_row_counts.get(table_name, 0)} row(s)")

    return 0


def run_analyst_question(question: str) -> int:
    """Optionally invoke the Data Analyst Agent on a natural-language question."""
    from agents.data_analyst_agent import DataAnalystAgent

    print("\n==========================================")
    print("DATA ANALYST AGENT")
    print("==========================================")
    try:
        agent = DataAnalystAgent()
        result = agent.analyze(question)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nData Analyst Agent failed: {exc}", file=sys.stderr)
        return 1

    print(result.format_response())
    return 0


def run_sql_question(question: str) -> int:
    """Optionally invoke the SQL Agent on a natural-language business question."""
    from agents.sql_agent import SQLAgent

    print("\n==========================================")
    print("SQL AGENT")
    print("==========================================")
    agent = None
    try:
        agent = SQLAgent()
        result = agent.answer_question(question)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nSQL Agent failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if agent is not None:
            agent.close()

    print(result.format_response())
    return 0


def run_visualization_request(request: str) -> int:
    """Optionally invoke the Visualization Agent on a natural-language chart request."""
    from agents.visualization_agent import VisualizationAgent

    print("\n==========================================")
    print("VISUALIZATION AGENT")
    print("==========================================")
    agent = None
    try:
        agent = VisualizationAgent()
        result = agent.create_visualization(request)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"\nVisualization Agent failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if agent is not None:
            agent.close()

    print(result.format_response())
    return 0


def run_insights_question(
    question: str,
    export_path: str | None = None,
    export_format: str = "markdown",
) -> int:
    """Optionally invoke the Business Insights Agent on a natural-language request."""
    from agents.business_insights_agent import BusinessInsightsAgent

    print("\n==========================================")
    print("BUSINESS INSIGHTS AGENT")
    print("==========================================")
    agent = None
    try:
        agent = BusinessInsightsAgent()
        report = agent.generate_insights(question)
        if export_path:
            saved = report.export_report(export_path, fmt=export_format)  # type: ignore[arg-type]
            print(f"Exported report ({export_format}) to: {saved}\n")
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"\nBusiness Insights Agent failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if agent is not None:
            agent.close()

    print(report.format_response())
    return 0


def run_orchestrator_question(question: str) -> int:
    """Optionally execute the complete LangGraph multi-agent BI workflow."""
    from orchestrator.graph import run_bi_workflow

    print("\n==========================================")
    print("MULTI-AGENT BI ORCHESTRATOR")
    print("==========================================")
    try:
        result = run_bi_workflow(question)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"\nOrchestrator workflow failed: {exc}", file=sys.stderr)
        return 1

    print(result.format_response())
    return 0 if result.execution_status != "failed" else 1


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for pipeline execution and optional agent testing."""
    parser = argparse.ArgumentParser(
        description="Run the BI data pipeline and optionally query an AI agent."
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Optional natural-language business question for the Data Analyst Agent.",
    )
    parser.add_argument(
        "--ask-sql",
        type=str,
        default=None,
        help="Optional natural-language business question for the SQL Agent.",
    )
    parser.add_argument(
        "--ask-viz",
        type=str,
        default=None,
        help="Optional natural-language visualization request for the Visualization Agent.",
    )
    parser.add_argument(
        "--ask-insights",
        type=str,
        default=None,
        help="Optional natural-language analysis request for the Business Insights Agent.",
    )
    parser.add_argument(
        "--ask-orchestrator",
        type=str,
        default=None,
        help="Optional natural-language request for the full LangGraph multi-agent orchestrator.",
    )
    parser.add_argument(
        "--export-insights",
        type=str,
        default=None,
        help="Optional file path to export the Business Insights report.",
    )
    parser.add_argument(
        "--insights-format",
        choices=["markdown", "json"],
        default="markdown",
        help="Export format for --export-insights (markdown or json).",
    )
    parser.add_argument(
        "--skip-pipeline",
        action="store_true",
        help="Skip data ingestion/preprocessing and only run an agent query flag.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the BI pipeline and optional AI agent queries."""
    args = _parse_args(argv)

    if args.skip_pipeline and not (
        args.ask
        or args.ask_sql
        or args.ask_viz
        or args.ask_insights
        or args.ask_orchestrator
    ):
        print(
            "Error: --skip-pipeline requires --ask, --ask-sql, --ask-viz, "
            "--ask-insights, or --ask-orchestrator.",
            file=sys.stderr,
        )
        return 1

    if not args.skip_pipeline:
        pipeline_exit = run_data_pipeline()
        if pipeline_exit != 0:
            return pipeline_exit

    if args.ask is not None:
        analyst_exit = run_analyst_question(args.ask)
        if analyst_exit != 0:
            return analyst_exit

    if args.ask_sql is not None:
        sql_exit = run_sql_question(args.ask_sql)
        if sql_exit != 0:
            return sql_exit

    if args.ask_viz is not None:
        viz_exit = run_visualization_request(args.ask_viz)
        if viz_exit != 0:
            return viz_exit

    if args.ask_insights is not None:
        insights_exit = run_insights_question(
            args.ask_insights,
            export_path=args.export_insights,
            export_format=args.insights_format,
        )
        if insights_exit != 0:
            return insights_exit

    if args.ask_orchestrator is not None:
        return run_orchestrator_question(args.ask_orchestrator)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
