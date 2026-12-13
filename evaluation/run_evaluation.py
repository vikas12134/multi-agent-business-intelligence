"""CLI runner to execute the Multi-Agent BI end-to-end evaluation suite."""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.benchmark import (
    DEFAULT_REPORTS_DIR,
    SystemEvaluator,
    save_evaluation_reports,
)
from utils.llm_config import initialize_llm


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the evaluation runner."""
    parser = argparse.ArgumentParser(
        description="Run end-to-end evaluation for the Multi-Agent Business Intelligence System."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use the configured live OpenAI LLM from .env instead of the deterministic offline evaluator.",
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(DEFAULT_REPORTS_DIR),
        help="Directory where JSON and Markdown evaluation reports will be saved.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute the full evaluation suite and save Markdown/JSON reports."""
    args = _parse_args(argv)

    llm = None
    if args.live:
        try:
            llm = initialize_llm()
        except (ValueError, RuntimeError) as exc:
            print(f"Live LLM initialization failed: {exc}", file=sys.stderr)
            return 1

    evaluator = SystemEvaluator(llm=llm)
    try:
        report = evaluator.run()
    finally:
        evaluator.close()

    json_path, md_path = save_evaluation_reports(report, reports_dir=args.reports_dir)
    summary = report["summary"]

    print("\n==========================================")
    print("MULTI-AGENT BI EVALUATION SUMMARY")
    print("==========================================")
    print(f"Evaluation Mode                  : {report['mode']}")
    print(f"Total Test Cases                 : {summary['total_test_cases']}")
    print(f"Passed Tests                     : {summary['passed_tests']}")
    print(f"Failed Tests                     : {summary['failed_tests']}")
    print(f"SQL Accuracy                     : {summary['sql_accuracy_pct']:.2f}%")
    print(f"SQL Safety Rejected              : {summary['sql_safety_rejected']}")
    print(
        f"Agent Execution Success Rate     : {summary['agent_execution_success_rate_pct']:.2f}%"
    )
    print(
        f"Chart Generation Success Rate    : {summary['chart_generation_success_rate_pct']:.2f}%"
    )
    print(f"JSON Report Saved                : {json_path}")
    print(f"Markdown Report Saved            : {md_path}")

    if report["identified_issues"]:
        print("\nIdentified Issues:")
        for issue in report["identified_issues"]:
            print(f"  - {issue}")

    return 0 if summary["failed_tests"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
