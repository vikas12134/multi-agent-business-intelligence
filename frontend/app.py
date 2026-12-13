"""Streamlit web application for the Multi-Agent Business Intelligence System."""

from pathlib import Path
import sys
import tempfile
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db_manager import DEFAULT_DB_PATH
from frontend.helpers import (
    build_plotly_figure_from_metadata,
    build_report_downloads,
    check_llm_configuration_status,
    ensure_demo_database_initialized,
    ensure_output_directories,
    execute_user_question,
    get_database_status,
    prepare_session_dataset_workspace,
    sync_streamlit_secrets_to_env,
    validate_uploaded_csv,
)


SAMPLE_QUESTIONS: tuple[str, ...] = (
    "What is our total revenue, total transactions, and average transaction value?",
    "Query the database for top 5 customers by total spending.",
    "Show monthly revenue trends in a line chart.",
    "Which region is underperforming and what should we do?",
    "Perform a complete business analysis with charts and recommendations.",
)


def _init_session_state() -> None:
    """Initialize Streamlit session state keys once per user session."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "active_db_path" not in st.session_state:
        st.session_state["active_db_path"] = str(DEFAULT_DB_PATH)
    if "active_processed_dir" not in st.session_state:
        st.session_state["active_processed_dir"] = None
    if "active_charts_dir" not in st.session_state:
        st.session_state["active_charts_dir"] = None
    if "dataset_mode" not in st.session_state:
        st.session_state["dataset_mode"] = "demo"
    if "pending_sample_question" not in st.session_state:
        st.session_state["pending_sample_question"] = None
    if "demo_db_initialized" not in st.session_state:
        st.session_state["demo_db_initialized"] = False


def _render_sidebar() -> None:
    """Render sidebar with project overview, DB/LLM status, and optional CSV upload."""
    with st.sidebar:
        st.header("System Overview")
        st.caption(
            "LangGraph multi-agent orchestration across Data Analyst, SQL, "
            "Visualization, and Business Insights agents."
        )

        # LLM Configuration Status (local check only — no API calls).
        llm_status = check_llm_configuration_status()
        if llm_status["configured"]:
            st.success(f"LLM Ready: {llm_status['provider']} ({llm_status['model']})")
        else:
            st.warning(f"LLM Not Configured: {llm_status['message']}")

        # Active Dataset & SQLite Status.
        st.subheader("Dataset Status")
        active_db = Path(st.session_state["active_db_path"])
        mode_label = (
            "Demo Dataset"
            if st.session_state["dataset_mode"] == "demo"
            else "Session Uploaded Dataset"
        )
        st.write(f"**Active Source:** {mode_label}")

        db_status = get_database_status(active_db)
        if db_status["available"]:
            counts = db_status["row_counts"]
            col1, col2, col3 = st.columns(3)
            col1.metric("Customers", counts.get("customers", 0))
            col2.metric("Products", counts.get("products", 0))
            col3.metric("Sales", counts.get("sales", 0))
        else:
            st.error(db_status["error"] or "Database is unavailable.")

        if st.session_state["dataset_mode"] != "demo":
            if st.button("Reset to Demo Dataset", use_container_width=True):
                st.session_state["active_db_path"] = str(DEFAULT_DB_PATH)
                st.session_state["active_processed_dir"] = None
                st.session_state["active_charts_dir"] = None
                st.session_state["dataset_mode"] = "demo"
                st.rerun()

        # Sample Questions.
        st.subheader("Example Questions")
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_q_{idx}", use_container_width=True):
                st.session_state["pending_sample_question"] = sample
                st.rerun()

        # Optional CSV Upload Section (isolated session workspace).
        with st.expander("Optional: Upload Custom CSV Datasets", expanded=False):
            st.caption(
                "Upload customers, products, and sales CSVs to analyze in an isolated "
                "session workspace. Your demo dataset will not be modified."
            )
            cust_file = st.file_uploader(
                "customers.csv", type=["csv"], key="upload_customers"
            )
            prod_file = st.file_uploader(
                "products.csv", type=["csv"], key="upload_products"
            )
            sales_file = st.file_uploader(
                "sales.csv", type=["csv"], key="upload_sales"
            )

            uploaded_frames: dict[str, pd.DataFrame] = {}
            validation_errors: list[str] = []

            for key, uploaded in (
                ("customers", cust_file),
                ("products", prod_file),
                ("sales", sales_file),
            ):
                if uploaded is not None:
                    df, err = validate_uploaded_csv(uploaded, key)
                    if err:
                        validation_errors.append(err)
                    elif df is not None:
                        uploaded_frames[key] = df
                        st.success(f"{key}.csv valid ({len(df)} rows)")

            for err in validation_errors:
                st.error(err)

            if len(uploaded_frames) == 3 and not validation_errors:
                if st.button(
                    "Load Uploaded Datasets into Session Workspace",
                    use_container_width=True,
                ):
                    try:
                        session_dir = Path(tempfile.mkdtemp(prefix="bi_session_"))
                        summary = prepare_session_dataset_workspace(
                            uploaded_frames["customers"],
                            uploaded_frames["products"],
                            uploaded_frames["sales"],
                            workspace_dir=session_dir,
                        )
                        st.session_state["active_db_path"] = summary["db_path"]
                        st.session_state["active_processed_dir"] = summary["processed_dir"]
                        st.session_state["active_charts_dir"] = str(session_dir / "charts")
                        st.session_state["dataset_mode"] = "uploaded"
                        st.success(
                            f"Loaded session workspace: {summary['row_counts']}"
                        )
                        st.rerun()
                    except (ValueError, RuntimeError, OSError) as exc:
                        st.error(f"Failed to load uploaded datasets: {exc}")

        if st.session_state["chat_history"]:
            if st.button("Clear Chat History", use_container_width=True):
                st.session_state["chat_history"] = []
                st.rerun()


def _render_assistant_message(entry: dict[str, Any], message_index: int) -> None:
    """Render one assistant response from session history without re-running agents."""
    if not entry.get("ok"):
        st.error(entry.get("error") or "An unknown error occurred.")
        return

    result: dict[str, Any] = entry["result"]
    status = result.get("execution_status", "unknown")
    selected_agents = result.get("agents_selected") or []
    intent = result.get("user_intent", "unknown")

    # Status and selected agents header.
    badge_col1, badge_col2 = st.columns([2, 1])
    badge_col1.markdown(
        f"**Intent:** `{intent}` | **Selected Agents:** "
        + (", ".join(f"`{a}`" for a in selected_agents) if selected_agents else "None")
    )
    if status == "completed":
        badge_col2.success(f"Status: {status}")
    elif status == "completed_with_warnings":
        badge_col2.warning(f"Status: {status}")
    else:
        badge_col2.error(f"Status: {status}")

    # Main readable business answer.
    st.markdown(result.get("final_response") or "No response generated.")

    # Visualizations rendered directly in Streamlit where possible.
    agent_results = result.get("agent_results") or {}
    viz_meta = agent_results.get("visualization_agent")
    if isinstance(viz_meta, dict):
        st.subheader("Visualization")
        fig, fig_err = build_plotly_figure_from_metadata(
            viz_meta, db_path=entry.get("db_path")
        )
        if fig is not None:
            st.plotly_chart(fig, key=f"plotly_chart_{message_index}")
        elif fig_err:
            st.warning(f"Could not render inline Plotly figure: {fig_err}")

        html_path_str = viz_meta.get("html_file_path")
        if html_path_str:
            html_path = Path(html_path_str)
            st.caption(f"Chart file: `{html_path}`")
            if html_path.is_file():
                html_bytes = html_path.read_bytes()
                if fig is None:
                    components.html(
                        html_bytes.decode("utf-8", errors="ignore"),
                        height=500,
                        scrolling=True,
                    )
                st.download_button(
                    label="Download Interactive Chart (HTML)",
                    data=html_bytes,
                    file_name=html_path.name,
                    mime="text/html",
                    key=f"dl_chart_{message_index}",
                )

    # Expandable inspection sections.
    sql_results = agent_results.get("sql_agent")
    if isinstance(sql_results, dict) and sql_results.get("generated_sql"):
        with st.expander("Generated SQL Query", expanded=False):
            st.code(sql_results["generated_sql"], language="sql")
            st.caption(f"Execution status: {sql_results.get('execution_status')}")

    if isinstance(sql_results, dict):
        with st.expander("SQL Query Results", expanded=False):
            if sql_results.get("result_summary"):
                st.write(sql_results["result_summary"])
            preview_rows = sql_results.get("preview_rows")
            if isinstance(preview_rows, list) and preview_rows:
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True)
            elif sql_results.get("preview_error"):
                st.warning(sql_results["preview_error"])

    if agent_results or result.get("execution_plan"):
        with st.expander("Agent Outputs & Execution Details", expanded=False):
            if result.get("execution_plan"):
                st.markdown("**Execution Plan:**")
                for step in result["execution_plan"]:
                    st.markdown(f"- {step}")
            if agent_results:
                st.markdown("**Raw Agent Outputs:**")
                st.json(agent_results)

    errors = result.get("errors") or []
    if errors:
        with st.expander(f"Errors & Warnings ({len(errors)})", expanded=False):
            for err in errors:
                st.warning(err)

    # Report Download Options (Markdown & JSON).
    if result.get("business_insights") or result.get("final_response"):
        md_report, json_report = build_report_downloads(result)
        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            label="Download Report (Markdown)",
            data=md_report,
            file_name=f"bi_report_{message_index + 1}.md",
            mime="text/markdown",
            key=f"dl_md_{message_index}",
            use_container_width=True,
        )
        dl_col2.download_button(
            label="Download Report (JSON)",
            data=json_report,
            file_name=f"bi_report_{message_index + 1}.json",
            mime="application/json",
            key=f"dl_json_{message_index}",
            use_container_width=True,
        )


def main() -> None:
    """Render the Streamlit Multi-Agent Business Intelligence dashboard."""
    st.set_page_config(
        page_title="Multi-Agent Business Intelligence System",
        page_icon="📊",
        layout="wide",
    )
    ensure_output_directories()
    try:
        sync_streamlit_secrets_to_env(st.secrets)
    except Exception:
        pass
    _init_session_state()

    if st.session_state["dataset_mode"] == "demo" and (
        not st.session_state["demo_db_initialized"] or not DEFAULT_DB_PATH.exists()
    ):
        init_status = ensure_demo_database_initialized()
        if init_status["initialized"]:
            st.session_state["demo_db_initialized"] = True
        elif init_status.get("error"):
            st.warning(f"Demo database initialization notice: {init_status['error']}")

    st.title("Multi-Agent Business Intelligence System")
    st.markdown(
        "Ask natural-language business questions across sales, customers, and products. "
        "The LangGraph orchestrator routes each request across specialist SQL, Data Analyst, "
        "Visualization, and Business Insights agents."
    )

    _render_sidebar()

    # Render persisted chat history without triggering any LLM calls on reruns.
    for idx, entry in enumerate(st.session_state["chat_history"]):
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            _render_assistant_message(entry, idx)

    # Handle either typed chat input or clicked sample question.
    queued_question = st.session_state.pop("pending_sample_question", None)
    typed_question = st.chat_input(
        "Ask a business question (e.g., 'Perform a complete business analysis with charts and recommendations.')"
    )
    submitted_question = typed_question or queued_question

    if submitted_question:
        with st.chat_message("user"):
            st.markdown(submitted_question)

        with st.chat_message("assistant"):
            with st.spinner("Running multi-agent BI workflow..."):
                outcome = execute_user_question(
                    submitted_question,
                    active_db_path=st.session_state["active_db_path"],
                    active_processed_dir=st.session_state["active_processed_dir"],
                    active_charts_dir=st.session_state["active_charts_dir"],
                )

            history_entry = {
                "question": submitted_question,
                "db_path": st.session_state["active_db_path"],
                "ok": outcome["ok"],
                "error": outcome["error"],
                "result": outcome["result"],
            }
            st.session_state["chat_history"].append(history_entry)
            _render_assistant_message(
                history_entry, len(st.session_state["chat_history"]) - 1
            )


if __name__ == "__main__":
    main()
