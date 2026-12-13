# Technical Documentation

## Data Layer & Relational Schema

### Raw & Processed Datasets
- **`customers` (`customers.csv` → `customers_cleaned.csv`)**: `customer_id` (PK), `customer_name`, `gender`, `city`, `signup_date`, plus engineered `signup_year`.
- **`products` (`products.csv` → `products_cleaned.csv`)**: `product_id` (PK), `product_name`, `category`, `unit_price` (`> 0`).
- **`sales` (`sales.csv` → `sales_cleaned.csv`)**: `transaction_id` (PK), `customer_id` (FK → `customers.customer_id`), `product_id` (FK → `products.product_id`), `quantity` (`> 0`), `transaction_date`, `region`, `payment_method`, plus engineered `unit_price`, `total_revenue`, `year`, `month`, `quarter`, `year_month`, `day_of_week`, `is_weekend`.

### Database Management (`database/db_manager.py`)
- Uses SQLAlchemy 2.x ORM (`Customer`, `Product`, `Sale`) with SQLite `PRAGMA foreign_keys=ON` and `connect_args={"timeout": 30, "check_same_thread": False}`.
- `create_tables()` uses a `threading.Lock()` and `checkfirst=True` (with race-safe per-table fallback) for idempotent initialization.
- `load_processed_data_to_db()` runs transactional chunked `ON CONFLICT DO UPDATE` upserts so repeated runs avoid duplicate rows.

## Agents & Tools Reference

| Component | Module | Key Symbols & Tools |
|---|---|---|
| LLM Config | `utils/llm_config.py` | `LLMConfig`, `load_llm_config()`, `initialize_llm()`, `validate_llm_setup()` |
| Data Analyst | `agents/data_analyst_agent.py`, `tools/analysis_tools.py` | `DataAnalystAgent`, `dataset_overview`, `data_quality_check`, `statistical_analysis`, `sales_analysis`, `trend_analysis` |
| SQL Agent | `agents/sql_agent.py`, `tools/sql_tools.py` | `SQLAgent`, `get_database_schema`, `validate_sql_query`, `execute_sql_query` |
| Visualization | `agents/visualization_agent.py`, `tools/visualization_tools.py` | `VisualizationAgent`, `ChartSpecification`, `generate_bar_chart`, `generate_line_chart`, `generate_pie_chart`, `generate_scatter_plot`, `generate_histogram` |
| Business Insights | `agents/business_insights_agent.py`, `tools/insights_tools.py` | `BusinessInsightsAgent`, `BusinessInsightsReport`, `business_kpi_analysis`, `revenue_performance_analysis`, `customer_performance_analysis`, `product_performance_analysis`, `trend_anomaly_analysis` |
| Orchestrator | `orchestrator/graph.py`, `orchestrator/state.py` | `BusinessIntelligenceOrchestrator`, `OrchestratorResult`, `run_bi_workflow()` |
| Frontend | `frontend/app.py`, `frontend/helpers.py` | `ensure_demo_database_initialized()`, `sync_streamlit_secrets_to_env()`, `execute_user_question()`, `prepare_session_dataset_workspace()` |

## SQL Safety Mechanisms (`tools/sql_tools.py`)

1. **AST Validation (`sqlglot`, SQLite dialect):** Rejects multiple statements, comments (`--`, `/* */`), empty `SELECT` lists, and any write/DDL/command AST nodes (`Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Pragma`, `Command`, etc.).
2. **Schema & System Table Guard:** Blocks `sqlite_*` and `pragma_*` tables/functions and verifies all referenced tables and columns against live database metadata.
3. **Engine-Level Enforcement:** Caps/injects `LIMIT` (`default=100`, `max=1000`), binds parameters, sets `PRAGMA query_only = ON`, and attaches a `sqlite3.set_authorizer` callback allowing only `SQLITE_SELECT`, `SQLITE_READ`, and `SQLITE_FUNCTION`.

## Configuration & Verification

Required environment variables (configured in `.env` locally or Streamlit Secrets in deployment):
- `OPENAI_API_KEY` (required)
- `LLM_PROVIDER` (default: `openai`)
- `LLM_MODEL` (default: `gpt-4o-mini`)
- `LLM_TEMPERATURE` (default: `0.0`)

Automated verification:
```bash
pytest tests -v
python evaluation/run_evaluation.py          # Offline deterministic evaluation (18 cases + SQL safety)
python evaluation/run_evaluation.py --live   # Live OpenAI evaluation (requires OPENAI_API_KEY)
```
