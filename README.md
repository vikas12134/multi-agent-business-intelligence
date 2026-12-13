# Multi-Agent Business Intelligence System

A modular Multi-Agent Business Intelligence (BI) system designed to automate data analysis, SQL querying, visualization, and executive insight generation through coordinated AI agents.

## Project Objective

The objective of this project is to enable natural-language business intelligence workflows where specialized agents collaborate to:
- Interpret user analytical questions and plan execution steps
- Query structured business datasets stored in SQLite
- Perform data transformations and statistical analysis using Pandas
- Generate interactive charts and executive summaries presented in a web interface

## Technology Stack

- **Language:** Python
- **Agent Orchestration:** LangGraph, LangChain
- **Data Processing:** Pandas
- **Database:** SQLite (`sqlite3`) with SQLAlchemy and `sqlglot` AST validation
- **Visualization:** Plotly
- **Frontend:** Streamlit

## Project Architecture

```text
multi-agent-business-intelligence/
├── .streamlit/
│   └── config.toml            # Streamlit theme and browser configuration
├── agents/                    # Data Analyst, SQL, Visualization, and Business Insights agents
├── orchestrator/              # LangGraph StateGraph, shared BIWorkflowState, and conditional routing
├── tools/                     # Analytical, SQL validation/execution, Plotly, and insights tools
├── data/
│   ├── raw/                   # Deterministic synthetic CSV datasets (customers, products, sales)
│   └── processed/             # Cleaned and feature-engineered CSV datasets
├── database/                  # SQLite/SQLAlchemy manager (auto-generates business_intelligence.db)
├── utils/                     # Data loader, data processor, and LLM configuration helpers
├── frontend/                  # Streamlit dashboard (app.py) and UI/session helpers (helpers.py)
├── evaluation/                # 18-case benchmark suite, CLI runner, and Markdown/JSON reports
├── tests/                     # Automated pytest suite (unit, security, E2E, and Streamlit AppTest)
├── .env.example               # Environment variable template for LLM API keys and settings
├── .gitignore                 # Excludes .env, venvs, caches, *.db, and generated outputs
├── requirements.txt           # Python dependencies
└── main.py                    # CLI pipeline and optional agent execution entry point
```

## Datasets

Synthetic business datasets are stored in `data/raw/` and generated deterministically with a fixed random seed (`42`):

- **`data/raw/customers.csv`** (~100 rows): `customer_id`, `customer_name`, `gender`, `city`, `signup_date`
- **`data/raw/products.csv`** (~30 rows): `product_id`, `product_name`, `category`, `unit_price`
- **`data/raw/sales.csv`** (~1,000 rows): `transaction_id`, `customer_id`, `product_id`, `quantity`, `transaction_date`, `region`, `payment_method`

### Dataset Relationships
- Every `customer_id` in `sales.csv` references an existing customer in `customers.csv`.
- Every `product_id` in `sales.csv` references an existing product in `products.csv`.
- Transaction dates span a 12-month window (`2025-12-01` to `2026-11-30`), with each transaction occurring on or after the corresponding customer's `signup_date`.

## Data Ingestion Process

The ingestion module [`utils/data_loader.py`](utils/data_loader.py) provides `load_all_datasets()`, which:
1. Verifies that `data/raw/` and all three required CSV files exist.
2. Loads each file into a Pandas DataFrame and checks for empty or malformed CSV errors.
3. Validates that all required schema columns are present, raising descriptive errors if files or columns are missing.
4. Displays each dataset's shape, columns, and sample rows, then returns `(customers_df, products_df, sales_df)`.

### Running the Ingestion & Preprocessing Pipeline

From inside the `multi-agent-business-intelligence` directory:

```bash
python main.py
```

## Data Profiling, Quality Validation, and Preprocessing

The preprocessing module [`utils/data_processor.py`](utils/data_processor.py) runs a five-stage pipeline on the ingested datasets:

1. **Data Profiling (`profile_all_datasets`)**: Reports dataset dimensions, column data types, missing-value counts and percentages, exact and business-key duplicate counts, numerical summary statistics, and categorical unique counts.
2. **Data Quality Checks (`run_data_quality_checks`)**: Validates missing values, duplicate IDs (`customer_id`, `product_id`, `transaction_id`), non-positive quantities or prices, foreign-key integrity (`sales` → `customers` and `products`), and valid date formatting.
3. **Data Cleaning (`clean_all_datasets`)**: Standardizes whitespace and casing on categorical/text fields, enforces numeric and datetime types, removes duplicate business keys, imputes non-critical missing attributes, drops invalid or orphaned records, and logs every removal or modification.
4. **Feature Engineering (`engineer_features`)**:
   - Adds `unit_price` and `total_revenue` (`quantity * unit_price`) to `sales`.
   - Extracts `year`, `month`, `quarter`, `year_month`, `day_of_week`, and `is_weekend` from `transaction_date`.
   - Extracts `signup_year` from `customers.signup_date`.
5. **Processed Data Export (`save_processed_datasets`)**: Writes the cleaned, feature-enriched datasets to:
   - `data/processed/customers_cleaned.csv`
   - `data/processed/products_cleaned.csv`
   - `data/processed/sales_cleaned.csv`

## Database Integration (SQLite + SQLAlchemy)

The database module [`database/db_manager.py`](database/db_manager.py) manages the local SQLite database at `database/business_intelligence.db` using SQLAlchemy 2.x.

### Tables & Relationships

- **`customers`** (Primary Key: `customer_id`): `customer_name`, `gender`, `city`, `signup_date`, `signup_year`
- **`products`** (Primary Key: `product_id`): `product_name`, `category`, `unit_price` (`> 0`)
- **`sales`** (Primary Key: `transaction_id`): `customer_id` (FK → `customers.customer_id`), `product_id` (FK → `products.product_id`), `quantity` (`> 0`), `transaction_date`, `region`, `payment_method`, `unit_price`, `total_revenue`, `year`, `month`, `quarter`, `year_month`, `day_of_week`, `is_weekend`

SQLite foreign-key enforcement (`PRAGMA foreign_keys=ON`) is enabled on every connection, and loading uses transactional chunked upserts (`ON CONFLICT DO UPDATE`) so re-running the pipeline never creates duplicate rows.

### Database Utilities

- `get_engine()`, `get_session_factory()`, `get_session()` — Engine and transactional session management.
- `create_tables()` — Creates relational tables and constraints.
- `load_processed_data_to_db()` — Loads cleaned CSVs from `data/processed/` into SQLite idempotently.
- `execute_read_only_query()` — Validates and executes read-only `SELECT` queries (with bound parameters and `PRAGMA query_only = ON`) and returns a Pandas DataFrame.
- `list_tables()`, `get_table_schema()`, `get_table_row_counts()` — Safe schema and row-count inspection helpers.

### Running & Verifying the Database Pipeline

1. Install dependencies (including SQLAlchemy):
   ```bash
   pip install -r requirements.txt
   ```
2. Run the full ingestion, preprocessing, and database pipeline:
   ```bash
   python main.py
   ```
3. Run the database integration tests:
   ```bash
   pytest tests/test_database.py
   ```

## LLM Configuration & Integration

### What an LLM Is in This Project

In this Multi-Agent Business Intelligence System, a **Large Language Model (LLM)** serves as the natural-language reasoning engine behind future specialized AI agents, accessed uniformly through LangChain's `BaseChatModel` interface (`ChatOpenAI` from `langchain-openai`).

### Why We Need an LLM

- **Natural Language Understanding:** Translates plain-English business questions into structured analytical plans.
- **SQL & Analysis Translation:** Helps generate valid read-only SQL queries and Pandas/Plotly analysis steps grounded in the database schema.
- **Executive Summarization:** Synthesizes query results and data insights into clear, human-readable business reports.

### Configuring the API Key

1. Copy `.env.example` to `.env` in the `multi-agent-business-intelligence/` directory (never commit `.env`; it is excluded in `.gitignore`).
2. Set your credentials and model parameters in `.env`:
   ```env
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-4o-mini
   LLM_TEMPERATURE=0.0
   OPENAI_API_KEY=your_real_api_key_here
   ```

### Initializing the Model in Code

```python
from utils.llm_config import initialize_llm

llm = initialize_llm()  # Loads .env, validates OPENAI_API_KEY, and returns ChatOpenAI
```

### Running the LLM Validation Script & Tests

- Run unit and validation tests (no external API call required):
  ```bash
  pytest tests/test_llm_config.py -v
  ```
- Validate local `.env` configuration and model initialization without calling the API:
  ```bash
  python -m utils.llm_config
  ```
- Optionally test a live API invocation when real credentials are configured in `.env`:
  ```bash
  python -m utils.llm_config --invoke
  ```

## Data Analyst Agent

The Data Analyst Agent ([`agents/data_analyst_agent.py`](agents/data_analyst_agent.py)) answers natural-language business intelligence questions by calling deterministic Python/Pandas analytical tools instead of letting the LLM invent numbers.

### Available Analytical Tools (`tools/analysis_tools.py`)

1. **`dataset_overview`** — Reports row counts, column names, and data types across `customers`, `products`, and `sales`.
2. **`data_quality_check`** — Audits missing values, exact and business-key duplicates, and validation checks.
3. **`statistical_analysis`** — Computes count, sum, mean, median, min, max, and standard deviation for any numerical column (validating dataset and column names).
4. **`sales_analysis`** — Calculates total revenue, transaction count, units sold, average transaction value, top products, category breakdowns, and regional comparisons (with optional `region`, `category`, and `top_n` filters).
5. **`trend_analysis`** — Analyzes monthly revenue trends, highest/lowest revenue months, and month-over-month dollar and percentage changes.

### How Tool Calling Works

1. `DataAnalystAgent` binds the five LangChain `StructuredTool` definitions to the configured chat model via `llm.bind_tools(...)`.
2. When `agent.analyze(question)` is called, the LLM selects appropriate tools and arguments based on the question.
3. Each requested tool runs against the processed CSV datasets (`data/processed/*.csv`), and its structured JSON output (or validation error) is passed back to the LLM via `ToolMessage`.
4. The agent returns an `AnalysisResult` containing `question_understood`, `tools_used`, `key_findings`, and `final_explanation`.

### Testing & Querying the Data Analyst Agent

- Run unit and mocked-LLM integration tests (no live API key required):
  ```bash
  pytest tests/test_data_analyst_agent.py -v
  ```
- Ask a business question via `main.py` (requires a valid `OPENAI_API_KEY` in `.env`; `--skip-pipeline` skips re-running ingestion/preprocessing):
  ```bash
  python main.py --skip-pipeline --ask "What are our top-selling product categories and regional revenue breakdown?"
  ```

### Example Business Questions

- *"What is our total revenue, total transactions, and average order value across all regions?"*
- *"Which month had the highest revenue and what was the month-over-month change?"*
- *"Give me descriptive statistics for `total_revenue` in the sales dataset."*
- *"Are there any missing values or duplicate records in our processed datasets?"*
- *"How did Electronics perform in the East region compared to overall sales?"*

## SQL Agent

The SQL Agent ([`agents/sql_agent.py`](agents/sql_agent.py)) translates natural-language business questions into validated, read-only SQLite `SELECT` queries, executes them against `database/business_intelligence.db`, and explains the actual results.

### SQL Tools (`tools/sql_tools.py`)

1. **`get_database_schema`** — Inspects live SQLite tables, columns, data types, primary keys, and foreign-key relationships via [`database/db_manager.py`](database/db_manager.py).
2. **`validate_sql_query`** — Parses and validates SQL queries before execution.
3. **`execute_sql_query`** — Runs validated read-only `SELECT` queries with enforced row limits and returns structured rows and column metadata.

### Natural-Language-to-SQL Workflow

1. `SQLAgent.answer_question(question)` receives a natural-language question.
2. The agent calls `get_database_schema` so queries are grounded in actual tables, columns, and foreign keys.
3. The LLM generates a SQLite `SELECT` query and passes it through `validate_sql_query` / `execute_sql_query`.
4. If a syntax or schema error occurs, the agent retries up to `max_sql_retries` times with corrected SQL.
5. The agent returns a `SQLAgentResult` containing `original_question`, `generated_sql`, `execution_status`, `result_summary`, and `explanation`.

### SQL Validation & Security Mechanisms

- **AST Parsing (`sqlglot`, SQLite dialect):** Parses the full query tree to reject multi-statement queries, non-`SELECT` statements (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `PRAGMA`, `ATTACH`), and SQL comments (`--`, `/* */`).
- **Schema & System-Table Protection:** Rejects access to `sqlite_*` internal tables (e.g., `sqlite_master`, `sqlite_schema`) and `pragma_*` virtual tables, and validates all referenced tables and columns against the inspected schema.
- **Row Limits & Read-Only Execution:** Automatically caps or injects a `LIMIT` (`default=100`, max `1000`), binds query parameters, enables `PRAGMA query_only = ON`, and attaches a `sqlite3.set_authorizer` callback permitting only `SELECT`/`READ`/`FUNCTION` actions.

### Testing & Querying the SQL Agent

- Run SQL tool and mocked-LLM agent tests (no live API key required):
  ```bash
  pytest tests/test_sql_agent.py -v
  ```
- Ask a natural-language SQL question via `main.py` (requires `OPENAI_API_KEY` in `.env`):
  ```bash
  python main.py --skip-pipeline --ask-sql "Which top 5 customers generated the highest total revenue?"
  ```

### Example SQL Questions

- *"What is the total revenue and transaction count per product category?"*
- *"List the top 5 customers by total spending along with their city."*
- *"Compare quarterly sales revenue across all four regions."*
- *"Which payment method has the highest average transaction value?"*

## Visualization Agent

The Visualization Agent ([`agents/visualization_agent.py`](agents/visualization_agent.py)) interprets natural-language chart requests, retrieves real data through [`tools/sql_tools.py`](tools/sql_tools.py), renders interactive Plotly figures via [`tools/visualization_tools.py`](tools/visualization_tools.py), and exports standalone HTML charts.

### Supported Chart Types (`tools/visualization_tools.py`)

- **Bar Chart (`generate_bar_chart`):** Compares metrics across regions, product categories, or top-performing products.
- **Line Chart (`generate_line_chart`):** Displays monthly revenue trends (`year_month`) and sales changes over time.
- **Pie Chart (`generate_pie_chart`):** Shows percentage contribution across categories, regions, or payment methods.
- **Scatter Plot (`generate_scatter_plot`):** Explores relationships between numerical metrics (e.g., `unit_price` vs. `total_revenue`).
- **Histogram (`generate_histogram`):** Visualizes distributions of numerical business metrics (`total_revenue`, `unit_price`, `quantity`).

### Chart Selection & Export

1. `VisualizationAgent.create_visualization(request)` inspects the SQLite schema and uses the configured LLM (via `ChartSpecification` structured output with JSON fallback) to choose `chart_type`, `x_axis`, `y_axis`, `group_by`, and `metric`, applying sensible defaults when requests are ambiguous.
2. Data is queried exclusively through `execute_sql_query_data()` in [`tools/sql_tools.py`](tools/sql_tools.py) (`PRAGMA query_only = ON` and `sqlglot` AST validation).
3. Generated Plotly figures are exported as standalone HTML files into `outputs/charts/` (directory created automatically).

### Testing & Using the Visualization Agent

- Run chart and mocked-LLM visualization tests (no live API key required):
  ```bash
  pytest tests/test_visualization_agent.py -v
  ```
- Generate a chart via `main.py` (requires `OPENAI_API_KEY` in `.env`):
  ```bash
  python main.py --skip-pipeline --ask-viz "Plot monthly revenue trends over time"
  ```

### Example Visualization Requests

- *"Create a bar chart comparing total revenue across regions."*
- *"Show monthly revenue trends over the last 12 months."*
- *"Display a pie chart of revenue share by product category."*
- *"Plot unit price vs. total revenue across product categories."*
- *"Show a histogram of transaction revenue amounts."*

## Business Insights Agent

The Business Insights Agent ([`agents/business_insights_agent.py`](agents/business_insights_agent.py)) synthesizes analytical findings from SQLite into executive, evidence-based reports with risks, opportunities, and actionable recommendations.

### Available Analytical Capabilities (`tools/insights_tools.py`)

1. **Revenue Performance Analysis (`revenue_performance_analysis`)**: Period-over-period comparisons, growth rates, and top/underperforming regions and categories.
2. **Customer Performance Analysis (`customer_performance_analysis`)**: High-value customers, mean/median customer spend, repeat purchase frequency, and declining customer activity detection.
3. **Product Performance Analysis (`product_performance_analysis`)**: Best-selling products, low-performing items, and zero-sale catalog products.
4. **Trend and Anomaly Analysis (`trend_anomaly_analysis`)**: Monthly revenue series with z-score and month-over-month anomaly detection.
5. **Business KPI Analysis (`business_kpi_analysis`)**: Total revenue, transactions, units sold, average transaction value, growth rates, and regional/category revenue shares.

### How Insights Are Generated

1. `BusinessInsightsAgent.generate_insights(question)` first checks whether sales records exist (failing gracefully on empty data without inventing metrics).
2. The LLM invokes relevant insights tools over the read-only SQLite layer (`execute_sql_query_data`).
3. Outputs are structured into a `BusinessInsightsReport` that explicitly separates **Observed Facts**, **Possible Contributing Factors (Requiring Further Investigation)**, **Recommendations**, and **Data Limitations**.
4. Reports can be exported as Markdown or JSON via `report.export_report(path, fmt="markdown" | "json")`.

### Example Report Structure

Only sections supported by retrieved data are included:
1. Executive Summary
2. Overall Business Performance
3. Revenue and Sales Trends
4. Regional Performance
5. Product and Category Performance
6. Customer Insights
7. Potential Risks
8. Business Opportunities
9. Actionable Recommendations

### Testing & Using the Business Insights Agent

- Run insights tool and mocked-LLM report tests (no live API key required):
  ```bash
  pytest tests/test_business_insights_agent.py -v
  ```
- Generate an executive insights report via `main.py` (requires `OPENAI_API_KEY` in `.env`):
  ```bash
  python main.py --skip-pipeline --ask-insights "Provide an executive summary of revenue performance, risks, and recommendations."
  ```
- Export the generated report as Markdown or JSON:
  ```bash
  python main.py --skip-pipeline --ask-insights "Analyze customer and product performance" --export-insights outputs/reports/insights.md --insights-format markdown
  ```

### Example Business Questions

- *"Give me an executive overview of revenue growth, regional gaps, and strategic recommendations."*
- *"Which customers are our highest spenders and are any showing declining activity?"*
- *"Which products are underperforming and what anomalies appeared in monthly revenue?"*

## Multi-Agent Orchestration (LangGraph)

### What LangGraph Is & Why Orchestration Is Needed

**LangGraph** is a stateful graph orchestration framework for building multi-agent workflows with explicit shared state, deterministic node transitions, conditional routing, and optional checkpointing (`MemorySaver`). While each specialist agent excels at a single responsibility (SQL generation, statistical analysis, Plotly visualization, or executive insights), real business questions often span multiple capabilities—requiring an orchestrator to route requests selectively, pass verified outputs between agents, bound execution steps, and synthesize one cohesive answer.

### Shared State Architecture (`orchestrator/state.py`)

`BIWorkflowState` (`TypedDict`) maintains the workflow context across every node:
- `user_question`, `user_intent`, `execution_plan`
- `selected_agents`, `pending_agents`, `completed_agents`
- `agent_results`, `analytical_findings`, `sql_results`, `charts`, `business_insights`
- `errors`, `final_response`, `workflow_status`, `step_count`, `max_steps`

### Graph Nodes & Conditional Routing (`orchestrator/graph.py`)

1. **`orchestrator` node:** Uses structured routing (`RoutingPlan`) to classify intent (`data_analysis`, `sql_query`, `visualization`, `business_insights`, `comprehensive_analysis`) and select only the required agents in canonical collaboration order.
2. **Specialist Agent Nodes (`sql_agent`, `data_analyst_agent`, `visualization_agent`, `business_insights_agent`):** Thin adapters invoking the existing agents without duplicating logic.
3. **Conditional Edges (`_route_next_node`):** Dynamically route to the next pending agent—or directly to `aggregator` when done or when `step_count >= max_steps`—preventing infinite loops and avoiding unnecessary agent calls.
4. **`aggregator` node:** Collects all agent outputs, deduplicates overlapping findings, includes generated HTML chart paths and recommendations, and clearly separates **Verified Numerical Findings** from **AI-Generated Interpretation**.

### Agent Collaboration & Error Handling

- **Upstream Context Sharing:** Verified `sql_results` flow into `data_analyst_agent` and `visualization_agent`; combined SQL, analytical, and chart metadata flow into `business_insights_agent`.
- **Resilience:** Bounded retries (`max_agent_retries`), graceful handling of unavailable (`None`) or empty agent outputs, explicit `max_steps` and `recursion_limit` controls, and non-crashing partial-warning reporting (`completed_with_warnings` / `failed`).

### Running & Testing the Orchestrator

- Run mocked multi-agent routing, collaboration, and error-handling tests (no API key required):
  ```bash
  pytest tests/test_orchestrator.py -v
  ```
- Execute the full LangGraph orchestrator from Python:
  ```python
  from orchestrator.graph import run_bi_workflow

  result = run_bi_workflow("Perform a complete business analysis with charts and recommendations.")
  print(result.format_response())
  ```
- Execute from `main.py` (requires `OPENAI_API_KEY` in `.env`):
  ```bash
  python main.py --skip-pipeline --ask-orchestrator "Perform a complete business analysis with charts and recommendations."
  ```

### Workflow Execution Examples

- **Data Analysis:** *"What is our total revenue and average transaction value?"* → `data_analyst_agent`
- **SQL Query:** *"Query the database for top 5 customers by spend."* → `sql_agent`
- **Visualization:** *"Show monthly revenue in a line chart."* → `sql_agent` → `visualization_agent`
- **Business Insights:** *"Which region is underperforming and what should we do?"* → `data_analyst_agent` → `business_insights_agent`
- **Comprehensive BI:** *"Perform a complete business analysis with charts and recommendations."* → `sql_agent` → `data_analyst_agent` → `visualization_agent` → `business_insights_agent`

## Streamlit Frontend

The interactive web dashboard ([`frontend/app.py`](frontend/app.py) and [`frontend/helpers.py`](frontend/helpers.py)) provides a chat-based BI interface connected to [`orchestrator/graph.py`](orchestrator/graph.py).

### Features

- **Chat Interface & Session History:** Submit natural-language questions and review persistent conversation history in `st.session_state` without re-running agents on UI reruns.
- **Zero Automatic API Calls on Startup:** Sidebar status inspects local `.env` readiness and SQLite row counts without calling external LLM APIs until a question is submitted.
- **Inline Plotly Charts & SQL Inspection:** Renders Plotly figures directly via `st.plotly_chart`, offers HTML chart downloads, and exposes expandable sections for generated SQL queries, tabular query results, execution plans, raw agent outputs, and warnings/errors.
- **Report Exports:** Download generated findings and executive insights as Markdown or JSON.
- **Isolated Custom CSV Upload:** Validate and load custom `customers.csv`, `products.csv`, and `sales.csv` files into an isolated session workspace without overwriting the demo dataset.

### Setup & Running the Streamlit App

1. Ensure dependencies are installed and the demo SQLite database is populated:
   ```bash
   pip install -r requirements.txt
   python main.py
   ```
2. Configure `OPENAI_API_KEY` in `.env` (copied from `.env.example`).
3. Launch the Streamlit application from inside `multi-agent-business-intelligence`:
   ```bash
   streamlit run frontend/app.py
   ```
4. Run frontend unit and `AppTest` smoke tests (no API key required):
   ```bash
   pytest tests/test_frontend.py -v
   ```

## Testing & End-to-End Evaluation

### Running the Complete Automated Test Suite

Run all unit, security, pipeline, orchestration, and UI tests from inside `multi-agent-business-intelligence` (no OpenAI API key required):

```bash
pytest tests -v
```

### Running the Benchmark Evaluation Suite

The evaluation module ([`evaluation/benchmark.py`](evaluation/benchmark.py) and [`evaluation/run_evaluation.py`](evaluation/run_evaluation.py)) runs 18 realistic business questions across revenue, monthly/quarterly trends, top products, customer behavior, regions, visualizations, and recommendations, plus 9 unsafe SQL injection probes, comparing agent outputs against live SQLite ground-truth calculations.

- **Offline deterministic evaluation (default, no paid API calls):**
  ```bash
  python evaluation/run_evaluation.py
  ```
- **Live LLM evaluation (requires `OPENAI_API_KEY` in `.env`):**
  ```bash
  python evaluation/run_evaluation.py --live
  ```

Generated reports are saved under `evaluation/reports/`:
- `evaluation/reports/evaluation_report.json`
- `evaluation/reports/evaluation_report.md`

## Deployment (Streamlit Community Cloud)

The repository is prepared for deployment on **Streamlit Community Cloud** without requiring system-level `packages.txt` dependencies (all packages are pure Python or pre-built wheels, and SQLite is built into Python).

### Deployment Configuration Files

- [`.streamlit/config.toml`](.streamlit/config.toml) — Light theme configuration and disabled telemetry prompt.
- [`requirements.txt`](requirements.txt) — Compatible package version ranges for Python 3.11–3.13.
- [`.env.example`](.env.example) — Safe placeholder template for environment variables.
- [`.gitignore`](.gitignore) — Excludes `.env`, `.streamlit/secrets.toml`, `*.db`, `outputs/`, and generated chart HTML artifacts.

### Step-by-Step Deployment Instructions

1. **Push the project to GitHub** (verify `.env` and `.streamlit/secrets.toml` are NOT committed).
2. **Create a new app on Streamlit Community Cloud** (https://share.streamlit.io):
   - **Repository:** `<your-github-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `multi-agent-business-intelligence/frontend/app.py` (or `frontend/app.py` if `multi-agent-business-intelligence` is the repository root)
3. **Configure App Secrets** in Streamlit Cloud (**App Settings → Secrets**) using your real key:
   ```toml
   OPENAI_API_KEY = "your_real_openai_api_key_here"
   LLM_PROVIDER = "openai"
   LLM_MODEL = "gpt-4o-mini"
   LLM_TEMPERATURE = "0.0"
   ```
4. **Deploy & Automatic First-Boot Initialization:**
   - On startup, `frontend/app.py` automatically creates `outputs/charts/` and `outputs/reports/`, syncs Streamlit Secrets into environment variables, and initializes `database/business_intelligence.db` from `data/raw/` / `data/processed/` if the `.db` file is not present.
   - No LLM API calls are made until a user submits a question in the chat interface.
