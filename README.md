# Multi-Agent Business Intelligence System

## 1. Project Overview

The **Multi-Agent Business Intelligence System** is an AI-powered analytics platform that transforms natural-language business questions into validated SQLite queries, statistical summaries, interactive Plotly visualizations, and executive recommendations. Built on **LangGraph**, **LangChain**, **SQLAlchemy**, and **Streamlit**, a central orchestrator dynamically routes each request across four specialist agents and synthesizes verified data findings separately from AI-generated interpretations.

> Detailed documentation: [Architecture](docs/architecture.md) | [Technical Documentation](docs/technical_documentation.md) | [User Guide](docs/user_guide.md)

## 2. Live Demo

- **Streamlit Application:** *Live URL not yet linked — deploy `frontend/app.py` on [Streamlit Community Cloud](https://share.streamlit.io) and replace this notice with your verified app URL.*
- **GitHub Repository:** [https://github.com/vikas12134/multi-agent-business-intelligence](https://github.com/vikas12134/multi-agent-business-intelligence)

## 3. Key Features

- **LangGraph Multi-Agent Orchestration:** Classifies user intent (`data_analysis`, `sql_query`, `visualization`, `business_insights`, `comprehensive_analysis`), selects only the required specialist agents, shares upstream outputs downstream, and bounds execution with step limits and retries.
- **SQL Agent:** Translates natural-language questions into SQLite `SELECT` queries grounded in live schema inspection, protected by `sqlglot` AST parsing, system-table blocking, `PRAGMA query_only = ON`, and `sqlite3.set_authorizer`.
- **Data Analyst Agent:** Runs deterministic Pandas tools for dataset overviews, data quality audits, descriptive statistics, sales KPIs, and monthly trend comparisons.
- **Visualization Agent:** Selects and renders interactive Plotly bar, line, pie, scatter, and histogram charts inline in Streamlit and exports standalone HTML files.
- **Business Insights Agent:** Analyzes revenue growth, customer behavior, product velocity, and monthly anomalies, separating observed facts from hypotheses, recommendations, and data limitations (exportable as Markdown or JSON).
- **Interactive Streamlit Dashboard:** Provides chat history via `st.session_state`, expandable SQL/agent inspection panels, report downloads, and isolated custom CSV uploads.

## 4. Tech Stack

- **Language:** Python 3.11+
- **Orchestration & LLM:** LangGraph, LangChain, OpenAI (`langchain-openai`)
- **Data & Database:** Pandas, SQLite (`sqlite3`), SQLAlchemy, `sqlglot`
- **Visualization & UI:** Plotly, Streamlit
- **Configuration & Testing:** `python-dotenv`, Pydantic, `pytest`

## 5. Architecture

```mermaid
flowchart TD
    U[User Question via Streamlit / CLI] --> O[Orchestrator Node: Intent & RoutingPlan]
    O -->|sql_query / viz / comprehensive| S[SQL Agent]
    O -->|data_analysis / insights| D[Data Analyst Agent]
    S -->|sql_results| D
    S -->|sql_results| V[Visualization Agent]
    D -->|analytical_findings| V
    D -->|analytical_findings| B[Business Insights Agent]
    V -->|charts| B
    S & D & V & B -->|conditional edges| A[Aggregator Node]
    A --> R[Unified BI Report: Verified Facts + Charts + Recommendations]
```

## 6. Project Structure

```text
multi-agent-business-intelligence/
├── .streamlit/config.toml        # Streamlit light theme and browser settings
├── agents/                       # Data Analyst, SQL, Visualization, and Business Insights agents
├── orchestrator/                 # LangGraph StateGraph, BIWorkflowState, and conditional routing
├── tools/                        # Analytical, SQL validation/execution, Plotly, and insights tools
├── data/                         # Raw synthetic CSVs and cleaned/feature-engineered CSVs
├── database/                     # SQLite + SQLAlchemy schema, idempotent loader, and query utilities
├── utils/                        # Data loader, profiler/preprocessor, and LLM configuration
├── frontend/                     # Streamlit chat dashboard (app.py) and session/UI helpers (helpers.py)
├── evaluation/                   # 18-case benchmark evaluator, CLI runner, and evaluation reports
├── tests/                        # Automated pytest suite (unit, security, E2E, and UI AppTest)
├── docs/                         # Architecture, technical documentation, and user guide
├── .env.example                  # Safe placeholder template for LLM API configuration
├── requirements.txt              # Python package dependencies
└── main.py                       # Data pipeline and CLI agent execution entry point
```

## 7. Setup & Installation

```bash
git clone https://github.com/vikas12134/multi-agent-business-intelligence.git
cd multi-agent-business-intelligence
pip install -r requirements.txt
```

Create a `.env` file from `.env.example` and configure your credentials:

```env
OPENAI_API_KEY=your_openai_api_key_here
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.0
```

Initialize the data pipeline and launch the Streamlit app:

```bash
python main.py
streamlit run frontend/app.py
```

Run tests and offline evaluation (no paid API calls required):

```bash
pytest tests -v
python evaluation/run_evaluation.py
```

## 8. Example Queries

1. *"What is our total revenue, total transactions, and average transaction value?"*
2. *"Query the database for the top 5 customers by total spending and order count."*
3. *"Show monthly revenue trends over time in a line chart."*
4. *"Which region is underperforming in revenue and what actions should we take?"*
5. *"Perform a complete business analysis of revenue, trends, charts, and recommendations."*

## 9. Screenshots

*No application screenshots are currently available in the repository.*

## 10. Author

- **GitHub:** [https://github.com/vikas12134](https://github.com/vikas12134)
