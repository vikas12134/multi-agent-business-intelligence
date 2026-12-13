# System Architecture

## Overview

The Multi-Agent Business Intelligence System combines a deterministic data engineering pipeline with a LangGraph-orchestrated multi-agent reasoning layer and a Streamlit web frontend.

```mermaid
flowchart LR
    RAW[data/raw/*.csv] --> LOADER[utils/data_loader.py]
    LOADER --> PROC[utils/data_processor.py]
    PROC --> CLEAN[data/processed/*.csv]
    CLEAN --> DBM[database/db_manager.py]
    DBM --> SQLITE[(database/business_intelligence.db)]
    SQLITE --> ORCH[orchestrator/graph.py]
    CLEAN --> ORCH
    ORCH --> UI[frontend/app.py]
```

## LangGraph Orchestration (`orchestrator/graph.py`)

`BusinessIntelligenceOrchestrator` compiles a `StateGraph` over `BIWorkflowState` (`orchestrator/state.py`):

1. **`orchestrator` node:** Uses structured routing (`RoutingPlan`) to classify the question into `data_analysis`, `sql_query`, `visualization`, `business_insights`, or `comprehensive_analysis` and populate `selected_agents` and `pending_agents`.
2. **Conditional Routing (`_route_next_node`):** Routes sequentially through only the selected specialist nodes in canonical collaboration order (`sql_agent` → `data_analyst_agent` → `visualization_agent` → `business_insights_agent`), stopping at `aggregator` once `pending_agents` is empty or `step_count >= max_steps`.
3. **Specialist Agent Nodes:**
   - `sql_agent` (`agents/sql_agent.py`)
   - `data_analyst_agent` (`agents/data_analyst_agent.py`)
   - `visualization_agent` (`agents/visualization_agent.py`)
   - `business_insights_agent` (`agents/business_insights_agent.py`)
4. **`aggregator` node:** Deduplicates findings, attaches generated HTML chart paths and recommendations, and separates **Verified Numerical Findings** from **AI-Generated Interpretation**.

## Agent Collaboration & Shared State

`BIWorkflowState` passes verified upstream outputs downstream:
- `sql_results` flows into `data_analyst_agent`, `visualization_agent`, and `business_insights_agent`.
- `analytical_findings` flows into `visualization_agent` and `business_insights_agent`.
- `charts` metadata flows into `business_insights_agent`.
- Execution errors are recorded in `errors` without crashing independent downstream or aggregation steps, supported by bounded `max_agent_retries` and optional `MemorySaver` checkpointing.
