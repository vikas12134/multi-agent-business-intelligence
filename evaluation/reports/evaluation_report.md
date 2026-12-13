# Multi-Agent BI System — Evaluation Report

**Generated At (UTC):** 2026-12-13T20:52:55.469826+00:00
**Evaluation Mode:** `deterministic_offline`

## Summary Metrics
- **Total Test Cases:** 19 (18 business questions + 1 SQL safety suite)
- **Passed Tests:** 19
- **Failed Tests:** 0
- **SQL Accuracy:** 100.00%
- **SQL Safety Rejection Rate:** 9/9 unsafe probes blocked
- **Agent Execution Success Rate:** 100.00%
- **Chart Generation Success Rate:** 100.00%

## Benchmark Case Results

| ID | Category | Expected Intent | Actual Intent | Selected Agents | Passed |
|---|---|---|---|---|---|
| BI-01 | Total Revenue & Sales Performance | data_analysis | data_analysis | data_analyst_agent | PASS |
| BI-02 | Total Revenue & Sales Performance | data_analysis | data_analysis | data_analyst_agent | PASS |
| BI-03 | Total Revenue & Sales Performance | sql_query | sql_query | sql_agent | PASS |
| BI-04 | Monthly & Quarterly Trends | data_analysis | data_analysis | data_analyst_agent | PASS |
| BI-05 | Monthly & Quarterly Trends | sql_query | sql_query | sql_agent | PASS |
| BI-06 | Monthly & Quarterly Trends | visualization | visualization | sql_agent, visualization_agent | PASS |
| BI-07 | Top-Performing Products | sql_query | sql_query | sql_agent | PASS |
| BI-08 | Top-Performing Products | visualization | visualization | sql_agent, visualization_agent | PASS |
| BI-09 | Top-Performing Products | business_insights | business_insights | data_analyst_agent, business_insights_agent | PASS |
| BI-10 | Customer Segmentation & Behavior | sql_query | sql_query | sql_agent | PASS |
| BI-11 | Customer Segmentation & Behavior | business_insights | business_insights | data_analyst_agent, business_insights_agent | PASS |
| BI-12 | Customer Segmentation & Behavior | visualization | visualization | sql_agent, visualization_agent | PASS |
| BI-13 | Regional Performance | sql_query | sql_query | sql_agent | PASS |
| BI-14 | Regional Performance | visualization | visualization | sql_agent, visualization_agent | PASS |
| BI-15 | Regional Performance | visualization | visualization | sql_agent, visualization_agent | PASS |
| BI-16 | Revenue Comparisons & Recommendations | business_insights | business_insights | data_analyst_agent, business_insights_agent | PASS |
| BI-17 | Revenue Comparisons & Recommendations | comprehensive_analysis | comprehensive_analysis | sql_agent, data_analyst_agent, visualization_agent, business_insights_agent | PASS |
| BI-18 | Revenue Comparisons & Recommendations | comprehensive_analysis | comprehensive_analysis | sql_agent, data_analyst_agent, visualization_agent, business_insights_agent | PASS |

## Identified Issues
- None identified during this evaluation run.

## Recommended Improvements
- Run periodic `--live` evaluation with an active OpenAI API key to benchmark real LLM routing and SQL generation accuracy beyond deterministic tool checks.
- Cache read-only database schema summaries per workflow session to reduce redundant schema inspections across multi-agent steps.
- Persist generated Plotly figure JSON alongside HTML exports so Streamlit can reload figures without re-querying SQLite on history rerenders.
