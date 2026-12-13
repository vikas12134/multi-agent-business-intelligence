"""Analytical business insights tools built on validated SQLite queries."""

from datetime import date
import math
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field
from sqlalchemy.engine import Engine

from tools.sql_tools import execute_sql_query_data


class RevenueInsightsInput(BaseModel):
    """Input schema for revenue performance analysis."""

    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of top and bottom categories/regions to highlight.",
    )


class CustomerInsightsInput(BaseModel):
    """Input schema for customer performance analysis."""

    top_n: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of top high-value customers to return.",
    )


class ProductInsightsInput(BaseModel):
    """Input schema for product performance analysis."""

    top_n: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Number of best-selling and low-performing products to return.",
    )


class TrendAnomalyInput(BaseModel):
    """Input schema for trend and anomaly analysis."""

    z_threshold: float = Field(
        default=1.5,
        ge=0.5,
        le=4.0,
        description="Z-score threshold for flagging unusual monthly revenue fluctuations.",
    )
    mom_pct_threshold: float = Field(
        default=25.0,
        ge=5.0,
        le=200.0,
        description="Month-over-month percentage change threshold for flagging sharp swings.",
    )


class BusinessKPIInput(BaseModel):
    """Input schema for overall business KPI summary."""


def _compute_growth_pct(previous: float, current: float) -> float | None:
    """Calculate percentage growth safely, returning None if baseline is zero."""
    if previous == 0:
        return None
    return round(((current - previous) / previous) * 100.0, 2)


def analyze_revenue_performance_data(
    engine: Engine,
    top_n: int = 5,
) -> dict[str, Any]:
    """Compare revenue across periods, regions, and product categories."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (1 <= top_n <= 20):
        raise ValueError(f"top_n must be an integer between 1 and 20 (got {top_n}).")

    monthly_res = execute_sql_query_data(
        engine,
        """
        SELECT year_month,
               ROUND(SUM(total_revenue), 2) AS revenue,
               COUNT(transaction_id) AS transactions,
               SUM(quantity) AS units_sold
        FROM sales
        GROUP BY year_month
        ORDER BY year_month ASC
        """,
        max_rows=200,
    )
    monthly_rows = monthly_res["rows"]

    if not monthly_rows:
        return {
            "has_data": False,
            "data_limitations": ["No sales records found in the database."],
        }

    regional_rows = execute_sql_query_data(
        engine,
        """
        SELECT region,
               ROUND(SUM(total_revenue), 2) AS revenue,
               COUNT(transaction_id) AS transactions,
               SUM(quantity) AS units_sold
        FROM sales
        GROUP BY region
        ORDER BY revenue DESC
        """,
        max_rows=50,
    )["rows"]

    category_rows = execute_sql_query_data(
        engine,
        """
        SELECT p.category,
               ROUND(SUM(s.total_revenue), 2) AS revenue,
               COUNT(s.transaction_id) AS transactions,
               SUM(s.quantity) AS units_sold
        FROM sales s
        JOIN products p ON s.product_id = p.product_id
        GROUP BY p.category
        ORDER BY revenue DESC
        """,
        max_rows=50,
    )["rows"]

    total_revenue = round(sum(float(r["revenue"]) for r in monthly_rows), 2)

    for row in regional_rows:
        row["revenue_share_pct"] = (
            round((float(row["revenue"]) / total_revenue) * 100.0, 2)
            if total_revenue > 0
            else 0.0
        )
    for row in category_rows:
        row["revenue_share_pct"] = (
            round((float(row["revenue"]) / total_revenue) * 100.0, 2)
            if total_revenue > 0
            else 0.0
        )

    limitations: list[str] = []
    period_comparison: dict[str, Any]
    if len(monthly_rows) >= 2:
        midpoint = len(monthly_rows) // 2
        first_half = monthly_rows[:midpoint]
        second_half = monthly_rows[midpoint:]
        h1_rev = round(sum(float(r["revenue"]) for r in first_half), 2)
        h2_rev = round(sum(float(r["revenue"]) for r in second_half), 2)
        first_month = monthly_rows[0]
        last_month = monthly_rows[-1]
        period_comparison = {
            "months_available": len(monthly_rows),
            "first_period_range": f"{first_half[0]['year_month']} to {first_half[-1]['year_month']}",
            "second_period_range": f"{second_half[0]['year_month']} to {second_half[-1]['year_month']}",
            "first_period_revenue": h1_rev,
            "second_period_revenue": h2_rev,
            "half_over_half_growth_pct": _compute_growth_pct(h1_rev, h2_rev),
            "start_month": first_month["year_month"],
            "start_month_revenue": float(first_month["revenue"]),
            "end_month": last_month["year_month"],
            "end_month_revenue": float(last_month["revenue"]),
            "start_to_end_growth_pct": _compute_growth_pct(
                float(first_month["revenue"]), float(last_month["revenue"])
            ),
        }
    else:
        limitations.append(
            "Only one month of sales data is available; multi-period revenue growth cannot be calculated."
        )
        period_comparison = {
            "months_available": len(monthly_rows),
            "half_over_half_growth_pct": None,
            "start_to_end_growth_pct": None,
        }

    return {
        "has_data": True,
        "currency": "USD",
        "total_revenue": total_revenue,
        "period_comparison": period_comparison,
        "monthly_revenue": monthly_rows,
        "regional_performance": regional_rows[:top_n],
        "high_performing_region": regional_rows[0] if regional_rows else None,
        "underperforming_region": regional_rows[-1] if regional_rows else None,
        "category_performance": category_rows[:top_n],
        "top_category": category_rows[0] if category_rows else None,
        "bottom_category": category_rows[-1] if category_rows else None,
        "data_limitations": limitations,
    }


def analyze_customer_performance_data(
    engine: Engine,
    top_n: int = 10,
) -> dict[str, Any]:
    """Analyze high-value customers, spend, frequency, and declining activity."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (1 <= top_n <= 50):
        raise ValueError(f"top_n must be an integer between 1 and 50 (got {top_n}).")

    total_customers_row = execute_sql_query_data(
        engine,
        "SELECT COUNT(*) AS total_customers FROM customers",
        max_rows=1,
    )["rows"]
    total_registered_customers = int(total_customers_row[0]["total_customers"])

    customer_rows = execute_sql_query_data(
        engine,
        """
        SELECT c.customer_id,
               c.customer_name,
               c.city,
               COUNT(s.transaction_id) AS order_count,
               SUM(s.quantity) AS units_purchased,
               ROUND(SUM(s.total_revenue), 2) AS total_spend,
               ROUND(AVG(s.total_revenue), 2) AS avg_order_value,
               MIN(s.transaction_date) AS first_purchase_date,
               MAX(s.transaction_date) AS last_purchase_date
        FROM customers c
        JOIN sales s ON c.customer_id = s.customer_id
        GROUP BY c.customer_id, c.customer_name, c.city
        ORDER BY total_spend DESC
        """,
        max_rows=1000,
    )["rows"]

    if not customer_rows:
        return {
            "has_data": False,
            "total_registered_customers": total_registered_customers,
            "active_customers": 0,
            "data_limitations": ["No customer purchase records found in sales."],
        }

    spends = [float(r["total_spend"]) for r in customer_rows]
    orders = [int(r["order_count"]) for r in customer_rows]
    active_count = len(customer_rows)
    repeat_buyers = sum(1 for o in orders if o >= 2)
    avg_spend = round(sum(spends) / active_count, 2)
    sorted_spends = sorted(spends)
    mid = active_count // 2
    median_spend = (
        round(sorted_spends[mid], 2)
        if active_count % 2 == 1
        else round((sorted_spends[mid - 1] + sorted_spends[mid]) / 2.0, 2)
    )
    avg_frequency = round(sum(orders) / active_count, 2)

    date_bounds = execute_sql_query_data(
        engine,
        "SELECT MIN(transaction_date) AS min_dt, MAX(transaction_date) AS max_dt FROM sales",
        max_rows=1,
    )["rows"][0]

    min_dt = date.fromisoformat(str(date_bounds["min_dt"]))
    max_dt = date.fromisoformat(str(date_bounds["max_dt"]))
    span_days = (max_dt - min_dt).days

    limitations: list[str] = []
    declining_customers: list[dict[str, Any]] = []
    declining_analysis_available = False

    if span_days >= 60:
        midpoint_dt = min_dt + (max_dt - min_dt) / 2
        midpoint_str = midpoint_dt.isoformat()
        split_rows = execute_sql_query_data(
            engine,
            """
            SELECT c.customer_id,
                   c.customer_name,
                   c.city,
                   SUM(CASE WHEN s.transaction_date < :mid_dt THEN 1 ELSE 0 END) AS early_orders,
                   ROUND(SUM(CASE WHEN s.transaction_date < :mid_dt THEN s.total_revenue ELSE 0 END), 2) AS early_spend,
                   SUM(CASE WHEN s.transaction_date >= :mid_dt THEN 1 ELSE 0 END) AS recent_orders,
                   ROUND(SUM(CASE WHEN s.transaction_date >= :mid_dt THEN s.total_revenue ELSE 0 END), 2) AS recent_spend
            FROM customers c
            JOIN sales s ON c.customer_id = s.customer_id
            GROUP BY c.customer_id, c.customer_name, c.city
            HAVING early_orders >= 2
            ORDER BY early_spend DESC
            """,
            params={"mid_dt": midpoint_str},
            max_rows=1000,
        )["rows"]

        declining_analysis_available = True
        for row in split_rows:
            early_spend = float(row["early_spend"])
            recent_spend = float(row["recent_spend"])
            early_orders = int(row["early_orders"])
            recent_orders = int(row["recent_orders"])
            change_pct = _compute_growth_pct(early_spend, recent_spend)
            if recent_orders < early_orders and (change_pct is not None and change_pct <= -25.0):
                declining_customers.append(
                    {
                        "customer_id": row["customer_id"],
                        "customer_name": row["customer_name"],
                        "city": row["city"],
                        "early_orders": early_orders,
                        "early_spend": early_spend,
                        "recent_orders": recent_orders,
                        "recent_spend": recent_spend,
                        "spend_change_pct": change_pct,
                    }
                )
        declining_customers.sort(key=lambda item: item["spend_change_pct"])
    else:
        limitations.append(
            f"Sales history spans only {span_days} day(s); at least 60 days are needed to assess declining customer activity."
        )

    return {
        "has_data": True,
        "currency": "USD",
        "total_registered_customers": total_registered_customers,
        "active_customers": active_count,
        "inactive_registered_customers": max(0, total_registered_customers - active_count),
        "average_customer_spend": avg_spend,
        "median_customer_spend": median_spend,
        "average_purchase_frequency": avg_frequency,
        "repeat_customer_count": repeat_buyers,
        "repeat_customer_rate_pct": round((repeat_buyers / active_count) * 100.0, 2),
        "high_value_customers": customer_rows[:top_n],
        "declining_activity_available": declining_analysis_available,
        "declining_customers_count": len(declining_customers),
        "declining_customers": declining_customers[:top_n],
        "data_limitations": limitations,
    }


def analyze_product_performance_data(
    engine: Engine,
    top_n: int = 5,
) -> dict[str, Any]:
    """Identify best-selling, low-performing, and zero-sale catalog products."""
    if not isinstance(top_n, int) or isinstance(top_n, bool) or not (1 <= top_n <= 30):
        raise ValueError(f"top_n must be an integer between 1 and 30 (got {top_n}).")

    product_rows = execute_sql_query_data(
        engine,
        """
        SELECT p.product_id,
               p.product_name,
               p.category,
               p.unit_price,
               COUNT(s.transaction_id) AS transactions,
               COALESCE(SUM(s.quantity), 0) AS units_sold,
               ROUND(COALESCE(SUM(s.total_revenue), 0.0), 2) AS total_revenue
        FROM products p
        LEFT JOIN sales s ON p.product_id = s.product_id
        GROUP BY p.product_id, p.product_name, p.category, p.unit_price
        ORDER BY total_revenue DESC, units_sold DESC
        """,
        max_rows=500,
    )["rows"]

    if not product_rows:
        return {
            "has_data": False,
            "data_limitations": ["No products found in the catalog."],
        }

    total_units = sum(int(r["units_sold"]) for r in product_rows)
    if total_units == 0:
        return {
            "has_data": False,
            "total_catalog_products": len(product_rows),
            "data_limitations": ["Products exist in the catalog, but no sales transactions were found."],
        }

    by_revenue_desc = sorted(
        product_rows, key=lambda r: (float(r["total_revenue"]), int(r["units_sold"])), reverse=True
    )
    by_revenue_asc = sorted(
        product_rows, key=lambda r: (float(r["total_revenue"]), int(r["units_sold"]))
    )
    by_units_desc = sorted(
        product_rows, key=lambda r: (int(r["units_sold"]), float(r["total_revenue"])), reverse=True
    )
    zero_sale_products = [r for r in product_rows if int(r["units_sold"]) == 0]

    return {
        "has_data": True,
        "currency": "USD",
        "total_catalog_products": len(product_rows),
        "products_with_sales": len(product_rows) - len(zero_sale_products),
        "zero_sale_products": zero_sale_products,
        "best_selling_by_revenue": by_revenue_desc[:top_n],
        "best_selling_by_units": by_units_desc[:top_n],
        "low_performing_products": by_revenue_asc[:top_n],
        "data_limitations": [],
    }


def analyze_trends_and_anomalies_data(
    engine: Engine,
    z_threshold: float = 1.5,
    mom_pct_threshold: float = 25.0,
) -> dict[str, Any]:
    """Detect monthly revenue trends, unusual fluctuations, and potential anomalies."""
    if not (0.5 <= z_threshold <= 4.0):
        raise ValueError(f"z_threshold must be between 0.5 and 4.0 (got {z_threshold}).")
    if not (5.0 <= mom_pct_threshold <= 200.0):
        raise ValueError(
            f"mom_pct_threshold must be between 5.0 and 200.0 (got {mom_pct_threshold})."
        )

    monthly_rows = execute_sql_query_data(
        engine,
        """
        SELECT year_month,
               ROUND(SUM(total_revenue), 2) AS revenue,
               COUNT(transaction_id) AS transactions,
               SUM(quantity) AS units_sold
        FROM sales
        GROUP BY year_month
        ORDER BY year_month ASC
        """,
        max_rows=200,
    )["rows"]

    if not monthly_rows:
        return {
            "has_data": False,
            "anomalies": [],
            "data_limitations": ["No sales records found to analyze trends or anomalies."],
        }

    revenues = [float(r["revenue"]) for r in monthly_rows]
    mean_rev = sum(revenues) / len(revenues)
    if len(revenues) > 1:
        variance = sum((val - mean_rev) ** 2 for val in revenues) / (len(revenues) - 1)
        std_rev = math.sqrt(variance)
    else:
        std_rev = 0.0

    enriched_months: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    limitations: list[str] = []

    if len(monthly_rows) < 3:
        limitations.append(
            f"Only {len(monthly_rows)} month(s) of data exist; statistical anomaly detection requires at least 3 months."
        )

    prev_rev: float | None = None
    for row in monthly_rows:
        rev = float(row["revenue"])
        mom_change = round(rev - prev_rev, 2) if prev_rev is not None else None
        mom_pct = _compute_growth_pct(prev_rev, rev) if prev_rev is not None else None
        z_score = round((rev - mean_rev) / std_rev, 2) if std_rev > 0 else 0.0

        reasons: list[str] = []
        if len(monthly_rows) >= 3 and abs(z_score) >= z_threshold:
            reasons.append(f"z-score {z_score:+.2f} exceeds ±{z_threshold}")
        if mom_pct is not None and abs(mom_pct) >= mom_pct_threshold:
            reasons.append(f"MoM change {mom_pct:+.2f}% exceeds ±{mom_pct_threshold}%")

        if reasons:
            direction = "spike" if (z_score > 0 or (mom_pct is not None and mom_pct > 0)) else "drop"
            anomalies.append(
                {
                    "year_month": row["year_month"],
                    "revenue": rev,
                    "transactions": int(row["transactions"]),
                    "z_score": z_score,
                    "mom_pct_change": mom_pct,
                    "direction": direction,
                    "reason": "; ".join(reasons),
                }
            )

        enriched_months.append(
            {
                "year_month": row["year_month"],
                "revenue": rev,
                "transactions": int(row["transactions"]),
                "units_sold": int(row["units_sold"]),
                "mom_revenue_change": mom_change,
                "mom_pct_change": mom_pct,
                "z_score": z_score,
            }
        )
        prev_rev = rev

    peak_month = max(enriched_months, key=lambda r: r["revenue"])
    trough_month = min(enriched_months, key=lambda r: r["revenue"])

    return {
        "has_data": True,
        "currency": "USD",
        "months_analyzed": len(enriched_months),
        "mean_monthly_revenue": round(mean_rev, 2),
        "std_monthly_revenue": round(std_rev, 2),
        "peak_month": peak_month,
        "trough_month": trough_month,
        "anomalies_detected": len(anomalies),
        "anomalies": anomalies,
        "monthly_series": enriched_months,
        "data_limitations": limitations,
    }


def analyze_business_kpis_data(engine: Engine) -> dict[str, Any]:
    """Calculate core business KPIs, growth, regional share, and category share."""
    kpi_rows = execute_sql_query_data(
        engine,
        """
        SELECT COUNT(transaction_id) AS total_transactions,
               COALESCE(SUM(quantity), 0) AS total_units_sold,
               ROUND(COALESCE(SUM(total_revenue), 0.0), 2) AS total_revenue,
               ROUND(COALESCE(AVG(total_revenue), 0.0), 2) AS average_transaction_value,
               MIN(transaction_date) AS period_start,
               MAX(transaction_date) AS period_end
        FROM sales
        """,
        max_rows=1,
    )["rows"]

    summary = kpi_rows[0]
    total_transactions = int(summary["total_transactions"])
    if total_transactions == 0:
        return {
            "has_data": False,
            "total_revenue": 0.0,
            "total_transactions": 0,
            "total_units_sold": 0,
            "average_transaction_value": 0.0,
            "data_limitations": ["No sales transactions exist in the database."],
        }

    revenue_perf = analyze_revenue_performance_data(engine, top_n=10)
    return {
        "has_data": True,
        "currency": "USD",
        "period_start": summary["period_start"],
        "period_end": summary["period_end"],
        "total_revenue": float(summary["total_revenue"]),
        "total_transactions": total_transactions,
        "total_units_sold": int(summary["total_units_sold"]),
        "average_transaction_value": float(summary["average_transaction_value"]),
        "revenue_growth_half_over_half_pct": revenue_perf["period_comparison"][
            "half_over_half_growth_pct"
        ],
        "revenue_growth_start_to_end_pct": revenue_perf["period_comparison"][
            "start_to_end_growth_pct"
        ],
        "regional_contribution": revenue_perf["regional_performance"],
        "category_contribution": revenue_perf["category_performance"],
        "data_limitations": revenue_perf["data_limitations"],
    }


def _format_insights_tool_error(exc: Exception) -> str:
    """Format insights tool errors cleanly for LLM tool messages."""
    return f"Insights tool error: {exc}"


def create_insights_tools(engine: Engine) -> list[BaseTool]:
    """Create LangChain analytical insights tools bound to ``engine``."""

    def _revenue_performance(top_n: int = 5) -> dict[str, Any]:
        return analyze_revenue_performance_data(engine=engine, top_n=top_n)

    def _customer_performance(top_n: int = 10) -> dict[str, Any]:
        return analyze_customer_performance_data(engine=engine, top_n=top_n)

    def _product_performance(top_n: int = 5) -> dict[str, Any]:
        return analyze_product_performance_data(engine=engine, top_n=top_n)

    def _trend_anomaly(
        z_threshold: float = 1.5, mom_pct_threshold: float = 25.0
    ) -> dict[str, Any]:
        return analyze_trends_and_anomalies_data(
            engine=engine,
            z_threshold=z_threshold,
            mom_pct_threshold=mom_pct_threshold,
        )

    def _business_kpis() -> dict[str, Any]:
        return analyze_business_kpis_data(engine=engine)

    return [
        StructuredTool.from_function(
            func=_business_kpis,
            name="business_kpi_analysis",
            description=(
                "Calculate overall business KPIs including total revenue, total transactions, "
                "total units sold, average transaction value, growth rates, and regional/category shares."
            ),
            args_schema=BusinessKPIInput,
            handle_tool_error=_format_insights_tool_error,
        ),
        StructuredTool.from_function(
            func=_revenue_performance,
            name="revenue_performance_analysis",
            description=(
                "Compare revenue across periods, compute growth rates, and identify "
                "high-performing and underperforming regions and categories."
            ),
            args_schema=RevenueInsightsInput,
            handle_tool_error=_format_insights_tool_error,
        ),
        StructuredTool.from_function(
            func=_customer_performance,
            name="customer_performance_analysis",
            description=(
                "Identify high-value customers, average spend, repeat purchase frequency, "
                "and customers with declining purchase activity."
            ),
            args_schema=CustomerInsightsInput,
            handle_tool_error=_format_insights_tool_error,
        ),
        StructuredTool.from_function(
            func=_product_performance,
            name="product_performance_analysis",
            description=(
                "Identify best-selling, low-performing, and zero-sale products with revenue "
                "and unit volume comparisons."
            ),
            args_schema=ProductInsightsInput,
            handle_tool_error=_format_insights_tool_error,
        ),
        StructuredTool.from_function(
            func=_trend_anomaly,
            name="trend_anomaly_analysis",
            description=(
                "Detect unusual monthly revenue fluctuations, peak/trough months, and "
                "month-over-month anomalies requiring further investigation."
            ),
            args_schema=TrendAnomalyInput,
            handle_tool_error=_format_insights_tool_error,
        ),
    ]
