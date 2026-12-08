"""Data access repository helpers returning clean DataFrames and health stats."""

from typing import Any

import pandas as pd
from sqlalchemy import Engine, func, select, text
from sqlalchemy.orm import Session

from database.models import (
    Customer,
    Delivery,
    DemandForecast,
    Inventory,
    OperatingExpense,
    Order,
    OrderItem,
    Payment,
    Product,
    ProductCost,
    ReturnRecord,
    RiskPrediction,
)


def get_table_counts(session: Session) -> dict[str, int]:
    """Return row counts for every CommercePilot table."""
    models = {
        "products": Product,
        "customers": Customer,
        "orders": Order,
        "order_items": OrderItem,
        "payments": Payment,
        "deliveries": Delivery,
        "product_costs": ProductCost,
        "operating_expenses": OperatingExpense,
        "returns": ReturnRecord,
        "inventory": Inventory,
        "demand_forecasts": DemandForecast,
        "risk_predictions": RiskPrediction,
    }
    counts: dict[str, int] = {}
    for name, model in models.items():
        counts[name] = int(session.scalar(select(func.count()).select_from(model)) or 0)
    return counts


def get_data_health(session: Session) -> dict[str, Any]:
    """Summarize ingested row counts and financial/ML data completeness."""
    counts = get_table_counts(session)
    date_bounds = session.execute(
        select(
            func.min(Order.order_purchase_timestamp),
            func.max(Order.order_purchase_timestamp),
        )
    ).first()

    min_date = date_bounds[0].isoformat() if date_bounds and date_bounds[0] else None
    max_date = date_bounds[1].isoformat() if date_bounds and date_bounds[1] else None

    total_products = counts["products"]
    cost_coverage_pct = (
        round((counts["product_costs"] / total_products) * 100.0, 2)
        if total_products > 0
        else 0.0
    )

    return {
        "table_counts": counts,
        "date_range": {"start": min_date, "end": max_date},
        "completeness": {
            "has_orders": counts["orders"] > 0,
            "has_product_costs": counts["product_costs"] > 0,
            "cost_coverage_pct": cost_coverage_pct,
            "has_operating_expenses": counts["operating_expenses"] > 0,
            "has_returns": counts["returns"] > 0,
            "has_deliveries": counts["deliveries"] > 0,
            "has_inventory": counts["inventory"] > 0,
        },
    }


def read_sql_df(engine: Engine, query: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Execute a parameterized SQL query and return a DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params or {})
