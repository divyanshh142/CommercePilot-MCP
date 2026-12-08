"""Cross-module analytics orchestrator for CommercePilot."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from core.delivery_engine import analyze_delivery_performance
from core.forecasting_engine import forecast_demand
from core.profit_engine import (
    get_loss_making_products,
    get_profit_summary,
    get_top_products,
)
from core.return_risk_engine import analyze_return_risk
from database.repositories import get_data_health


def get_business_overview(engine: Engine, days: int | None = None) -> dict[str, Any]:
    """Assemble an executive overview across profit, returns, delivery, and inventory."""
    with Session(engine) as session:
        health = get_data_health(session)

    profit = get_profit_summary(engine, days=days)
    top_winners = get_top_products(engine, metric="net_profit", limit=5, days=days)
    loss_makers = get_loss_making_products(engine, days=days, limit=5)
    delivery = analyze_delivery_performance(engine, limit=5)
    returns = analyze_return_risk(engine, limit=5)
    reorder_alerts = forecast_demand(
        engine, horizon_days=30, only_reorder_alerts=True, limit=5
    )

    delivery_overall = delivery.get("overall", {})
    worst_carrier = (
        delivery["by_carrier"][0] if delivery.get("by_carrier") else None
    )

    return {
        "window_days": days,
        "data_health": health,
        "financial_summary": profit,
        "delivery_summary": {
            "total_deliveries": delivery_overall.get("total_deliveries", 0),
            "on_time_rate_pct": delivery_overall.get("on_time_rate_pct", 0.0),
            "late_rate_pct": delivery_overall.get("late_rate_pct", 0.0),
            "avg_delay_days_when_late": delivery_overall.get("avg_delay_days_when_late", 0.0),
            "worst_carrier": worst_carrier,
        },
        "return_summary": {
            "has_return_history": returns.get("has_return_history", False),
            "high_risk_products_count": returns.get("high_risk_count", 0),
            "top_return_risks": returns.get("products", [])[:3],
        },
        "inventory_alerts": {
            "urgent_reorder_count": reorder_alerts.get("reorder_urgent_count", 0),
            "top_urgent_skus": reorder_alerts.get("forecasts", [])[:5],
        },
        "top_profitable_products": top_winners.get("products", []),
        "top_loss_making_products": loss_makers.get("products", []),
    }
