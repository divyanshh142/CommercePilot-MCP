"""Insight & Recommendation Engine synthesizing cross-domain action items."""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine

from core.delivery_engine import analyze_delivery_performance
from core.forecasting_engine import forecast_demand
from core.pricing_engine import simulate_product_price
from core.profit_engine import compute_product_profitability, get_loss_making_products
from core.return_risk_engine import analyze_return_risk


def get_business_recommendations(
    engine: Engine,
    days: int | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Identify the biggest business problems & profit opportunities, ranked by financial impact."""
    recommendations: list[dict[str, Any]] = []

    # 1. Loss-making products ("revenue traps")
    losses = get_loss_making_products(engine, days=days, limit=5)
    for prod in losses.get("products", []):
        loss_amt = abs(float(prod["net_profit"]))
        top_driver = (
            prod["primary_loss_drivers"][0]["driver"]
            if prod.get("primary_loss_drivers")
            else "margin_compression"
        )
        recommendations.append(
            {
                "category": "profit_leak",
                "severity": "critical" if loss_amt >= 300 else "high",
                "estimated_financial_impact": round(loss_amt, 2),
                "entity_id": prod["product_id"],
                "title": f"Stop net losses on {prod['product_name']} (${loss_amt:,.2f} loss)",
                "problem": (
                    f"{prod['product_name']} generated ${prod['gross_revenue']:,.2f} in gross revenue "
                    f"({prod['units_sold']} units) but lost ${loss_amt:,.2f} net profit "
                    f"(net margin {prod['net_margin_pct']}%). Primary driver: {top_driver}."
                ),
                "recommended_action": (
                    "Audit ad spend ROAS, test a 5-10% price increase via simulate_product_price, "
                    "and address return/shipping leakage before scaling volume further."
                ),
            }
        )

    # 2. High return-risk products
    ret_analysis = analyze_return_risk(engine, min_return_rate_pct=12.0, limit=5)
    if ret_analysis.get("has_return_history"):
        for rprod in ret_analysis.get("products", []):
            refund_loss = float(rprod["refund_and_restock_loss"])
            recommendations.append(
                {
                    "category": "return_risk",
                    "severity": "high" if rprod["risk_tier"] == "high" else "medium",
                    "estimated_financial_impact": round(refund_loss, 2),
                    "entity_id": rprod["product_id"],
                    "title": (
                        f"Reduce {rprod['return_rate_pct']}% return rate on {rprod['product_name']}"
                    ),
                    "problem": (
                        f"{rprod['units_returned']}/{rprod['units_sold']} units returned "
                        f"(reason: {rprod['top_return_reason']}), costing ${refund_loss:,.2f} in refunds & restocking."
                    ),
                    "recommended_action": (
                        "Improve product sizing/spec accuracy on PDP, tighten supplier QC for defective batches, "
                        "and route away from slow carriers if late deliveries trigger cancellations."
                    ),
                }
            )

    # 3. Courier / delivery bottlenecks
    delivery = analyze_delivery_performance(engine, limit=5)
    for carrier in delivery.get("by_carrier", []):
        if carrier["late_rate_pct"] >= 20.0 and carrier["deliveries"] >= 20:
            late_orders = int(carrier["late_deliveries"])
            est_impact = round(late_orders * 12.0, 2)  # Estimated churn + support + return drag per late order
            recommendations.append(
                {
                    "category": "delivery_bottleneck",
                    "severity": "high" if carrier["late_rate_pct"] >= 30.0 else "medium",
                    "estimated_financial_impact": est_impact,
                    "entity_id": carrier["carrier_name"],
                    "title": (
                        f"Fix {carrier['late_rate_pct']}% late deliveries with {carrier['carrier_name']}"
                    ),
                    "problem": (
                        f"{carrier['carrier_name']} delayed {late_orders} of {carrier['deliveries']} orders "
                        f"(avg review {carrier['avg_review_score']}/5.0, return rate {carrier['return_rate_pct']}%)."
                    ),
                    "recommended_action": (
                        "Shift volume on underperforming destination states to SwiftShip or PrimeAir "
                        "and renegotiate SLA penalties with carrier."
                    ),
                }
            )

    # 4. Inventory stockout risks for profitable SKUs
    forecasts = forecast_demand(engine, horizon_days=30, only_reorder_alerts=True, limit=10)
    profit_all = compute_product_profitability(engine, days=days, limit=500)
    profit_map = {p["product_id"]: p for p in profit_all.get("products", [])}

    for f in forecasts.get("forecasts", []):
        pid = f["product_id"]
        p_econ = profit_map.get(pid, {})
        unit_profit = max(0.0, float(p_econ.get("net_profit_per_unit", 5.0)))
        if f["stockout_risk"] in ("critical", "high") and f["recommended_reorder_units"] > 0:
            at_risk_units = max(0.0, f["predicted_units"] - f["available_stock"])
            at_risk_profit = round(at_risk_units * unit_profit, 2)
            recommendations.append(
                {
                    "category": "inventory_reorder",
                    "severity": "critical" if f["stockout_risk"] == "critical" else "high",
                    "estimated_financial_impact": max(at_risk_profit, 100.0),
                    "entity_id": pid,
                    "title": (
                        f"Reorder {f['recommended_reorder_units']} units of {f['product_name']} "
                        f"({f['days_of_supply']}d stock left)"
                    ),
                    "problem": (
                        f"Only {f['available_stock']} units available vs {f['predicted_units']} units "
                        f"forecasted over next 30 days (supplier lead time: {f['lead_time_days']}d)."
                    ),
                    "recommended_action": (
                        f"Issue PO for {f['recommended_reorder_units']} units immediately to prevent stockout."
                    ),
                }
            )

    # 5. Pricing optimization opportunities on top products
    top_prods = profit_all.get("products", [])[:10]
    for p in top_prods:
        sim = simulate_product_price(engine, product_id=p["product_id"], price_change_pct=5.0)
        if not sim.get("found"):
            continue
        opt = sim["optimal_price_recommendation"]
        if opt["net_profit_uplift"] >= 50.0 and opt["price_change_pct"] != 0.0:
            recommendations.append(
                {
                    "category": "pricing_opportunity",
                    "severity": "medium",
                    "estimated_financial_impact": round(opt["net_profit_uplift"], 2),
                    "entity_id": p["product_id"],
                    "title": (
                        f"Price optimization on {p['product_name']} ({opt['price_change_pct']:+.1f}%)"
                    ),
                    "problem": (
                        f"Current price ${sim['current']['unit_price']:.2f} leaves an estimated "
                        f"${opt['net_profit_uplift']:,.2f} net profit on the table under elasticity "
                        f"{sim['assumed_elasticity']}."
                    ),
                    "recommended_action": (
                        f"A/B test moving price from ${sim['current']['unit_price']:.2f} to "
                        f"${opt['projected_unit_price']:.2f} ({opt['price_change_pct']:+.1f}%)."
                    ),
                }
            )

    # Deduplicate by (category, entity_id) and rank by severity + estimated financial impact
    sev_weight = {"critical": 3, "high": 2, "medium": 1, "low": 0}
    recommendations.sort(
        key=lambda r: (-sev_weight.get(r["severity"], 0), -r["estimated_financial_impact"])
    )

    top_recs = recommendations[:top_n]
    return {
        "window_days": days,
        "total_opportunities_found": len(recommendations),
        "returned_count": len(top_recs),
        "recommendations": top_recs,
    }
