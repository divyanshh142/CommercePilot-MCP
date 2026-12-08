"""Smart Pricing Engine: Elasticity-based price simulation & margin optimization."""

from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy import Engine

from config.settings import get_settings
from core.profit_engine import compute_product_profitability


CATEGORY_ELASTICITY_PRIORS: dict[str, float] = {
    "electronics": -1.35,
    "office": -1.20,
    "home & kitchen": -1.30,
    "beauty & care": -1.15,
    "fitness": -1.35,
    "fashion": -1.65,
}


def simulate_product_price(
    engine: Engine,
    product_id: str,
    price_change_pct: float,
    price_elasticity: float | None = None,
) -> dict[str, Any]:
    """Simulate revenue, volume, contribution profit, and net profit for a price change."""
    profit_res = compute_product_profitability(engine, product_id=product_id, limit=1)
    if not profit_res["products"]:
        return {
            "found": False,
            "product_id": product_id,
            "message": f"No sales/profitability data found for product_id='{product_id}'.",
        }

    p = profit_res["products"][0]
    units_sold = max(1, int(p["units_sold"]))
    cur_price = float(p["avg_selling_price"]) if p["avg_selling_price"] > 0 else float(p["list_price"])
    if cur_price <= 0:
        return {
            "found": False,
            "product_id": product_id,
            "message": f"Product '{product_id}' has zero price; cannot simulate price change.",
        }

    if price_elasticity is None:
        cat_key = str(p.get("category", "")).lower()
        elasticity = CATEGORY_ELASTICITY_PRIORS.get(
            cat_key, get_settings().default_price_elasticity
        )
    else:
        elasticity = float(price_elasticity)

    # Derive per-unit variable and fixed economics from observed history
    gross_rev = max(float(p["gross_revenue"]), 1.0)
    discount_rate = float(p["discounts"]) / max(float(p["gross_sales"]), 1.0)
    return_rate = float(p["return_rate_pct"]) / 100.0
    cogs_per_unit = float(p["cogs_total"]) / units_sold

    # Platform & payment fees scale with revenue; fulfillment, shipping subsidy, ad spend scale mostly with units/orders
    rev_fee_rate = (float(p["platform_fee"]) + float(p["payment_processing_fee"])) / gross_rev
    unit_var_cost = (
        float(p["fulfillment_fee"]) + float(p["shipping_subsidy"]) + float(p["ad_spend"])
    ) / units_sold
    overhead_total = float(p["allocated_overhead"])

    def _evaluate(delta_pct: float) -> dict[str, Any]:
        multiplier = max(0.2, 1.0 + delta_pct / 100.0)
        new_price = cur_price * multiplier
        # Constant-elasticity demand curve: Q_new = Q_0 * (P_new / P_0) ^ epsilon
        demand_mult = multiplier ** elasticity
        proj_units = max(0.0, units_sold * demand_mult)

        proj_gross_sales = proj_units * new_price
        proj_gross_rev = proj_gross_sales * (1.0 - discount_rate)
        proj_refunds = proj_gross_rev * return_rate
        proj_net_rev = max(0.0, proj_gross_rev - proj_refunds)

        proj_cogs = proj_units * cogs_per_unit
        proj_rev_fees = proj_gross_rev * rev_fee_rate
        proj_unit_opex = proj_units * unit_var_cost
        proj_var_exp = proj_rev_fees + proj_unit_opex

        proj_gross_profit = proj_net_rev - proj_cogs
        proj_contrib_profit = proj_gross_profit - proj_var_exp
        proj_net_profit = proj_contrib_profit - overhead_total

        return {
            "price_change_pct": round(delta_pct, 2),
            "projected_unit_price": round(new_price, 2),
            "projected_units": round(proj_units, 1),
            "projected_gross_revenue": round(proj_gross_rev, 2),
            "projected_net_revenue": round(proj_net_rev, 2),
            "projected_gross_profit": round(proj_gross_profit, 2),
            "projected_contribution_profit": round(proj_contrib_profit, 2),
            "projected_net_profit": round(proj_net_profit, 2),
            "projected_net_margin_pct": round(
                (proj_net_profit / proj_net_rev) * 100.0, 2
            )
            if proj_net_rev > 0
            else 0.0,
        }

    baseline = _evaluate(0.0)
    scenario = _evaluate(price_change_pct)

    # Grid search optimal price change in [-20%, +25%]
    grid = [_evaluate(pct) for pct in np.arange(-20.0, 27.5, 2.5)]
    best_scenario = max(grid, key=lambda s: s["projected_net_profit"])

    # Breakeven volume change for the requested price change
    cur_contrib_per_unit = float(p["contribution_profit"]) / units_sold
    new_unit_price = scenario["projected_unit_price"]
    new_contrib_per_unit = (
        scenario["projected_contribution_profit"] / max(scenario["projected_units"], 1e-6)
    )
    if new_contrib_per_unit > 0 and cur_contrib_per_unit > 0:
        breakeven_vol_change_pct = round(
            ((cur_contrib_per_unit / new_contrib_per_unit) - 1.0) * 100.0, 2
        )
    else:
        breakeven_vol_change_pct = None

    return {
        "found": True,
        "product_id": product_id,
        "product_name": p["product_name"],
        "category": p["category"],
        "assumed_elasticity": round(elasticity, 2),
        "current": {
            "unit_price": round(cur_price, 2),
            "units_sold": units_sold,
            "net_revenue": p["net_revenue"],
            "contribution_profit": p["contribution_profit"],
            "net_profit": p["net_profit"],
            "net_margin_pct": p["net_margin_pct"],
        },
        "simulated": {
            **scenario,
            "net_profit_delta": round(scenario["projected_net_profit"] - p["net_profit"], 2),
            "net_revenue_delta": round(scenario["projected_net_revenue"] - p["net_revenue"], 2),
            "breakeven_max_volume_change_pct": breakeven_vol_change_pct,
        },
        "optimal_price_recommendation": {
            **best_scenario,
            "net_profit_uplift": round(
                best_scenario["projected_net_profit"] - p["net_profit"], 2
            ),
        },
        "baseline_check": baseline,
    }
