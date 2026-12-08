"""Profit Intelligence Engine: Revenue, Gross Profit, Contribution Profit, and Net Profit."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from database.repositories import read_sql_df


def _load_profit_frames(engine: Engine, days: int | None = None) -> dict[str, pd.DataFrame]:
    """Load orders, items, products, costs, operating expenses, and returns."""
    orders = read_sql_df(
        engine,
        """
        SELECT order_id, order_status, order_purchase_timestamp
        FROM orders
        WHERE LOWER(order_status) NOT IN ('canceled', 'cancelled', 'unavailable')
        """,
    )
    if orders.empty:
        return {"empty": pd.DataFrame()}

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    orders = orders.dropna(subset=["order_purchase_timestamp"])
    if days is not None and days > 0 and not orders.empty:
        max_ts = orders["order_purchase_timestamp"].max()
        cutoff = max_ts - timedelta(days=days)
        orders = orders[orders["order_purchase_timestamp"] >= cutoff]

    valid_order_ids = set(orders["order_id"].astype(str))
    if not valid_order_ids:
        return {"empty": pd.DataFrame()}

    items = read_sql_df(
        engine,
        "SELECT order_id, product_id, quantity, unit_price, freight_value, discount_amount FROM order_items",
    )
    items = items[items["order_id"].astype(str).isin(valid_order_ids)]

    products = read_sql_df(
        engine,
        "SELECT product_id, sku, product_name, category, brand, list_price FROM products",
    )
    costs = read_sql_df(
        engine,
        "SELECT product_id, cogs_unit, packaging_cost_unit, inbound_freight_unit FROM product_costs",
    )
    opex = read_sql_df(
        engine,
        """
        SELECT order_id, product_id, platform_fee, payment_processing_fee,
               ad_spend, fulfillment_fee, shipping_subsidy, allocated_overhead
        FROM operating_expenses
        """,
    )
    if not opex.empty:
        opex = opex[
            opex["order_id"].isna() | opex["order_id"].astype(str).isin(valid_order_ids)
        ]

    returns = read_sql_df(
        engine,
        """
        SELECT order_id, product_id, quantity_returned, refund_amount,
               restocking_cost, is_resellable
        FROM returns
        """,
    )
    if not returns.empty:
        returns = returns[returns["order_id"].astype(str).isin(valid_order_ids)]

    return {
        "orders": orders,
        "items": items,
        "products": products,
        "costs": costs,
        "opex": opex,
        "returns": returns,
    }


def compute_product_profitability(
    engine: Engine,
    product_id: str | None = None,
    category: str | None = None,
    days: int | None = None,
    sort_by: str = "net_profit",
    ascending: bool = False,
    limit: int = 50,
) -> dict[str, Any]:
    """Calculate product-wise revenue, COGS, gross profit, contribution profit, and net profit."""
    frames = _load_profit_frames(engine, days=days)
    if "empty" in frames or frames["items"].empty:
        return {
            "products": [],
            "data_completeness": {
                "has_orders": False,
                "has_cogs": False,
                "has_operating_expenses": False,
                "has_returns": False,
                "note": "No order items found for the selected window.",
            },
        }

    items = frames["items"].copy()
    products = frames["products"].copy()
    costs = frames["costs"].copy()
    opex = frames["opex"].copy()
    returns = frames["returns"].copy()

    has_cogs = not costs.empty
    has_opex = not opex.empty
    has_returns = not returns.empty

    items["gross_sales"] = items["unit_price"] * items["quantity"]
    items["gross_revenue"] = (items["gross_sales"] - items["discount_amount"]).clip(lower=0.0)

    item_agg = (
        items.groupby("product_id", as_index=False)
        .agg(
            orders_count=("order_id", "nunique"),
            units_sold=("quantity", "sum"),
            gross_sales=("gross_sales", "sum"),
            discounts=("discount_amount", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            freight_collected=("freight_value", "sum"),
            avg_selling_price=("unit_price", "mean"),
        )
    )

    df = products.merge(item_agg, on="product_id", how="inner")
    if product_id:
        df = df[df["product_id"] == product_id]
    if category:
        df = df[df["category"].str.lower() == category.lower()]

    if df.empty:
        return {
            "products": [],
            "data_completeness": {
                "has_orders": True,
                "has_cogs": has_cogs,
                "has_operating_expenses": has_opex,
                "has_returns": has_returns,
            },
        }

    # Join product costs
    if has_cogs:
        df = df.merge(costs, on="product_id", how="left")
        df["has_product_cost"] = df["cogs_unit"].notna()
        for c in ("cogs_unit", "packaging_cost_unit", "inbound_freight_unit"):
            df[c] = df[c].fillna(0.0)
    else:
        df["has_product_cost"] = False
        df["cogs_unit"] = 0.0
        df["packaging_cost_unit"] = 0.0
        df["inbound_freight_unit"] = 0.0

    # Join returns
    if has_returns:
        returns["resellable_units"] = np.where(
            returns["is_resellable"].astype(bool), returns["quantity_returned"], 0
        )
        ret_agg = returns.groupby("product_id", as_index=False).agg(
            units_returned=("quantity_returned", "sum"),
            resellable_units=("resellable_units", "sum"),
            refund_amount=("refund_amount", "sum"),
            restocking_cost=("restocking_cost", "sum"),
        )
        df = df.merge(ret_agg, on="product_id", how="left")
    else:
        df["units_returned"] = 0
        df["resellable_units"] = 0
        df["refund_amount"] = 0.0
        df["restocking_cost"] = 0.0

    for c in ("units_returned", "resellable_units", "refund_amount", "restocking_cost"):
        df[c] = df[c].fillna(0.0)

    # Join operating expenses (allocated by product_id, or order_id fallback)
    opex_cols = [
        "platform_fee",
        "payment_processing_fee",
        "ad_spend",
        "fulfillment_fee",
        "shipping_subsidy",
        "allocated_overhead",
    ]
    if has_opex and "product_id" in opex.columns and opex["product_id"].notna().any():
        opex_agg = opex.groupby("product_id", as_index=False)[opex_cols].sum()
        df = df.merge(opex_agg, on="product_id", how="left")
    else:
        for c in opex_cols:
            df[c] = 0.0

    for c in opex_cols:
        df[c] = df[c].fillna(0.0)

    # Financial Waterfall
    df["net_revenue"] = (df["gross_revenue"] - df["refund_amount"]).clip(lower=0.0)
    df["unit_landed_cost"] = (
        df["cogs_unit"] + df["packaging_cost_unit"] + df["inbound_freight_unit"]
    )
    # Resellable returns recover base COGS, minus restocking costs
    df["cogs_total"] = (
        df["unit_landed_cost"] * df["units_sold"]
        - df["cogs_unit"] * df["resellable_units"]
        + df["restocking_cost"]
    ).clip(lower=0.0)

    df["gross_profit"] = df["net_revenue"] - df["cogs_total"]
    df["variable_expenses"] = (
        df["platform_fee"]
        + df["payment_processing_fee"]
        + df["ad_spend"]
        + df["fulfillment_fee"]
        + df["shipping_subsidy"]
    )
    df["contribution_profit"] = df["gross_profit"] - df["variable_expenses"]
    df["net_profit"] = df["contribution_profit"] - df["allocated_overhead"]

    rev_denom = df["net_revenue"].replace(0.0, np.nan)
    df["gross_margin_pct"] = ((df["gross_profit"] / rev_denom) * 100.0).fillna(0.0)
    df["contribution_margin_pct"] = (
        (df["contribution_profit"] / rev_denom) * 100.0
    ).fillna(0.0)
    df["net_margin_pct"] = ((df["net_profit"] / rev_denom) * 100.0).fillna(0.0)
    df["return_rate_pct"] = (
        (df["units_returned"] / df["units_sold"].replace(0, np.nan)) * 100.0
    ).fillna(0.0)
    df["net_profit_per_unit"] = (
        df["net_profit"] / df["units_sold"].replace(0, np.nan)
    ).fillna(0.0)

    valid_sort = sort_by if sort_by in df.columns else "net_profit"
    df = df.sort_values(by=valid_sort, ascending=ascending).head(limit)

    numeric_round_cols = [
        "list_price",
        "avg_selling_price",
        "gross_sales",
        "discounts",
        "gross_revenue",
        "refund_amount",
        "net_revenue",
        "cogs_total",
        "gross_profit",
        "platform_fee",
        "payment_processing_fee",
        "ad_spend",
        "fulfillment_fee",
        "shipping_subsidy",
        "variable_expenses",
        "contribution_profit",
        "allocated_overhead",
        "net_profit",
        "gross_margin_pct",
        "contribution_margin_pct",
        "net_margin_pct",
        "return_rate_pct",
        "net_profit_per_unit",
    ]
    for col in numeric_round_cols:
        df[col] = df[col].round(2)

    records = []
    for row in df.to_dict(orient="records"):
        row["orders_count"] = int(row["orders_count"])
        row["units_sold"] = int(row["units_sold"])
        row["units_returned"] = int(row["units_returned"])
        row["has_product_cost"] = bool(row["has_product_cost"])
        records.append(row)

    caveats = []
    if not has_cogs:
        caveats.append(
            "product_costs table is empty; COGS is 0, so gross/net profit only reflect revenue less expenses."
        )
    if not has_opex:
        caveats.append(
            "operating_expenses table is empty; platform fees, ads, and overhead are 0."
        )
    if not has_returns:
        caveats.append("returns table is empty; refund impact is 0.")

    return {
        "window_days": days,
        "count": len(records),
        "products": records,
        "data_completeness": {
            "has_orders": True,
            "has_cogs": has_cogs,
            "has_operating_expenses": has_opex,
            "has_returns": has_returns,
            "caveats": caveats,
        },
    }


def get_top_products(
    engine: Engine,
    metric: str = "net_profit",
    limit: int = 10,
    days: int | None = None,
) -> dict[str, Any]:
    """Return top performing products ranked by net_profit, contribution_profit, gross_revenue, or units_sold."""
    allowed = {"net_profit", "contribution_profit", "gross_profit", "net_revenue", "gross_revenue", "units_sold"}
    sort_col = metric if metric in allowed else "net_profit"
    return compute_product_profitability(
        engine=engine,
        days=days,
        sort_by=sort_col,
        ascending=False,
        limit=limit,
    )


def get_loss_making_products(
    engine: Engine,
    days: int | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Identify products losing money (net_profit < 0 or contribution_profit < 0) and diagnose loss drivers."""
    all_res = compute_product_profitability(
        engine=engine,
        days=days,
        sort_by="net_profit",
        ascending=True,
        limit=1000,
    )
    loss_items = [
        p
        for p in all_res["products"]
        if p["net_profit"] < 0 or p["contribution_profit"] < 0
    ][:limit]

    for p in loss_items:
        # Identify biggest cost/leakage drivers relative to gross revenue
        drivers = {
            "high_cogs": p["cogs_total"],
            "ad_spend": p["ad_spend"],
            "refund_losses": p["refund_amount"] + p.get("restocking_cost", 0.0),
            "shipping_subsidy": p["shipping_subsidy"],
            "platform_and_payment_fees": p["platform_fee"] + p["payment_processing_fee"],
            "allocated_overhead": p["allocated_overhead"],
        }
        sorted_drivers = sorted(drivers.items(), key=lambda x: x[1], reverse=True)
        rev = max(p["gross_revenue"], 1.0)
        p["primary_loss_drivers"] = [
            {
                "driver": k,
                "amount": round(v, 2),
                "pct_of_gross_revenue": round((v / rev) * 100.0, 1),
            }
            for k, v in sorted_drivers[:3]
            if v > 0
        ]

    total_net_loss = round(sum(p["net_profit"] for p in loss_items if p["net_profit"] < 0), 2)
    return {
        "window_days": days,
        "loss_making_count": len(loss_items),
        "total_net_loss": total_net_loss,
        "products": loss_items,
        "data_completeness": all_res["data_completeness"],
    }


def get_profit_summary(engine: Engine, days: int | None = None) -> dict[str, Any]:
    """Aggregate overall business profit waterfall across all products."""
    res = compute_product_profitability(engine=engine, days=days, limit=10000)
    prods = res["products"]
    if not prods:
        return {
            "window_days": days,
            "total_orders": 0,
            "total_units_sold": 0,
            "gross_revenue": 0.0,
            "net_revenue": 0.0,
            "cogs_total": 0.0,
            "gross_profit": 0.0,
            "variable_expenses": 0.0,
            "contribution_profit": 0.0,
            "allocated_overhead": 0.0,
            "net_profit": 0.0,
            "gross_margin_pct": 0.0,
            "net_margin_pct": 0.0,
            "data_completeness": res["data_completeness"],
        }

    sum_fields = [
        "units_sold",
        "units_returned",
        "gross_sales",
        "discounts",
        "gross_revenue",
        "refund_amount",
        "net_revenue",
        "cogs_total",
        "gross_profit",
        "ad_spend",
        "platform_fee",
        "payment_processing_fee",
        "shipping_subsidy",
        "fulfillment_fee",
        "variable_expenses",
        "contribution_profit",
        "allocated_overhead",
        "net_profit",
    ]
    totals = {k: round(sum(p[k] for p in prods), 2) for k in sum_fields}
    totals["units_sold"] = int(totals["units_sold"])
    totals["units_returned"] = int(totals["units_returned"])

    # Exact distinct orders count from orders table
    frames = _load_profit_frames(engine, days=days)
    total_orders = int(frames["orders"]["order_id"].nunique()) if "orders" in frames else 0

    net_rev = totals["net_revenue"] or 1.0
    units = totals["units_sold"] or 1
    return {
        "window_days": days,
        "active_products": len(prods),
        "total_orders": total_orders,
        **totals,
        "gross_margin_pct": round((totals["gross_profit"] / net_rev) * 100.0, 2),
        "contribution_margin_pct": round((totals["contribution_profit"] / net_rev) * 100.0, 2),
        "net_margin_pct": round((totals["net_profit"] / net_rev) * 100.0, 2),
        "return_rate_pct": round((totals["units_returned"] / units) * 100.0, 2),
        "data_completeness": res["data_completeness"],
    }
