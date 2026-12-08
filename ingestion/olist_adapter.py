"""Adapter to map raw Kaggle Olist CSV files into CommercePilot's canonical schema.

Important data-integrity note:
Olist provides orders, items, products, customers, payments, reviews, and delivery timestamps,
but does NOT contain product COGS, operating expenses, inventory levels, or return events.
This adapter maps only observed Olist columns and loads supplementary business CSVs
if provided alongside the raw Olist files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


OLIST_FILENAMES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def is_olist_directory(directory: Path) -> bool:
    """Detect whether a directory contains Olist raw CSV files."""
    return (directory / OLIST_FILENAMES["orders"]).exists() and (
        directory / OLIST_FILENAMES["order_items"]
    ).exists()


def load_olist_directory(directory: Path) -> dict[str, pd.DataFrame]:
    """Read Olist raw CSVs and map them into CommercePilot canonical DataFrames."""
    tables: dict[str, pd.DataFrame] = {}

    orders_raw = pd.read_csv(directory / OLIST_FILENAMES["orders"])
    items_raw = pd.read_csv(directory / OLIST_FILENAMES["order_items"])

    # Average unit price per product as list_price proxy
    price_proxy = (
        items_raw.groupby("product_id", as_index=False)["price"]
        .mean()
        .rename(columns={"price": "list_price"})
    )

    if (directory / OLIST_FILENAMES["products"]).exists():
        prod_raw = pd.read_csv(directory / OLIST_FILENAMES["products"])
        if (directory / OLIST_FILENAMES["category_translation"]).exists():
            trans = pd.read_csv(directory / OLIST_FILENAMES["category_translation"])
            prod_raw = prod_raw.merge(trans, on="product_category_name", how="left")
            prod_raw["category"] = (
                prod_raw["product_category_name_english"]
                .fillna(prod_raw["product_category_name"])
                .fillna("uncategorized")
            )
        else:
            prod_raw["category"] = prod_raw["product_category_name"].fillna("uncategorized")

        prod_raw = prod_raw.merge(price_proxy, on="product_id", how="left")
        tables["products"] = pd.DataFrame(
            {
                "product_id": prod_raw["product_id"].astype(str),
                "sku": prod_raw["product_id"].astype(str).str[:12],
                "product_name": prod_raw["category"].astype(str)
                + " ("
                + prod_raw["product_id"].astype(str).str[:8]
                + ")",
                "category": prod_raw["category"].astype(str),
                "brand": None,
                "list_price": prod_raw["list_price"].fillna(0.0).round(2),
                "weight_g": prod_raw.get("product_weight_g"),
                "length_cm": prod_raw.get("product_length_cm"),
                "height_cm": prod_raw.get("product_height_cm"),
                "width_cm": prod_raw.get("product_width_cm"),
            }
        )

    if (directory / OLIST_FILENAMES["customers"]).exists():
        cust_raw = pd.read_csv(directory / OLIST_FILENAMES["customers"])
        tables["customers"] = pd.DataFrame(
            {
                "customer_id": cust_raw["customer_id"].astype(str),
                "customer_unique_id": cust_raw.get("customer_unique_id"),
                "city": cust_raw.get("customer_city"),
                "state": cust_raw.get("customer_state"),
                "zip_code_prefix": cust_raw.get("customer_zip_code_prefix").astype(str)
                if "customer_zip_code_prefix" in cust_raw
                else None,
                "segment": "standard",
            }
        )

    tables["orders"] = pd.DataFrame(
        {
            "order_id": orders_raw["order_id"].astype(str),
            "customer_id": orders_raw["customer_id"].astype(str),
            "order_status": orders_raw["order_status"].astype(str),
            "order_purchase_timestamp": orders_raw["order_purchase_timestamp"],
            "order_approved_at": orders_raw.get("order_approved_at"),
            "channel": "olist_marketplace",
            "currency": "BRL",
        }
    )

    tables["order_items"] = pd.DataFrame(
        {
            "order_id": items_raw["order_id"].astype(str),
            "order_item_id": items_raw["order_item_id"].astype(int),
            "product_id": items_raw["product_id"].astype(str),
            "seller_id": items_raw.get("seller_id").astype(str)
            if "seller_id" in items_raw
            else None,
            "quantity": 1,
            "unit_price": items_raw["price"].astype(float),
            "freight_value": items_raw["freight_value"].astype(float),
            "discount_amount": 0.0,
        }
    )

    if (directory / OLIST_FILENAMES["payments"]).exists():
        pay_raw = pd.read_csv(directory / OLIST_FILENAMES["payments"])
        tables["payments"] = pd.DataFrame(
            {
                "order_id": pay_raw["order_id"].astype(str),
                "payment_sequential": pay_raw["payment_sequential"].astype(int),
                "payment_type": pay_raw["payment_type"].astype(str),
                "payment_installments": pay_raw["payment_installments"].astype(int),
                "payment_value": pay_raw["payment_value"].astype(float),
                "gateway_fee": 0.0,
            }
        )

    # Build deliveries from orders + customer destination + seller origin + reviews
    deliv = orders_raw[
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_delivered_carrier_date",
            "order_estimated_delivery_date",
            "order_delivered_customer_date",
        ]
    ].copy()

    if "customers" in tables:
        deliv = deliv.merge(
            tables["customers"][["customer_id", "state"]].rename(
                columns={"state": "destination_state"}
            ),
            on="customer_id",
            how="left",
        )
    else:
        deliv["destination_state"] = None

    if (directory / OLIST_FILENAMES["reviews"]).exists():
        rev = (
            pd.read_csv(directory / OLIST_FILENAMES["reviews"])
            .groupby("order_id", as_index=False)["review_score"]
            .mean()
        )
        deliv = deliv.merge(rev, on="order_id", how="left")
    else:
        deliv["review_score"] = None

    est = pd.to_datetime(deliv["order_estimated_delivery_date"], errors="coerce")
    act = pd.to_datetime(deliv["order_delivered_customer_date"], errors="coerce")
    status = []
    for order_st, e, a in zip(deliv["order_status"], est, act):
        if pd.isna(a):
            status.append(str(order_st))
        elif pd.notna(e) and a > e:
            status.append("delivered_late")
        else:
            status.append("delivered_on_time")

    tables["deliveries"] = pd.DataFrame(
        {
            "order_id": deliv["order_id"].astype(str),
            "carrier_name": "Olist Logistics",
            "origin_state": None,
            "destination_state": deliv["destination_state"],
            "dispatched_at": deliv["order_delivered_carrier_date"],
            "estimated_delivery_date": deliv["order_estimated_delivery_date"],
            "delivered_at": deliv["order_delivered_customer_date"],
            "delivery_status": status,
            "review_score": deliv["review_score"],
        }
    )

    # Load optional supplementary CSVs if user placed them in the same folder
    for supp in ("product_costs", "operating_expenses", "returns", "inventory"):
        supp_path = directory / f"{supp}.csv"
        if supp_path.exists():
            tables[supp] = pd.read_csv(supp_path)

    return tables
