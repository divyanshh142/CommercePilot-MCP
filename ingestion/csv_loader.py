"""CSV ingestion pipeline loading CommercePilot canonical or Olist CSVs into DB."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, delete
from sqlalchemy.orm import Session

from database.connection import get_engine
from database.models import (
    Customer,
    Delivery,
    Inventory,
    OperatingExpense,
    Order,
    OrderItem,
    Payment,
    Product,
    ProductCost,
    ReturnRecord,
    init_db,
)
from database.repositories import get_data_health
from ingestion.data_validator import (
    check_required_tables,
    deduplicate_primary_key,
    validate_dataframe,
)
from ingestion.olist_adapter import is_olist_directory, load_olist_directory


TABLE_LOAD_ORDER = [
    ("products", Product),
    ("customers", Customer),
    ("orders", Order),
    ("order_items", OrderItem),
    ("payments", Payment),
    ("deliveries", Delivery),
    ("product_costs", ProductCost),
    ("operating_expenses", OperatingExpense),
    ("returns", ReturnRecord),
    ("inventory", Inventory),
]

DATETIME_COLUMNS: dict[str, list[str]] = {
    "products": ["created_at"],
    "customers": ["created_at"],
    "orders": ["order_purchase_timestamp", "order_approved_at"],
    "deliveries": ["dispatched_at", "estimated_delivery_date", "delivered_at"],
    "product_costs": ["effective_from"],
    "operating_expenses": ["expense_date"],
    "returns": ["return_date"],
    "inventory": ["updated_at"],
}


def _coerce_table_types(table_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Coerce datetime/boolean columns and populate defaults for omitted optional columns."""
    out = df.copy()
    now = datetime.utcnow()
    column_defaults: dict[str, dict[str, Any]] = {
        "products": {"list_price": 0.0, "created_at": now},
        "customers": {"created_at": now},
        "orders": {"channel": "storefront", "currency": "USD"},
        "order_items": {
            "order_item_id": 1,
            "quantity": 1,
            "unit_price": 0.0,
            "freight_value": 0.0,
            "discount_amount": 0.0,
        },
        "payments": {
            "payment_sequential": 1,
            "payment_installments": 1,
            "payment_value": 0.0,
            "gateway_fee": 0.0,
        },
        "product_costs": {
            "packaging_cost_unit": 0.0,
            "inbound_freight_unit": 0.0,
            "lead_time_days": 14,
            "effective_from": now,
        },
        "operating_expenses": {
            "platform_fee": 0.0,
            "payment_processing_fee": 0.0,
            "ad_spend": 0.0,
            "fulfillment_fee": 0.0,
            "shipping_subsidy": 0.0,
            "allocated_overhead": 0.0,
        },
        "returns": {
            "quantity_returned": 1,
            "refund_amount": 0.0,
            "restocking_cost": 0.0,
            "is_resellable": True,
            "return_status": "completed",
        },
        "inventory": {
            "stock_on_hand": 0,
            "reserved_stock": 0,
            "reorder_point": 20,
            "safety_stock": 10,
            "reorder_qty": 50,
            "updated_at": now,
        },
    }
    for col, default_val in column_defaults.get(table_name, {}).items():
        if col not in out.columns:
            out[col] = default_val
        else:
            out[col] = out[col].fillna(default_val)

    for col in DATETIME_COLUMNS.get(table_name, []):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")
    if table_name == "returns" and "is_resellable" in out.columns:
        out["is_resellable"] = out["is_resellable"].astype(bool)
    return out


def _read_canonical_directory(directory: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for table_name, _ in TABLE_LOAD_ORDER:
        csv_path = directory / f"{table_name}.csv"
        if csv_path.exists():
            tables[table_name] = pd.read_csv(csv_path)
    return tables


def ingest_directory(
    directory: str | Path,
    engine: Engine | None = None,
    replace: bool = True,
) -> dict[str, Any]:
    """Validate and ingest CSV files from `directory` into the database."""
    target_dir = Path(directory)
    if not target_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {target_dir}")

    db_engine = engine or get_engine()
    init_db(db_engine)

    source_format = "olist" if is_olist_directory(target_dir) else "canonical"
    raw_tables = (
        load_olist_directory(target_dir)
        if source_format == "olist"
        else _read_canonical_directory(target_dir)
    )

    if not raw_tables:
        raise ValueError(f"No recognized CSV files found in {target_dir}")

    validations = []
    cleaned_tables: dict[str, pd.DataFrame] = {}
    for table_name, _ in TABLE_LOAD_ORDER:
        if table_name not in raw_tables:
            continue
        df = deduplicate_primary_key(table_name, raw_tables[table_name])
        res = validate_dataframe(table_name, df)
        validations.append(res.to_dict())
        if not res.is_valid:
            raise ValueError(
                f"Validation failed for '{table_name}': {'; '.join(res.errors)}"
            )
        cleaned_tables[table_name] = _coerce_table_types(table_name, df)

    notices = check_required_tables(cleaned_tables.keys())

    # Filter child rows to valid parent foreign keys to avoid FK errors on dirty CSVs
    valid_products = (
        set(cleaned_tables["products"]["product_id"].astype(str))
        if "products" in cleaned_tables
        else set()
    )
    valid_orders = (
        set(cleaned_tables["orders"]["order_id"].astype(str))
        if "orders" in cleaned_tables
        else set()
    )

    with db_engine.begin() as conn:
        if replace:
            for _, model in reversed(TABLE_LOAD_ORDER):
                conn.execute(delete(model))

        for table_name, model in TABLE_LOAD_ORDER:
            if table_name not in cleaned_tables:
                continue
            df = cleaned_tables[table_name]
            if df.empty:
                continue

            if table_name in ("order_items", "returns") and valid_products and valid_orders:
                df = df[
                    df["order_id"].astype(str).isin(valid_orders)
                    & df["product_id"].astype(str).isin(valid_products)
                ]
            elif table_name in ("payments", "deliveries") and valid_orders:
                df = df[df["order_id"].astype(str).isin(valid_orders)]
            elif table_name in ("product_costs", "inventory") and valid_products:
                df = df[df["product_id"].astype(str).isin(valid_products)]
            elif table_name == "operating_expenses":
                if valid_orders and "order_id" in df.columns:
                    df = df[df["order_id"].isna() | df["order_id"].astype(str).isin(valid_orders)]
                if valid_products and "product_id" in df.columns:
                    df = df[df["product_id"].isna() | df["product_id"].astype(str).isin(valid_products)]

            # Keep only columns defined on the SQLAlchemy model
            allowed_cols = {c.name for c in model.__table__.columns}
            insert_cols = [c for c in df.columns if c in allowed_cols]
            if not insert_cols:
                continue

            df_to_load = df[insert_cols]
            df_to_load.to_sql(
                name=model.__tablename__,
                con=conn,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi" if not db_engine.url.drivername.startswith("sqlite") else None,
            )

    with Session(db_engine) as session:
        health = get_data_health(session)

    return {
        "source_format": source_format,
        "directory": str(target_dir),
        "validations": validations,
        "notices": notices,
        "health": health,
    }
