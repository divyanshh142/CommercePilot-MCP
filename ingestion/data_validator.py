"""Schema and business-rule validation for CommercePilot CSV datasets."""

from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd


REQUIRED_COLUMNS: dict[str, list[str]] = {
    "products": ["product_id", "product_name", "category", "list_price"],
    "customers": ["customer_id"],
    "orders": ["order_id", "order_status", "order_purchase_timestamp"],
    "order_items": ["order_id", "product_id", "unit_price"],
    "payments": ["order_id", "payment_type", "payment_value"],
    "deliveries": ["order_id", "carrier_name", "delivery_status"],
    "product_costs": ["product_id", "cogs_unit"],
    "operating_expenses": ["platform_fee", "payment_processing_fee", "ad_spend"],
    "returns": ["return_id", "order_id", "product_id", "return_date", "refund_amount"],
    "inventory": ["product_id", "stock_on_hand"],
}

NON_NEGATIVE_COLUMNS: dict[str, list[str]] = {
    "products": ["list_price", "weight_g"],
    "order_items": ["quantity", "unit_price", "freight_value", "discount_amount"],
    "payments": ["payment_value", "gateway_fee"],
    "product_costs": ["cogs_unit", "packaging_cost_unit", "inbound_freight_unit"],
    "operating_expenses": [
        "platform_fee",
        "payment_processing_fee",
        "ad_spend",
        "fulfillment_fee",
        "shipping_subsidy",
        "allocated_overhead",
    ],
    "returns": ["quantity_returned", "refund_amount", "restocking_cost"],
    "inventory": ["stock_on_hand", "reserved_stock", "reorder_point", "safety_stock"],
}

PRIMARY_KEY_COLUMNS: dict[str, str] = {
    "products": "product_id",
    "customers": "customer_id",
    "orders": "order_id",
    "deliveries": "order_id",
    "product_costs": "product_id",
    "returns": "return_id",
    "inventory": "product_id",
}


@dataclass
class ValidationResult:
    table_name: str
    row_count: int
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "table_name": self.table_name,
            "row_count": self.row_count,
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_dataframe(table_name: str, df: pd.DataFrame) -> ValidationResult:
    """Validate a DataFrame against expected CommercePilot table rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        warnings.append(f"Table '{table_name}' is empty (0 rows).")
        return ValidationResult(table_name, 0, True, errors, warnings)

    required = REQUIRED_COLUMNS.get(table_name, [])
    missing = [col for col in required if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns in '{table_name}': {missing}")
        return ValidationResult(table_name, len(df), False, errors, warnings)

    pk = PRIMARY_KEY_COLUMNS.get(table_name)
    if pk and pk in df.columns:
        null_pks = int(df[pk].isna().sum())
        if null_pks > 0:
            errors.append(f"Table '{table_name}' has {null_pks} null primary keys ({pk}).")
        dup_pks = int(df[pk].duplicated().sum())
        if dup_pks > 0:
            warnings.append(
                f"Table '{table_name}' has {dup_pks} duplicate primary keys ({pk}); last occurrence kept on load."
            )

    for col in NON_NEGATIVE_COLUMNS.get(table_name, []):
        if col in df.columns:
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            neg_count = int((numeric_series < 0).sum())
            if neg_count > 0:
                errors.append(
                    f"Table '{table_name}' column '{col}' contains {neg_count} negative values."
                )

    return ValidationResult(
        table_name=table_name,
        row_count=len(df),
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )


def deduplicate_primary_key(table_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate primary keys if the table defines a single-column PK."""
    pk = PRIMARY_KEY_COLUMNS.get(table_name)
    if pk and pk in df.columns and not df.empty:
        return df.drop_duplicates(subset=[pk], keep="last").reset_index(drop=True)
    return df


def check_required_tables(available_tables: Iterable[str]) -> list[str]:
    """Return warnings for missing core vs supplementary business tables."""
    present = set(available_tables)
    notices: list[str] = []
    core = {"products", "orders", "order_items"}
    missing_core = sorted(core - present)
    if missing_core:
        notices.append(f"Missing core tables: {missing_core}")
    supplementary = {"product_costs", "operating_expenses", "returns", "inventory"}
    missing_supp = sorted(supplementary - present)
    if missing_supp:
        notices.append(
            "Missing supplementary business tables (some profit/return metrics will be partial): "
            f"{missing_supp}"
        )
    return notices
