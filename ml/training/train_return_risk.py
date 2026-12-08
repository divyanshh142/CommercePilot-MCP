"""Train return-risk binary classifier using LightGBM (with HistGradientBoosting fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import Engine

from config.settings import get_settings
from database.repositories import read_sql_df


RETURN_FEATURES = [
    "unit_price",
    "quantity",
    "freight_value",
    "discount_amount",
    "is_late",
    "delay_days",
    "review_score",
    "weight_g",
    "category_code",
]


def build_return_feature_frame(engine: Engine) -> pd.DataFrame:
    """Join order items, deliveries, products, and returns into a supervised training table."""
    items = read_sql_df(
        engine,
        """
        SELECT oi.order_id, oi.product_id, oi.quantity, oi.unit_price,
               oi.freight_value, oi.discount_amount
        FROM order_items oi
        JOIN orders o ON o.order_id = oi.order_id
        WHERE LOWER(o.order_status) NOT IN ('canceled', 'cancelled', 'unavailable')
        """,
    )
    returns = read_sql_df(engine, "SELECT DISTINCT order_id, product_id FROM returns")
    if items.empty or returns.empty:
        return pd.DataFrame()

    deliveries = read_sql_df(
        engine,
        "SELECT order_id, estimated_delivery_date, delivered_at, delivery_status, review_score FROM deliveries",
    )
    products = read_sql_df(
        engine, "SELECT product_id, category, weight_g FROM products"
    )

    returns["was_returned"] = 1
    df = items.merge(returns, on=["order_id", "product_id"], how="left")
    df["was_returned"] = df["was_returned"].fillna(0).astype(int)

    if not deliveries.empty:
        deliveries["estimated_delivery_date"] = pd.to_datetime(
            deliveries["estimated_delivery_date"], errors="coerce"
        )
        deliveries["delivered_at"] = pd.to_datetime(
            deliveries["delivered_at"], errors="coerce"
        )
        deliveries["delay_days"] = (
            (deliveries["delivered_at"] - deliveries["estimated_delivery_date"])
            .dt.total_seconds()
            .div(86400.0)
            .clip(lower=0.0)
            .fillna(0.0)
        )
        deliveries["is_late"] = (
            deliveries["delivery_status"].astype(str).str.contains("late", case=False, na=False)
            | (deliveries["delay_days"] > 0)
        ).astype(int)
        df = df.merge(
            deliveries[["order_id", "is_late", "delay_days", "review_score"]],
            on="order_id",
            how="left",
        )
    else:
        df["is_late"] = 0
        df["delay_days"] = 0.0
        df["review_score"] = 4.0

    df = df.merge(products, on="product_id", how="left")
    df["review_score"] = df["review_score"].fillna(4.0)
    df["weight_g"] = df["weight_g"].fillna(500.0)
    df["is_late"] = df["is_late"].fillna(0)
    df["delay_days"] = df["delay_days"].fillna(0.0)
    df["category"] = df["category"].fillna("unknown")
    df["category_code"] = df["category"].astype("category").cat.codes
    return df


def train_return_risk_model(
    engine: Engine,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Train and persist a return-risk probability classifier."""
    df = build_return_feature_frame(engine)
    if df.empty or df["was_returned"].nunique() < 2 or len(df) < 40:
        return {
            "trained": False,
            "reason": "Need return records with both positive and negative classes (>=40 rows).",
        }

    X = df[RETURN_FEATURES]
    y = df["was_returned"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    try:
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=23,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        algo = "LightGBMClassifier"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, random_state=42)
        algo = "HistGradientBoostingClassifier"

    model.fit(X_train, y_train)
    probs = model.predict_proba(X_val)[:, 1]
    auc = float(roc_auc_score(y_val, probs))

    # Refit on full dataset
    model.fit(X, y)

    categories = sorted(df["category"].unique().tolist())
    cat_mapping = {cat: idx for idx, cat in enumerate(categories)}

    target_path = Path(output_path) if output_path else Path(get_settings().model_dir) / "return_risk_lgb.joblib"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "algorithm": algo,
            "features": RETURN_FEATURES,
            "category_mapping": cat_mapping,
            "metrics": {"val_roc_auc": round(auc, 4)},
        },
        target_path,
    )

    return {
        "trained": True,
        "algorithm": algo,
        "model_path": str(target_path),
        "rows": int(len(df)),
        "positive_rate": round(float(y.mean()), 4),
        "val_roc_auc": round(auc, 4),
    }
