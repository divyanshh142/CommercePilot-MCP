"""Product-level return risk inference using saved LightGBM classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


def score_products_with_model(
    model_path: Path,
    merged_items_df: pd.DataFrame,
    products_df: pd.DataFrame,
) -> dict[str, float]:
    """Predict average return-risk probability per product from order-item features."""
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    cat_map: dict[str, int] = bundle.get("category_mapping", {})

    df = merged_items_df.merge(
        products_df[["product_id", "category"]], on="product_id", how="left"
    ).copy()
    if "delay_days" not in df.columns:
        df["delay_days"] = df["is_late"].astype(float) * 2.0
    if "weight_g" not in df.columns:
        df["weight_g"] = 500.0
    if "freight_value" not in df.columns:
        df["freight_value"] = 0.0
    if "discount_amount" not in df.columns:
        df["discount_amount"] = 0.0

    df["review_score"] = df["review_score"].fillna(4.0)
    df["category_code"] = df["category"].map(lambda c: cat_map.get(str(c), -1))

    probs = model.predict_proba(df[features])[:, 1]
    df["pred_prob"] = probs
    return df.groupby("product_id")["pred_prob"].mean().to_dict()
