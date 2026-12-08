"""Return Risk Engine: Product & order return diagnostics and ML risk scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from config.settings import get_settings
from database.repositories import read_sql_df


def _risk_tier(score: float) -> str:
    if score >= 0.65:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def analyze_return_risk(
    engine: Engine,
    product_id: str | None = None,
    min_return_rate_pct: float = 0.0,
    limit: int = 20,
) -> dict[str, Any]:
    """Analyze product return rates, refund losses, and risk drivers."""
    items = read_sql_df(
        engine,
        """
        SELECT oi.order_id, oi.product_id, oi.quantity, oi.unit_price, oi.discount_amount,
               o.order_status
        FROM order_items oi
        JOIN orders o ON o.order_id = oi.order_id
        WHERE LOWER(o.order_status) NOT IN ('canceled', 'cancelled', 'unavailable')
        """,
    )
    products = read_sql_df(
        engine, "SELECT product_id, sku, product_name, category, list_price FROM products"
    )
    deliveries = read_sql_df(
        engine, "SELECT order_id, carrier_name, delivery_status, review_score FROM deliveries"
    )
    returns = read_sql_df(
        engine,
        """
        SELECT return_id, order_id, product_id, quantity_returned,
               return_reason, refund_amount, restocking_cost, is_resellable
        FROM returns
        """,
    )

    if items.empty or products.empty:
        return {
            "has_return_history": not returns.empty,
            "products": [],
            "message": "No order items available to analyze return risk.",
        }

    if product_id:
        items = items[items["product_id"] == product_id]
        products = products[products["product_id"] == product_id]

    if not deliveries.empty:
        items = items.merge(deliveries, on="order_id", how="left")
        items["is_late"] = items["delivery_status"].astype(str).str.contains("late", case=False, na=False).astype(float)
    else:
        items["is_late"] = 0.0
        items["review_score"] = np.nan

    has_returns = not returns.empty
    if not has_returns:
        # Honest fallback when using raw Olist without supplementary returns table
        agg = (
            items.groupby("product_id", as_index=False)
            .agg(
                units_sold=("quantity", "sum"),
                late_delivery_rate_pct=("is_late", lambda s: float(np.mean(s) * 100.0)),
                avg_review_score=("review_score", "mean"),
            )
            .merge(products, on="product_id", how="inner")
        )
        agg["avg_review_score"] = agg["avg_review_score"].fillna(4.0)
        # Proxy risk indicator only (not a return rate)
        agg["risk_score"] = np.clip(
            0.35 * (agg["late_delivery_rate_pct"] / 100.0)
            + 0.65 * np.clip((4.0 - agg["avg_review_score"]) / 3.0, 0.0, 1.0),
            0.0,
            1.0,
        ).round(3)
        agg["risk_tier"] = agg["risk_score"].apply(_risk_tier)
        agg = agg.sort_values("risk_score", ascending=False).head(limit)
        return {
            "has_return_history": False,
            "mode": "proxy_risk_indicators_only",
            "warning": (
                "No records in 'returns' table. Showing proxy risk indicators from late deliveries "
                "and low review scores rather than actual return rates."
            ),
            "products": agg.round(2).to_dict(orient="records"),
        }

    # Merge actual return events onto order items
    ret_order = returns.groupby(["order_id", "product_id"], as_index=False).agg(
        units_returned=("quantity_returned", "sum"),
        refund_amount=("refund_amount", "sum"),
        restocking_cost=("restocking_cost", "sum"),
        return_reason=("return_reason", "first"),
    )
    merged = items.merge(ret_order, on=["order_id", "product_id"], how="left")
    merged["units_returned"] = merged["units_returned"].fillna(0)
    merged["refund_amount"] = merged["refund_amount"].fillna(0.0)
    merged["restocking_cost"] = merged["restocking_cost"].fillna(0.0)
    merged["was_returned"] = (merged["units_returned"] > 0).astype(int)

    # Category benchmark return rate
    cat_merged = merged.merge(products[["product_id", "category"]], on="product_id", how="left")
    cat_rate = cat_merged.groupby("category")["was_returned"].mean().to_dict()

    # Check if ML return-risk model exists
    model_path = Path(get_settings().model_dir) / "return_risk_lgb.joblib"
    ml_scores: dict[str, float] = {}
    if model_path.exists():
        try:
            from ml.inference.return_predictor import score_products_with_model

            ml_scores = score_products_with_model(model_path, merged, products)
        except Exception:
            ml_scores = {}

    results = []
    for pid, grp in merged.groupby("product_id"):
        p_rows = products[products["product_id"] == pid]
        if p_rows.empty:
            continue
        p = p_rows.iloc[0]

        units_sold = int(grp["quantity"].sum())
        units_returned = int(grp["units_returned"].sum())
        return_rate = (units_returned / units_sold) if units_sold > 0 else 0.0
        return_rate_pct = return_rate * 100.0
        if return_rate_pct < min_return_rate_pct:
            continue

        refund_loss = float(grp["refund_amount"].sum() + grp["restocking_cost"].sum())
        late_rate = float(grp["is_late"].mean())
        avg_review = float(grp["review_score"].dropna().mean()) if grp["review_score"].notna().any() else 4.0

        late_grp = grp[grp["is_late"] == 1]
        ontime_grp = grp[grp["is_late"] == 0]
        late_ret_pct = float(late_grp["was_returned"].mean() * 100.0) if len(late_grp) > 0 else 0.0
        ontime_ret_pct = float(ontime_grp["was_returned"].mean() * 100.0) if len(ontime_grp) > 0 else 0.0

        reasons = grp.loc[grp["return_reason"].notna(), "return_reason"].value_counts()
        top_reason = str(reasons.index[0]) if not reasons.empty else "none"

        if pid in ml_scores:
            risk_score = float(ml_scores[pid])
            model_used = "lightgbm_classifier"
        else:
            # Interpretable composite risk score [0, 1]
            rate_component = min(1.0, return_rate / 0.28)
            late_component = min(1.0, late_rate / 0.40)
            review_component = float(np.clip((4.2 - avg_review) / 2.2, 0.0, 1.0))
            risk_score = float(
                np.clip(0.55 * rate_component + 0.25 * late_component + 0.20 * review_component, 0.0, 1.0)
            )
            model_used = "heuristic_risk_index"

        factors = []
        if return_rate_pct >= 12.0:
            factors.append(
                f"High return rate ({return_rate_pct:.1f}% vs {cat_rate.get(p['category'], 0.08)*100:.1f}% category avg)"
            )
        if top_reason != "none":
            factors.append(f"Primary return reason: {top_reason}")
        if late_ret_pct > ontime_ret_pct + 5.0:
            factors.append(
                f"Late deliveries drive returns ({late_ret_pct:.1f}% late vs {ontime_ret_pct:.1f}% on-time)"
            )
        if avg_review < 3.6:
            factors.append(f"Low customer review score ({avg_review:.2f}/5.0)")

        results.append(
            {
                "product_id": pid,
                "sku": p["sku"],
                "product_name": p["product_name"],
                "category": p["category"],
                "units_sold": units_sold,
                "units_returned": units_returned,
                "return_rate_pct": round(return_rate_pct, 2),
                "refund_and_restock_loss": round(refund_loss, 2),
                "late_delivery_rate_pct": round(late_rate * 100.0, 1),
                "late_vs_ontime_return_pct": {
                    "late": round(late_ret_pct, 1),
                    "on_time": round(ontime_ret_pct, 1),
                },
                "avg_review_score": round(avg_review, 2),
                "top_return_reason": top_reason,
                "risk_score": round(risk_score, 3),
                "risk_tier": _risk_tier(risk_score),
                "model_used": model_used,
                "risk_factors": factors,
            }
        )

    results.sort(key=lambda r: (-r["risk_score"], -r["refund_and_restock_loss"]))
    results = results[:limit]

    return {
        "has_return_history": True,
        "count": len(results),
        "high_risk_count": sum(1 for r in results if r["risk_tier"] == "high"),
        "total_refund_and_restock_loss": round(sum(r["refund_and_restock_loss"] for r in results), 2),
        "products": results,
    }
