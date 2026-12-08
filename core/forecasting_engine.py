"""Demand Forecasting & Inventory Reorder Engine (LightGBM + Seasonal EWMA fallback)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from config.settings import get_settings
from database.repositories import read_sql_df


def load_daily_demand_series(engine: Engine) -> pd.DataFrame:
    """Build complete daily units-sold time series per product_id."""
    df = read_sql_df(
        engine,
        """
        SELECT o.order_purchase_timestamp, oi.product_id, oi.quantity
        FROM order_items oi
        JOIN orders o ON o.order_id = oi.order_id
        WHERE LOWER(o.order_status) NOT IN ('canceled', 'cancelled', 'unavailable')
        """,
    )
    if df.empty:
        return pd.DataFrame(columns=["product_id", "date", "units"])

    df["date"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    if df.empty:
        return pd.DataFrame(columns=["product_id", "date", "units"])

    max_date = df["date"].max()
    min_date = df["date"].min()
    all_dates = pd.date_range(min_date, max_date, freq="D")

    daily = (
        df.groupby(["product_id", "date"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "units"})
    )

    products = daily["product_id"].unique()
    full_idx = pd.MultiIndex.from_product([products, all_dates], names=["product_id", "date"])
    daily_full = (
        daily.set_index(["product_id", "date"])
        .reindex(full_idx, fill_value=0)
        .reset_index()
    )
    return daily_full


def _statistical_forecast_series(
    units_series: pd.Series,
    dates_series: pd.Series,
    horizon_days: int,
) -> tuple[float, float, float, list[dict[str, Any]]]:
    """Trend-adjusted seasonal EWMA forecast for one product."""
    y = units_series.to_numpy(dtype=float)
    n = len(y)
    if n == 0:
        return 0.0, 0.0, 0.0, []

    recent_14 = float(np.mean(y[-min(14, n) :]))
    recent_30 = float(np.mean(y[-min(30, n) :]))
    overall = float(np.mean(y))
    base_rate = 0.55 * recent_14 + 0.30 * recent_30 + 0.15 * overall

    # Dampened linear trend over last 30 days
    window = y[-min(30, n) :]
    if len(window) >= 7 and np.std(window) > 0:
        x = np.arange(len(window), dtype=float)
        slope = float(np.polyfit(x, window, 1)[0])
        # Dampen slope so short-term noise doesn't explode 60-day forecasts
        dampened_slope = float(np.clip(slope, -0.04 * max(base_rate, 0.5), 0.04 * max(base_rate, 0.5)))
    else:
        dampened_slope = 0.0

    # Day-of-week seasonality multiplier
    tmp = pd.DataFrame({"dow": pd.to_datetime(dates_series).dt.day_of_week, "y": y})
    overall_mean = max(float(tmp["y"].mean()), 1e-6)
    dow_mults = tmp.groupby("dow")["y"].mean() / overall_mean
    dow_map = {int(k): float(np.clip(v, 0.65, 1.45)) for k, v in dow_mults.items()}

    daily_std = float(np.std(y[-min(30, n) :])) if n > 1 else max(0.3 * base_rate, 0.5)
    last_date = pd.to_datetime(dates_series).max()

    daily_preds = []
    total_pred = 0.0
    for step in range(1, horizon_days + 1):
        f_date = last_date + timedelta(days=step)
        dow = int(f_date.day_of_week)
        trend_component = dampened_slope * (step * 0.5)
        raw_pred = max(0.0, (base_rate + trend_component) * dow_map.get(dow, 1.0))
        daily_preds.append(
            {
                "date": f_date.strftime("%Y-%m-%d"),
                "predicted_units": round(raw_pred, 2),
            }
        )
        total_pred += raw_pred

    # Aggregate interval scales with sqrt(horizon_days)
    horizon_sigma = daily_std * np.sqrt(horizon_days)
    lower = max(0.0, total_pred - 1.64 * horizon_sigma)
    upper = total_pred + 1.64 * horizon_sigma
    return total_pred, lower, upper, daily_preds


def forecast_demand(
    engine: Engine,
    product_id: str | None = None,
    horizon_days: int = 30,
    only_reorder_alerts: bool = False,
    limit: int = 30,
    use_ml_if_available: bool = True,
) -> dict[str, Any]:
    """Forecast product demand over `horizon_days` and calculate stockout/reorder recommendations."""
    horizon_days = max(1, min(int(horizon_days), 180))
    daily_df = load_daily_demand_series(engine)
    if daily_df.empty:
        return {
            "horizon_days": horizon_days,
            "model_used": "none",
            "forecasts": [],
            "message": "No order history available for forecasting.",
        }

    products = read_sql_df(
        engine, "SELECT product_id, sku, product_name, category, list_price FROM products"
    )
    inventory = read_sql_df(
        engine,
        "SELECT product_id, stock_on_hand, reserved_stock, reorder_point, safety_stock, reorder_qty FROM inventory",
    )
    costs = read_sql_df(
        engine, "SELECT product_id, lead_time_days FROM product_costs"
    )

    if product_id:
        daily_df = daily_df[daily_df["product_id"] == product_id]
        if daily_df.empty:
            return {
                "horizon_days": horizon_days,
                "model_used": "none",
                "forecasts": [],
                "message": f"No sales history found for product_id='{product_id}'.",
            }

    # Check if trained LightGBM model exists
    ml_predictions: dict[str, dict[str, Any]] = {}
    model_path = Path(get_settings().model_dir) / "demand_forecast_lgb.joblib"
    if use_ml_if_available and model_path.exists():
        try:
            from ml.inference.forecast_predictor import predict_with_lgbm_model

            ml_predictions = predict_with_lgbm_model(
                model_path=model_path,
                daily_df=daily_df,
                products_df=products,
                horizon_days=horizon_days,
            )
        except Exception:
            ml_predictions = {}

    prod_map = products.set_index("product_id").to_dict(orient="index") if not products.empty else {}
    inv_map = inventory.set_index("product_id").to_dict(orient="index") if not inventory.empty else {}
    cost_map = costs.set_index("product_id").to_dict(orient="index") if not costs.empty else {}

    results = []
    for pid, grp in daily_df.groupby("product_id"):
        grp = grp.sort_values("date")
        hist_30_units = float(grp.tail(30)["units"].sum())
        hist_daily_avg = float(grp["units"].mean())

        if pid in ml_predictions:
            pred_info = ml_predictions[pid]
            total_pred = float(pred_info["predicted_units"])
            lower = float(pred_info["lower_bound"])
            upper = float(pred_info["upper_bound"])
            daily_schedule = pred_info.get("daily_schedule", [])
            model_used = "lightgbm_recursive"
        else:
            total_pred, lower, upper, daily_schedule = _statistical_forecast_series(
                grp["units"], grp["date"], horizon_days
            )
            model_used = "seasonal_ewma"

        pmeta = prod_map.get(pid, {})
        inv = inv_map.get(pid, {})
        lead_time = int(cost_map.get(pid, {}).get("lead_time_days", 14))

        stock_on_hand = int(inv.get("stock_on_hand", 0))
        reserved = int(inv.get("reserved_stock", 0))
        available_stock = max(0, stock_on_hand - reserved)
        safety_stock = int(inv.get("safety_stock", 10))
        reorder_point = int(inv.get("reorder_point", 20))

        forecast_daily_rate = total_pred / horizon_days
        days_of_supply = (
            round(available_stock / forecast_daily_rate, 1)
            if forecast_daily_rate > 0.01
            else 999.0
        )

        # Needed stock to cover horizon + lead time buffer + safety stock
        lead_time_demand = forecast_daily_rate * lead_time
        target_cover = total_pred + safety_stock
        recommended_reorder = max(0, int(np.ceil(target_cover - available_stock)))

        if available_stock <= lead_time_demand or days_of_supply <= lead_time:
            stockout_risk = "critical"
        elif available_stock <= reorder_point or days_of_supply <= horizon_days * 0.75:
            stockout_risk = "high"
        elif available_stock < target_cover:
            stockout_risk = "medium"
        else:
            stockout_risk = "low"

        needs_reorder = stockout_risk in ("critical", "high") or recommended_reorder > 0

        item = {
            "product_id": pid,
            "sku": pmeta.get("sku"),
            "product_name": pmeta.get("product_name", pid),
            "category": pmeta.get("category", "unknown"),
            "horizon_days": horizon_days,
            "model_used": model_used,
            "historical_30d_units": round(hist_30_units, 1),
            "historical_daily_avg": round(hist_daily_avg, 2),
            "predicted_units": round(total_pred, 1),
            "predicted_daily_rate": round(forecast_daily_rate, 2),
            "lower_bound_90": round(lower, 1),
            "upper_bound_90": round(upper, 1),
            "available_stock": available_stock,
            "safety_stock": safety_stock,
            "lead_time_days": lead_time,
            "days_of_supply": days_of_supply,
            "stockout_risk": stockout_risk,
            "needs_reorder_this_week": stockout_risk in ("critical", "high"),
            "recommended_reorder_units": recommended_reorder if needs_reorder else 0,
        }
        if product_id:
            item["daily_forecast"] = daily_schedule
        results.append(item)

    if only_reorder_alerts:
        results = [r for r in results if r["stockout_risk"] in ("critical", "high")]

    risk_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    results.sort(key=lambda r: (risk_rank[r["stockout_risk"]], -r["predicted_units"]))
    results = results[:limit]

    return {
        "horizon_days": horizon_days,
        "count": len(results),
        "reorder_urgent_count": sum(1 for r in results if r["needs_reorder_this_week"]),
        "forecasts": results,
    }
