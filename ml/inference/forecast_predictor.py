"""Recursive multi-step demand inference using saved LightGBM bundle."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


def predict_with_lgbm_model(
    model_path: Path,
    daily_df: pd.DataFrame,
    products_df: pd.DataFrame,
    horizon_days: int = 30,
) -> dict[str, dict[str, Any]]:
    """Run recursive day-by-day forecast per product using saved LightGBM model."""
    bundle = joblib.load(model_path)
    model = bundle["model"]
    cat_map: dict[str, int] = bundle.get("category_mapping", {})
    residual_std: float = float(bundle.get("residual_std", 1.0))

    p_meta = products_df.set_index("product_id").to_dict(orient="index")
    predictions: dict[str, dict[str, Any]] = {}

    for pid, grp in daily_df.groupby("product_id"):
        grp = grp.sort_values("date")
        history = grp["units"].to_numpy(dtype=float).tolist()
        if len(history) < 14:
            continue

        last_date = pd.to_datetime(grp["date"].max())
        meta = p_meta.get(pid, {})
        list_price = float(meta.get("list_price", 0.0))
        cat_code = int(cat_map.get(str(meta.get("category", "")), -1))

        daily_schedule = []
        total_pred = 0.0
        for step in range(1, horizon_days + 1):
            f_date = last_date + timedelta(days=step)
            dow = int(f_date.day_of_week)
            is_weekend = 1 if dow in (5, 6) else 0
            lag_1 = history[-1]
            lag_7 = history[-7] if len(history) >= 7 else history[0]
            rolling_mean_7 = float(np.mean(history[-7:]))
            rolling_mean_14 = float(np.mean(history[-14:]))
            rolling_std_7 = float(np.std(history[-7:]))

            row = pd.DataFrame(
                [
                    {
                        "lag_1": lag_1,
                        "lag_7": lag_7,
                        "rolling_mean_7": rolling_mean_7,
                        "rolling_mean_14": rolling_mean_14,
                        "rolling_std_7": rolling_std_7,
                        "day_of_week": dow,
                        "is_weekend": is_weekend,
                        "list_price": list_price,
                        "category_code": cat_code,
                    }
                ]
            )
            yhat = max(0.0, float(model.predict(row)[0]))
            history.append(yhat)
            total_pred += yhat
            daily_schedule.append(
                {
                    "date": f_date.strftime("%Y-%m-%d"),
                    "predicted_units": round(yhat, 2),
                }
            )

        sigma = residual_std * np.sqrt(horizon_days)
        predictions[pid] = {
            "predicted_units": total_pred,
            "lower_bound": max(0.0, total_pred - 1.64 * sigma),
            "upper_bound": total_pred + 1.64 * sigma,
            "daily_schedule": daily_schedule,
        }

    return predictions
