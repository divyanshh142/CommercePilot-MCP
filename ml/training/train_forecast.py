"""Train LightGBM global demand forecasting model across product daily time series."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sqlalchemy import Engine

from config.settings import get_settings
from core.forecasting_engine import load_daily_demand_series
from database.repositories import read_sql_df


FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_7",
    "day_of_week",
    "is_weekend",
    "list_price",
    "category_code",
]


def _build_lag_features(daily_df: pd.DataFrame, products_df: pd.DataFrame) -> pd.DataFrame:
    df = daily_df.sort_values(["product_id", "date"]).copy()
    grp = df.groupby("product_id")["units"]
    df["lag_1"] = grp.shift(1)
    df["lag_7"] = grp.shift(7)
    df["rolling_mean_7"] = grp.shift(1).rolling(7, min_periods=1).mean()
    df["rolling_mean_14"] = grp.shift(1).rolling(14, min_periods=1).mean()
    df["rolling_std_7"] = grp.shift(1).rolling(7, min_periods=1).std().fillna(0.0)
    df["day_of_week"] = pd.to_datetime(df["date"]).dt.day_of_week
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    p_meta = products_df[["product_id", "list_price", "category"]].copy()
    p_meta["category_code"] = p_meta["category"].astype("category").cat.codes
    df = df.merge(p_meta[["product_id", "list_price", "category_code"]], on="product_id", how="left")
    df["list_price"] = df["list_price"].fillna(0.0)
    df["category_code"] = df["category_code"].fillna(-1)
    return df.dropna(subset=["lag_1", "lag_7"]).reset_index(drop=True)


def train_demand_forecast_model(
    engine: Engine,
    output_path: Path | None = None,
    holdout_days: int = 14,
) -> dict[str, Any]:
    """Train and evaluate a LightGBM regressor (with HistGradientBoosting fallback) for daily demand."""
    daily_df = load_daily_demand_series(engine)
    if daily_df.empty:
        return {"trained": False, "reason": "No daily demand data found."}

    products_df = read_sql_df(engine, "SELECT product_id, list_price, category FROM products")
    feat_df = _build_lag_features(daily_df, products_df)
    if len(feat_df) < 50:
        return {"trained": False, "reason": "Insufficient historical rows (<50) to train ML forecaster."}

    max_date = feat_df["date"].max()
    cutoff = max_date - pd.Timedelta(days=holdout_days)
    train_df = feat_df[feat_df["date"] <= cutoff]
    val_df = feat_df[feat_df["date"] > cutoff]

    if train_df.empty or val_df.empty:
        split_idx = int(len(feat_df) * 0.8)
        train_df = feat_df.iloc[:split_idx]
        val_df = feat_df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["units"]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["units"]

    try:
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            n_estimators=180,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            verbose=-1,
        )
        algo = "LightGBMRegressor"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42)
        algo = "HistGradientBoostingRegressor"

    model.fit(X_train, y_train)
    preds = np.clip(model.predict(X_val), 0.0, None)
    mae = float(mean_absolute_error(y_val, preds))
    rmse = float(root_mean_squared_error(y_val, preds))
    residual_std = float(np.std(y_val.to_numpy() - preds))

    # Refit on full feature set
    model.fit(feat_df[FEATURE_COLUMNS], feat_df["units"])

    categories = sorted(products_df["category"].dropna().unique().tolist())
    cat_mapping = {cat: idx for idx, cat in enumerate(categories)}

    target_path = Path(output_path) if output_path else Path(get_settings().model_dir) / "demand_forecast_lgb.joblib"
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "algorithm": algo,
            "features": FEATURE_COLUMNS,
            "category_mapping": cat_mapping,
            "residual_std": residual_std,
            "metrics": {"val_mae": round(mae, 4), "val_rmse": round(rmse, 4)},
        },
        target_path,
    )

    return {
        "trained": True,
        "algorithm": algo,
        "model_path": str(target_path),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "val_mae": round(mae, 4),
        "val_rmse": round(rmse, 4),
    }
