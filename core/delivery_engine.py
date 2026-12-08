"""Delivery Intelligence Engine: Carrier SLA, regional delays, and return/review impact."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine

from database.repositories import read_sql_df


def analyze_delivery_performance(
    engine: Engine,
    carrier_name: str | None = None,
    destination_state: str | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Analyze courier performance, regional bottlenecks, and late-delivery business impact."""
    deliv = read_sql_df(
        engine,
        """
        SELECT order_id, carrier_name, origin_state, destination_state,
               dispatched_at, estimated_delivery_date, delivered_at,
               delivery_status, review_score
        FROM deliveries
        """,
    )
    if deliv.empty:
        return {
            "total_deliveries": 0,
            "message": "No delivery records available.",
        }

    if carrier_name:
        deliv = deliv[deliv["carrier_name"].str.lower() == carrier_name.lower()]
    if destination_state:
        deliv = deliv[deliv["destination_state"].str.lower() == destination_state.lower()]

    if deliv.empty:
        return {
            "total_deliveries": 0,
            "message": "No deliveries matched the requested filter.",
        }

    for col in ("dispatched_at", "estimated_delivery_date", "delivered_at"):
        deliv[col] = pd.to_datetime(deliv[col], errors="coerce")

    deliv["transit_days"] = (
        deliv["delivered_at"] - deliv["dispatched_at"]
    ).dt.total_seconds() / 86400.0
    deliv["delay_days"] = (
        deliv["delivered_at"] - deliv["estimated_delivery_date"]
    ).dt.total_seconds() / 86400.0

    deliv["is_late"] = (
        deliv["delivery_status"].astype(str).str.contains("late", case=False, na=False)
        | (deliv["delay_days"] > 0.0)
    )
    deliv["positive_delay_days"] = deliv["delay_days"].clip(lower=0.0)

    # Join returns if available to quantify late->return correlation
    returns = read_sql_df(engine, "SELECT DISTINCT order_id FROM returns")
    if not returns.empty:
        ret_ids = set(returns["order_id"].astype(str))
        deliv["had_return"] = deliv["order_id"].astype(str).isin(ret_ids).astype(int)
    else:
        deliv["had_return"] = 0

    total = len(deliv)
    late_df = deliv[deliv["is_late"]]
    ontime_df = deliv[~deliv["is_late"]]

    overall = {
        "total_deliveries": int(total),
        "on_time_count": int(len(ontime_df)),
        "late_count": int(len(late_df)),
        "on_time_rate_pct": round((len(ontime_df) / total) * 100.0, 2),
        "late_rate_pct": round((len(late_df) / total) * 100.0, 2),
        "avg_transit_days": round(float(deliv["transit_days"].dropna().mean() or 0.0), 2),
        "avg_delay_days_when_late": round(
            float(late_df["positive_delay_days"].dropna().mean() or 0.0), 2
        ),
        "avg_review_on_time": round(float(ontime_df["review_score"].dropna().mean() or 0.0), 2),
        "avg_review_late": round(float(late_df["review_score"].dropna().mean() or 0.0), 2),
        "return_rate_on_time_pct": round(float(ontime_df["had_return"].mean() * 100.0), 2)
        if not ontime_df.empty
        else 0.0,
        "return_rate_late_pct": round(float(late_df["had_return"].mean() * 100.0), 2)
        if not late_df.empty
        else 0.0,
    }

    by_carrier = (
        deliv.groupby("carrier_name", as_index=False)
        .agg(
            deliveries=("order_id", "count"),
            late_deliveries=("is_late", "sum"),
            late_rate_pct=("is_late", lambda s: float(np.mean(s) * 100.0)),
            avg_transit_days=("transit_days", "mean"),
            avg_delay_days_all=("positive_delay_days", "mean"),
            avg_review_score=("review_score", "mean"),
            return_rate_pct=("had_return", lambda s: float(np.mean(s) * 100.0)),
        )
        .sort_values("late_rate_pct", ascending=False)
    )
    for c in ("late_rate_pct", "avg_transit_days", "avg_delay_days_all", "avg_review_score", "return_rate_pct"):
        by_carrier[c] = by_carrier[c].fillna(0.0).round(2)
    by_carrier["deliveries"] = by_carrier["deliveries"].astype(int)
    by_carrier["late_deliveries"] = by_carrier["late_deliveries"].astype(int)

    by_state = (
        deliv.dropna(subset=["destination_state"])
        .groupby("destination_state", as_index=False)
        .agg(
            deliveries=("order_id", "count"),
            late_deliveries=("is_late", "sum"),
            late_rate_pct=("is_late", lambda s: float(np.mean(s) * 100.0)),
            avg_transit_days=("transit_days", "mean"),
            avg_review_score=("review_score", "mean"),
        )
        .sort_values("late_rate_pct", ascending=False)
        .head(limit)
    )
    for c in ("late_rate_pct", "avg_transit_days", "avg_review_score"):
        by_state[c] = by_state[c].fillna(0.0).round(2)
    by_state["deliveries"] = by_state["deliveries"].astype(int)
    by_state["late_deliveries"] = by_state["late_deliveries"].astype(int)

    lanes = (
        deliv.dropna(subset=["destination_state"])
        .groupby(["carrier_name", "destination_state"], as_index=False)
        .agg(
            deliveries=("order_id", "count"),
            late_deliveries=("is_late", "sum"),
            late_rate_pct=("is_late", lambda s: float(np.mean(s) * 100.0)),
            avg_delay_days=("positive_delay_days", "mean"),
        )
    )
    lanes = lanes[lanes["deliveries"] >= 5].sort_values(
        ["late_rate_pct", "late_deliveries"], ascending=[False, False]
    ).head(limit)
    for c in ("late_rate_pct", "avg_delay_days"):
        lanes[c] = lanes[c].fillna(0.0).round(2)
    lanes["deliveries"] = lanes["deliveries"].astype(int)
    lanes["late_deliveries"] = lanes["late_deliveries"].astype(int)

    return {
        "overall": overall,
        "by_carrier": by_carrier.to_dict(orient="records"),
        "by_destination_state": by_state.to_dict(orient="records"),
        "worst_lanes": lanes.to_dict(orient="records"),
    }
