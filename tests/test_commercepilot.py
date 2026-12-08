"""End-to-end tests for CommercePilot ingestion, engines, ML, and MCP server."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.delivery_engine import analyze_delivery_performance
from core.forecasting_engine import forecast_demand
from core.pricing_engine import simulate_product_price
from core.profit_engine import (
    compute_product_profitability,
    get_loss_making_products,
    get_profit_summary,
    get_top_products,
)
from core.return_risk_engine import analyze_return_risk
from database.connection import reset_engine
from ingestion.csv_loader import ingest_directory
from ingestion.data_validator import validate_dataframe
from ingestion.sample_generator import generate_sample_dataset
from mcp_server.server import create_server
from ml.training.train_forecast import train_demand_forecast_model
from ml.training.train_return_risk import train_return_risk_model
from services.analytics_service import get_business_overview
from services.recommendation_service import get_business_recommendations


@pytest.fixture()
def seeded_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create an isolated SQLite DB + sample CSV dataset + isolated model dir."""
    db_path = tmp_path / "test_commercepilot.db"
    sample_dir = tmp_path / "sample"
    model_dir = tmp_path / "models"

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))

    from config.settings import get_settings

    get_settings.cache_clear()
    engine = reset_engine(f"sqlite:///{db_path.as_posix()}")

    generate_sample_dataset(output_dir=sample_dir, num_days=90, seed=42)
    ingest_res = ingest_directory(sample_dir, engine=engine, replace=True)

    yield {"engine": engine, "sample_dir": sample_dir, "model_dir": model_dir, "ingest": ingest_res}

    engine.dispose()
    get_settings.cache_clear()


def test_validation_rejects_negative_price():
    bad_df = pd.DataFrame(
        [
            {"product_id": "P1", "product_name": "Bad", "category": "Cat", "list_price": -10.0}
        ]
    )
    res = validate_dataframe("products", bad_df)
    assert not res.is_valid
    assert any("negative" in err.lower() for err in res.errors)


def test_ingestion_and_profit_waterfall(seeded_env):
    engine = seeded_env["engine"]
    assert seeded_env["ingest"]["source_format"] == "canonical"
    assert seeded_env["ingest"]["health"]["completeness"]["has_product_costs"]

    summary = get_profit_summary(engine)
    assert summary["total_orders"] > 200
    assert summary["gross_revenue"] > summary["net_revenue"]
    assert summary["gross_profit"] > summary["contribution_profit"] > summary["net_profit"]

    top = get_top_products(engine, metric="net_profit", limit=5)
    assert len(top["products"]) == 5
    assert top["products"][0]["net_profit"] >= top["products"][1]["net_profit"]

    losses = get_loss_making_products(engine, limit=10)
    assert losses["loss_making_count"] >= 1
    assert all(p["net_profit"] < 0 or p["contribution_profit"] < 0 for p in losses["products"])
    assert losses["products"][0]["primary_loss_drivers"]


def test_incomplete_costs_caveat(tmp_path: Path):
    """Ensure profit engine reports explicit caveats when supplementary tables are absent."""
    db_path = tmp_path / "partial.db"
    csv_dir = tmp_path / "partial_csv"
    csv_dir.mkdir()

    pd.DataFrame(
        [{"product_id": "P1", "product_name": "Widget", "category": "Tech", "list_price": 50.0}]
    ).to_csv(csv_dir / "products.csv", index=False)
    pd.DataFrame(
        [{"order_id": "O1", "order_status": "delivered", "order_purchase_timestamp": "2026-11-01T10:00:00"}]
    ).to_csv(csv_dir / "orders.csv", index=False)
    pd.DataFrame(
        [{"order_id": "O1", "product_id": "P1", "quantity": 2, "unit_price": 50.0, "freight_value": 5.0, "discount_amount": 0.0}]
    ).to_csv(csv_dir / "order_items.csv", index=False)

    engine = reset_engine(f"sqlite:///{db_path.as_posix()}")
    ingest_directory(csv_dir, engine=engine, replace=True)

    profit = compute_product_profitability(engine)
    assert profit["data_completeness"]["has_cogs"] is False
    assert profit["data_completeness"]["has_returns"] is False
    assert len(profit["data_completeness"]["caveats"]) >= 2

    ret = analyze_return_risk(engine)
    assert ret["has_return_history"] is False
    assert ret["mode"] == "proxy_risk_indicators_only"
    engine.dispose()


def test_forecasting_delivery_returns_and_pricing(seeded_env):
    engine = seeded_env["engine"]

    fc = forecast_demand(engine, horizon_days=30, limit=20)
    assert fc["count"] == 20
    assert fc["reorder_urgent_count"] >= 1
    assert all(item["predicted_units"] >= 0 for item in fc["forecasts"])

    deliv = analyze_delivery_performance(engine)
    assert deliv["overall"]["total_deliveries"] > 200
    assert deliv["by_carrier"][0]["carrier_name"] == "BudgetPost"
    assert deliv["by_carrier"][0]["late_rate_pct"] > deliv["by_carrier"][-1]["late_rate_pct"]

    ret = analyze_return_risk(engine, min_return_rate_pct=10.0)
    assert ret["has_return_history"] is True
    assert ret["count"] >= 1

    sim = simulate_product_price(engine, product_id="PROD-001", price_change_pct=5.0)
    assert sim["found"] is True
    assert sim["simulated"]["projected_unit_price"] > sim["current"]["unit_price"]
    assert sim["simulated"]["projected_units"] < sim["current"]["units_sold"]


def test_ml_training_and_inference(seeded_env):
    engine = seeded_env["engine"]
    model_dir = seeded_env["model_dir"]

    f_res = train_demand_forecast_model(
        engine, output_path=model_dir / "demand_forecast_lgb.joblib", holdout_days=14
    )
    assert f_res["trained"] is True
    assert f_res["val_mae"] >= 0.0

    r_res = train_return_risk_model(
        engine, output_path=model_dir / "return_risk_lgb.joblib"
    )
    assert r_res["trained"] is True
    assert 0.0 <= r_res["val_roc_auc"] <= 1.0

    # Forecast & return engines should now pick up the trained models
    fc = forecast_demand(engine, product_id="PROD-001", horizon_days=14)
    assert fc["forecasts"][0]["model_used"] == "lightgbm_recursive"
    assert len(fc["forecasts"][0]["daily_forecast"]) == 14


def test_overview_recommendations_and_mcp_registration(seeded_env):
    engine = seeded_env["engine"]

    overview = get_business_overview(engine)
    assert "financial_summary" in overview
    assert "delivery_summary" in overview
    assert "inventory_alerts" in overview

    recs = get_business_recommendations(engine, top_n=5)
    assert recs["returned_count"] == 5
    assert recs["total_opportunities_found"] >= 5

    server = create_server()
    assert server.name == "CommercePilot"
