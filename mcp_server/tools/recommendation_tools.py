"""Executive overview, recommendations, ingestion, and ML training MCP tools."""

from pathlib import Path
from typing import Literal, Optional

from mcp.server.mcpserver import MCPServer
from sqlalchemy.orm import Session

from config.settings import get_settings
from database.connection import get_engine
from database.repositories import get_data_health as _get_data_health
from ingestion.csv_loader import ingest_directory
from ingestion.sample_generator import generate_sample_dataset
from ml.training.train_forecast import train_demand_forecast_model
from ml.training.train_return_risk import train_return_risk_model
from services.analytics_service import get_business_overview as _get_business_overview
from services.recommendation_service import (
    get_business_recommendations as _get_business_recommendations,
)


def register_recommendation_tools(mcp: MCPServer) -> None:
    """Register executive overview, recommendations, data ingestion, and ML training tools."""

    @mcp.tool()
    def get_business_overview(days: Optional[int] = None) -> dict:
        """Get a complete executive snapshot across profit waterfall, top/loss-making SKUs, delivery, returns, and stock alerts.

        Args:
            days: Optional lookback window in days (e.g., 30, 90). Omit for full dataset.
        """
        return _get_business_overview(engine=get_engine(), days=days)

    @mcp.tool()
    def get_business_recommendations(
        days: Optional[int] = None,
        top_n: int = 5,
    ) -> dict:
        """Investigate the whole business and return the top N prioritized problems & profit opportunities with dollar impact.

        Args:
            days: Optional lookback window in days.
            top_n: Number of top recommendations to return (default 5).
        """
        return _get_business_recommendations(
            engine=get_engine(),
            days=days,
            top_n=top_n,
        )

    @mcp.tool()
    def get_data_health() -> dict:
        """Inspect current database row counts, date range, and data completeness flags."""
        with Session(get_engine()) as session:
            return _get_data_health(session)

    @mcp.tool()
    def ingest_ecommerce_data(
        source: Literal["sample", "raw_olist", "custom"] = "sample",
        custom_directory: Optional[str] = None,
        regenerate_sample: bool = False,
    ) -> dict:
        """Load e-commerce CSV data (generated sample, Olist raw dataset, or custom CSV directory) into the database.

        Args:
            source: 'sample' uses data/sample, 'raw_olist' uses data/raw, 'custom' uses custom_directory.
            custom_directory: Path to directory containing CSV files when source='custom'.
            regenerate_sample: If true and source='sample', regenerate fresh sample CSVs before ingesting.
        """
        settings = get_settings()
        if source == "sample":
            target = settings.sample_data_dir
            if regenerate_sample or not (target / "orders.csv").exists():
                generate_sample_dataset(output_dir=target)
        elif source == "raw_olist":
            target = settings.raw_data_dir
        else:
            if not custom_directory:
                raise ValueError("custom_directory is required when source='custom'.")
            target = Path(custom_directory)

        return ingest_directory(directory=target, engine=get_engine(), replace=True)

    @mcp.tool()
    def train_ml_models() -> dict:
        """Train LightGBM demand forecasting and return-risk classification models on the ingested dataset."""
        engine = get_engine()
        forecast_res = train_demand_forecast_model(engine=engine)
        return_res = train_return_risk_model(engine=engine)
        return {
            "demand_forecast_model": forecast_res,
            "return_risk_model": return_res,
        }
