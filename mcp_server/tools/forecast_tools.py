"""Demand forecasting and inventory reorder MCP tools."""

from typing import Optional
from mcp.server.mcpserver import MCPServer

from core.forecasting_engine import forecast_demand
from database.connection import get_engine


def register_forecast_tools(mcp: MCPServer) -> None:
    """Register demand forecasting tools on the MCPServer."""

    @mcp.tool()
    def forecast_product_demand(
        product_id: Optional[str] = None,
        horizon_days: int = 30,
        only_reorder_alerts: bool = False,
        limit: int = 25,
    ) -> dict:
        """Forecast future unit demand (7/30/60+ days), days of stock remaining, and reorder quantities.

        Uses trained LightGBM model if available, otherwise trend-adjusted seasonal EWMA.

        Args:
            product_id: Optional product ID for detailed forecast including daily schedule.
            horizon_days: Forecast horizon in days (e.g., 7, 30, 60).
            only_reorder_alerts: If true, return only products at critical/high stockout risk.
            limit: Maximum number of products to return.
        """
        return forecast_demand(
            engine=get_engine(),
            product_id=product_id,
            horizon_days=horizon_days,
            only_reorder_alerts=only_reorder_alerts,
            limit=limit,
        )
