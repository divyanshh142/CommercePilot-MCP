"""Smart pricing simulation MCP tools."""

from typing import Optional
from mcp.server.mcpserver import MCPServer

from core.pricing_engine import simulate_product_price as _simulate_product_price
from database.connection import get_engine


def register_pricing_tools(mcp: MCPServer) -> None:
    """Register pricing simulation tools on the MCPServer."""

    @mcp.tool()
    def simulate_product_price(
        product_id: str,
        price_change_pct: float,
        price_elasticity: Optional[float] = None,
    ) -> dict:
        """Simulate how a price change affects unit volume, revenue, contribution profit, net profit, and optimal price.

        Args:
            product_id: Target product ID (e.g., 'PROD-001', 'PROD-009').
            price_change_pct: Percentage price adjustment to simulate (e.g., 5.0 for +5%, -10.0 for -10%).
            price_elasticity: Optional elasticity override (negative number, e.g. -1.4). Defaults to category prior.
        """
        return _simulate_product_price(
            engine=get_engine(),
            product_id=product_id,
            price_change_pct=price_change_pct,
            price_elasticity=price_elasticity,
        )
