"""Return risk analysis MCP tools."""

from typing import Optional
from mcp.server.mcpserver import MCPServer

from core.return_risk_engine import analyze_return_risk as _analyze_return_risk
from database.connection import get_engine


def register_return_tools(mcp: MCPServer) -> None:
    """Register return risk tools on the MCPServer."""

    @mcp.tool()
    def analyze_return_risk(
        product_id: Optional[str] = None,
        min_return_rate_pct: float = 0.0,
        limit: int = 20,
    ) -> dict:
        """Identify products with high return rates, refund losses, risk scores, and root-cause drivers.

        If no explicit return records exist in the database, reports proxy risk indicators honestly.

        Args:
            product_id: Optional product ID to inspect.
            min_return_rate_pct: Filter to products at or above this return rate percentage (e.g., 10.0).
            limit: Maximum number of products to return.
        """
        return _analyze_return_risk(
            engine=get_engine(),
            product_id=product_id,
            min_return_rate_pct=min_return_rate_pct,
            limit=limit,
        )
