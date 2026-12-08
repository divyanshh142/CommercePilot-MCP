"""Profitability MCP tools."""

from typing import Literal, Optional
from mcp.server.mcpserver import MCPServer

from core.profit_engine import (
    compute_product_profitability,
    get_loss_making_products as _get_loss_making_products,
    get_top_products as _get_top_products,
)
from database.connection import get_engine


def register_profit_tools(mcp: MCPServer) -> None:
    """Register profit intelligence tools on the MCPServer."""

    @mcp.tool()
    def get_product_profitability(
        product_id: Optional[str] = None,
        category: Optional[str] = None,
        days: Optional[int] = None,
        sort_by: Literal[
            "net_profit",
            "contribution_profit",
            "gross_profit",
            "net_revenue",
            "gross_revenue",
            "units_sold",
            "net_margin_pct",
        ] = "net_profit",
        limit: int = 25,
    ) -> dict:
        """Analyze product-wise revenue, COGS, gross profit, variable costs, contribution profit, and net profit.

        Args:
            product_id: Optional single product ID (e.g., 'PROD-001') to inspect.
            category: Optional category filter (e.g., 'Electronics').
            days: Optional lookback window in days relative to latest order (e.g., 30, 60, 90). Omit for all history.
            sort_by: Metric to sort descending by.
            limit: Maximum number of products to return.
        """
        return compute_product_profitability(
            engine=get_engine(),
            product_id=product_id,
            category=category,
            days=days,
            sort_by=sort_by,
            ascending=False,
            limit=limit,
        )

    @mcp.tool()
    def get_top_products(
        metric: Literal[
            "net_profit",
            "contribution_profit",
            "gross_profit",
            "net_revenue",
            "gross_revenue",
            "units_sold",
        ] = "net_profit",
        limit: int = 10,
        days: Optional[int] = None,
    ) -> dict:
        """Get top-performing products ranked by net profit, contribution profit, revenue, or units sold.

        Args:
            metric: Ranking metric (default 'net_profit').
            limit: Number of top products to return (default 10).
            days: Optional lookback window in days.
        """
        return _get_top_products(
            engine=get_engine(),
            metric=metric,
            limit=limit,
            days=days,
        )

    @mcp.tool()
    def get_loss_making_products(
        days: Optional[int] = None,
        limit: int = 20,
    ) -> dict:
        """Identify products that are selling but losing money (negative net or contribution profit) and their loss drivers.

        Args:
            days: Optional lookback window in days.
            limit: Maximum number of loss-making products to return.
        """
        return _get_loss_making_products(
            engine=get_engine(),
            days=days,
            limit=limit,
        )
