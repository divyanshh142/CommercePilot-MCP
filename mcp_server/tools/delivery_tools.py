"""Delivery & logistics performance MCP tools."""

from typing import Optional
from mcp.server.mcpserver import MCPServer

from core.delivery_engine import analyze_delivery_performance as _analyze_delivery_performance
from database.connection import get_engine


def register_delivery_tools(mcp: MCPServer) -> None:
    """Register delivery intelligence tools on the MCPServer."""

    @mcp.tool()
    def analyze_delivery_performance(
        carrier_name: Optional[str] = None,
        destination_state: Optional[str] = None,
        limit: int = 15,
    ) -> dict:
        """Analyze delivery SLA performance, courier delays, problem destination states/lanes, and return/review impact.

        Args:
            carrier_name: Optional courier partner name filter (e.g., 'BudgetPost').
            destination_state: Optional destination state code filter (e.g., 'FL', 'WA').
            limit: Maximum number of states/lanes to return.
        """
        return _analyze_delivery_performance(
            engine=get_engine(),
            carrier_name=carrier_name,
            destination_state=destination_state,
            limit=limit,
        )
