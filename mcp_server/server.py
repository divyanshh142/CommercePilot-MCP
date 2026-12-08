"""CommercePilot MCP Server entrypoint (stdio & streamable-http compatible)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer

# Ensure project root is importable when invoked directly via `python mcp_server/server.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from database.connection import get_engine
from database.models import init_db
from mcp_server.resources.business_resources import register_resources_and_prompts
from mcp_server.tools.delivery_tools import register_delivery_tools
from mcp_server.tools.forecast_tools import register_forecast_tools
from mcp_server.tools.pricing_tools import register_pricing_tools
from mcp_server.tools.profit_tools import register_profit_tools
from mcp_server.tools.recommendation_tools import register_recommendation_tools
from mcp_server.tools.return_tools import register_return_tools


def create_server() -> MCPServer:
    """Instantiate and configure the CommercePilot MCPServer."""
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    init_db(get_engine())

    mcp = MCPServer(
        name="CommercePilot",
        instructions=(
            "You are CommercePilot, an AI E-commerce Growth & Intelligence Copilot. "
            "Always retrieve numbers using the CommercePilot MCP tools rather than guessing. "
            "Distinguish clearly between gross revenue, gross profit, contribution profit, and net profit, "
            "and always surface data completeness caveats if supplementary cost or return tables are missing."
        ),
    )

    register_profit_tools(mcp)
    register_forecast_tools(mcp)
    register_return_tools(mcp)
    register_delivery_tools(mcp)
    register_pricing_tools(mcp)
    register_recommendation_tools(mcp)
    register_resources_and_prompts(mcp)

    return mcp


mcp = create_server()


def main() -> None:
    """Run CommercePilot MCP server over stdio transport (for Claude Desktop)."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
