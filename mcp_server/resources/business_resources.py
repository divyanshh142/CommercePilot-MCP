"""Read-only MCP resources and reusable prompts for CommercePilot."""

import json
from mcp.server.mcpserver import MCPServer
from sqlalchemy.orm import Session

from database.connection import get_engine
from database.repositories import get_data_health
from services.analytics_service import get_business_overview


METRICS_GLOSSARY = """# CommercePilot Financial & Operations Metrics Glossary

- **Gross Sales**: sum(unit_price * quantity) before order discounts.
- **Gross Revenue**: Gross Sales minus discounts.
- **Net Revenue**: Gross Revenue minus customer refunds.
- **COGS Total**: (cogs_unit + packaging_cost_unit + inbound_freight_unit) * units_sold - recovered_resellable_cogs + restocking_cost.
- **Gross Profit**: Net Revenue - COGS Total.
- **Variable Expenses**: platform_fee + payment_processing_fee + ad_spend + fulfillment_fee + shipping_subsidy.
- **Contribution Profit**: Gross Profit - Variable Expenses.
- **Net Profit**: Contribution Profit - allocated_overhead.
- **Return Rate (%)**: units_returned / units_sold * 100.
- **Days of Supply**: available_stock / predicted_daily_demand_rate.
"""


def register_resources_and_prompts(mcp: MCPServer) -> None:
    """Register MCP resources and prompts."""

    @mcp.resource("commercepilot://metrics-glossary")
    def metrics_glossary() -> str:
        """Definitions of CommercePilot profitability, return, and inventory metrics."""
        return METRICS_GLOSSARY

    @mcp.resource("commercepilot://data-health")
    def data_health_resource() -> str:
        """Current database row counts, date span, and completeness status."""
        with Session(get_engine()) as session:
            return json.dumps(get_data_health(session), indent=2)

    @mcp.resource("commercepilot://business-snapshot")
    def business_snapshot_resource() -> str:
        """Executive business snapshot JSON across profit, delivery, returns, and stock alerts."""
        return json.dumps(get_business_overview(get_engine()), indent=2)

    @mcp.prompt()
    def weekly_executive_review() -> str:
        """Prompt template for a full weekly e-commerce business health review."""
        return (
            "Run a comprehensive weekly executive review for my e-commerce business:\n"
            "1. Call get_business_overview and get_business_recommendations(top_n=5).\n"
            "2. Highlight top profitable products vs loss-making bestsellers.\n"
            "3. Summarize urgent 30-day reorder alerts from forecast_product_demand(only_reorder_alerts=True).\n"
            "4. Identify courier partners or states hurting delivery SLA and driving returns.\n"
            "5. Provide a concrete prioritized action plan for this week."
        )

    @mcp.prompt()
    def profit_and_pricing_audit() -> str:
        """Prompt template for auditing product margins and simulating price changes."""
        return (
            "Audit my product profitability and pricing opportunities:\n"
            "1. Call get_loss_making_products and get_top_products(limit=10).\n"
            "2. For the top 3 loss-making or tight-margin SKUs, run simulate_product_price(+5%) and (+10%).\n"
            "3. Explain whether price increases, ad spend cuts, or return reduction should come first."
        )
