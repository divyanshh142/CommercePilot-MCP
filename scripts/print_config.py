"""Print the Claude Desktop config entry for this copy of CommercePilot."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

config = {
    "mcpServers": {
        "commercepilot": {
            "command": sys.executable,
            "args": [str(ROOT / "mcp_server" / "server.py")],
            "env": {
                "PYTHONPATH": str(ROOT),
                "DATABASE_URL": "postgresql+psycopg://postgres:commercepilot@127.0.0.1:5433/commercepilot",
            },
        }
    }
}

print(json.dumps(config, indent=2))
