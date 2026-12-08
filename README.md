# CommercePilot — AI-Powered E-commerce Growth & Intelligence MCP

CommercePilot connects **Claude Desktop** to your e-commerce data through the Model Context Protocol (MCP). Claude can calculate product profitability, forecast 7/30/60-day demand, diagnose return risk, find courier delays, simulate price changes and rank business actions.

## Requirements

- Windows with PowerShell
- Python 3.11
- Docker Desktop
- Claude Desktop (the desktop app, not the browser)

## Quick start

Run these from the project folder.

### 1. Install

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

`Copy-Item` overwrites an existing `.env`, so skip it if you already have one.

### 2. Start the database

Open Docker Desktop, then:

```powershell
docker compose up -d --wait
```

Set this line in `.env`:

```dotenv
DATABASE_URL=postgresql+psycopg://postgres:commercepilot@127.0.0.1:5433/commercepilot
```

### 3. Load sample data and train the models

> **Warning:** this command replaces the data already in the database.

```powershell
python scripts/bootstrap.py --source sample
pytest -v
```

### 4. Connect Claude Desktop

```powershell
python scripts/print_config.py
```

1. In Claude Desktop, open **Settings → Developer → Edit Config**.
2. Add the printed `commercepilot` entry inside `mcpServers`. Keep any servers already there.
3. Save, quit Claude from the system tray, and open it again.
4. Check **+ → Connectors** for `commercepilot`.

## Example questions

- "Analyze my business and tell me the five biggest problems."
- "Which 10 products generate the highest actual profit?"
- "Which products sell well but lose money?"
- "Forecast demand for 30 days and tell me what to reorder this week."
- "Which courier causes the most delivery delays?"
- "What happens if I increase PROD-001's price by 5%?"

## Daily use

Open Docker Desktop and run `docker compose up -d` before using Claude.

## Troubleshooting

| Problem | Fix |
|---|---|
| `password authentication failed` | Check that `DATABASE_URL` uses port `5433` and the password above |
| Server takes minutes to start | Use `127.0.0.1`, not `localhost` |
| Connector is missing | Open the config with **Edit Config**; its location differs between installs |
| Changes have no effect | Quit Claude fully from the system tray and reopen it |

## Using your own data

The files in `data/sample/` show the expected file and column names. Put your CSVs in `data/raw/` and rename columns to match, then run:

```powershell
python scripts/bootstrap.py --source raw_olist
```

The Kaggle Olist dataset can be loaded the same way. Olist has no product costs, operating expenses or return events, so some results will be incomplete.

## Limitations and privacy

- The sample data is generated. Results from it are for testing only.
- Evaluate the models on your own data before relying on predictions.
- The database runs on your computer, but tool results are sent to Claude to answer your questions. Don't load data you aren't allowed to share.
- The database password above is for local use only.

## Architecture

- `mcp_server/`: MCP server with analytics and ML tools, resources and prompts
- `core/`: profit, forecasting, return-risk, delivery and pricing engines
- `ml/`: LightGBM training and inference, with scikit-learn fallbacks
- `ingestion/`: validated CSV loader
- `database/`: SQLAlchemy models and PostgreSQL schema
- `services/`: executive overview and recommendations