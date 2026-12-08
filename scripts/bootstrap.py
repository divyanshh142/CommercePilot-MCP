"""Bootstrap script: generate sample data, ingest into DB, and train ML models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from database.connection import get_engine
from ingestion.csv_loader import ingest_directory
from ingestion.sample_generator import generate_sample_dataset
from ml.training.train_forecast import train_demand_forecast_model
from ml.training.train_return_risk import train_return_risk_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap CommercePilot DB and ML models.")
    parser.add_argument(
        "--source",
        choices=["sample", "raw_olist"],
        default="sample",
        help="Dataset source to ingest (default: sample).",
    )
    parser.add_argument(
        "--skip-ml",
        action="store_true",
        help="Skip training LightGBM demand and return-risk models.",
    )
    args = parser.parse_args()

    settings = get_settings()
    engine = get_engine()

    if args.source == "sample":
        generate_sample_dataset(output_dir=settings.sample_data_dir)
        target_dir = settings.sample_data_dir
    else:
        target_dir = settings.raw_data_dir

    ingest_res = ingest_directory(target_dir, engine=engine, replace=True)
    output: dict = {"ingestion": ingest_res}

    if not args.skip_ml:
        output["ml_training"] = {
            "demand_forecast": train_demand_forecast_model(engine=engine),
            "return_risk": train_return_risk_model(engine=engine),
        }

    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
