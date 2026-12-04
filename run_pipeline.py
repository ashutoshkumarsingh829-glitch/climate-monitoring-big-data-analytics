from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from config.settings import PREDICTION_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from ingestion.collect_data import collect_cities, SUPPORTED_CITIES, validate_date_range
from processing.spark_session import create_spark_session, stop_spark_session
from processing.clean_data import process_csv_to_outputs
from prediction.train_model import load_processed_csv_files, train_rainfall_model
from processing.dataset_loader import load_processed_climate_data
from storage.hdfs_manager import HDFSManager


PROJECT_ROOT = Path(__file__).resolve().parent


def run_pipeline(
    cities,
    start_date: str,
    end_date: str,
    development_sample: bool,
    upload_to_hdfs: bool,
) -> dict:
    start_date, end_date = validate_date_range(start_date, end_date)
    if not cities:
        raise ValueError("At least one city must be selected")
    existing = load_processed_climate_data(PROCESSED_DATA_DIR)
    raw_files = []
    skipped_cities = []
    collection_failures = []
    for city in cities:
        raw_path = RAW_DATA_DIR / (
            f"{city.lower().replace(' ', '_')}_{start_date}_{end_date}.csv"
        )
        if raw_path.exists():
            raw_files.append(raw_path)
            continue
        city_history = (
            existing.loc[existing["city"].astype(str) == city]
            if "city" in existing and not development_sample
            else pd.DataFrame()
        )
        if "data_source" in city_history:
            city_history = city_history.loc[
                city_history["data_source"].astype(str).str.upper()
                == "NASA_POWER_API"
            ]
        existing_dates = (
            set(
                pd.to_datetime(city_history["date"], errors="coerce")
                .dropna()
                .dt.strftime("%Y-%m-%d")
            )
            if "date" in city_history
            else set()
        )
        expected_dates = set(
            pd.date_range(start_date, end_date, freq="D").strftime("%Y-%m-%d")
        )
        if expected_dates.issubset(existing_dates):
            skipped_cities.append(city)
            continue
        try:
            collected = collect_cities(
                cities=[city],
                start_date=start_date,
                end_date=end_date,
                output_dir=RAW_DATA_DIR,
                use_development_sample=development_sample,
                existing_records=None if development_sample else existing,
            )
        except (OSError, ValueError) as error:
            collection_failures.append(f"{city}: {error}")
            continue
        if collected:
            raw_files.extend(collected)
        else:
            collection_failures.append(
                f"{city}: NASA POWER returned no new rows for the uncovered dates."
            )

    spark = create_spark_session("ClimateEndToEndPipeline")
    processed_count = 0
    reused_processed_count = 0
    input_count = 0
    processing_started = time.perf_counter()
    try:
        for raw_file in raw_files:
            stem = raw_file.stem
            csv_output = PROCESSED_DATA_DIR / f"{stem}_csv"
            parquet_output = PROCESSED_DATA_DIR / f"{stem}_parquet"
            if csv_output.exists() or parquet_output.exists():
                if csv_output.exists() and parquet_output.exists():
                    input_count += (
                        spark.read.option("header", "true")
                        .option("inferSchema", "true")
                        .csv(str(raw_file))
                        .count()
                    )
                    reused_processed_count += (
                        spark.read.option("header", "true")
                        .csv(str(csv_output))
                        .count()
                    )
                    continue
                raise FileExistsError(
                    f"Refusing to overwrite partial Spark outputs for {raw_file}"
                )
            input_count += (
                spark.read.option("header", "true")
                .option("inferSchema", "true")
                .csv(str(raw_file))
                .count()
            )
            cleaned = process_csv_to_outputs(
                spark,
                raw_file,
                csv_output,
                parquet_output,
            )
            processed_count += cleaned.count()
    finally:
        stop_spark_session(spark)
    elapsed_seconds = time.perf_counter() - processing_started

    dataframe = load_processed_csv_files(PROCESSED_DATA_DIR)
    _, metrics = train_rainfall_model(dataframe)

    hdfs_result = None
    if upload_to_hdfs:
        manager = HDFSManager(timeout=5)
        status = manager.status()
        hdfs_result = {
            "connected": status.connected,
            "message": status.message,
        }
        if status.connected:
            directories = manager.create_directories()
            failed_directories = [
                directory for directory, created in directories.items() if not created
            ]
            hdfs_result["directories"] = directories
            if failed_directories:
                hdfs_result["message"] = (
                    "HDFS uploads were not attempted because directory creation "
                    "failed for: " + ", ".join(failed_directories)
                )
            else:
                hdfs_result["uploads"] = [
                    manager.upload_file(raw_file, "/climate/raw")
                    for raw_file in raw_files
                ]

    return {
        "raw_files": [str(path) for path in raw_files],
        "input_records": input_count,
        "processed_records": processed_count,
        "previously_processed_records_reused": reused_processed_count,
        "processing_elapsed_seconds": elapsed_seconds,
        "skipped_cities_already_covered": skipped_cities,
        "collection_failures": collection_failures,
        "mae": metrics.mae,
        "rmse": metrics.rmse,
        "r2": metrics.r2,
        "hdfs": hdfs_result,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the climate data pipeline")
    parser.add_argument("--cities", nargs="+", choices=SUPPORTED_CITIES)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--development-sample", action="store_true")
    parser.add_argument("--upload-to-hdfs", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.development_sample:
        print(
            f"NASA POWER will be queried for uncovered city-days from "
            f"{args.start_date} through {args.end_date}; already-covered days "
            "will not be duplicated."
        )
    result = run_pipeline(
        cities=args.cities or SUPPORTED_CITIES,
        start_date=args.start_date,
        end_date=args.end_date,
        development_sample=args.development_sample,
        upload_to_hdfs=args.upload_to_hdfs,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
