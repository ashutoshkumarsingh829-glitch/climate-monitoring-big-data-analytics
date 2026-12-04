from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys

from pyspark.sql import DataFrame, SparkSession

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import HDFS_NAMENODE_RPC_URL, HDFS_USER
from processing.clean_data import clean_climate_dataframe
from processing.spark_session import create_spark_session, stop_spark_session


REQUIRED_AGGREGATION_COLUMNS = {
    "temperature",
    "temperature_min",
    "temperature_max",
    "humidity",
    "wind_speed",
    "rainfall",
}


@dataclass(frozen=True)
class HDFSPipelineResult:
    input_path: str
    output_path: str
    input_rows: int
    cleaned_rows: int
    aggregate_rows: int
    verified_rows: int
    roundtrip_matches: bool


def qualify_hdfs_path(namenode_rpc_url: str, hdfs_path: str) -> str:
    if hdfs_path.startswith("hdfs://"):
        return hdfs_path
    return f"{namenode_rpc_url.rstrip('/')}/{hdfs_path.lstrip('/')}"


def aggregate_monthly_climate(spark: SparkSession, cleaned: DataFrame) -> DataFrame:
    missing = REQUIRED_AGGREGATION_COLUMNS.difference(cleaned.columns)
    if missing:
        raise ValueError(
            f"Missing climate columns for aggregation: {', '.join(sorted(missing))}"
        )

    cleaned.createOrReplaceTempView("hdfs_climate_records")
    return spark.sql(
        """
        SELECT
            city,
            trunc(date, 'month') AS month,
            count(*) AS record_count,
            avg(temperature) AS average_temperature,
            min(temperature_min) AS minimum_temperature,
            max(temperature_max) AS maximum_temperature,
            avg(humidity) AS average_humidity,
            avg(wind_speed) AS average_wind_speed,
            sum(rainfall) AS total_rainfall
        FROM hdfs_climate_records
        GROUP BY city, trunc(date, 'month')
        ORDER BY city, month
        """
    )


def process_hdfs_csv(
    spark: SparkSession,
    input_path: str,
    output_path: str,
    namenode_rpc_url: str = HDFS_NAMENODE_RPC_URL,
) -> HDFSPipelineResult:
    hdfs_input = qualify_hdfs_path(namenode_rpc_url, input_path)
    hdfs_output = qualify_hdfs_path(namenode_rpc_url, output_path)

    source = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .csv(hdfs_input)
    )
    source.cache()
    cleaned = None
    aggregate = None
    try:
        input_rows = source.count()
        cleaned = clean_climate_dataframe(source).cache()
        cleaned_rows = cleaned.count()
        if cleaned_rows == 0:
            raise ValueError(f"No valid climate records found in {hdfs_input}")

        aggregate = aggregate_monthly_climate(spark, cleaned).cache()
        expected_rows = aggregate.collect()
        aggregate_rows = len(expected_rows)
        if aggregate_rows == 0:
            raise ValueError(
                f"Spark SQL produced no monthly aggregates for {hdfs_input}"
            )

        aggregate.write.mode("errorifexists").parquet(hdfs_output)
        verified_rows_data = spark.read.parquet(hdfs_output).collect()
        verified_rows = len(verified_rows_data)
        if verified_rows != aggregate_rows:
            raise RuntimeError(
                f"HDFS Parquet verification failed: wrote {aggregate_rows} rows "
                f"but read back {verified_rows}"
            )

        missing_rows = Counter(expected_rows) - Counter(verified_rows_data)
        unexpected_rows = Counter(verified_rows_data) - Counter(expected_rows)
        if missing_rows or unexpected_rows:
            raise RuntimeError(
                "HDFS Parquet content verification failed: "
                f"{sum(missing_rows.values())} aggregate rows missing and "
                f"{sum(unexpected_rows.values())} unexpected rows read back"
            )
    finally:
        if aggregate is not None:
            aggregate.unpersist()
        if cleaned is not None:
            cleaned.unpersist()
        source.unpersist()

    return HDFSPipelineResult(
        input_path=hdfs_input,
        output_path=hdfs_output,
        input_rows=input_rows,
        cleaned_rows=cleaned_rows,
        aggregate_rows=aggregate_rows,
        verified_rows=verified_rows,
        roundtrip_matches=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read climate CSV from HDFS, aggregate with Spark SQL, and write Parquet"
    )
    parser.add_argument(
        "--input",
        default="/climate/raw/bengaluru_nasa_power_2024-01-01_2024-01-10.csv",
        help="HDFS path to a climate CSV file",
    )
    parser.add_argument(
        "--output",
        help="New HDFS output path; existing paths are never overwritten",
    )
    args = parser.parse_args()

    output_path = args.output or (
        "/climate/processed/bengaluru_monthly_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + ".parquet"
    )

    spark = create_spark_session(
        "ClimateHDFSProcessing",
        hdfs_namenode_rpc_url=HDFS_NAMENODE_RPC_URL,
        hdfs_user=HDFS_USER,
    )
    try:
        result = process_hdfs_csv(
            spark,
            input_path=args.input,
            output_path=output_path,
        )
        print(json.dumps(asdict(result), indent=2))
    finally:
        stop_spark_session(spark)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
