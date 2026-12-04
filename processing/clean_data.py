from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType


REQUIRED_COLUMNS = (
    "date",
    "city",
    "latitude",
    "longitude",
)

NUMERIC_COLUMNS = (
    "temperature",
    "temperature_max",
    "temperature_min",
    "humidity",
    "wind_speed",
    "rainfall",
)


def read_csv(spark: SparkSession, input_path: str | Path) -> DataFrame:
    path = str(input_path)
    return spark.read.option("header", "true").option("inferSchema", "true").csv(path)


def read_climate_data(
    spark: SparkSession,
    input_path: str | Path,
) -> DataFrame:
    path = str(input_path)
    if path.lower().endswith(".parquet"):
        return spark.read.parquet(path)
    return read_csv(spark, path)


def clean_climate_dataframe(dataframe: DataFrame) -> DataFrame:
    missing = set(REQUIRED_COLUMNS).difference(dataframe.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    cleaned = dataframe.dropDuplicates()
    cleaned = cleaned.withColumn("date", F.to_date(F.col("date")))
    cleaned = cleaned.withColumn("city", F.trim(F.col("city").cast("string")))
    cleaned = cleaned.withColumn("latitude", F.col("latitude").cast(DoubleType()))
    cleaned = cleaned.withColumn("longitude", F.col("longitude").cast(DoubleType()))

    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            numeric_value = F.col(column).cast(DoubleType())
            cleaned = cleaned.withColumn(
                column,
                F.when(numeric_value == -999.0, F.lit(None).cast(DoubleType()))
                .otherwise(numeric_value),
            )

    cleaned = cleaned.dropna(subset=list(REQUIRED_COLUMNS))
    cleaned = cleaned.where(F.col("city") != "")

    if "rainfall" in cleaned.columns:
        cleaned = cleaned.withColumn(
            "rainfall",
            F.when(F.col("rainfall") < 0, None).otherwise(F.col("rainfall")),
        )
    if "humidity" in cleaned.columns:
        cleaned = cleaned.withColumn(
            "humidity",
            F.when(
                (F.col("humidity") < 0) | (F.col("humidity") > 100),
                None,
            ).otherwise(F.col("humidity")),
        )

    return cleaned


def process_csv_to_outputs(
    spark: SparkSession,
    input_path: str | Path,
    csv_output_dir: str | Path,
    parquet_output_dir: str | Path | None = None,
):
    cleaned = clean_climate_dataframe(read_climate_data(spark, input_path))
    csv_output_dir = Path(csv_output_dir)
    csv_output_dir.mkdir(parents=True, exist_ok=True)

    cleaned.coalesce(1).write.mode("overwrite").option("header", "true").csv(
        str(csv_output_dir)
    )
    if parquet_output_dir is not None:
        parquet_output = Path(parquet_output_dir)
        parquet_output.mkdir(parents=True, exist_ok=True)
        cleaned.write.mode("overwrite").parquet(str(parquet_output))
    return cleaned
