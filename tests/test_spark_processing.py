import pandas as pd
from pyspark.sql import Row

from dashboard.views.dataset_management import validate_nasa_raw_file
from processing.clean_data import clean_climate_dataframe
from processing.climate_analysis import (
    city_comparison,
    register_climate_view,
)
from processing.spark_session import create_spark_session, stop_spark_session
from processing.climate_analysis import (
    correlation_matrix,
    detect_rainfall_anomalies,
    monthly_climate_summary,
    rainfall_distribution,
)


def test_spark_cleaning_removes_duplicates_and_invalid_humidity():
    spark = create_spark_session("ClimateProcessingTest")
    try:
        dataframe = spark.createDataFrame(
            [
                Row(
                    date="2024-01-01",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=25.0,
                    temperature_min=18.0,
                    temperature_max=31.0,
                    humidity=60.0,
                    wind_speed=3.0,
                    rainfall=5.0,
                ),
                Row(
                    date="2024-01-01",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=25.0,
                    temperature_min=18.0,
                    temperature_max=31.0,
                    humidity=60.0,
                    wind_speed=3.0,
                    rainfall=5.0,
                ),
                Row(
                    date="2024-01-02",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=26.0,
                    temperature_min=19.0,
                    temperature_max=32.0,
                    humidity=120.0,
                    wind_speed=4.0,
                    rainfall=-1.0,
                ),
            ]
        )

        cleaned = clean_climate_dataframe(dataframe)

        assert cleaned.count() == 2
        assert cleaned.where(cleaned.rainfall < 0).count() == 0
        assert cleaned.where(cleaned.humidity > 100).count() == 0
    finally:
        stop_spark_session(spark)


def test_spark_cleaning_does_not_impute_missing_climate_values():
    spark = create_spark_session("ClimateMissingValueTest")
    try:
        dataframe = spark.createDataFrame(
            [
                Row(
                    date="2024-01-01",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=24.0,
                    humidity=60.0,
                    wind_speed=3.0,
                    rainfall=5.0,
                ),
                Row(
                    date="2024-01-02",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=None,
                    humidity=60.0,
                    wind_speed=3.0,
                    rainfall=5.0,
                )
            ]
        )

        cleaned = clean_climate_dataframe(dataframe)

        assert cleaned.count() == 2
        assert cleaned.where(cleaned.temperature.isNull()).count() == 1
    finally:
        stop_spark_session(spark)


def test_spark_validates_collected_nasa_city_dates_and_source(tmp_path):
    raw_path = tmp_path / "delhi.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "city": ["Delhi", "Delhi"],
            "latitude": [28.6139, 28.6139],
            "longitude": [77.209, 77.209],
            "temperature": [20.0, 21.0],
            "data_source": ["NASA_POWER_API", "NASA_POWER_API"],
        }
    ).to_csv(raw_path, index=False)
    spark = create_spark_session("NASACollectionValidationTest")
    try:
        rows = validate_nasa_raw_file(
            spark,
            raw_path,
            "Delhi",
            "2024-01-01",
            "2024-01-02",
        )
        assert rows == 2
    finally:
        stop_spark_session(spark)


def test_spark_sql_city_comparison():
    spark = create_spark_session("ClimateAnalysisTest")
    try:
        dataframe = spark.createDataFrame(
            [
                Row(
                    date="2024-01-01",
                    city="Delhi",
                    latitude=28.6139,
                    longitude=77.209,
                    temperature=25.0,
                    temperature_min=18.0,
                    temperature_max=31.0,
                    humidity=60.0,
                    wind_speed=3.0,
                    rainfall=5.0,
                )
            ]
        )
        register_climate_view(dataframe)

        result = city_comparison(spark).collect()

        assert result[0]["city"] == "Delhi"
        assert result[0]["record_count"] == 1
    finally:
        stop_spark_session(spark)


def test_monthly_and_yearly_analytics():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-02-01"],
            "city": ["Delhi", "Delhi", "Delhi"],
            "temperature": [20.0, 22.0, 24.0],
            "temperature_min": [15.0, 16.0, 18.0],
            "temperature_max": [25.0, 27.0, 29.0],
            "humidity": [50.0, 55.0, 60.0],
            "rainfall": [1.0, 2.0, 100.0],
        }
    )

    monthly = monthly_climate_summary(dataframe)
    distribution = rainfall_distribution(dataframe)

    assert len(monthly) == 2
    assert monthly["total_rainfall"].sum() == 103.0
    assert len(distribution) == 7


def test_correlation_and_iqr_anomaly_detection():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5),
            "temperature": [20.0, 21.0, 22.0, 23.0, 24.0],
            "humidity": [50.0, 52.0, 54.0, 56.0, 58.0],
            "wind_speed": [3.0, 3.1, 3.2, 3.3, 3.4],
            "rainfall": [0.0, 1.0, 2.0, 3.0, 50.0],
        }
    )

    correlations = correlation_matrix(dataframe)
    anomalies = detect_rainfall_anomalies(dataframe)

    assert correlations.shape == (4, 4)
    assert anomalies["anomaly"].sum() == 1
