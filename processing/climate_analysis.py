from __future__ import annotations

import pandas as pd
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from pyspark.sql import DataFrame


def monthly_climate_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = dataframe.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    return (
        frame.groupby(["city", "month"], as_index=False)
        .agg(
            average_temperature=("temperature", "mean"),
            minimum_temperature=("temperature_min", "min"),
            maximum_temperature=("temperature_max", "max"),
            average_humidity=("humidity", "mean"),
            total_rainfall=("rainfall", lambda values: values.sum(min_count=1)),
        )
        .sort_values(["city", "month"])
    )


def yearly_rainfall_summary(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = dataframe.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["year"] = frame["date"].dt.year
    return (
        frame.groupby(["city", "year"], as_index=False)
        .agg(
            total_rainfall=("rainfall", lambda values: values.sum(min_count=1)),
            average_daily_rainfall=("rainfall", "mean"),
        )
        .sort_values(["city", "year"])
    )


def city_climate_comparison(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "city" not in dataframe:
        raise ValueError("City column is required for city-wise comparison")

    frame = dataframe.copy()
    result = (
        frame.groupby("city", as_index=False, dropna=False)
        .size()
        .rename(columns={"size": "record_count"})
    )
    for column, output_column in (
        ("temperature", "average_temperature"),
        ("humidity", "average_humidity"),
    ):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            means = frame.groupby("city", dropna=False)[column].mean()
            result[output_column] = result["city"].map(means)

    if "rainfall" in frame:
        frame["rainfall"] = pd.to_numeric(frame["rainfall"], errors="coerce")
        totals = frame.groupby("city", dropna=False)["rainfall"].sum(min_count=1)
        result["total_rainfall"] = result["city"].map(totals)
    return result.sort_values("city")


def temperature_variation_by_city(dataframe: pd.DataFrame) -> pd.DataFrame:
    if "city" not in dataframe or "temperature" not in dataframe:
        return pd.DataFrame(
            columns=[
                "city",
                "minimum_temperature",
                "maximum_temperature",
                "temperature_range",
                "temperature_std_dev",
                "temperature_observations",
            ]
        )

    frame = dataframe[["city", "temperature"]].copy()
    frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
    variation = (
        frame.dropna(subset=["city"])
        .groupby("city", as_index=False)
        .agg(
            minimum_temperature=("temperature", "min"),
            maximum_temperature=("temperature", "max"),
            temperature_std_dev=("temperature", "std"),
            temperature_observations=("temperature", "count"),
        )
    )
    variation["temperature_range"] = (
        variation["maximum_temperature"] - variation["minimum_temperature"]
    )
    return variation.sort_values("city")


def correlation_matrix(
    dataframe: pd.DataFrame,
    columns: Iterable[str] = (
        "temperature",
        "humidity",
        "wind_speed",
        "rainfall",
    ),
) -> pd.DataFrame:
    available = [column for column in columns if column in dataframe.columns]
    if len(available) < 2:
        raise ValueError("At least two numeric climate columns are required")
    return dataframe[available].corr(numeric_only=True)


def rainfall_distribution(dataframe: pd.DataFrame) -> pd.DataFrame:
    rainfall = pd.to_numeric(dataframe["rainfall"], errors="coerce").dropna()
    if rainfall.empty:
        raise ValueError("Rainfall data is empty")
    quantiles = rainfall.quantile([0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0])
    return quantiles.rename("rainfall_mm").rename_axis("quantile").reset_index()


def detect_rainfall_anomalies(
    dataframe: pd.DataFrame,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    return _detect_iqr_anomalies(dataframe, "rainfall", iqr_multiplier)


def detect_temperature_anomalies(
    dataframe: pd.DataFrame,
    iqr_multiplier: float = 1.5,
) -> pd.DataFrame:
    return _detect_iqr_anomalies(dataframe, "temperature", iqr_multiplier)


def _detect_iqr_anomalies(
    dataframe: pd.DataFrame,
    column: str,
    iqr_multiplier: float,
) -> pd.DataFrame:
    if iqr_multiplier < 0:
        raise ValueError("The IQR multiplier must be non-negative")
    frame = dataframe.copy()
    values = pd.to_numeric(frame[column], errors="coerce")

    def quantile_or_missing(group: pd.Series, quantile: float) -> float:
        if group.notna().sum() < 4:
            return float("nan")
        return float(group.quantile(quantile))

    if "city" in frame:
        lower_quartile = values.groupby(frame["city"]).transform(
            lambda group: quantile_or_missing(group, 0.25)
        )
        upper_quartile = values.groupby(frame["city"]).transform(
            lambda group: quantile_or_missing(group, 0.75)
        )
    else:
        lower_quartile = quantile_or_missing(values, 0.25)
        upper_quartile = quantile_or_missing(values, 0.75)
    iqr = upper_quartile - lower_quartile
    frame[f"{column}_lower_bound"] = lower_quartile - iqr_multiplier * iqr
    frame[f"{column}_upper_bound"] = upper_quartile + iqr_multiplier * iqr
    frame[column] = values
    frame["anomaly"] = (
        (values < frame[f"{column}_lower_bound"])
        | (values > frame[f"{column}_upper_bound"])
    ).fillna(False)
    return frame


def summarize_key_climate_insights(dataframe: pd.DataFrame) -> dict[str, object]:
    """Calculate selected-period findings from raw observations only."""
    frame = dataframe.copy()
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if "city" in frame:
        frame["city"] = frame["city"].astype("string").str.strip()
    for column in ("temperature", "humidity", "rainfall"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    result: dict[str, object] = {
        "highest_mean_temperature": None,
        "highest_cumulative_rainfall": None,
        "wettest_month": None,
        "largest_temperature_std_dev": None,
        "temperature_humidity_correlation": None,
        "rainfall_anomalies": pd.DataFrame(),
        "temperature_anomalies": pd.DataFrame(),
        "anomaly_method": (
            "City-specific Tukey 1.5×IQR bounds on selected daily observations; "
            "groups with fewer than four valid measurements are not screened."
        ),
    }

    if "city" in frame:
        comparison = city_climate_comparison(frame)
        if (
            "average_temperature" in comparison
            and comparison["average_temperature"].notna().any()
        ):
            city = comparison.loc[comparison["average_temperature"].idxmax()]
            result["highest_mean_temperature"] = {
                "city": str(city["city"]),
                "value": float(city["average_temperature"]),
            }
        if (
            "total_rainfall" in comparison
            and comparison["total_rainfall"].notna().any()
        ):
            city = comparison.loc[comparison["total_rainfall"].idxmax()]
            result["highest_cumulative_rainfall"] = {
                "city": str(city["city"]),
                "value": float(city["total_rainfall"]),
            }

        variation = temperature_variation_by_city(frame)
        valid_std = variation["temperature_std_dev"].dropna()
        if not valid_std.empty:
            city = variation.loc[valid_std.idxmax()]
            result["largest_temperature_std_dev"] = {
                "city": str(city["city"]),
                "value": float(city["temperature_std_dev"]),
                "observations": int(city["temperature_observations"]),
            }

    if {"date", "rainfall"}.issubset(frame.columns):
        monthly = frame.dropna(subset=["date"]).assign(
            _month=frame["date"].dt.to_period("M")
        )
        totals = monthly.groupby("_month")["rainfall"].sum(min_count=1).dropna()
        if not totals.empty:
            month = totals.idxmax()
            result["wettest_month"] = {
                "label": month.strftime("%B %Y"),
                "value": float(totals.loc[month]),
            }

    if {"temperature", "humidity"}.issubset(frame.columns):
        paired = frame[["temperature", "humidity"]].dropna()
        if (
            len(paired) >= 3
            and paired["temperature"].nunique() > 1
            and paired["humidity"].nunique() > 1
        ):
            coefficient = float(paired["temperature"].corr(paired["humidity"]))
            if pd.notna(coefficient):
                if abs(coefficient) < 0.1:
                    interpretation = "near-zero linear association"
                else:
                    direction = "positive" if coefficient > 0 else "negative"
                    interpretation = f"{direction} linear association"
                result["temperature_humidity_correlation"] = {
                    "coefficient": coefficient,
                    "observations": len(paired),
                    "interpretation": interpretation,
                }

    if "rainfall" in frame:
        flagged = detect_rainfall_anomalies(frame)
        result["rainfall_anomalies"] = flagged.loc[flagged["anomaly"]].copy()
    if "temperature" in frame:
        flagged = detect_temperature_anomalies(frame)
        result["temperature_anomalies"] = flagged.loc[
            flagged["anomaly"]
        ].copy()
    return result


def register_climate_view(dataframe: DataFrame, view_name: str = "climate") -> None:
    dataframe.createOrReplaceTempView(view_name)


def monthly_analysis(spark, view_name: str = "climate") -> DataFrame:
    return spark.sql(
        f"""
        SELECT
            city,
            year(date) AS year,
            month(date) AS month,
            avg(temperature) AS average_temperature,
            min(temperature_min) AS minimum_temperature,
            max(temperature_max) AS maximum_temperature,
            avg(humidity) AS average_humidity,
            sum(rainfall) AS total_rainfall,
            avg(wind_speed) AS average_wind_speed
        FROM {view_name}
        GROUP BY city, year(date), month(date)
        ORDER BY city, year, month
        """
    )


def yearly_rainfall(spark, view_name: str = "climate") -> DataFrame:
    return spark.sql(
        f"""
        SELECT
            city,
            year(date) AS year,
            sum(rainfall) AS total_rainfall,
            avg(rainfall) AS average_daily_rainfall
        FROM {view_name}
        GROUP BY city, year(date)
        ORDER BY city, year
        """
    )


def city_comparison(spark, view_name: str = "climate") -> DataFrame:
    return spark.sql(
        f"""
        SELECT
            city,
            count(*) AS record_count,
            avg(temperature) AS average_temperature,
            avg(humidity) AS average_humidity,
            sum(rainfall) AS total_rainfall
        FROM {view_name}
        GROUP BY city
        ORDER BY city
        """
    )
