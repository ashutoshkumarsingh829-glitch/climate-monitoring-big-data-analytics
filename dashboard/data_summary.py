from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd


CLIMATE_NUMERIC_COLUMNS = (
    "temperature",
    "temperature_min",
    "temperature_max",
    "humidity",
    "wind_speed",
    "rainfall",
)
COMPLETE_CLIMATE_COLUMNS = ("temperature", "humidity", "rainfall", "wind_speed")


def prepare_climate_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    frame = dataframe.copy()
    if "date" in frame:
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if "city" in frame:
        frame["city"] = frame["city"].astype("string").str.strip()
    for column in CLIMATE_NUMERIC_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def observed_climate_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Keep explicitly sourced observations; exclude unknown and synthetic rows."""
    frame = prepare_climate_dataframe(dataframe)
    if "data_source" not in frame:
        return frame.iloc[0:0].copy()
    sources = (
        frame["data_source"]
        .fillna("")
        .astype("string")
        .str.strip()
        .str.upper()
    )
    excluded_sources = {"", "UNKNOWN", "SYNTHETIC_DEVELOPMENT_SAMPLE"}
    observed = frame.loc[~sources.isin(excluded_sources)].copy()
    observed.attrs.update(frame.attrs)
    return observed


def filter_climate_dataframe(
    dataframe: pd.DataFrame,
    start_date: date,
    end_date: date,
    cities: list[str],
) -> pd.DataFrame:
    if start_date > end_date:
        raise ValueError("The start date must be on or before the end date")

    frame = prepare_climate_dataframe(dataframe)
    if not {"date", "city"}.issubset(frame.columns):
        raise ValueError("Date and city columns are required for climate filtering")

    selected = frame.loc[
        frame["date"].dt.date.between(start_date, end_date)
        & frame["city"].isin(cities)
    ].copy()
    selected.attrs.update(
        {
            "filter_start_date": start_date.isoformat(),
            "filter_end_date": end_date.isoformat(),
            "filter_cities": list(cities),
        }
    )
    return selected


def summarize_observation_coverage(dataframe: pd.DataFrame) -> dict[str, Any]:
    frame = prepare_climate_dataframe(dataframe)
    start_value = dataframe.attrs.get("filter_start_date")
    end_value = dataframe.attrs.get("filter_end_date")
    selected_cities = dataframe.attrs.get("filter_cities")

    if start_value and end_value and selected_cities is not None:
        start = pd.Timestamp(start_value).date()
        end = pd.Timestamp(end_value).date()
        cities = list(selected_cities)
    elif {"date", "city"}.issubset(frame.columns) and frame["date"].notna().any():
        start = frame["date"].min().date()
        end = frame["date"].max().date()
        cities = sorted(frame["city"].dropna().astype(str).unique())
    else:
        start = end = None
        cities = []

    expected_city_days = (
        max((end - start).days + 1, 0) * len(cities)
        if start is not None and end is not None
        else 0
    )
    valid_keys = (
        frame.dropna(subset=["date", "city"])
        if {"date", "city"}.issubset(frame.columns)
        else frame.iloc[0:0]
    )
    observed_city_days = int(valid_keys[["date", "city"]].drop_duplicates().shape[0])

    present_complete_columns = [
        column for column in COMPLETE_CLIMATE_COLUMNS if column in frame.columns
    ]
    if len(present_complete_columns) == len(COMPLETE_CLIMATE_COLUMNS):
        complete_rows = frame[present_complete_columns].notna().all(axis=1)
        complete_city_days = int(
            frame.loc[complete_rows, ["date", "city"]].dropna().drop_duplicates().shape[0]
        )
    else:
        complete_city_days = 0

    zero_rainfall_days = (
        int((frame["rainfall"].notna() & frame["rainfall"].eq(0)).sum())
        if "rainfall" in frame
        else 0
    )
    return {
        "date_start": start.isoformat() if start else None,
        "date_end": end.isoformat() if end else None,
        "cities": cities,
        "expected_city_days": expected_city_days,
        "observed_city_days": observed_city_days,
        "complete_city_days": complete_city_days,
        "missing_expected_city_days": max(expected_city_days - observed_city_days, 0),
        "incomplete_observed_city_days": max(observed_city_days - complete_city_days, 0),
        "completeness_percent": (
            100 * complete_city_days / expected_city_days
            if expected_city_days
            else None
        ),
        "missing_values": {
            column: int(frame[column].isna().sum())
            for column in COMPLETE_CLIMATE_COLUMNS
            if column in frame.columns
        },
        "zero_rainfall_days": zero_rainfall_days,
    }


def aggregate_climate_trends(
    dataframe: pd.DataFrame,
    frequency: str,
) -> pd.DataFrame:
    """Aggregate raw daily observations into non-overlapping chart intervals."""
    periods = {
        "Daily": lambda dates: dates.dt.normalize(),
        "Weekly": lambda dates: dates.dt.to_period("W-SUN").dt.start_time,
        "Monthly": lambda dates: dates.dt.to_period("M").dt.start_time,
        "Yearly": lambda dates: dates.dt.to_period("Y").dt.start_time,
    }
    if frequency not in periods:
        raise ValueError(f"Unsupported climate trend frequency: {frequency}")

    frame = prepare_climate_dataframe(dataframe)
    if not {"date", "city"}.issubset(frame.columns):
        raise ValueError("Date and city columns are required for climate trends")

    frame = frame.dropna(subset=["date", "city"])
    frame["period"] = periods[frequency](frame["date"])
    aggregations = {
        column: "mean"
        for column in ("temperature", "humidity", "wind_speed")
        if column in frame
    }
    if "rainfall" in frame:
        aggregations["rainfall"] = lambda values: values.sum(min_count=1)
    if not aggregations:
        return pd.DataFrame(columns=["period", "city"])

    return (
        frame.groupby(["period", "city"], as_index=False)
        .agg(aggregations)
        .sort_values(["period", "city"])
        .reset_index(drop=True)
    )


def format_date_coverage(
    date_start: date | datetime | str | None,
    date_end: date | datetime | str | None,
) -> str:
    if date_start is None or date_end is None:
        return "Unavailable"

    start = pd.to_datetime(date_start, errors="coerce")
    end = pd.to_datetime(date_end, errors="coerce")
    if pd.isna(start) or pd.isna(end):
        return "Unavailable"
    return f"{start:%b %d, %Y} - {end:%b %d, %Y}"


def summarize_climate_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    if dataframe.empty:
        return {
            "records": 0,
            "city_count": 0,
            "cities": [],
            "date_start": None,
            "date_end": None,
            "source_counts": {},
            "missing_values": {},
            "synthetic_rows_excluded": 0,
            "duplicate_city_date_rows_removed": 0,
        }

    dates = (
        pd.to_datetime(dataframe["date"], errors="coerce")
        if "date" in dataframe
        else pd.Series(dtype="datetime64[ns]")
    )
    cities = (
        sorted(dataframe["city"].dropna().astype(str).str.strip().unique().tolist())
        if "city" in dataframe
        else []
    )
    sources = (
        dataframe["data_source"].fillna("UNKNOWN").astype(str).value_counts()
        if "data_source" in dataframe
        else pd.Series({"UNKNOWN": len(dataframe)})
    )

    return {
        "records": len(dataframe),
        "city_count": len(cities),
        "cities": cities,
        "date_start": dates.min().date().isoformat() if dates.notna().any() else None,
        "date_end": dates.max().date().isoformat() if dates.notna().any() else None,
        "source_counts": {str(source): int(count) for source, count in sources.items()},
        "missing_values": {
            column: int(count)
            for column, count in dataframe.isna().sum().items()
            if count
        },
        "synthetic_rows_excluded": int(
            dataframe.attrs.get("synthetic_rows_excluded", 0)
        ),
        "duplicate_city_date_rows_removed": int(
            dataframe.attrs.get("duplicate_city_date_rows_removed", 0)
        ),
    }
