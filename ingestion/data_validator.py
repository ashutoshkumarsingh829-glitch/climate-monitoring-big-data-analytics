from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "date",
    "city",
    "latitude",
    "longitude",
}

CLIMATE_COLUMNS = {
    "temperature",
    "temperature_max",
    "temperature_min",
    "humidity",
    "wind_speed",
    "rainfall",
}


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    total_rows: int
    duplicate_rows_removed: int
    missing_values: dict[str, int]
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    invalid_rows_removed: int = 0


def validate_dataset(
    dataframe: pd.DataFrame,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
) -> ValidationReport:
    missing_columns = sorted(set(required_columns).difference(dataframe.columns))
    missing_values = {
        column: int(dataframe[column].isna().sum())
        for column in dataframe.columns
        if dataframe[column].isna().sum() > 0
    }
    duplicate_count = int(dataframe.duplicated().sum())
    errors = []
    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}")
    if dataframe.empty:
        errors.append("Dataset is empty")

    warnings: list[str] = []
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate rows will be removed")
    if missing_values:
        warnings.append(
            "Missing values found: "
            + ", ".join(f"{column}={count}" for column, count in missing_values.items())
        )

    valid = not errors
    return ValidationReport(
        valid=valid,
        total_rows=len(dataframe),
        duplicate_rows_removed=duplicate_count,
        missing_values=missing_values,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def clean_dataset(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]:
    report = validate_dataset(dataframe)
    if not report.valid:
        raise ValueError("; ".join(report.errors))

    cleaned = dataframe.copy().drop_duplicates()
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["city"] = cleaned["city"].astype("string").str.strip()
    cleaned["latitude"] = pd.to_numeric(cleaned["latitude"], errors="coerce")
    cleaned["longitude"] = pd.to_numeric(cleaned["longitude"], errors="coerce")

    for column in CLIMATE_COLUMNS.intersection(cleaned.columns):
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if "rainfall" in cleaned.columns:
        cleaned.loc[cleaned["rainfall"] < 0, "rainfall"] = np.nan
    if "humidity" in cleaned.columns:
        cleaned.loc[
            (cleaned["humidity"] < 0) | (cleaned["humidity"] > 100),
            "humidity",
        ] = np.nan

    rows_before_required_fields = len(cleaned)
    cleaned = cleaned.dropna(subset=["date", "city", "latitude", "longitude"])
    cleaned = cleaned.loc[cleaned["city"].ne("")]
    invalid_rows_removed = rows_before_required_fields - len(cleaned)
    remaining_missing = {
        column: int(count)
        for column, count in cleaned.isna().sum().items()
        if count
    }

    warnings = list(report.warnings)
    if invalid_rows_removed:
        warnings.append(
            f"{invalid_rows_removed} rows with invalid date, city, or coordinates were removed"
        )
    if remaining_missing:
        warnings.append(
            "Missing climate values remain and were not imputed: "
            + ", ".join(
                f"{column}={count}" for column, count in remaining_missing.items()
            )
        )

    final_report = ValidationReport(
        valid=True,
        total_rows=report.total_rows,
        duplicate_rows_removed=report.duplicate_rows_removed,
        missing_values=remaining_missing,
        errors=(),
        warnings=tuple(warnings),
        invalid_rows_removed=invalid_rows_removed,
    )
    return cleaned.reset_index(drop=True), final_report
