from datetime import date, timedelta

import pandas as pd
import pytest

from ingestion.collect_data import (
    collect_cities,
    create_development_sample,
    validate_date_range,
)
from ingestion.data_validator import clean_dataset, validate_dataset


def test_validate_dataset_reports_missing_required_columns():
    report = validate_dataset(pd.DataFrame({"city": ["Delhi"]}))

    assert not report.valid
    assert any("Missing required columns" in error for error in report.errors)


def test_clean_dataset_removes_duplicates_and_invalid_values():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "city": ["Delhi", "Delhi", "Delhi"],
            "latitude": [28.6139, 28.6139, 28.6139],
            "longitude": [77.2090, 77.2090, 77.2090],
            "temperature": [25.0, 25.0, None],
            "humidity": [60.0, 60.0, 120.0],
            "rainfall": [5.0, 5.0, -1.0],
        }
    )

    cleaned, report = clean_dataset(dataframe)

    assert len(cleaned) == 2
    assert report.valid
    assert cleaned["rainfall"].min() >= 0
    assert cleaned["humidity"].max() <= 100


def test_development_sample_is_explicitly_labeled():
    sample = create_development_sample("Bengaluru", "2024-01-01", "2024-01-03")

    assert len(sample) == 3
    assert set(sample["data_source"]) == {"SYNTHETIC_DEVELOPMENT_SAMPLE"}
    assert sample["rainfall"].min() >= 0


def test_clean_dataset_preserves_missing_climate_values():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "latitude": [28.6139],
            "longitude": [77.2090],
            "temperature": [None],
            "humidity": [60.0],
            "rainfall": [5.0],
        }
    )

    cleaned, report = clean_dataset(dataframe)

    assert pd.isna(cleaned.loc[0, "temperature"])
    assert report.missing_values == {"temperature": 1}
    assert any("not imputed" in warning for warning in report.warnings)


def test_clean_dataset_reports_invalid_required_rows():
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "not-a-date"],
            "city": ["Delhi", "Delhi"],
            "latitude": [28.6139, 28.6139],
            "longitude": [77.2090, 77.2090],
            "temperature": [20.0, 21.0],
        }
    )

    cleaned, report = clean_dataset(dataframe)

    assert len(cleaned) == 1
    assert report.invalid_rows_removed == 1


def test_collection_refuses_to_overwrite_an_existing_dataset(tmp_path):
    existing = tmp_path / "delhi_2024-01-01_2024-01-02.csv"
    existing.write_text("preserve this dataset", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        collect_cities(
            ["Delhi"],
            "2024-01-01",
            "2024-01-02",
            output_dir=tmp_path,
        )

    assert existing.read_text(encoding="utf-8") == "preserve this dataset"


def test_collection_rejects_duplicate_city_requests_before_writing(tmp_path):
    with pytest.raises(ValueError, match="duplicate entries"):
        collect_cities(
            ["Delhi", "Delhi"],
            "2024-01-01",
            "2024-01-02",
            output_dir=tmp_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_nasa_collection_date_range_accepts_supported_historical_period():
    assert validate_date_range("1981-01-01", "2024-12-31") == (
        "1981-01-01",
        "2024-12-31",
    )


def test_nasa_collection_rejects_unsupported_or_reversed_dates():
    with pytest.raises(ValueError, match="starts on 1981-01-01"):
        validate_date_range("1980-12-31", "1981-01-01")
    with pytest.raises(ValueError, match="on or before"):
        validate_date_range("2024-02-01", "2024-01-01")
    future = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="future"):
        validate_date_range("2024-01-01", future)


def test_collection_preserves_existing_nasa_city_days_without_duplicate_rows(
    tmp_path,
    monkeypatch,
):
    from ingestion import collect_data

    fetched = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=3),
            "city": ["Delhi"] * 3,
            "temperature": [20.0, 21.0, 22.0],
            "data_source": ["NASA_POWER_API"] * 3,
        }
    )
    existing = pd.DataFrame(
        {
            "date": ["2024-01-02"],
            "city": ["Delhi"],
            "data_source": ["NASA_POWER_API"],
        }
    )
    monkeypatch.setattr(collect_data, "fetch_nasa_power", lambda *args: fetched)

    paths = collect_cities(
        ["Delhi"],
        "2024-01-01",
        "2024-01-03",
        output_dir=tmp_path,
        existing_records=existing,
    )

    saved = pd.read_csv(paths[0])
    assert saved["date"].tolist() == ["2024-01-01", "2024-01-03"]
    assert not saved.duplicated(["city", "date"]).any()
