from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import NASA_POWER_API_URL, RAW_DATA_DIR, SUPPORTED_CITIES


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
LOGGER = logging.getLogger(__name__)

CITY_COORDINATES = {
    "Bengaluru": (12.9716, 77.5946),
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Hyderabad": (17.3850, 78.4867),
}

NASA_PARAMETERS = "T2M,T2M_MAX,T2M_MIN,RH2M,WS2M,PRECTOTCORR"
NASA_POWER_START_DATE = date(1981, 1, 1)


def validate_date_range(start_date: str, end_date: str) -> tuple[str, str]:
    try:
        start = date.fromisoformat(str(start_date))
        end = date.fromisoformat(str(end_date))
    except ValueError as error:
        raise ValueError("Dates must use the YYYY-MM-DD format") from error

    if start < NASA_POWER_START_DATE:
        raise ValueError("NASA POWER daily data starts on 1981-01-01")
    if end > datetime.now().date():
        raise ValueError("The end date cannot be in the future")
    if start > end:
        raise ValueError("The start date must be on or before the end date")
    return start.isoformat(), end.isoformat()


def fetch_nasa_power(
    city: str,
    start_date: str,
    end_date: str,
    timeout: int = 30,
) -> pd.DataFrame:
    if city not in CITY_COORDINATES:
        raise ValueError(
            f"Unsupported city '{city}'. Choose one of: {', '.join(SUPPORTED_CITIES)}"
        )
    start_date, end_date = validate_date_range(start_date, end_date)

    latitude, longitude = CITY_COORDINATES[city]
    params = {
        "parameters": NASA_PARAMETERS,
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_date.replace("-", ""),
        "end": end_date.replace("-", ""),
        "format": "JSON",
    }

    response = requests.get(NASA_POWER_API_URL, params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    parameters = payload.get("properties", {}).get("parameter", {})
    if not parameters:
        raise ValueError("NASA POWER returned no climate parameters")

    if "PRECTOTCORR" not in parameters:
        raise ValueError("NASA POWER response did not include rainfall")

    dates = sorted(parameters["PRECTOTCORR"].keys())
    rows = []
    for date_key in dates:
        def numeric_parameter(name: str) -> float:
            value = parameters.get(name, {}).get(date_key)
            if value is None:
                return np.nan
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                return np.nan
            if not np.isfinite(numeric_value) or numeric_value == -999.0:
                return np.nan
            return numeric_value

        rows.append(
            {
                "date": pd.to_datetime(date_key, format="%Y%m%d"),
                "city": city,
                "latitude": latitude,
                "longitude": longitude,
                "temperature": numeric_parameter("T2M"),
                "temperature_max": numeric_parameter("T2M_MAX"),
                "temperature_min": numeric_parameter("T2M_MIN"),
                "humidity": numeric_parameter("RH2M"),
                "wind_speed": numeric_parameter("WS2M"),
                "rainfall": numeric_parameter("PRECTOTCORR"),
            }
        )

    dataframe = pd.DataFrame(rows)
    if not dataframe.empty:
        requested_start = pd.Timestamp(start_date)
        requested_end = pd.Timestamp(end_date)
        if not dataframe["date"].between(requested_start, requested_end).all():
            raise ValueError("NASA POWER returned observations outside the requested dates")
        if dataframe["date"].duplicated().any():
            raise ValueError("NASA POWER returned duplicate city/date observations")
    dataframe["data_source"] = "NASA_POWER_API"
    return dataframe


def create_development_sample(
    city: str,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> pd.DataFrame:
    if city not in CITY_COORDINATES:
        raise ValueError(f"Unsupported city '{city}'")

    latitude, longitude = CITY_COORDINATES[city]
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    rng = np.random.default_rng(seed)
    city_offset = SUPPORTED_CITIES.index(city) * 0.35
    day_number = np.arange(len(dates))
    seasonal = np.sin(2 * np.pi * day_number / 365.25)

    rainfall = np.maximum(
        rng.gamma(shape=1.1, scale=5.0, size=len(dates))
        * (1 + 0.35 * (seasonal + 1)),
        0,
    )
    rainfall[rng.random(len(dates)) < 0.58] = 0

    dataframe = pd.DataFrame(
        {
            "date": dates,
            "city": city,
            "latitude": latitude,
            "longitude": longitude,
            "temperature": 24.0 + city_offset + 5.0 * seasonal + rng.normal(0, 1.0, len(dates)),
            "temperature_max": 30.0 + city_offset + 5.0 * seasonal + rng.normal(0, 1.2, len(dates)),
            "temperature_min": 19.0 + city_offset + 4.0 * seasonal + rng.normal(0, 1.0, len(dates)),
            "humidity": np.clip(65 + 12 * seasonal + rng.normal(0, 5.0, len(dates)), 20, 100),
            "wind_speed": np.clip(3.0 + rng.normal(0, 1.0, len(dates)), 0, None),
            "rainfall": rainfall,
            "data_source": "SYNTHETIC_DEVELOPMENT_SAMPLE",
        }
    )
    return dataframe


def collect_cities(
    cities: Iterable[str],
    start_date: str,
    end_date: str,
    output_dir: Path = RAW_DATA_DIR,
    use_development_sample: bool = False,
    existing_records: pd.DataFrame | None = None,
) -> list[Path]:
    city_list = list(cities)
    if len(city_list) != len(set(city_list)):
        raise ValueError("City list contains duplicate entries")
    if not city_list:
        raise ValueError("At least one city must be selected")
    invalid_cities = sorted(set(city_list).difference(CITY_COORDINATES))
    if invalid_cities:
        raise ValueError(
            f"Unsupported cities: {', '.join(invalid_cities)}. "
            f"Choose from: {', '.join(SUPPORTED_CITIES)}"
        )
    start_date, end_date = validate_date_range(start_date, end_date)
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_files = [
        output_dir / f"{city.lower().replace(' ', '_')}_{start_date}_{end_date}.csv"
        for city in city_list
        if (output_dir / f"{city.lower().replace(' ', '_')}_{start_date}_{end_date}.csv").exists()
    ]
    if existing_files:
        raise FileExistsError(
            "Refusing to overwrite existing climate datasets: "
            + ", ".join(str(path) for path in existing_files)
        )

    saved_files: list[Path] = []

    for city in city_list:
        try:
            if use_development_sample:
                raise requests.RequestException("Development sample requested")
            dataframe = fetch_nasa_power(city, start_date, end_date)
        except (requests.RequestException, ValueError) as error:
            LOGGER.warning("Collection unavailable for %s: %s", city, error)
            if not use_development_sample:
                LOGGER.warning(
                    "Use --development-sample to create an explicitly labeled synthetic dataset"
                )
                continue
            dataframe = create_development_sample(city, start_date, end_date)

        if existing_records is not None and not existing_records.empty:
            existing = existing_records.copy()
            if {"date", "city"}.issubset(existing.columns):
                if "data_source" in existing:
                    existing = existing.loc[
                        existing["data_source"].astype(str).str.upper()
                        == "NASA_POWER_API"
                    ]
                existing_dates = pd.to_datetime(existing["date"], errors="coerce")
                existing_keys = set(
                    zip(
                        existing["city"].astype(str).str.strip(),
                        existing_dates.dt.strftime("%Y-%m-%d"),
                    )
                )
                keys = list(
                    zip(
                        dataframe["city"].astype(str).str.strip(),
                        pd.to_datetime(dataframe["date"]).dt.strftime("%Y-%m-%d"),
                    )
                )
                dataframe = dataframe.loc[
                    [key not in existing_keys for key in keys]
                ].copy()
                if dataframe.empty:
                    LOGGER.info(
                        "All requested observations for %s already exist; "
                        "no duplicate rows were saved",
                        city,
                    )
                    continue

        safe_city = city.lower().replace(" ", "_")
        filename = f"{safe_city}_{start_date}_{end_date}.csv"
        output_path = output_dir / filename
        dataframe.to_csv(output_path, index=False, mode="x")
        LOGGER.info("Saved %d records to %s", len(dataframe), output_path)
        saved_files.append(output_path)

    return saved_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect climate observations")
    parser.add_argument("--cities", nargs="+", choices=SUPPORTED_CITIES)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument(
        "--development-sample",
        action="store_true",
        help="Create explicitly labeled synthetic data instead of calling NASA POWER",
    )
    parser.add_argument("--output-dir", type=Path, default=RAW_DATA_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cities = args.cities or SUPPORTED_CITIES
    saved_files = collect_cities(
        cities=cities,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=args.output_dir,
        use_development_sample=args.development_sample,
    )
    if not saved_files:
        LOGGER.error("No climate datasets were collected")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
