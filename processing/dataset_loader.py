from __future__ import annotations

from pathlib import Path

import pandas as pd


SYNTHETIC_SOURCE = "SYNTHETIC_DEVELOPMENT_SAMPLE"
SOURCE_PRIORITY = {
    "NASA_POWER_API": 0,
    "USER_UPLOAD": 1,
    "UNKNOWN": 2,
    SYNTHETIC_SOURCE: 3,
}


def load_processed_climate_data(directory: Path) -> pd.DataFrame:
    directory = Path(directory)
    csv_paths = (
        [directory]
        if directory.is_file()
        else sorted(directory.rglob("*.csv"))
    )
    frames = []
    input_source_counts: dict[str, int] = {}
    for csv_path in csv_paths:
        try:
            frame = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError:
            continue
        if frame.empty:
            continue

        missing_columns = {"date", "city"}.difference(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        if "data_source" not in frame.columns:
            frame["data_source"] = "UNKNOWN"
        frame["data_source"] = (
            frame["data_source"]
            .fillna("UNKNOWN")
            .astype("string")
            .str.strip()
            .replace("", "UNKNOWN")
        )
        for source, count in frame["data_source"].value_counts().items():
            input_source_counts[str(source)] = (
                input_source_counts.get(str(source), 0) + int(count)
            )
        frame["_source_file"] = str(csv_path)
        frames.append(frame)

    if not frames:
        empty = pd.DataFrame()
        empty.attrs.update(
            {
                "input_source_counts": {},
                "loaded_source_counts": {},
                "synthetic_rows_excluded": 0,
                "invalid_key_rows_excluded": 0,
                "duplicate_city_date_rows_removed": 0,
                "input_file_count": 0,
            }
        )
        return empty

    dataframe = pd.concat(frames, ignore_index=True, sort=False)
    source_key = dataframe["data_source"].str.upper()
    synthetic_mask = source_key == SYNTHETIC_SOURCE
    synthetic_rows_excluded = int(synthetic_mask.sum()) if (~synthetic_mask).any() else 0
    if synthetic_rows_excluded:
        dataframe = dataframe.loc[~synthetic_mask].copy()

    dataframe["date"] = pd.to_datetime(dataframe["date"], errors="coerce")
    dataframe["city"] = dataframe["city"].astype("string").str.strip()
    valid_key = dataframe["date"].notna() & dataframe["city"].notna()
    valid_key &= dataframe["city"].ne("")
    invalid_key_rows_excluded = int((~valid_key).sum())
    dataframe = dataframe.loc[valid_key].copy()

    source_key = dataframe["data_source"].str.upper()
    dataframe["_source_priority"] = source_key.map(SOURCE_PRIORITY).fillna(2)
    duplicate_rows = int(
        dataframe.duplicated(subset=["city", "date"], keep="first").sum()
    )
    dataframe = (
        dataframe.sort_values(
            ["_source_priority", "_source_file", "date", "city"],
            kind="stable",
        )
        .drop_duplicates(subset=["city", "date"], keep="first")
        .sort_values(["date", "city"], kind="stable")
        .drop(columns=["_source_file", "_source_priority"])
        .reset_index(drop=True)
    )

    dataframe.attrs.update(
        {
            "input_source_counts": input_source_counts,
            "loaded_source_counts": {
                str(source): int(count)
                for source, count in dataframe["data_source"].value_counts().items()
            },
            "synthetic_rows_excluded": synthetic_rows_excluded,
            "invalid_key_rows_excluded": invalid_key_rows_excluded,
            "duplicate_city_date_rows_removed": duplicate_rows,
            "input_file_count": len(frames),
        }
    )
    return dataframe
