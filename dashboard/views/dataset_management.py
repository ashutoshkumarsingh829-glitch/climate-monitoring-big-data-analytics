import re
import time
import uuid
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from config.deployment import COMMUNITY_CLOUD
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, SUPPORTED_CITIES
from ingestion.data_validator import clean_dataset
from ingestion.collect_data import collect_cities, validate_date_range
from dashboard.data_summary import (
    format_date_coverage,
    summarize_climate_dataframe,
)
from storage.hdfs_manager import HDFSManager

try:
    from py4j.protocol import Py4JError
    from pyspark.errors import PySparkException
    from pyspark.sql import functions as F
    from processing.clean_data import process_csv_to_outputs
    from processing.spark_session import create_spark_session, stop_spark_session
except ModuleNotFoundError as error:
    if error.name not in {"py4j", "pyspark"}:
        raise
    SPARK_AVAILABLE = False
else:
    SPARK_AVAILABLE = True


def validate_nasa_raw_file(
    spark,
    raw_path: Path,
    city: str,
    start_date: str,
    end_date: str,
) -> int:
    if not SPARK_AVAILABLE:
        raise RuntimeError("NASA validation requires the local PySpark runtime.")

    raw = spark.read.option("header", "true").option("inferSchema", "true").csv(
        str(raw_path)
    )
    required = {"date", "city", "latitude", "longitude", "data_source"}
    missing_columns = required.difference(raw.columns)
    if missing_columns:
        raise ValueError(
            "Collected dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    date_column = F.to_date(F.col("date"))
    stats = raw.agg(
        F.count("*").alias("records"),
        F.countDistinct(F.struct(F.trim(F.col("city")), date_column)).alias(
            "unique_city_days"
        ),
        F.min(date_column).alias("first_date"),
        F.max(date_column).alias("last_date"),
        F.countDistinct("data_source").alias("source_count"),
        F.min("data_source").alias("source"),
        F.count(F.when(date_column.isNull(), 1)).alias("invalid_dates"),
        F.count(
            F.when(
                F.col("city").isNull() | (F.trim(F.col("city")) == ""),
                1,
            )
        ).alias("invalid_cities"),
    ).first()
    cities = {
        row["city"].strip()
        for row in raw.select(F.trim(F.col("city")).alias("city"))
        .distinct()
        .collect()
        if row["city"]
    }
    if stats["records"] == 0:
        raise ValueError("NASA POWER returned no observations for this city and range")
    if cities != {city}:
        raise ValueError(
            f"Collected city values {sorted(cities)} do not match requested city {city}"
        )
    if stats["invalid_dates"]:
        raise ValueError(
            f"Collected dataset contains {stats['invalid_dates']} invalid date rows"
        )
    if stats["invalid_cities"]:
        raise ValueError(
            f"Collected dataset contains {stats['invalid_cities']} invalid city rows"
        )
    if stats["unique_city_days"] != stats["records"]:
        raise ValueError("Collected dataset contains duplicate city/date observations")
    if stats["source_count"] != 1 or stats["source"] != "NASA_POWER_API":
        raise ValueError("Collected dataset is not consistently labeled NASA_POWER_API")
    if (
        str(stats["first_date"]) < start_date
        or str(stats["last_date"]) > end_date
    ):
        raise ValueError("Collected observations fall outside the requested date range")
    return int(stats["records"])


def _render_field_profile(dataframe: pd.DataFrame) -> None:
    st.subheader("Field profile")
    profile_rows = []
    for column in dataframe.columns:
        description = {
            "date": "Observation date",
            "city": "City identifier",
            "latitude": "Latitude (degrees)",
            "longitude": "Longitude (degrees)",
            "temperature": "Daily mean air temperature (°C)",
            "temperature_min": "Daily minimum air temperature (°C)",
            "temperature_max": "Daily maximum air temperature (°C)",
            "humidity": "Relative humidity (%)",
            "wind_speed": "Wind speed (m/s)",
            "rainfall": "Daily rainfall (mm)",
            "data_source": "Source label",
        }.get(column, "Additional dataset field")
        profile_rows.append(
            {
                "Field": column,
                "Meaning": description,
                "Type": str(dataframe[column].dtype),
                "Missing": int(dataframe[column].isna().sum()),
            }
        )
    st.dataframe(profile_rows, use_container_width=True, hide_index=True)


def _render_cloud_upload() -> None:
    st.subheader("Validate a climate CSV")
    st.caption(
        "Uploads are validated in memory in this public deployment. The runtime "
        "filesystem is temporary; download validated data to keep a copy."
    )
    uploaded = st.file_uploader("Upload climate CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        candidate = pd.read_csv(uploaded)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        st.error(f"Could not parse uploaded CSV: {error}")
        return

    st.write(
        {
            "Input rows": len(candidate),
            "Columns": len(candidate.columns),
            "Duplicate rows": int(candidate.duplicated().sum()),
        }
    )
    try:
        cleaned, report = clean_dataset(candidate)
    except ValueError as error:
        st.error(f"Dataset validation failed: {error}")
        return
    if report.warnings:
        for warning in report.warnings:
            st.warning(warning)
    validation_metrics = st.columns(3)
    validation_metrics[0].metric("Valid rows", f"{len(cleaned):,}")
    validation_metrics[1].metric(
        "Duplicate rows removed",
        f"{report.duplicate_rows_removed:,}",
    )
    validation_metrics[2].metric(
        "Invalid-key rows removed",
        f"{report.invalid_rows_removed:,}",
    )
    if report.missing_values:
        st.warning(
            "Missing values are preserved, not imputed: "
            + ", ".join(
                f"{column}={count}"
                for column, count in report.missing_values.items()
            )
        )
    if not report.valid or cleaned.empty:
        st.error("This file has no valid climate rows to download.")
        return

    cleaned["data_source"] = "USER_UPLOAD"
    st.dataframe(cleaned.head(20), use_container_width=True)
    st.download_button(
        "Download validated CSV",
        cleaned.to_csv(index=False),
        file_name="uploaded_climate_cleaned.csv",
        mime="text/csv",
    )


def render(dataframe: pd.DataFrame) -> None:
    st.title("Dataset Management")
    summary = summarize_climate_dataframe(dataframe)
    st.caption(
        "Inspect the analysis dataset, validate uploaded data and review its "
        "source and completeness."
    )
    st.caption(
        f"Dashboard source: {summary['records']:,} observations across "
        f"{summary['city_count']} cities, "
        f"{format_date_coverage(summary['date_start'], summary['date_end'])}."
    )
    source_label = ", ".join(
        f"{source} ({count:,})"
        for source, count in sorted(summary["source_counts"].items())
    )
    dataset_metrics = st.columns(4)
    dataset_metrics[0].metric("Daily records", f"{summary['records']:,}")
    dataset_metrics[1].metric("Cities", summary["city_count"])
    dataset_metrics[2].metric("Fields", len(dataframe.columns))
    dataset_metrics[3].metric(
        "Duplicate city/date keys",
        (
            f"{int(dataframe.duplicated(['city', 'date']).sum()):,}"
            if {"city", "date"}.issubset(dataframe.columns)
            else "Unavailable"
        ),
    )
    st.write(f"**Dataset source:** {source_label or 'Unknown'}")
    st.write("**Cities:** " + (", ".join(summary["cities"]) or "Unavailable"))
    if "date" in dataframe:
        dates = pd.to_datetime(dataframe["date"], errors="coerce")
        if dates.notna().any():
            st.write(
                f"**Observation window:** {format_date_coverage(dates.min(), dates.max())}"
            )
    if summary["synthetic_rows_excluded"]:
        st.info(
            f"{summary['synthetic_rows_excluded']:,} legacy synthetic rows are "
            "excluded from analysis while genuine observations are available."
        )
    if summary["missing_values"]:
        st.warning(
            "Missing fields in the active dataset: "
            + ", ".join(
                f"{column} ({count:,})"
                for column, count in summary["missing_values"].items()
            )
        )
    else:
        st.success("No missing values were found in the active dashboard dataset.")

    if COMMUNITY_CLOUD:
        st.info(
            "NASA POWER collection, local Spark processing, local file writes and "
            "HDFS uploads are available only in the local Docker/Hadoop setup. "
            "They are not connected to this public deployment."
        )
        _render_field_profile(dataframe)
        _render_cloud_upload()
        return

    manager = HDFSManager(timeout=5)
    hdfs_status = manager.status()
    if not SPARK_AVAILABLE:
        st.warning(
            "Install requirements-local.txt to enable NASA collection and local "
            "Spark processing."
        )

    st.subheader("Collect historical NASA POWER observations")
    st.caption(
        "Collection is separate from dashboard date filters. Select a historical "
        "range and cities to fetch genuine daily data; existing city/date records "
        "are retained and not duplicated."
    )
    today = date.today()
    loaded_dates = (
        pd.to_datetime(dataframe["date"], errors="coerce").dropna()
        if "date" in dataframe
        else pd.Series(dtype="datetime64[ns]")
    )
    default_start = (
        max(loaded_dates.min().date(), date(1981, 1, 1))
        if not loaded_dates.empty
        else date(2024, 1, 1)
    )
    default_end = min(loaded_dates.max().date(), today) if not loaded_dates.empty else min(
        date(2024, 12, 31), today
    )
    if default_start > default_end:
        default_start = default_end

    with st.expander("Historical data collection", expanded=False):
        collection_cities = st.multiselect(
            "Cities to collect",
            options=list(SUPPORTED_CITIES),
            default=list(SUPPORTED_CITIES),
            key="nasa_collection_cities",
        )
        collection_dates = st.date_input(
            "NASA POWER collection date range",
            value=(default_start, default_end),
            min_value=date(1981, 1, 1),
            max_value=today,
            key="nasa_collection_dates",
        )
        upload_collection_to_hdfs = st.checkbox(
            "Upload newly collected raw files to HDFS",
            value=False,
            key="nasa_collection_hdfs",
        )
        if isinstance(collection_dates, (tuple, list)):
            if len(collection_dates) == 2:
                collection_start, collection_end = collection_dates
            elif len(collection_dates) == 1:
                collection_start = collection_end = collection_dates[0]
            else:
                collection_start = collection_end = None
        else:
            collection_start = collection_end = collection_dates

        if st.button(
            "Fetch and Spark-process selected dates",
            key="collect_nasa_data",
            disabled=not SPARK_AVAILABLE,
        ):
            if not collection_cities:
                st.error("Select at least one city before starting collection.")
            elif collection_start is None or collection_end is None:
                st.error("Select both a start date and an end date.")
            else:
                try:
                    start_text, end_text = validate_date_range(
                        collection_start.isoformat(),
                        collection_end.isoformat(),
                    )
                except ValueError as error:
                    st.error(f"Invalid NASA POWER date range: {error}")
                else:
                    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
                    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
                    raw_files: list[tuple[str, Path, bool]] = []
                    failures: list[str] = []
                    already_covered = []
                    for city in collection_cities:
                        stem = city.lower().replace(" ", "_")
                        raw_path = RAW_DATA_DIR / (
                            f"{stem}_{start_text}_{end_text}.csv"
                        )
                        if raw_path.exists():
                            raw_files.append((city, raw_path, False))
                            continue
                        existing_city_dates = set()
                        if {"date", "city"}.issubset(dataframe.columns):
                            existing = dataframe.loc[
                                dataframe["city"].astype(str).str.strip() == city
                            ]
                            if "data_source" in existing:
                                existing = existing.loc[
                                    existing["data_source"].astype(str).str.upper()
                                    == "NASA_POWER_API"
                                ]
                            existing_city_dates = set(
                                pd.to_datetime(
                                    existing["date"],
                                    errors="coerce",
                                )
                                .dropna()
                                .dt.strftime("%Y-%m-%d")
                            )
                        expected_city_dates = set(
                            pd.date_range(start_text, end_text, freq="D").strftime(
                                "%Y-%m-%d"
                            )
                        )
                        if expected_city_dates.issubset(existing_city_dates):
                            already_covered.append(city)
                            continue
                        try:
                            saved = collect_cities(
                                [city],
                                start_text,
                                end_text,
                                output_dir=RAW_DATA_DIR,
                                existing_records=dataframe,
                            )
                        except (OSError, ValueError, requests.RequestException) as error:
                            failures.append(f"{city}: {error}")
                            continue
                        if saved:
                            raw_files.append((city, saved[0], True))
                        else:
                            failures.append(
                                f"{city}: no new rows were saved (the requested "
                                "city-days may already exist or NASA POWER returned "
                                "no usable observations; see the application log)."
                            )

                    processed_records = 0
                    reused_records = 0
                    processed_cities = []
                    elapsed_seconds = 0.0
                    hdfs_uploads = []
                    hdfs_upload_ready = False
                    if (
                        upload_collection_to_hdfs
                        and hdfs_status.connected
                        and any(newly for _, _, newly in raw_files)
                    ):
                        directory_results = manager.create_directories()
                        failed_directories = [
                            directory
                            for directory, created in directory_results.items()
                            if not created
                        ]
                        if failed_directories:
                            failures.append(
                                "WebHDFS directories were not ready for upload: "
                                + ", ".join(failed_directories)
                            )
                        else:
                            hdfs_upload_ready = True
                    if raw_files and not SPARK_AVAILABLE:
                        failures.append(
                            "Spark is not installed; use requirements-local.txt "
                            "to process collected data."
                        )
                    elif raw_files:
                        spark = None
                        try:
                            spark = create_spark_session("NASAHistoricalCollection")
                            started = time.perf_counter()
                            for city, raw_path, newly_collected in raw_files:
                                try:
                                    input_records = validate_nasa_raw_file(
                                        spark,
                                        raw_path,
                                        city,
                                        start_text,
                                        end_text,
                                    )
                                    csv_output = PROCESSED_DATA_DIR / f"{raw_path.stem}_csv"
                                    parquet_output = (
                                        PROCESSED_DATA_DIR / f"{raw_path.stem}_parquet"
                                    )
                                    if csv_output.exists() or parquet_output.exists():
                                        if csv_output.exists() and parquet_output.exists():
                                            existing_output_count = spark.read.option(
                                                "header", "true"
                                            ).csv(str(csv_output)).count()
                                            existing_parquet_count = spark.read.parquet(
                                                str(parquet_output)
                                            ).count()
                                            if existing_output_count != existing_parquet_count:
                                                failures.append(
                                                    f"{city}: existing Spark CSV and "
                                                    "Parquet outputs have different row "
                                                    "counts; neither was overwritten."
                                                )
                                                continue
                                            reused_records += existing_output_count
                                            processed_cities.append(
                                                f"{city} (existing Spark outputs reused "
                                                f"unchanged: {existing_output_count:,} rows "
                                                "in both CSV and Parquet)"
                                            )
                                            if newly_collected and upload_collection_to_hdfs:
                                                if not hdfs_status.connected:
                                                    failures.append(
                                                        f"{city}: local Spark outputs "
                                                        "were reused, but HDFS upload "
                                                        "was not attempted because "
                                                        f"WebHDFS is unavailable: {hdfs_status.message}"
                                                    )
                                                elif not hdfs_upload_ready:
                                                    failures.append(
                                                        f"{city}: local Spark outputs "
                                                        "were reused, but raw HDFS upload "
                                                        "was not attempted because HDFS "
                                                        "directories could not be verified."
                                                    )
                                                else:
                                                    result = manager.upload_file(
                                                        raw_path,
                                                        "/climate/raw",
                                                    )
                                                    hdfs_uploads.append(result["hdfs_path"])
                                            continue
                                        failures.append(
                                            f"{city}: only one prior Spark output exists; "
                                            "refusing to overwrite either output."
                                        )
                                        continue
                                    cleaned = process_csv_to_outputs(
                                        spark,
                                        raw_path,
                                        csv_output,
                                        parquet_output,
                                    )
                                    measurement_columns = [
                                        column
                                        for column in (
                                            "temperature",
                                            "humidity",
                                            "wind_speed",
                                            "rainfall",
                                        )
                                        if column in cleaned.columns
                                    ]
                                    validation_stats = cleaned.agg(
                                        F.count("*").alias("records"),
                                        *[
                                            F.sum(
                                                F.when(
                                                    F.col(column).isNull(),
                                                    1,
                                                ).otherwise(0)
                                            ).alias(f"missing_{column}")
                                            for column in measurement_columns
                                        ],
                                    ).first()
                                    output_records = int(validation_stats["records"])
                                    if output_records == 0:
                                        failures.append(
                                            f"{city}: Spark produced no valid records."
                                        )
                                        continue
                                    processed_records += output_records
                                    processed_cities.append(
                                        f"{city} ({input_records:,} input → "
                                        f"{output_records:,} Spark output records; "
                                        + (
                                            "missing values: "
                                            + ", ".join(
                                                f"{column}={int(validation_stats[f'missing_{column}'] or 0)}"
                                                for column in measurement_columns
                                            )
                                            if measurement_columns
                                            else "no climate measurement columns"
                                        )
                                        + ")"
                                    )
                                    if newly_collected and upload_collection_to_hdfs:
                                        if not hdfs_status.connected:
                                            failures.append(
                                                f"{city}: local Spark processing completed, "
                                                "but HDFS upload was not attempted because "
                                                f"WebHDFS is unavailable: {hdfs_status.message}"
                                            )
                                        elif not hdfs_upload_ready:
                                            failures.append(
                                                f"{city}: local Spark processing completed, "
                                                "but raw HDFS upload was not attempted "
                                                "because HDFS directories could not be "
                                                "verified."
                                            )
                                        else:
                                            result = manager.upload_file(
                                                raw_path,
                                                "/climate/raw",
                                            )
                                            hdfs_uploads.append(result["hdfs_path"])
                                except (
                                    OSError,
                                    ValueError,
                                    requests.RequestException,
                                    RuntimeError,
                                    Py4JError,
                                    PySparkException,
                                ) as error:
                                    failures.append(f"{city}: {error}")
                            elapsed_seconds = time.perf_counter() - started
                        except (
                            OSError,
                            RuntimeError,
                            ValueError,
                            Py4JError,
                            PySparkException,
                        ) as error:
                            failures.append(f"Spark session: {error}")
                        finally:
                            if spark is not None:
                                stop_spark_session(spark)

                    result_lines = [
                        f"Requested range: {start_text} to {end_text}.",
                        f"New Spark-processed rows: {processed_records:,}.",
                        f"Previously processed rows reused unchanged: {reused_records:,}.",
                        f"Measured Spark step elapsed time: {elapsed_seconds:.2f} seconds.",
                    ]
                    if already_covered:
                        result_lines.append(
                            "No duplicate collection was needed for fully covered "
                            "cities: " + ", ".join(already_covered) + "."
                        )
                    if processed_cities:
                        result_lines.append("Processed: " + "; ".join(processed_cities))
                    if hdfs_uploads:
                        result_lines.append(
                            "Raw files uploaded to HDFS: " + ", ".join(hdfs_uploads)
                        )
                    if failures:
                        result_lines.append("Issues: " + " | ".join(failures))
                    st.session_state["historical_collection_status"] = " ".join(
                        result_lines
                    )
                    if processed_records:
                        if failures:
                            st.warning(st.session_state["historical_collection_status"])
                        else:
                            st.success(st.session_state["historical_collection_status"])
                        st.rerun()
                    elif failures:
                        st.error(st.session_state["historical_collection_status"])
                    else:
                        st.info(st.session_state["historical_collection_status"])

    previous_collection = st.session_state.get("historical_collection_status")
    if previous_collection:
        st.info(previous_collection)

    _render_field_profile(dataframe)

    st.subheader("HDFS storage")
    if hdfs_status.connected:
        st.success(f"WebHDFS: {hdfs_status.message}")
        storage_rows = []
        for directory in ("/climate/raw", "/climate/processed", "/climate/predictions"):
            try:
                summary = manager.content_summary(directory)
                storage_rows.append(
                    {
                        "HDFS directory": directory,
                        "Directories": summary["directoryCount"],
                        "Files": summary["fileCount"],
                        "Logical bytes": summary["length"],
                        "Space consumed": summary["spaceConsumed"],
                    }
                )
            except (requests.RequestException, ValueError) as error:
                st.error(f"Could not list {directory}: {error}")
        if storage_rows:
            st.dataframe(storage_rows, use_container_width=True, hide_index=True)
    else:
        st.error(f"WebHDFS: {hdfs_status.message}")

    st.subheader("Validate and upload climate CSV")
    previous_upload = st.session_state.get("dataset_upload_status")
    if previous_upload:
        st.info(previous_upload)
    uploaded = st.file_uploader("Upload climate CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            candidate = pd.read_csv(uploaded)
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            ValueError,
        ) as error:
            st.error(f"Could not parse uploaded CSV: {error}")
            return

        st.write(
            {
                "Input rows": len(candidate),
                "Columns": len(candidate.columns),
                "Duplicate rows": int(candidate.duplicated().sum()),
            }
        )
        st.subheader("Missing values in uploaded file")
        missing_values = candidate.isna().sum().rename("missing_rows").reset_index()
        missing_values = missing_values.rename(columns={"index": "column"})
        st.dataframe(missing_values, use_container_width=True, hide_index=True)

        try:
            cleaned, report = clean_dataset(candidate)
        except ValueError as error:
            st.error(f"Dataset validation failed: {error}")
            return

        if report.warnings:
            for warning in report.warnings:
                st.warning(warning)
        validation_metrics = st.columns(3)
        validation_metrics[0].metric("Valid rows", f"{len(cleaned):,}")
        validation_metrics[1].metric(
            "Duplicate rows removed",
            f"{report.duplicate_rows_removed:,}",
        )
        validation_metrics[2].metric(
            "Invalid-key rows removed",
            f"{report.invalid_rows_removed:,}",
        )
        st.caption(
            "Validation preserves missing climate measurements; it does not impute "
            "or invent values."
        )
        if report.missing_values:
            st.warning(
                "Remaining missing values are preserved, not imputed: "
                + ", ".join(
                    f"{column}={count}"
                    for column, count in report.missing_values.items()
                )
            )
        st.subheader("Dataset Preview")
        st.dataframe(cleaned.head(20), use_container_width=True)

        if not report.valid or cleaned.empty:
            st.error("This file has no valid climate rows to save.")
            return

        cleaned["data_source"] = "USER_UPLOAD"
        upload_to_hdfs = st.checkbox(
            "Also upload raw and cleaned copies to HDFS",
            value=True,
        )
        if st.button("Save validated dataset"):
            filename_stem = re.sub(
                r"[^A-Za-z0-9._-]+",
                "_",
                Path(uploaded.name).stem,
            ).strip("._")
            filename_stem = filename_stem or "climate_upload"
            unique_name = f"{filename_stem}-{uuid.uuid4().hex}"
            raw_path = RAW_DATA_DIR / f"{unique_name}.csv"
            processed_path = PROCESSED_DATA_DIR / f"{unique_name}_cleaned.csv"
            RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
            PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
            try:
                with raw_path.open("xb") as destination:
                    destination.write(raw_bytes)
                cleaned.to_csv(processed_path, index=False, mode="x")
            except OSError as error:
                st.error(f"Could not save local dataset files: {error}")
                return

            st.success(
                f"Saved raw input to {raw_path} and cleaned data to {processed_path}."
            )
            st.session_state["dataset_upload_status"] = (
                f"Validated {len(candidate):,} uploaded rows; retained "
                f"{len(cleaned):,} valid rows. Raw and cleaned copies are saved "
                "locally; optional HDFS upload status follows."
            )
            if upload_to_hdfs:
                if not hdfs_status.connected:
                    st.error(
                        "Local files were saved, but HDFS upload was not attempted: "
                        + hdfs_status.message
                    )
                    st.session_state["dataset_upload_status"] += (
                        " HDFS upload was not attempted because WebHDFS is unavailable."
                    )
                else:
                    uploaded_paths = []
                    for local_path, hdfs_directory in (
                        (raw_path, "/climate/raw"),
                        (processed_path, "/climate/processed"),
                    ):
                        try:
                            result = manager.upload_file(local_path, hdfs_directory)
                        except (OSError, requests.RequestException) as error:
                            st.error(
                                f"HDFS upload failed for {local_path}; "
                                f"previous uploads: {uploaded_paths}. Error: {error}"
                            )
                            st.session_state["dataset_upload_status"] += (
                                f" HDFS upload failed for {local_path.name}: {error}"
                            )
                            break
                        uploaded_paths.append(result["hdfs_path"])
                    if len(uploaded_paths) == 2:
                        st.success(
                            "Uploaded raw and cleaned files to HDFS: "
                            + ", ".join(uploaded_paths)
                        )
                        st.session_state["dataset_upload_status"] += (
                            " Raw and cleaned HDFS uploads both completed."
                        )
            else:
                st.session_state["dataset_upload_status"] += (
                    " HDFS upload was not requested."
                )

        st.download_button(
            "Download cleaned CSV",
            cleaned.to_csv(index=False),
            file_name="uploaded_climate_cleaned.csv",
            mime="text/csv",
        )
