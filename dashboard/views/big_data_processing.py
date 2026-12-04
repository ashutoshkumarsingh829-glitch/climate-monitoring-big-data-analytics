import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from config.deployment import COMMUNITY_CLOUD
from config.settings import HDFS_NAMENODE_RPC_URL, HDFS_USER
from dashboard.data_summary import format_date_coverage, summarize_climate_dataframe
from storage.hdfs_manager import HDFSManager

try:
    from py4j.protocol import Py4JError
    from pyspark.errors import PySparkException
    from processing.hdfs_pipeline import process_hdfs_csv
    from processing.spark_session import create_spark_session
except ModuleNotFoundError as error:
    if error.name not in {"py4j", "pyspark"}:
        raise
    SPARK_AVAILABLE = False
else:
    SPARK_AVAILABLE = True


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = PROJECT_ROOT / "docker" / "docker-compose.yml"
HDFS_RAW_DIRECTORY = "/climate/raw"


def docker_command() -> str:
    command = shutil.which("docker")
    if command:
        return command
    for candidate in (
        "/opt/homebrew/bin/docker",
        "/usr/local/bin/docker",
        "/Applications/Docker.app/Contents/Resources/bin/docker",
    ):
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return "docker"


def check_docker_services() -> tuple[bool, str, str]:
    docker = docker_command()
    try:
        engine = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError as error:
        return False, f"Docker CLI unavailable: {error}", ""
    except subprocess.TimeoutExpired as error:
        return False, f"Docker engine check timed out: {error}", ""

    if engine.returncode != 0:
        detail = engine.stderr.strip() or engine.stdout.strip()
        return False, f"Docker engine unavailable: {detail}", ""

    try:
        services = subprocess.run(
            [
                docker,
                "compose",
                "-f",
                str(COMPOSE_FILE),
                "ps",
                "--all",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except FileNotFoundError as error:
        return False, f"Docker Compose CLI unavailable: {error}", ""
    except subprocess.TimeoutExpired as error:
        return False, f"Docker Compose status check timed out: {error}", ""

    if services.returncode != 0:
        detail = services.stderr.strip() or services.stdout.strip()
        return False, f"Could not inspect Hadoop containers: {detail}", ""

    version = engine.stdout.strip()
    status_text = services.stdout.strip() or "No Hadoop containers found."
    return True, f"Docker engine reachable (v{version})", status_text


def check_compose_spark_service(container_status: str) -> tuple[bool, str]:
    try:
        services = parse_compose_services(container_status)
    except ValueError as error:
        return False, f"Could not parse Compose container status: {error}"

    spark = next(
        (service for service in services if service.get("Service") == "spark"),
        None,
    )
    if spark is None:
        return False, "Compose Spark service is not present."

    state = str(spark.get("State", "unknown"))
    health = str(spark.get("Health", "unknown"))
    if state != "running" or health != "healthy":
        return False, f"Compose Spark is {state} (health: {health})."
    return True, "Compose Spark container is running and healthy."


def parse_compose_services(container_status: str) -> list[dict[str, object]]:
    try:
        services = []
        for line in container_status.splitlines():
            if not line.strip():
                continue
            service = json.loads(line)
            if not isinstance(service, dict):
                raise ValueError("Compose status records must be JSON objects")
            services.append(service)
        return services
    except json.JSONDecodeError as error:
        raise ValueError(str(error)) from error


def compose_service_rows(container_status: str) -> list[dict[str, str]]:
    return [
        {
            "Service": str(service.get("Service", "unknown")),
            "State": str(service.get("State", "unknown")),
            "Health": str(service.get("Health", "unknown")),
            "Status": str(service.get("Status", "")),
            "Ports": str(service.get("Ports", "")),
        }
        for service in parse_compose_services(container_status)
    ]


def check_hdfs_rpc_service() -> tuple[bool, str]:
    docker = docker_command()
    try:
        report = subprocess.run(
            [
                docker,
                "compose",
                "-f",
                str(COMPOSE_FILE),
                "exec",
                "-T",
                "namenode",
                "hdfs",
                "dfsadmin",
                "-report",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except FileNotFoundError as error:
        return False, f"Docker CLI unavailable: {error}"
    except subprocess.TimeoutExpired as error:
        return False, f"HDFS RPC check timed out: {error}"

    if report.returncode != 0:
        detail = report.stderr.strip() or report.stdout.strip()
        return False, f"HDFS RPC check failed: {detail}"
    live_nodes = re.search(r"Live datanodes \((\d+)\)", report.stdout)
    if live_nodes is None:
        return False, "HDFS RPC report did not include a live DataNode count."
    count = int(live_nodes.group(1))
    if count == 0:
        return False, "HDFS RPC is reachable, but no DataNodes are live."
    return True, f"HDFS RPC is reachable; {count} live DataNode(s)."


def check_host_spark_hdfs(hdfs_path: str) -> tuple[bool, str]:
    if not SPARK_AVAILABLE:
        return False, "Host Spark is unavailable: PySpark is not installed."

    spark = None
    try:
        spark = create_spark_session(
            "ClimateDashboardHostHDFSHealthcheck",
            hdfs_namenode_rpc_url=HDFS_NAMENODE_RPC_URL,
            hdfs_user=HDFS_USER,
        )
        record_count = (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .csv(hdfs_path)
            .count()
        )
        if record_count == 0:
            return False, f"Host Spark read zero records from {hdfs_path}."
        return (
            True,
            f"Host Spark {spark.version} read {record_count:,} HDFS rows from "
            f"{hdfs_path}.",
        )
    except (OSError, Py4JError, PySparkException, RuntimeError) as error:
        return False, f"Host Spark HDFS read failed: {error}"
    finally:
        if spark is not None:
            spark.stop()


def run_verified_spark_pipeline(input_hdfs_path: str) -> tuple[dict, pd.DataFrame]:
    if not SPARK_AVAILABLE:
        raise RuntimeError("Verified processing requires the local PySpark runtime.")

    output_name = (
        "nasa_power_6cities_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + ".parquet"
    )
    output_path = f"/climate/processed/{output_name}"
    spark = create_spark_session(
        "ClimateDashboardVerifiedHDFSPipeline",
        hdfs_namenode_rpc_url=HDFS_NAMENODE_RPC_URL,
        hdfs_user=HDFS_USER,
    )
    try:
        started = time.perf_counter()
        result = process_hdfs_csv(
            spark,
            input_path=input_hdfs_path,
            output_path=output_path,
        )
        elapsed_seconds = time.perf_counter() - started
        preview_rows = [
            row.asDict(recursive=True)
            for row in (
                spark.read.parquet(result.output_path)
                .orderBy("city", "month")
                .limit(12)
                .collect()
            )
        ]
        preview = pd.DataFrame(preview_rows)
        return (
            {
                **result.__dict__,
                "elapsed_seconds": elapsed_seconds,
                "spark_version": spark.version,
            },
            preview,
        )
    finally:
        spark.stop()


def render(
    dataframe: pd.DataFrame,
    filtered_dataframe: pd.DataFrame | None = None,
) -> None:
    st.title("Big Data Processing")
    summary = summarize_climate_dataframe(dataframe)
    filtered = (
        filtered_dataframe
        if filtered_dataframe is not None
        else dataframe.iloc[0:0]
    )
    filtered_summary = summarize_climate_dataframe(filtered)
    st.caption(
        "Live Hadoop and Spark status is checked directly. Big Data processing "
        "reads raw inputs from HDFS; local dashboard records are shown separately."
    )
    st.subheader("Dashboard datasets")
    st.caption(
        f"Loaded processed dashboard dataset: {summary['records']:,} observations across "
        f"{summary['city_count']} cities, "
        f"{format_date_coverage(summary['date_start'], summary['date_end'])}."
    )
    selected_cities = filtered.attrs.get("filter_cities", filtered_summary["cities"])
    selected_start = filtered.attrs.get("filter_start_date", filtered_summary["date_start"])
    selected_end = filtered.attrs.get("filter_end_date", filtered_summary["date_end"])
    local_metrics = st.columns(4)
    local_metrics[0].metric(
        "Loaded processed dashboard records",
        f"{summary['records']:,}",
    )
    local_metrics[1].metric("Dashboard cities", summary["city_count"])
    local_metrics[2].metric(
        "Local source files",
        dataframe.attrs.get("input_file_count", "Not recorded"),
    )
    local_metrics[3].metric(
        "Dashboard-filtered observations",
        f"{filtered_summary['records']:,}",
    )
    st.caption(
        "Dashboard-filtered results: "
        f"{', '.join(selected_cities) if selected_cities else 'no cities selected'} · "
        f"{format_date_coverage(selected_start, selected_end)}. These are separate "
        "from the raw HDFS inputs and the Spark aggregation output below."
    )

    if COMMUNITY_CLOUD:
        st.subheader("HDFS and Spark (local services)")
        st.info(
            "HDFS, WebHDFS, Docker and Apache Spark are supported for local runs, "
            "but are not connected to this public deployment. No local-service "
            "checks or Spark jobs are attempted here."
        )
        st.dataframe(
            [
                {
                    "Data layer": "Bundled processed dashboard dataset",
                    "Location": "Repository CSV dataset",
                    "Records": summary["records"],
                    "Public deployment status": "Loaded",
                },
                {
                    "Data layer": "Dashboard-filtered results",
                    "Location": "Current city/date filters",
                    "Records": filtered_summary["records"],
                    "Public deployment status": "Available",
                },
                {
                    "Data layer": "Raw HDFS input",
                    "Location": HDFS_RAW_DIRECTORY,
                    "Records": "Not queried",
                    "Public deployment status": "Local only; not connected",
                },
                {
                    "Data layer": "Spark-processed / aggregated output",
                    "Location": "/climate/processed",
                    "Records": "Not queried",
                    "Public deployment status": "Local only; not connected",
                },
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Verified Spark processing")
        st.caption(
            "Run the existing HDFS-backed Spark SQL pipeline from the local "
            "Docker/Hadoop environment. The public deployment does not substitute "
            "local dashboard data for Spark output."
        )
        return

    st.subheader("HDFS storage by data layer")
    manager = HDFSManager(timeout=5)
    hdfs_status = manager.status()
    raw_csv_path = None
    if hdfs_status.connected:
        st.success(f"WebHDFS: {hdfs_status.message}")
        storage_rows = []
        for layer, directory in (
            ("Raw dataset", HDFS_RAW_DIRECTORY),
            ("Spark processed / aggregated outputs", "/climate/processed"),
            ("Prediction artifacts", "/climate/predictions"),
        ):
            try:
                summary = manager.content_summary(directory)
                storage_rows.append(
                    {
                        "Data layer": layer,
                        "HDFS directory": directory,
                        "Directories": summary["directoryCount"],
                        "Files": summary["fileCount"],
                        "Logical bytes": summary["length"],
                        "Space consumed": summary["spaceConsumed"],
                    }
                )
            except (requests.RequestException, ValueError) as error:
                st.error(f"{directory}: {error}")
        try:
            files = manager.list_directory(HDFS_RAW_DIRECTORY)
            csv_files = [
                entry
                for entry in files
                if entry.get("type") == "FILE"
                and str(entry.get("pathSuffix", "")).lower().endswith(".csv")
            ]
            if csv_files:
                input_paths = {
                    str(entry["pathSuffix"]): (
                        f"{HDFS_NAMENODE_RPC_URL.rstrip('/')}"
                        f"{HDFS_RAW_DIRECTORY}/{entry['pathSuffix']}"
                    )
                    for entry in csv_files
                }
                default_name = max(
                    csv_files,
                    key=lambda entry: int(entry.get("length", 0)),
                )["pathSuffix"]
                preferred_name = next(
                    (
                        name
                        for name in input_paths
                        if "nasa_power_india_6cities_2024" in name.lower()
                    ),
                    default_name,
                )
                selected_name = st.selectbox(
                    "HDFS CSV input for Spark",
                    options=list(input_paths),
                    index=list(input_paths).index(preferred_name),
                    help=(
                        "Select a raw dataset to process with Spark SQL and verify "
                        "through an HDFS Parquet read-back."
                    ),
                )
                raw_csv_path = input_paths[selected_name]
        except requests.RequestException as error:
            st.error(f"Could not inspect {HDFS_RAW_DIRECTORY}: {error}")
        if storage_rows:
            st.dataframe(
                storage_rows,
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.error(f"WebHDFS: {hdfs_status.message}")

    docker_connected, docker_message, container_status = check_docker_services()
    if docker_connected:
        st.success(docker_message)
        try:
            service_rows = compose_service_rows(container_status)
        except ValueError as error:
            st.error(f"Could not parse Compose container status: {error}")
        else:
            st.dataframe(service_rows, use_container_width=True, hide_index=True)
        compose_spark_connected, compose_spark_message = (
            check_compose_spark_service(container_status)
        )
        if compose_spark_connected:
            st.success(compose_spark_message)
        else:
            st.error(compose_spark_message)
    else:
        st.error(docker_message)
        st.error("Compose Spark status is unavailable because Docker is unavailable.")

    hdfs_rpc_connected, hdfs_rpc_message = check_hdfs_rpc_service()
    if hdfs_rpc_connected:
        st.success(hdfs_rpc_message)
    else:
        st.error(hdfs_rpc_message)

    if raw_csv_path:
        host_spark_connected, host_spark_message = check_host_spark_hdfs(raw_csv_path)
        if host_spark_connected:
            st.success(host_spark_message)
        else:
            st.error(host_spark_message)
    else:
        st.error("Host Spark HDFS read unavailable: no CSV file exists in /climate/raw.")

    st.subheader("Verified Spark processing")
    st.caption(
        "Run the existing Spark SQL pipeline against a raw HDFS CSV. It validates "
        "the HDFS input, cleans observations with Spark, aggregates monthly climate "
        "by city, writes a new Parquet output path, and verifies the read-back. "
        "The dashboard-filtered local result above is not substituted for this job."
    )
    if not raw_csv_path:
        st.info(
            f"Upload or place a CSV in {HDFS_RAW_DIRECTORY} to run the verified "
            "Spark processing demonstration."
        )
    elif not hdfs_status.connected or not hdfs_rpc_connected:
        st.info(
            "Verified processing is unavailable until both WebHDFS and the HDFS "
            "NameNode/DataNode RPC check are healthy."
        )
    elif not SPARK_AVAILABLE:
        st.info("Install requirements-local.txt to enable the local Spark pipeline.")
    elif st.button("Run verified Spark pipeline", type="primary"):
        try:
            with st.spinner("Spark is processing and verifying the HDFS dataset..."):
                result, preview = run_verified_spark_pipeline(raw_csv_path)
        except (
            OSError,
            ValueError,
            RuntimeError,
            Py4JError,
            PySparkException,
            requests.RequestException,
        ) as error:
            st.error(f"Spark processing or HDFS verification failed: {error}")
        else:
            st.session_state["verified_spark_pipeline"] = {
                **result,
                "preview": preview.to_dict("records"),
            }
            st.rerun()

    pipeline_result = st.session_state.get("verified_spark_pipeline")
    if pipeline_result:
        pipeline_metrics = st.columns(4)
        pipeline_metrics[0].metric(
            "Raw HDFS input records", f"{pipeline_result['input_rows']:,}"
        )
        pipeline_metrics[1].metric(
            "Spark-cleaned records", f"{pipeline_result['cleaned_rows']:,}"
        )
        pipeline_metrics[2].metric(
            "City-month aggregates", f"{pipeline_result['aggregate_rows']:,}"
        )
        pipeline_metrics[3].metric(
            "Verified HDFS Parquet records", f"{pipeline_result['verified_rows']:,}"
        )
        st.success(
            f"Spark {pipeline_result['spark_version']} completed in "
            f"{pipeline_result['elapsed_seconds']:.2f} seconds. "
            f"Parquet round-trip verified: {pipeline_result['roundtrip_matches']}."
        )
        st.caption(
            f"Input: {pipeline_result['input_path']} · "
            f"Output: {pipeline_result['output_path']}"
        )
        st.dataframe(
            pd.DataFrame(pipeline_result["preview"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Preview of the verified city-by-month Spark SQL output. Timing covers "
            "pipeline processing, write and read-back verification."
        )
    else:
        st.info(
            "No Spark run has been verified in this dashboard session yet. "
            "The live HDFS and container checks above report current service status "
            "without implying that a processing job has run."
        )
