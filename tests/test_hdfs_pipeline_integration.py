import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from config.settings import HDFS_NAMENODE_RPC_URL, HDFS_USER
from processing.spark_session import create_spark_session, stop_spark_session
from storage.hdfs_manager import HDFSManager


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = PROJECT_ROOT / "docker" / "docker-compose.yml"

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_HDFS_INTEGRATION_TESTS") != "1",
    reason="Set RUN_HDFS_INTEGRATION_TESTS=1 to run against live Hadoop",
)


def _docker_command() -> str:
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


def _run_compose_pipeline(input_path: str) -> dict:
    manager = HDFSManager(timeout=5)
    status = manager.status()
    if not status.connected:
        pytest.skip(status.message)

    input_name = input_path.rsplit("/", 1)[-1]
    if not any(entry.get("pathSuffix") == input_name
               for entry in manager.list_directory("/climate/raw")):
        pytest.skip(f"Required HDFS input dataset is missing: {input_path}")

    output_path = f"/climate/processed/integration-{uuid.uuid4().hex}.parquet"
    completed = subprocess.run(
        [
            _docker_command(),
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "run",
            "--rm",
            "-T",
            "--no-deps",
            "spark",
            "/opt/spark/bin/spark-submit",
            "--master",
            "local[1]",
            "--conf",
            "spark.ui.enabled=false",
            "processing/hdfs_pipeline.py",
            "--input",
            input_path,
            "--output",
            output_path,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout

    marker = completed.stdout.rfind('"input_path":')
    json_start = completed.stdout.rfind("{", 0, marker)
    assert marker >= 0 and json_start >= 0, completed.stdout
    return json.loads(completed.stdout[json_start:])


def test_spark_reads_hdfs_and_roundtrips_parquet():
    result = _run_compose_pipeline(
        "/climate/raw/bengaluru_nasa_power_2024-01-01_2024-01-10.csv"
    )

    assert result["input_rows"] == 10
    assert result["cleaned_rows"] == 10
    assert result["aggregate_rows"] == result["verified_rows"] == 1
    assert result["roundtrip_matches"] is True


def test_spark_processes_six_city_nasa_dataset_in_hdfs():
    result = _run_compose_pipeline(
        "/climate/raw/nasa_power_india_6cities_2024.csv"
    )

    assert result["input_rows"] == result["cleaned_rows"] == 2196
    assert result["aggregate_rows"] == result["verified_rows"] == 72
    assert result["roundtrip_matches"] is True


def test_host_spark_reads_six_city_nasa_dataset_from_hdfs():
    manager = HDFSManager(timeout=5)
    status = manager.status()
    if not status.connected:
        pytest.skip(status.message)

    input_path = (
        f"{HDFS_NAMENODE_RPC_URL.rstrip('/')}/climate/raw/"
        "nasa_power_india_6cities_2024.csv"
    )
    spark = create_spark_session(
        "ClimateHostHDFSIntegrationTest",
        hdfs_namenode_rpc_url=HDFS_NAMENODE_RPC_URL,
        hdfs_user=HDFS_USER,
    )
    try:
        dataframe = (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .csv(input_path)
        )
        assert dataframe.count() == 2196
        assert dataframe.select("city").distinct().count() == 6
    finally:
        stop_spark_session(spark)
