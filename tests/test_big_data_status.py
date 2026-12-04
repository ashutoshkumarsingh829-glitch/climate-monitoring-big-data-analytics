import subprocess
from unittest.mock import Mock, patch

import pandas as pd

from dashboard.views.big_data_processing import (
    check_compose_spark_service,
    check_docker_services,
    compose_service_rows,
    check_hdfs_rpc_service,
    check_host_spark_hdfs,
    render,
)
from storage.hdfs_manager import HDFSStatus


def test_docker_status_exposes_engine_connection_error():
    failure = subprocess.CompletedProcess(
        args=["docker", "info"],
        returncode=1,
        stdout="",
        stderr="cannot connect to Docker socket",
    )

    with patch(
        "dashboard.views.big_data_processing.subprocess.run",
        return_value=failure,
    ):
        connected, message, services = check_docker_services()

    assert not connected
    assert "cannot connect to Docker socket" in message
    assert services == ""


def test_docker_status_includes_actual_container_status_output():
    engine = subprocess.CompletedProcess(
        args=["docker", "info"],
        returncode=0,
        stdout="29.10.1\n",
        stderr="",
    )
    services = subprocess.CompletedProcess(
        args=["docker", "compose", "ps"],
        returncode=0,
        stdout='{"Name":"climate-hadoop-namenode","State":"running"}\n',
        stderr="",
    )

    with patch(
        "dashboard.views.big_data_processing.subprocess.run",
        side_effect=[engine, services],
    ) as run:
        connected, message, status = check_docker_services()

    assert connected
    assert "29.10.1" in message
    assert "climate-hadoop-namenode" in status
    assert run.call_count == 2
    assert run.call_args_list[1].args[0][1:3] == ["compose", "-f"]


def test_compose_spark_status_requires_a_healthy_running_container():
    connected, message = check_compose_spark_service(
        '{"Service":"spark","State":"running","Health":"healthy"}'
    )

    assert connected
    assert "running and healthy" in message


def test_compose_spark_status_reports_unhealthy_container():
    connected, message = check_compose_spark_service(
        '{"Service":"spark","State":"running","Health":"starting"}'
    )

    assert not connected
    assert "starting" in message


def test_compose_status_rows_only_include_operational_fields():
    rows = compose_service_rows(
        '{"Service":"spark","State":"running","Health":"healthy",'
        '"Status":"Up 2 minutes","Ports":"","Labels":"local host paths"}'
    )

    assert rows == [
        {
            "Service": "spark",
            "State": "running",
            "Health": "healthy",
            "Status": "Up 2 minutes",
            "Ports": "",
        }
    ]


def test_host_spark_status_reads_an_actual_hdfs_path():
    spark = Mock()
    spark.read.option.return_value.option.return_value.csv.return_value.count.return_value = 10
    spark.version = "3.5.5"

    with patch(
        "dashboard.views.big_data_processing.create_spark_session",
        return_value=spark,
    ):
        connected, message = check_host_spark_hdfs(
            "hdfs://localhost:8020/climate/raw/test.csv"
        )

    assert connected
    assert "read 10 HDFS rows" in message
    spark.read.option.return_value.option.return_value.csv.assert_called_once_with(
        "hdfs://localhost:8020/climate/raw/test.csv"
    )
    spark.stop.assert_called_once_with()


def test_host_spark_status_reports_runtime_error():
    with patch(
        "dashboard.views.big_data_processing.create_spark_session",
        side_effect=RuntimeError("JVM could not start"),
    ):
        connected, message = check_host_spark_hdfs(
            "hdfs://localhost:8020/climate/raw/test.csv"
        )

    assert not connected
    assert "JVM could not start" in message


def test_hdfs_rpc_status_reports_live_datanode_count():
    report = subprocess.CompletedProcess(
        args=["docker", "compose"],
        returncode=0,
        stdout="Live datanodes (2):\n",
        stderr="",
    )
    with patch(
        "dashboard.views.big_data_processing.subprocess.run",
        return_value=report,
    ):
        connected, message = check_hdfs_rpc_service()

    assert connected
    assert "2 live DataNode(s)" in message


def test_big_data_page_reports_recursive_storage_and_checks_host_spark():
    manager = Mock()
    manager.status.return_value = HDFSStatus(True, "WebHDFS is reachable")
    manager.content_summary.return_value = {
        "directoryCount": 2,
        "fileCount": 4,
        "length": 1024,
        "spaceConsumed": 3072,
    }
    manager.list_directory.return_value = [
        {
            "type": "FILE",
            "pathSuffix": "climate.csv",
            "length": 1024,
        }
    ]
    streamlit = Mock()
    metric_groups = []

    def create_columns(spec):
        group = [Mock() for _ in range(spec if isinstance(spec, int) else len(spec))]
        metric_groups.append(group)
        return group

    streamlit.columns.side_effect = create_columns
    streamlit.selectbox.return_value = "climate.csv"
    streamlit.button.return_value = False
    streamlit.session_state = {}
    compose_status = (
        '{"Service":"spark","State":"running","Health":"healthy",'
        '"Status":"Up","Ports":""}'
    )
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "city": ["Delhi", "Mumbai"],
            "data_source": ["NASA_POWER_API", "NASA_POWER_API"],
        }
    )
    filtered_dataframe = dataframe.iloc[[0]].copy()
    filtered_dataframe.attrs.update(
        {
            "filter_start_date": "2024-01-01",
            "filter_end_date": "2024-01-01",
            "filter_cities": ["Delhi"],
        }
    )

    with (
        patch(
            "dashboard.views.big_data_processing.HDFSManager",
            return_value=manager,
        ),
        patch("dashboard.views.big_data_processing.st", streamlit),
        patch(
            "dashboard.views.big_data_processing.check_docker_services",
            return_value=(True, "Docker reachable", compose_status),
        ),
        patch(
            "dashboard.views.big_data_processing.check_compose_spark_service",
            return_value=(True, "Compose Spark healthy"),
        ),
        patch(
            "dashboard.views.big_data_processing.check_hdfs_rpc_service",
            return_value=(True, "1 live DataNode"),
        ),
        patch(
            "dashboard.views.big_data_processing.check_host_spark_hdfs",
            return_value=(True, "Host Spark read one row"),
        ) as host_spark_check,
    ):
        render(dataframe, filtered_dataframe=filtered_dataframe)

    manager.content_summary.assert_any_call("/climate/processed")
    manager.list_directory.assert_called_once_with("/climate/raw")
    host_spark_check.assert_called_once_with(
        "hdfs://localhost:8020/climate/raw/climate.csv"
    )
    storage_rows = streamlit.dataframe.call_args_list[0].args[0]
    assert metric_groups[0][0].metric.call_args.args == (
        "Loaded processed dashboard records",
        "2",
    )
    assert metric_groups[0][3].metric.call_args.args == (
        "Dashboard-filtered observations",
        "1",
    )
    assert storage_rows[0]["Files"] == 4
    assert storage_rows[0]["Data layer"] == "Raw dataset"
    assert storage_rows[0]["Logical bytes"] == 1024


def test_public_big_data_page_does_not_probe_local_services(monkeypatch):
    import dashboard.views.big_data_processing as big_data_page

    monkeypatch.setattr(big_data_page, "COMMUNITY_CLOUD", True)
    streamlit = Mock()
    streamlit.columns.side_effect = lambda count: [Mock() for _ in range(count)]
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "data_source": ["NASA_POWER_API"],
        }
    )
    manager = Mock()

    with (
        patch.object(big_data_page, "st", streamlit),
        patch.object(big_data_page, "HDFSManager", return_value=manager),
        patch.object(big_data_page, "check_docker_services") as docker_check,
        patch.object(big_data_page, "check_hdfs_rpc_service") as hdfs_check,
    ):
        big_data_page.render(dataframe, filtered_dataframe=dataframe)

    manager.assert_not_called()
    docker_check.assert_not_called()
    hdfs_check.assert_not_called()
    assert any(
        "not connected to this public deployment" in call.args[0]
        for call in streamlit.info.call_args_list
    )
