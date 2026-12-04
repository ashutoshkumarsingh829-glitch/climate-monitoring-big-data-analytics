from unittest.mock import Mock

import pytest
import requests

from storage.hdfs_manager import HDFSManager


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self.payload = payload or {}
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload

    def iter_content(self, chunk_size=1024):
        yield self.content


def test_hdfs_status_reports_connection_failure():
    session = Mock()
    session.get.side_effect = requests.ConnectionError("unavailable")
    manager = HDFSManager(session=session)

    status = manager.status()

    assert not status.connected
    assert "failed" in status.message.lower()


def test_upload_and_retrieve_hdfs_file(tmp_path):
    local_source = tmp_path / "climate.csv"
    local_source.write_text("date,rainfall\n2024-01-01,5\n")
    local_destination = tmp_path / "retrieved.csv"

    session = Mock()
    session.put.return_value = FakeResponse({"boolean": True})
    session.get.return_value = FakeResponse(content=local_source.read_bytes())
    manager = HDFSManager(session=session)

    upload = manager.upload_file(local_source, "/climate/raw")
    retrieved = manager.retrieve_file(upload["hdfs_path"], local_destination)

    assert upload["hdfs_path"] == "/climate/raw/climate.csv"
    assert session.put.call_args.kwargs["params"]["overwrite"] == "false"
    assert retrieved == local_destination
    assert retrieved.read_text() == "date,rainfall\n2024-01-01,5\n"


def test_list_directory_parses_hdfs_status():
    session = Mock()
    session.get.return_value = FakeResponse(
        {"FileStatuses": {"FileStatus": [{"pathSuffix": "climate.csv"}]}}
    )
    manager = HDFSManager(session=session)

    files = manager.list_directory("/climate/raw")

    assert files == [{"pathSuffix": "climate.csv"}]


def test_content_summary_reports_recursive_hdfs_storage_counts():
    session = Mock()
    session.get.return_value = FakeResponse(
        {
            "ContentSummary": {
                "directoryCount": 4,
                "fileCount": 9,
                "length": 2048,
                "spaceConsumed": 6144,
            }
        }
    )
    manager = HDFSManager(session=session)

    summary = manager.content_summary("/climate/processed")

    assert summary == {
        "directoryCount": 4,
        "fileCount": 9,
        "length": 2048,
        "spaceConsumed": 6144,
    }
    assert session.get.call_args.kwargs["params"]["op"] == "GETCONTENTSUMMARY"


def test_content_summary_rejects_incomplete_hdfs_response():
    session = Mock()
    session.get.return_value = FakeResponse({"ContentSummary": {"fileCount": 2}})
    manager = HDFSManager(session=session)

    with pytest.raises(ValueError, match="incomplete content summary"):
        manager.content_summary("/climate/processed")
