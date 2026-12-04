from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock, patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_modules_import_without_spark_dependencies():
    script = """
import importlib.abc
import os
import sys

class BlockSparkImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in {"pyspark", "py4j"}:
            raise ModuleNotFoundError("Spark dependencies blocked for cloud test", name=fullname.split(".", 1)[0])

sys.meta_path.insert(0, BlockSparkImports())
os.environ["CLIMATE_DEPLOYMENT_TARGET"] = "streamlit_community_cloud"

from dashboard.app import PAGE_RENDERERS, load_processed_dataframe
from dashboard.views import big_data_processing, dataset_management

assert len(PAGE_RENDERERS) == 6
assert big_data_processing.SPARK_AVAILABLE is False
assert dataset_management.SPARK_AVAILABLE is False
dataset = load_processed_dataframe()
assert len(dataset) == 2196
assert set(dataset["data_source"]) == {"NASA_POWER_API"}
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_public_dataset_page_validates_uploads_without_local_service_calls(monkeypatch):
    import dashboard.views.dataset_management as dataset_page

    monkeypatch.setattr(dataset_page, "COMMUNITY_CLOUD", True)
    streamlit = Mock()
    streamlit.columns.side_effect = lambda count: [Mock() for _ in range(count)]
    streamlit.file_uploader.return_value = None
    dataframe = pd.DataFrame(
        {
            "date": ["2024-01-01"],
            "city": ["Delhi"],
            "data_source": ["NASA_POWER_API"],
        }
    )

    with (
        patch.object(dataset_page, "st", streamlit),
        patch.object(dataset_page, "HDFSManager") as hdfs_manager,
    ):
        dataset_page.render(dataframe)

    streamlit.file_uploader.assert_called_once_with("Upload climate CSV", type=["csv"])
    hdfs_manager.assert_not_called()
    assert any(
        "not connected to this public deployment" in call.args[0]
        for call in streamlit.info.call_args_list
    )
