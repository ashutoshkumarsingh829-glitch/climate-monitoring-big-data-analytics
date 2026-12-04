from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from config.settings import HDFS_USER, HDFS_WEBHDFS_URL


HDFS_DIRECTORIES = (
    "/climate/raw",
    "/climate/processed",
    "/climate/analytics",
    "/climate/predictions",
)


@dataclass(frozen=True)
class HDFSStatus:
    connected: bool
    message: str


class HDFSManager:
    def __init__(
        self,
        webhdfs_url: str = HDFS_WEBHDFS_URL,
        user: str = HDFS_USER,
        timeout: int = 15,
        session: requests.Session | None = None,
    ) -> None:
        self.webhdfs_url = webhdfs_url.rstrip("/")
        self.user = user
        self.timeout = timeout
        self.session = session or requests.Session()

    def _url(self, hdfs_path: str) -> str:
        return f"{self.webhdfs_url}/{hdfs_path.lstrip('/')}"

    def status(self) -> HDFSStatus:
        try:
            response = self.session.get(
                self._url("/"),
                params={"op": "LISTSTATUS", "user.name": self.user},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return HDFSStatus(True, "HDFS WebHDFS is reachable")
        except requests.RequestException as error:
            return HDFSStatus(False, f"HDFS connection failed: {error}")

    def create_directories(self) -> dict[str, bool]:
        results: dict[str, bool] = {}
        for directory in HDFS_DIRECTORIES:
            try:
                response = self.session.put(
                    self._url(directory),
                    params={"op": "MKDIRS", "user.name": self.user},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                results[directory] = response.json().get("boolean", False)
            except (requests.RequestException, ValueError):
                results[directory] = False
        return results

    def upload_file(self, local_path: Path, hdfs_directory: str) -> dict[str, Any]:
        local_path = Path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")

        hdfs_path = f"{hdfs_directory.rstrip('/')}/{local_path.name}"
        with local_path.open("rb") as source:
            response = self.session.put(
                self._url(hdfs_path),
                params={
                    "op": "CREATE",
                    "overwrite": "false",
                    "user.name": self.user,
                },
                data=source,
                timeout=self.timeout,
                allow_redirects=True,
            )
        response.raise_for_status()
        return {
            "local_path": str(local_path),
            "hdfs_path": hdfs_path,
            "size_bytes": local_path.stat().st_size,
        }

    def retrieve_file(self, hdfs_path: str, local_path: Path) -> Path:
        response = self.session.get(
            self._url(hdfs_path),
            params={"op": "OPEN", "user.name": self.user},
            timeout=self.timeout,
            allow_redirects=True,
            stream=True,
        )
        response.raise_for_status()

        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        with local_path.open("wb") as destination:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    destination.write(chunk)
        return local_path

    def list_directory(self, hdfs_directory: str) -> list[dict[str, Any]]:
        response = self.session.get(
            self._url(hdfs_directory),
            params={"op": "LISTSTATUS", "user.name": self.user},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json().get("FileStatuses", {}).get("FileStatus", [])

    def content_summary(self, hdfs_directory: str) -> dict[str, int]:
        response = self.session.get(
            self._url(hdfs_directory),
            params={"op": "GETCONTENTSUMMARY", "user.name": self.user},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(
            payload.get("ContentSummary"), dict
        ):
            raise ValueError(
                f"WebHDFS returned no content summary for {hdfs_directory}"
            )

        summary = payload["ContentSummary"]
        keys = ("directoryCount", "fileCount", "length", "spaceConsumed")
        try:
            return {key: int(summary[key]) for key in keys}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"WebHDFS returned an incomplete content summary for "
                f"{hdfs_directory}: {error}"
            ) from error
