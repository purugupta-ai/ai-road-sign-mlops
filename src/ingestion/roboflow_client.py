"""Minimal client for the documented Roboflow REST endpoints used by this project.

Endpoints used (all documented by Roboflow):
  POST {api_base}/{workspace}/{project}/search        -> list images (paginated)
  GET  {api_base}/{workspace}/{project}/images/{id}   -> image details + RAW annotation
  GET  <the image's 'original' URL>                   -> original image bytes

Safety rules:
  * The API key is sent ONLY in the Authorization header to api.roboflow.com.
  * The key is never logged, and image URLs are never placed in error messages.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

# Temporary problems worth retrying (rate limit and server-side hiccups)
RETRY_STATUS = {429, 500, 502, 503, 504}

# Only fields documented for the search endpoint
SEARCH_FIELDS = ["id", "name", "owner", "annotations", "split", "tags", "created"]


class RoboflowError(Exception):
    """Any failure talking to Roboflow. Messages never contain secrets."""


class RoboflowAuthError(RoboflowError):
    """HTTP 401/403: wrong key, or the key cannot access this project."""


class RoboflowClient:
    def __init__(
        self,
        api_base: str,
        workspace: str,
        project: str,
        api_key: str,
        timeout: int = 60,
        max_retries: int = 4,
        backoff: float = 2.0,
        delay: float = 0.3,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.workspace = workspace
        self.project = project
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.delay = delay

        # Session 1: talks to api.roboflow.com and carries the key in a header.
        self._api = requests.Session()
        self._api.headers.update({"Authorization": f"Bearer {api_key}"})

        # Session 2: downloads original images. It carries NO key.
        # "identity" asks the server not to compress, so file sizes can be checked.
        self._public = requests.Session()
        self._public.headers.update({"Accept-Encoding": "identity"})

    @property
    def _project_url(self) -> str:
        return f"{self.api_base}/{self.workspace}/{self.project}"

    def _wait_before_retry(self, attempt: int, retry_after: str | None) -> None:
        """Exponential backoff; respect the server's Retry-After if it sends one."""
        wait = self.backoff * (2 ** (attempt - 1))
        if retry_after and retry_after.isdigit():
            wait = max(wait, int(retry_after))
        time.sleep(wait)

    def _api_request(self, method: str, url: str, **kwargs) -> requests.Response:
        """Call the Roboflow API, retrying only on temporary errors."""
        last_problem = "unknown"
        for attempt in range(1, self.max_retries + 1):
            retry_after = None
            try:
                resp = self._api.request(method, url, timeout=self.timeout, **kwargs)
            except requests.RequestException as exc:
                # Only the exception TYPE is kept: its text could contain the URL.
                last_problem = type(exc).__name__
            else:
                if resp.status_code in (401, 403):
                    raise RoboflowAuthError(
                        f"HTTP {resp.status_code}: key rejected or no access to this project"
                    )
                if resp.status_code in RETRY_STATUS:
                    last_problem = f"HTTP {resp.status_code}"
                    retry_after = resp.headers.get("Retry-After")
                elif resp.ok:
                    return resp
                else:
                    raise RoboflowError(f"HTTP {resp.status_code} from Roboflow API")
            if attempt < self.max_retries:
                log.warning(
                    "Roboflow API problem (%s); retry %d of %d",
                    last_problem, attempt, self.max_retries - 1,
                )
                self._wait_before_retry(attempt, retry_after)
        raise RoboflowError(
            f"Roboflow API failed after {self.max_retries} attempts ({last_problem})"
        )

    def search_all(self, page_size: int = 250) -> tuple[int, list[dict]]:
        """List every image that is part of the project dataset (all pages)."""
        url = f"{self._project_url}/search"
        offset = 0
        total: int | None = None
        results: list[dict] = []
        while total is None or offset < total:
            body = {
                "in_dataset": True,   # only images that are in the dataset
                "offset": offset,
                "limit": page_size,
                "fields": SEARCH_FIELDS,
            }
            data = self._api_request("POST", url, json=body).json()
            total = int(data["total"])
            page = data.get("results", [])
            if not page:
                break
            results.extend(page)
            offset += len(page)
            time.sleep(self.delay)
        return int(total or 0), results

    def get_image_details(self, image_id: str) -> bytes:
        """Return the RAW JSON response bytes for one image (saved unchanged)."""
        url = f"{self._project_url}/images/{image_id}"
        return self._api_request("GET", url).content

    def download_file(self, url: str, dest: Path) -> int:
        """Download the original image bytes to dest. Returns the byte count.

        Writes to dest + '.part' first and renames only when the download is
        complete, so a half-downloaded file can never look finished.
        """
        tmp = dest.with_name(dest.name + ".part")
        last_problem = "unknown"
        for attempt in range(1, self.max_retries + 1):
            try:
                with self._public.get(url, stream=True, timeout=self.timeout) as resp:
                    if resp.status_code in RETRY_STATUS:
                        last_problem = f"HTTP {resp.status_code}"
                    elif not resp.ok:
                        raise RoboflowError(f"image download failed: HTTP {resp.status_code}")
                    else:
                        expected = resp.headers.get("Content-Length")
                        written = 0
                        with open(tmp, "wb") as fh:
                            for chunk in resp.iter_content(chunk_size=65536):
                                fh.write(chunk)
                                written += len(chunk)
                        if expected is not None and expected.isdigit() and int(expected) != written:
                            last_problem = "incomplete download"
                        else:
                            os.replace(tmp, dest)
                            return written
            except requests.RequestException as exc:
                last_problem = type(exc).__name__
            if attempt < self.max_retries:
                self._wait_before_retry(attempt, None)
        tmp.unlink(missing_ok=True)
        raise RoboflowError(
            f"image download failed after {self.max_retries} attempts ({last_problem})"
        )