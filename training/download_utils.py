"""Resilient HTTP download helper with timeout, User-Agent, retry, and atomic write."""
from __future__ import annotations

import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_USER_AGENT = "pico-intent-router-pretrain/0.3.2"


def download_with_retry(
    url: str,
    dest: Path,
    *,
    timeout: int = 60,
    retries: int = 3,
    backoff_sec: float = 2.0,
) -> Path:
    """Download `url` to `dest` with retries and atomic rename on completion."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            tmp_path.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                wait = backoff_sec * (2 ** (attempt - 1))
                print(f"[download] attempt {attempt}/{retries} failed ({exc}); retrying in {wait:.1f}s...")
                time.sleep(wait)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err
