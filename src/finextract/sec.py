"""Polite, disk-cached access to SEC EDGAR (sec.gov / data.sec.gov).

Every response is cached on disk under ``data/raw/`` so that rebuilding the
dataset never re-hits EDGAR. Requests are throttled well below the SEC's
10 requests/second fair-access limit.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import requests

USER_AGENT = os.environ.get("FINEXTRACT_SEC_UA", "FinExtract research rudramantri.dev@gmail.com")
MAX_RPS = 8.0
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = Path(os.environ.get("FINEXTRACT_RAW_DIR", ROOT / "data" / "raw"))

_lock = threading.Lock()
_last_request = 0.0
_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        _session = s
    return _session


def _throttle() -> None:
    global _last_request
    with _lock:
        wait = (1.0 / MAX_RPS) - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def cache_path(url: str) -> Path:
    """Deterministic cache location for a URL (keeps the file name readable)."""
    name = url.rstrip("/").rsplit("/", 1)[-1] or "index"
    digest = hashlib.sha1(url.encode()).hexdigest()[:10]
    host = url.split("/")[2]
    return RAW_DIR / host / f"{digest}-{name}"


def fetch(url: str, *, retries: int = 4) -> bytes:
    """GET ``url`` with caching, throttling and simple backoff on 429/5xx."""
    path = cache_path(url)
    if path.exists():
        return path.read_bytes()
    last_exc: Exception | None = None
    for attempt in range(retries):
        _throttle()
        try:
            resp = _get_session().get(url, timeout=60)
        except requests.RequestException as exc:  # network hiccup
            last_exc = exc
            time.sleep(2**attempt)
            continue
        if resp.status_code == 200:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(resp.content)
            tmp.replace(path)
            return resp.content
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** (attempt + 1))
            last_exc = RuntimeError(f"HTTP {resp.status_code} for {url}")
            continue
        resp.raise_for_status()
    raise RuntimeError(f"giving up on {url}: {last_exc}")


def fetch_json(url: str) -> dict:
    return json.loads(fetch(url))


def company_facts(cik: str) -> dict:
    return fetch_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json")


def submissions(cik: str) -> dict:
    return fetch_json(f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json")


def filing_document(cik: str, accession: str, primary_document: str) -> str:
    acc = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{primary_document}"
    return fetch(url).decode("utf-8", errors="replace")


def ticker_map() -> dict[str, str]:
    """Ticker -> 10-digit CIK from SEC's public company_tickers.json."""
    data = fetch_json("https://www.sec.gov/files/company_tickers.json")
    return {row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()}
