"""football-data.co.uk üzerinden CSV indirme — paralel + retry + session pooling."""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.ingest.config import BASE_URL, LEAGUES, SEASONS

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TIMEOUT_SECONDS = 30
MAX_WORKERS = 6   # Rate-limit'e takilmamak icin 6 paralel (12'de %30 FAIL aliyorduk)
MAX_RETRIES = 3   # Timeout sonrasi 3 deneme

# Thread-local session — her thread kendi keep-alive baglantisini kullanir
_thread_local = threading.local()


def _get_session() -> requests.Session:
    """Thread-local session: connection pool + retry."""
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        retry = Retry(
            total=MAX_RETRIES,
            backoff_factor=1.5,  # 1.5sn, 3sn, 6sn artarak bekle
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _thread_local.session = s
    return _thread_local.session


def csv_url(league_code: str, season_code: str) -> str:
    return f"{BASE_URL}/{season_code}/{league_code}.csv"


def target_path(season_label: str, league_code: str) -> Path:
    return RAW_DIR / f"{season_label}_{league_code}.csv"


def download_one(season_label: str, season_code: str, league_code: str) -> tuple[str, bool, str]:
    url = csv_url(league_code, season_code)
    dest = target_path(season_label, league_code)
    session = _get_session()
    # Manuel retry — request retries timeout'a uygulanmiyor (sadece status code)
    last_err = "unknown"
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=TIMEOUT_SECONDS)
            resp.raise_for_status()
            body = resp.content
            if not body.lstrip().lower().startswith(b"div") and b"," not in body[:200]:
                return (f"{season_label} {league_code}", False, "non-csv response")
            dest.write_bytes(body)
            size_kb = len(body) / 1024
            return (f"{season_label} {league_code}", True, f"{size_kb:.1f} KB")
        except requests.RequestException as e:
            last_err = str(e)[:80]
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 ** (attempt + 1))  # exponential backoff
    return (f"{season_label} {league_code}", False, last_err)


def main() -> int:
    """PARALEL indirme — 112 CSV ~10-20 saniyede.

    Eski seri yontem: 112 × 2-3 sn = 4-5 dakika.
    Yeni paralel: ThreadPoolExecutor ile {MAX_WORKERS} esanli istek.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s_label, s_code, l_code)
             for s_label, s_code in SEASONS.items()
             for l_code in LEAGUES]
    total = len(tasks)
    print(f"Indiriliyor: {total} CSV  ({MAX_WORKERS} paralel worker)", flush=True)

    results: list[tuple[str, bool, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(download_one, sl, sc, lc): (sl, sc, lc)
            for sl, sc, lc in tasks
        }
        for i, future in enumerate(as_completed(future_map), 1):
            r = future.result()
            results.append(r)
            name, success, info = r
            marker = "OK " if success else "FAIL"
            print(f"  [{i:>3}/{total}] [{marker}] {name:18s} {info}", flush=True)

    ok = sum(1 for _, success, _ in results if success)
    print(f"\n=== {ok}/{total} indirildi ===", flush=True)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
