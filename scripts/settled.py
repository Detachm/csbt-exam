"""Restore active days from historical USDTSETTLED month files for reused tickers."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.check_index import PREFIX, entries, months
from scripts.download import EXCLUDE, download


def restore(out):
    manifest = out / "settled.json"
    if not manifest.exists():
        names = [
            p.split("/")[-2]
            for p in entries(PREFIX, "/")
            if p.endswith("USDTSETTLED/") or p.endswith("USDTSETTLEDSETTLED/")
        ]
        with ThreadPoolExecutor(max_workers=5) as pool:
            index = dict(zip(names, pool.map(months, names)))
        manifest.write_text(json.dumps(index, indent=2))
    index = json.loads(manifest.read_text())
    tasks = [
        (out / "cache", name, m, 0, True)
        for name, archive in index.items()
        if name.split("USDT")[0] not in EXCLUDE
        for m in archive
        if "2022-08" <= m <= "2026-04"
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        if "failed" in list(pool.map(download, tasks)):
            raise ValueError("Retry missing SETTLED archives")
    print(len(tasks), "SETTLED archives")


if __name__ == "__main__":
    restore(Path("data"))
