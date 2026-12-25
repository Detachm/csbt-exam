"""Verify historical contract coverage independently against 5m K-line listings."""

import json
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from scripts.archive_index import INDEX

PREFIX = "data/futures/um/monthly/klines/"


def entries(prefix, delimiter=""):
    marker = ""
    while True:
        query = urlencode(dict(prefix=prefix, delimiter=delimiter, marker=marker), safe="/")
        for attempt in range(6):
            try:
                with urlopen(INDEX + "?" + query, timeout=35) as response:
                    tree = ET.fromstring(response.read())
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2 ** (attempt + 1))
        keys = [e.text for e in tree.findall("{*}Contents/{*}Key")]
        keys.extend(e.text for e in tree.findall("{*}CommonPrefixes/{*}Prefix"))
        yield from keys
        if tree.findtext("{*}IsTruncated") == "false":
            return
        marker = tree.findtext("{*}NextMarker") or max(keys)


def months(symbol):
    path = Path("data/cache") / (symbol + ".json")
    if path.exists():
        return json.loads(path.read_text())
    prefix = PREFIX + symbol + "/5m/"
    result = sorted(
        k[-11:-4]
        for k in entries(prefix)
        if k.endswith(".zip") and "2022-08" <= k[-11:-4] <= "2026-04"
    )
    path.write_text(json.dumps(result))
    return result


def check():
    names = sorted({p.split("/")[-2] for p in entries(PREFIX, "/") if p.endswith("USDT/")})
    print(len(names), flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        k = dict(zip(names, pool.map(months, names)))
    k = {s: m for s, m in k.items() if m}
    Path("data/klines.json").write_text(json.dumps(k, indent=2, ensure_ascii=False))
    f = json.loads(Path("data/archives.json").read_text())
    print("Only K-lines", sorted(k.keys() - f.keys()))
    print("Only funding", sorted(f.keys() - k.keys()))
