"""List historical Binance USD-M perpetual funding archives, including delistings."""

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

PREFIX = "data/futures/um/monthly/fundingRate/"
INDEX = "https://s3.ap-northeast-1.amazonaws.com/data.binance.vision"


def discover(directory):
    directory.mkdir(parents=True, exist_ok=True)
    marker = ""
    result = {}
    for page in range(1, 1000):
        cache = directory / f"index-{page}.xml"
        if not cache.exists():
            url = (
                INDEX
                + "?"
                + urlencode(dict(prefix=PREFIX, marker=marker, **{"max-keys": 1000}), safe="/")
            )
            for attempt in range(7):
                try:
                    with urlopen(url, timeout=45) as response:
                        data = response.read()
                    ET.fromstring(data)
                    cache.write_bytes(data)
                    break
                except Exception:
                    if attempt == 6:
                        raise
                    time.sleep(min(2 ** (attempt + 1), 60))
        root = ET.parse(cache)
        if (root.findtext("{*}Marker") or "") != marker:
            raise ValueError("Archive index pagination changed")
        for entry in root.findall("{*}Contents"):
            marker = entry.findtext("{*}Key")
            symbol, name = marker[len(PREFIX) :].split("/")
            if not symbol.endswith("USDT") or not name.endswith(".zip"):
                continue
            month = name.removeprefix(symbol + "-fundingRate-")[:-4]
            if "2022-08" <= month <= "2026-04" and len(month) == 7:
                result.setdefault(symbol, {})[month] = int(entry.findtext("{*}Size"))
        print(page, marker, len(result), flush=True)
        if root.findtext("{*}IsTruncated") == "false":
            return result
    raise ValueError("Incomplete archive index")


if __name__ == "__main__":
    out = Path("data")
    index = discover(out / "cache")
    (out / "archives.json").write_text(json.dumps(index, indent=2, ensure_ascii=False))
    print(len(index), sum(map(len, index.values())))
