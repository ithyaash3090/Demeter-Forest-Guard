"""Cache NASA FIRMS Brazil MODIS tables and prefilter records by region."""

import csv
import hashlib
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import requests

from .forest_sources import catalog, regions


def collect(root):
    sites = catalog(root)
    boxes = dict(regions(sites))
    folder = root / "forest" / "firms"
    folder.mkdir(exist_ok=True)
    dates = [
        date.fromisoformat(f["acquired"]) for s in sites.values() for f in s["frames"]
    ]
    feeds = {k: [] for k in boxes}
    sources = {}
    for year in range(min(dates).year, max(dates).year + 1):
        name = f"modis_{year}_Brazil.csv"
        url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/{name}"
        path = folder / name
        if not path.exists():
            r = requests.get(url, timeout=120)
            if r.status_code == 404:
                print("Unavailable", year, flush=True)
                continue
            r.raise_for_status()
            if not r.content.startswith(b"latitude,longitude,"):
                raise ValueError("Unexpected FIRMS table")
            path.write_bytes(r.content)
        first, last = "9999", ""
        with path.open(newline="", encoding="utf8") as f:
            for row in csv.DictReader(f):
                day = row["acq_date"]
                if date.fromisoformat(day).year != year or row["instrument"] != "MODIS":
                    raise ValueError("Unexpected FIRMS observation")
                first, last = min(day, first), max(day, last)
                x, y = float(row["longitude"]), float(row["latitude"])
                for k, (w, s, e, n) in boxes.items():
                    if w <= x <= e and s <= y <= n:
                        feeds[k].append(row)
        if not last:
            raise ValueError("Empty annual table")
        sources[year] = {
            "url": url,
            "first": first,
            "last": last,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "retrieved": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
        }
        print(year, first, last, flush=True)
    for k, rows in feeds.items():
        (root / "forest" / k / "modis.json").write_text(
            json.dumps({"sources": sources, "rows": rows})
        )


def missing_years(sources, a, c):
    gaps = []
    for year in range(int(a[:4]), int(c[:4]) + 1):
        item = sources.get(str(year))
        if (
            not item
            or item["first"] > max(a, f"{year}-01-01")
            or item["last"] < min(c, f"{year}-12-31")
        ):
            gaps.append(year)
    return gaps


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
