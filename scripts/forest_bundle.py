"""Build a separate research bundle for Brazil forest-loss review."""

import json
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.features import geometry_mask
from rasterio.warp import transform, transform_geom

from imagery.context import fire_points
from imagery.forest_modis import missing_years
from imagery.forest_radar import comparable, risk, verify_triplet
from imagery.forest_sources import bounds, catalog
from imagery.forest_stack import intersects, polygons
from imagery.gfw_alerts import alerts


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def clip_polygon(geometry, grid):
    geom = transform_geom("EPSG:4326", grid["crs"], geometry)
    return geometry_mask(
        [geom],
        tuple(grid["size"][::-1]),
        rasterio.Affine(*grid["transform"]),
        invert=True,
    )


def gate(forest, usable, screened):
    if not forest:
        return "no_baseline"
    if usable / forest < 0.7:
        return "cloud_hold"
    return "candidate" if screened else "open"


def crosscheck(usable, flags, feeds):
    """Count each provider once, irrespective of repeated observations."""
    if flags is None or len(feeds) < 2:
        return None
    for layer in (usable, flags, *feeds.values()):
        if layer.shape != usable.shape or layer.dtype != bool or layer.ndim != 2:
            raise ValueError("Invalid cross-check grid")
    if np.any(flags & ~usable):
        raise ValueError("Flags outside eligible forest")
    overlap = np.stack(list(feeds.values())).sum(axis=0) >= 2
    return overlap & usable & ~flags


def build(data, model, output, images):
    evaluation = json.loads((model / "evaluation.json").read_text())
    if digest(model / "forest.joblib") != evaluation["model_sha256"]:
        raise ValueError("Unverified model")
    manifest = json.loads((model / "manifest.json").read_text())
    if manifest["model"] != evaluation["model_sha256"]:
        raise ValueError("Prediction manifest mismatch")
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for k, s in sorted(catalog(data).items()):
        folder = data / "forest" / k
        region = folder.parent / s["group"]
        epsg, x, y, n = s["grid"]
        grid = {
            "crs": f"EPSG:{epsg}",
            "size": [n, n],
            "transform": [10, 0, x, 0, -10, y],
            "pixel_size_m": 10,
        }
        box = bounds(s)
        a, _b, c = [f["acquired"] for f in s["frames"]]
        root = output / k
        root.mkdir(exist_ok=True)
        layers = {}

        def save(name, image, root=root, layers=layers):
            file = root / (name + ".png")
            image.save(file)
            layers[name] = digest(file)

        def paint(name, mask, color, n=n, save=save):
            img = Image.new("RGBA", (n, n), color)
            img.putalpha(Image.fromarray(mask.astype("uint8") * 165))
            save(name, img)

        if manifest["sites"][k] != {
            "mask": digest(model / (k + ".npy")),
            "inputs": digest(folder / "stack.npz"),
        }:
            raise ValueError("Stale predictions " + k)
        with np.load(folder / "stack.npz") as d:
            forest = d["forest"]
            usable = forest & d["okB"] & d["okC"]
            flags = np.load(model / (k + ".npy"))
            if (
                flags.dtype != bool
                or flags.shape != forest.shape
                or (flags & ~usable).any()
            ):
                raise ValueError("Invalid model support")
            status = gate(int(forest.sum()), int(usable.sum()), int(flags.sum()))
            ndvi = d["A"][0] - d["C"][0]
            nbr = d["A"][1] - d["C"][1]
            paint("forest", forest, "#22c55e")
            paint("excluded", forest & ~usable, "#93c5fd")
            if status in ("open", "candidate"):
                paint("loss", flags, "#f43f5e")
            for name, delta in (("ndvi", ndvi), ("nbr", nbr)):
                img = Image.new("RGBA", (n, n), "#ffb300")
                img.putalpha(
                    Image.fromarray(
                        (np.where(usable, np.clip(delta, 0, 1), 0) * 235).astype(
                            "uint8"
                        )
                    )
                )
                save(name, img)
            paint("history", (d["history"] > 0) & (d["history"] <= 24), "#a78bfa")
            if k.startswith("BR"):
                paint("reference", d["label"], "#22d3ee")

            def average(delta, usable=usable):
                return round(float(delta[usable].mean()), 4) if usable.any() else None

            metrics = {
                "baseline": int(forest.sum()),
                "usable": int(usable.sum()),
                "status": status,
                "loss": int(flags.sum()) if status in ("open", "candidate") else None,
                "mean_ndvi_drop": average(ndvi),
                "mean_nbr_drop": average(nbr),
            }
            coverage = {role: int(d["ok" + role].sum()) for role in "ABC"}
            coverage["joint"] = int((d["okA"] & d["okB"] & d["okC"]).sum())
        context = {"clear_pixels": coverage}
        feeds = {}
        for name, layer, field, color in (
            ("protected", "conservation_units_legal_amazon", "nome", "#d946ef"),
            ("indigenous", "indigenous_area_legal_amazon", "terrai_nom", "#6366f1"),
            ("alerts", "deter_amz", "classname", "#fb923c"),
        ):
            union = np.zeros_like(forest)
            matched = {}
            for bbox, feat in polygons(region, layer):
                if not intersects(box, bbox):
                    continue
                p = feat["properties"]
                if name == "alerts" and not a <= p["view_date"] <= c:
                    continue
                mask = clip_polygon(feat["geometry"], grid)
                if not mask.any():
                    continue
                uid = str(p["gid"] if name == "alerts" else p["id"])
                matched[uid] = {
                    "id": uid,
                    "name": p[field],
                    "date": p.get("view_date"),
                    "pixels": int(mask.sum()),
                }
                union |= mask
            context[name] = {
                "pixels": int(union.sum()),
                "records": list(matched.values()),
            }
            if name == "alerts":
                feeds[name] = union
            if union.any():
                paint(name, union, color)
        for name, feed, color in (
            ("glad", "umd_glad_landsat_alerts", "#d9ff18"),
            ("radd", "wur_radd_alerts", "#ff63cf"),
        ):
            if (region / (feed + ".tif")).exists():
                mask, context[name] = alerts(region / (feed + ".tif"), grid, a, c)
                feeds[name] = mask
                paint(name, mask, color)
        review = crosscheck(
            usable, flags if metrics["loss"] is not None else None, feeds
        )
        metrics["crosscheck"] = None if review is None else int(review.sum())
        if review is not None and review.any():
            paint("crosscheck", review, "#00e5ff")
        for layer, filename, color in (
            ("fire", "fire.json", "#ff4b00"),
            ("modis", "modis.json", "#df2779"),
        ):
            fire = region / filename
            context[layer] = None
            if not fire.exists():
                continue
            raw = json.loads(fire.read_text())
            if layer == "fire":
                if raw["start"] > a or raw["end"] < c:
                    continue
                records = [dict(**r, acq_date=r["alert__date"]) for r in raw["rows"]]
            else:
                records = raw["rows"]
                context["modis_missing"] = missing_years(raw["sources"], a, c)
                context["modis_sources"] = raw["sources"]
            points = fire_points(
                records, grid, date.fromisoformat(a), date.fromisoformat(c), radius_m=0
            )["features"]
            if layer == "fire" or not context["modis_missing"] or points:
                context[layer] = points
            if points:
                img = Image.new("RGBA", (n, n))
                draw = ImageDraw.Draw(img)
                for point in points:
                    lon, lat = point["geometry"]["coordinates"]
                    xx, yy = transform("EPSG:4326", grid["crs"], [lon], [lat])
                    i, j = (xx[0] - x) / 10, (y - yy[0]) / 10
                    draw.ellipse(
                        (i - 3, j - 3, i + 3, j + 3), fill=color, outline="white"
                    )
                save(layer, img)
        radar_files = ("radar.json", "radar.npz", "height.npy", "geometry.json")
        if all((folder / name).exists() for name in radar_files):
            radar = json.loads((folder / "radar.json").read_text())
            geom = json.loads((folder / "geometry.json").read_text())
            verify_triplet(s, radar, geom["items"])
            h = np.load(folder / "height.npy")
            if tuple(geom["grid"]) != tuple(s["grid"]) or h.shape != (n, n):
                raise ValueError("Misregistered elevation")
            blocked = risk(h)
            with np.load(folder / "radar.npz") as r:
                ok = comparable(r, blocked)
                if ok is not None:
                    radar.update(
                        terrain_excluded=int(blocked.sum()),
                        usable=int(ok.sum()),
                        dem=geom["dem"],
                    )
                    for channel in ("vh", "vv"):
                        alpha = np.zeros((n, n), dtype="uint8")
                        ratio = r["A" + channel][ok] / r["C" + channel][ok]
                        alpha[ok] = (np.clip(np.log10(ratio), 0, 1) * 220).astype(
                            "uint8"
                        )
                        img = Image.new("RGBA", (n, n), "#38bdf8")
                        img.putalpha(Image.fromarray(alpha))
                        save(channel, img)
                    context["radar"] = radar
        rgb = {}
        for f in s["frames"]:
            path = images / k / (f["role"] + "-" + f["acquired"] + ".png")
            with Image.open(path) as img:
                if img.size != (n, n):
                    raise ValueError("RGB dimensions differ")
            rgb[path.name] = digest(path)
        sources = {
            p.name: digest(p)
            for p in region.glob("*.*")
            if p.suffix in (".json", ".tif")
        }
        for role in "ABC":
            for path in [
                region / role / "item.json",
                *(
                    folder / role / (band + ".tif")
                    for band in ("nir", "red", "swir22", "scl")
                ),
            ]:
                sources[role + "/" + path.name] = digest(path)
        for name in radar_files:
            if (folder / name).exists():
                sources[name] = digest(folder / name)
        entry = {
            "site": k,
            "grid": grid,
            "frames": s["frames"],
            "split": evaluation["groups"].get(s["group"], "outside study period"),
            "metrics": metrics,
            "context": context,
            "layers": layers,
            "rgb": rgb,
            "inputs": sources,
            "stack_sha256": digest(folder / "stack.npz"),
            "model_sha256": evaluation["model_sha256"],
            "threshold": evaluation["threshold"],
            "confidence_available": False,
        }
        file = root / "report.json"
        file.write_text(
            json.dumps(entry, ensure_ascii=False, sort_keys=True), encoding="utf8"
        )
        rows[k] = dict(**metrics, sha256=digest(file))
        print(k, status, metrics["loss"], flush=True)
    index = output / "index.json"
    index.write_text(
        json.dumps({"sites": rows, "evaluation": evaluation}, sort_keys=True),
        encoding="utf8",
    )


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
