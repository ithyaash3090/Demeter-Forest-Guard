"""Build two synthetic handoffs for API and UI integration. No satellite data."""

import json
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .evidence import measure, validate_sequence


def rectangle(box):
    mask = Image.new("1", (32, 32))
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    return mask


def build(root, cloudy=False):
    case = "SIM-CLOUD" if cloudy else "SIM-CLEAR"
    folder = Path(root) / case
    folder.mkdir(parents=True, exist_ok=True)
    grid = dict(crs="LOCAL_SYNTHETIC", size=[32, 32],
                transform=[10, 0, 0, 0, -10, 320], pixel_size_m=10)
    frames = []
    valid = rectangle((0, 0, 31, 31))
    followup = rectangle((0, 0, 15 if cloudy else 18, 31))
    initial = rectangle((10, 10, 19, 19))
    later = rectangle((10, 10, 18, 18))
    for role, day, mask, change in [
        ("A", "2023-07-01", valid, None),
        ("B", "2024-07-01", valid, initial),
        ("C", "2025-07-01", followup, later),
    ]:
        rgb = Image.new("RGB", valid.size, "#245336")
        if change is not None:
            rgb.paste("#b48958", (0, 0, *rgb.size), change)
        rgb = Image.composite(rgb, Image.new("RGB", rgb.size, "#dddddd"), mask)
        rgb.save(folder / f"{role}.png")
        mask.save(folder / f"{role}-valid.png")
        frames.append(dict(role=role, acquired=day, grid=grid,
                           image=f"{role}.png", valid=f"{role}-valid.png"))
    validate_sequence(frames)
    overlays = {}
    intensity = initial.convert("L")
    outline = ImageChops.subtract(intensity, intensity.filter(ImageFilter.MinFilter(3)))
    for name, alpha, color in [("outline", outline, "yellow"), ("change", intensity, "red")]:
        layer = Image.new("RGBA", valid.size, color)
        layer.putalpha(alpha.point(lambda value: value // 2) if name == "change" else alpha)
        overlays[name] = f"{name}.png"
        layer.save(folder / overlays[name])
    manifest = dict(case_id=case, source="simulated", version=1, alert_date="2024-07-03",
                    frames=frames, overlays=overlays, hectares=None,
                    metrics=measure(valid, valid, followup, initial, later))
    (folder / "case.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    for cloudy in (False, True):
        result = build("build/imagery", cloudy)
        print(result["case_id"], result["metrics"])
