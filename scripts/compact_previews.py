"""Losslessly shrink generated review PNGs before publication."""

from io import BytesIO

from PIL import Image


def indexed(rgba):
    """Encode exact RGBA tuples, including colour under fully transparent pixels."""
    colours = rgba.getcolors(256)
    if not colours:
        return None
    palette = sorted(value for _, value in colours)
    lookup = {value: i for i, value in enumerate(palette)}
    values = rgba.get_flattened_data() if hasattr(rgba, "get_flattened_data") else rgba.getdata()
    result = Image.frombytes("P", rgba.size, bytes(lookup[v] for v in values))
    result.putpalette(bytes(channel for value in palette for channel in value[:3]))
    result.info["transparency"] = bytes(value[3] for value in palette)
    return result


def compact(path):
    original = path.read_bytes()
    with Image.open(BytesIO(original)) as image:
        if image.format != "PNG" or image.n_frames != 1:
            raise ValueError("Only single-frame PNGs are supported")
        # Preserve display profiles and georeferencing on non-generated inputs.
        if set(image.info) - {"transparency"} or image.mode not in ("RGB", "RGBA"):
            return len(original), len(original)
        reference = image.convert("RGBA")
        best = original
        for candidate in (image, indexed(reference)):
            if candidate is None:
                continue
            buffer = BytesIO()
            candidate.save(buffer, format="PNG", optimize=True)
            data = buffer.getvalue()
            if len(data) >= len(best):
                continue
            with Image.open(BytesIO(data)) as decoded:
                if decoded.size != image.size or decoded.convert("RGBA").tobytes() != reference.tobytes():
                    raise ValueError(f"Re-encoding changed samples in {path.name}")
            best = data
        if best is not original:
            path.write_bytes(best)
        return len(original), len(best)


def compact_set(folder):
    before = after = 0
    for path in sorted(folder.glob("*.png")):
        initial, final = compact(path)
        before += initial
        after += final
    return before, after
