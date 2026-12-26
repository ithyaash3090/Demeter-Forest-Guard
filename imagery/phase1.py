"""Run Phase 1 from local source rasters to a verified, portable archive."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def resolve_inputs(site, index, variant=None, datasets=Path("datasets")):
    """Match the shared follow-up unless the user asks for a different C."""
    july = bool(re.fullmatch(r"BR\d{3}", site))
    root = datasets / ("july_256" if july else "brazil_hackathon")
    if site not in index:
        if july:
            raise ValueError(f"Missing July index entry: {site}")
        return root, variant == "cloudy", None
    if july:
        if variant == "cloudy":
            raise ValueError("No alternate cloudy C in the July series")
        return root, False, index
    catalog = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    observations = {s["site_id"]: s["observations"] for s in catalog["sites"]}[site]
    expected = index[site]["frames"][2]["stac_id"]
    matching = [v for v in ("clear", "cloudy")
                if observations.get("C_" + v, {}).get("stac_id") == expected]
    if len(matching) != 1:
        raise ValueError(f"Cannot identify the indexed follow-up for {site}")
    chosen = variant or matching[0]
    reference = index
    if chosen != matching[0]:
        # Keep A/B and site bounds under validation even on an alternate follow-up.
        alt = observations["C_" + chosen]
        ref = index[site]
        frames = ref["frames"][:2] + [dict(role="C", acquired=alt["datetime"][:10],
                                           stac_id=alt["stac_id"])]
        reference = {site: dict(ref, frames=frames)}
    return root, chosen == "cloudy", reference


def run(site, root, output, cloudy=False, index=None):
    from .align import align
    from .bundle import package
    from .contract import validate_case, verify_files
    from .previews import previews

    folder = output / site / ("cloudy" if cloudy else "clear")
    align(site, root, folder, cloudy)
    case = previews(folder)
    validate_case(case, index)
    archive = package(folder)
    with TemporaryDirectory() as tmp, ZipFile(archive) as packaged:
        expected = set(json.loads(packaged.read("case.json"))["sha256"]) | {"case.json", "index.html"}
        if set(packaged.namelist()) != expected or len(packaged.namelist()) != len(expected):
            raise ValueError("Archive file inventory differs from manifest")
        packaged.extractall(tmp)
        evidence = json.loads((Path(tmp) / "case.json").read_text(encoding="utf-8"))
        validate_case(evidence, index)
        verify_files(evidence, Path(tmp))
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="BR051, BR012, BR021 or an installer site ID")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cloudy", dest="variant", action="store_const", const="cloudy")
    group.add_argument("--clear", dest="variant", action="store_const", const="clear")
    parser.add_argument("--output", type=Path, default=Path("build/phase1"))
    args = parser.parse_args()
    index = json.loads(Path("frontend/src/sites.json").read_text(encoding="utf-8"))
    root, cloudy, reference = resolve_inputs(args.site, index, args.variant)
    print(run(args.site, root, args.output, cloudy, reference))
