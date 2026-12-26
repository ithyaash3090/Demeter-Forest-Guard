"""Run Phase 1 from local source rasters to a verified, portable archive."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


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
    parser.add_argument("--cloudy", action="store_true", help="Use indexed cloudy C if present")
    parser.add_argument("--output", type=Path, default=Path("build/phase1"))
    args = parser.parse_args()
    index = json.loads(Path("frontend/src/sites.json").read_text(encoding="utf-8"))
    july = args.site in index
    root = Path("datasets/july_256" if july else "datasets/brazil_hackathon")
    print(run(args.site, root, args.output, args.cloudy, index if july else None))
