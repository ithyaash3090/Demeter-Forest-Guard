"""Attach an independent report to a copy of the imagery evidence."""

import argparse
import json
from datetime import date
from pathlib import Path

from PIL import Image, ImageChops

from backend.contracts import validate_imagery_manifest_alignment


def handoff(folder, source_id, report_date):
    if not source_id.strip():
        raise ValueError("Provide a source report ID")
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    if case.get("alert_date") is not None:
        raise ValueError("The evidence already has a report date")
    case.update(source_id=source_id.strip(), alert_date=date.fromisoformat(report_date).isoformat(),
                site_id=case["case_id"], title=f"{case['case_id']} imagery review",
                missing_inputs=["initial_change_mask", "followup_coverage"], hectares=None)
    masks = []
    for frame in case["frames"][:2]:
        path = (folder / frame["valid"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Invalid validity mask path")
        with Image.open(path) as mask:
            if list(mask.size) != frame["grid"]["size"] or mask.mode != "L" or sum(mask.histogram()[1:255]):
                raise ValueError("Invalid binary mask")
            masks.append(mask.convert("1"))
    usable = ImageChops.logical_and(*masks)
    case["metrics"] = dict(coverage_ab=usable.histogram()[255] / (usable.width * usable.height),
                           coverage_followup=None, persistence=None, flagged=None, visible=None,
                           persistent=None, state="needs_clearer_imagery")
    validate_imagery_manifest_alignment(case)
    return case


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--report-date", required=True)
    args = parser.parse_args()
    print(json.dumps(handoff(args.folder, args.source_id, args.report_date), indent=2))
