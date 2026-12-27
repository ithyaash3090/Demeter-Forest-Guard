#!/usr/bin/env python3
"""Audit ML release compliance: pinned dependencies, model card, and benchmark citations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.audit_v2 import audit as audit_candidate
from ml.release import check_evaluation, load_release
from scripts.verify_handover import checked_reference


def check_requirements_alignment(repo_root: Path) -> List[str]:
    """Audit direct and included pins used by imagery and ML installs."""
    root = repo_root.resolve()
    errors: List[str] = []
    pins: dict[str, tuple[str, str]] = {}
    seen: set[Path] = set()

    def visit(path: Path, parents: tuple[Path, ...] = ()) -> None:
        path = path.resolve()
        if not path.is_relative_to(root):
            errors.append("Requirements include outside repository")
            return
        label = path.relative_to(root).as_posix()
        if path in parents:
            errors.append(f"Circular requirements include at {label}")
            return
        if path in seen:
            return
        seen.add(path)
        if not path.is_file():
            errors.append(f"Missing {label}")
            return
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.partition("#")[0].strip()
            if not line:
                continue
            if line.startswith(("-r ", "--requirement ")):
                visit(path.parent / line.split(maxsplit=1)[1], (*parents, path))
                continue
            source = f"{label}:{number}"
            match = re.fullmatch(r"([\w.-]+)\s*==\s*([\w.+!-]+)", line)
            if not match:
                errors.append(f"Unpinned dependency in {source}: {line}")
                continue
            name = re.sub(r"[-_.]+", "-", match[1]).lower()
            version = match[2]
            previous, origin = pins.setdefault(name, (version, source))
            if previous != version:
                errors.append(f"Version mismatch for {name}: {origin} has {previous}, {source} has {version}")

    for filename in ("ml/requirements.txt", "requirements-datasets.txt", "imagery/requirements.txt"):
        visit(root / filename)
    return errors


def check_docs_and_benchmarks(repo_root: Path) -> List[str]:
    """Cross-check MODEL_CARD.md, README.md, and benchmark JSONs for measured numbers."""
    errors: List[str] = []
    model_card = repo_root / "ml" / "MODEL_CARD.md"
    readme = repo_root / "README.md"

    if not model_card.exists():
        errors.append("Missing ml/MODEL_CARD.md")
        return errors
    if not readme.exists():
        errors.append("Missing README.md")
        return errors

    mc_text = model_card.read_text(encoding="utf-8")
    rm_text = readme.read_text(encoding="utf-8")

    # Verify required scope-limit statements
    required_mc_phrases = [
        "No cross-domain accuracy claim",
        "No field-verified ground truth in Brazil",
        "JL1-CD-Trees",
    ]
    for phrase in required_mc_phrases:
        if phrase not in mc_text:
            errors.append(f"ml/MODEL_CARD.md missing required scope phrase: {phrase!r}")

    if "Benchmark results cannot establish accuracy at the Brazilian sites" not in rm_text:
        errors.append("README.md missing Brazilian site benchmark disclaimer")

    # Validate the actual API projection against the frozen confusion counts.
    try:
        reference = checked_reference(repo_root)
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid benchmark release: {exc}")
    else:
        labels = {"rgb_diff_baseline": "RGB difference", "siamese_unet_resnet34": "Siamese U-Net"}
        rows = [[cell.strip() for cell in line.strip("|").split("|")]
                for line in rm_text.splitlines() if line.startswith("|")]
        for model in reference.models:
            label = labels[model.model_name]
            values = (model.decision_threshold, model.iou, model.precision, model.recall,
                      model.f1, model.false_positive_rate)
            matches = [row[1:] for row in rows if row[0] == label]
            try:
                if len(matches) != 1 or tuple(map(float, matches[0])) != values:
                    errors.append(f"README.md benchmark mismatch for {label}")
            except ValueError:
                errors.append(f"README.md invalid benchmark numbers for {label}")

    evaluation = repo_root / "build/ml_benchmark/forest_change_p3t4.json"
    if evaluation.is_file():
        try:
            check_evaluation(load_release(repo_root / "ml/forest_change_v1.json"), evaluation.read_bytes())
        except (OSError, ValueError) as exc:
            errors.append(f"Invalid evaluation evidence: {exc}")

    # Ensure measured CPU benchmark numbers in MODEL_CARD.md are present
    expected_measured_numbers = ["4.83", "262.26", "231,273", "219,846", "126,509", "212,042"]
    for num in expected_measured_numbers:
        if num not in mc_text:
            errors.append(f"ml/MODEL_CARD.md missing measured benchmark value: {num}")

    return errors


def run_audit(repo_root: Path) -> Tuple[bool, List[str]]:
    """Run all ML release compliance checks."""
    errors: List[str] = []
    errors.extend(check_requirements_alignment(repo_root))
    errors.extend(check_docs_and_benchmarks(repo_root))
    try:
        audit_candidate(json.loads((repo_root / "ml/forest_change_v2.json").read_bytes()))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(f"Invalid v2 candidate evidence: {exc}")
    return (len(errors) == 0, errors)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit ML release compliance.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    args = parser.parse_args(argv)

    ok, errors = run_audit(args.repo_root)
    if ok:
        print("ML release compliance audit PASSED.")
        return 0

    print("ML release compliance audit FAILED:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
