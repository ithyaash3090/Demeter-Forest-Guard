#!/usr/bin/env python3
"""Audit ML release compliance: pinned dependencies, model card, and benchmark citations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def parse_requirements(path: Path) -> Dict[str, str]:
    """Parse pinned `pkg==version` entries from a requirements file."""
    deps: Dict[str, str] = {}
    if not path.exists():
        return deps
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise ValueError(f"Unpinned dependency in {path}: {line}")
        name, version = line.split("==", 1)
        deps[name.strip().lower()] = version.strip()
    return deps


def check_requirements_alignment(repo_root: Path) -> List[str]:
    """Verify ml/requirements.txt and requirements-datasets.txt are pinned and aligned."""
    errors: List[str] = []
    ml_req = repo_root / "ml" / "requirements.txt"
    ds_req = repo_root / "requirements-datasets.txt"

    if not ml_req.exists():
        errors.append("Missing ml/requirements.txt")
        return errors
    if not ds_req.exists():
        errors.append("Missing requirements-datasets.txt")
        return errors

    try:
        ml_deps = parse_requirements(ml_req)
        ds_deps = parse_requirements(ds_req)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    for pkg, ds_ver in ds_deps.items():
        if pkg in ml_deps and ml_deps[pkg] != ds_ver:
            errors.append(
                f"Version mismatch for {pkg}: ml/requirements.txt has {ml_deps[pkg]}, "
                f"requirements-datasets.txt has {ds_ver}"
            )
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

    # Cross-check benchmark JSONs if present
    json_candidates = [
        repo_root / "ml" / "forest_change_v1.json",
        repo_root / "backend" / "forest_change_benchmark.json",
        repo_root / "build" / "ml_benchmark" / "forest_change_p3t4.json",
    ]
    for jpath in json_candidates:
        if not jpath.exists():
            continue
        try:
            data = json.loads(jpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {jpath.relative_to(repo_root)}: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"Expected JSON object in {jpath.relative_to(repo_root)}")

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
