"""Verify JSON handovers offline against Forest-Change v1 and optionally a trusted DB."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from backend.db import build_coverage_breakdown, build_dates_summary, get_case_detail
from backend.evidence import evaluate_raw_counts
from backend.models import CaseExportResponse, ExportBenchmark
from backend.validation import validate_frame_sequence_and_grid
from ml.release import METRICS, load_release

ROOT = Path(__file__).resolve().parents[1]


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _read_json(data: bytes) -> dict:
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                     parse_constant=_finite, parse_float=_finite)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def checked_reference(root: Path = ROOT) -> ExportBenchmark:
    """Recompute metrics from frozen counts before trusting the packaged API table."""
    release = load_release(root / "ml/forest_change_v1.json")
    data = _read_json((root / "backend/forest_change_benchmark.json").read_bytes())
    reference = ExportBenchmark.model_validate(data, strict=True)
    if data != reference.model_dump():
        raise ValueError("Unexpected benchmark fields")
    for key in ("dataset_id", "dataset_revision", "split_counts", "linked_groups", "scope_limitation"):
        if getattr(reference, key) != getattr(release, key):
            raise ValueError(f"Benchmark {key} differs from release")
    if not reference.limitations or any(not note.strip() for note in reference.limitations):
        raise ValueError("Missing benchmark limitations")
    if sorted(m.model_name for m in reference.models) != sorted(release.models):
        raise ValueError("Benchmark must include each released detector exactly once")
    for row in reference.models:
        frozen = release.models[row.model_name]
        expected = {
            "model_version": frozen.model_version,
            "evaluation_split": release.evaluation_split,
            "score_type": "calibrated_probability",
            "decision_threshold": frozen.decision_threshold,
            "threshold_selected_on": release.threshold_selected_on,
            "calibration_method": frozen.parameters.method,
            "checkpoint_sha256": frozen.checkpoint_sha256,
            "provenance_id": frozen.provenance_id,
            **{key: getattr(frozen.metrics, key) for key in METRICS},
        }
        for key, value in expected.items():
            if getattr(row, key) != value:
                raise ValueError(f"{row.model_name}.{key} differs from release")
    return reference


def _benchmark_errors(actual: ExportBenchmark | None, reference: ExportBenchmark) -> list[str]:
    if actual is None:
        return ["benchmark.missing"]
    errors = [f"benchmark.{key}" for key in type(reference).model_fields
              if key != "models" and getattr(reference, key) != getattr(actual, key)]
    rows = {m.model_name: m for m in actual.models}
    if len(rows) != len(actual.models) or set(rows) != {m.model_name for m in reference.models}:
        return errors + ["benchmark.detectors"]
    for model in reference.models:
        row = rows[model.model_name]
        errors.extend(f"benchmark.{model.model_name}.{key}" for key in type(model).model_fields
                      if getattr(model, key) != getattr(row, key))
    return errors


def _case_errors(report: CaseExportResponse) -> list[str]:
    case = report.case
    errors = []
    history = report.decision_history
    ids = [row.decision_id for row in history]
    if (history != case.decisions or ids != sorted(set(ids))
            or case.latest_decision != (history[-1] if history else None)):
        errors.append("history.order_or_content")
    if any(row.case_id != case.case_id or row.evidence_version > case.version
           or row.decision_id <= 0 or not row.reason.strip() or not row.reviewer.strip()
           for row in history):
        errors.append("history.identity_or_evidence")
    try:
        times = [datetime.fromisoformat(row.created_at) for row in history]
        times.append(datetime.fromisoformat(report.exported_at))
        if any(value.tzinfo is None for value in times) or times != sorted(times):
            errors.append("history.timestamp")
    except ValueError:
        errors.append("history.timestamp")
    if not report.disclaimer.strip():
        errors.append("disclaimer.missing")
    try:
        validate_frame_sequence_and_grid([frame.model_dump(mode="json") for frame in case.frames])
    except ValueError:
        errors.append("case.frame_grid")
    if case.dates_summary != build_dates_summary(case, case.frames, case.alerts):
        errors.append("case.dates_summary")
    if (case.confidence_available != (case.calibrated_confidence is not None)
            or any(x is not None and not 0 <= x <= 1 for x in (case.model_score, case.calibrated_confidence))):
        errors.append("case.confidence_or_score")
    metrics = case.metrics
    if ((metrics.visible is not None and metrics.flagged is None)
            or (metrics.persistent is not None and metrics.visible is None)
            or (len(case.frames) < 3 and (metrics.visible is not None or metrics.persistent is not None))):
        errors.append("case.incomplete_counts")
    try:
        evidence = evaluate_raw_counts(
            coverage_ab=metrics.coverage_ab, flagged=metrics.flagged,
            visible=metrics.visible, persistent=metrics.persistent, has_followup=len(case.frames) == 3,
        )
    except ValueError:
        return errors + ["case.pixel_counts"]
    if case.coverage_breakdown != build_coverage_breakdown(metrics, case.frames):
        errors.append("case.coverage_breakdown")
    if (case.queue_state != evidence.queue_state or metrics.state != evidence.imagery_state
            or (case.priority_score is not None and (
                evidence.queue_state != "ranked" or not 0 <= case.priority_score <= case.priority_max
            ))):
        errors.append("case.queue_or_priority")
    # Seed ratios can be rounded to two places. Gate on unrounded counts above.
    for field in ("coverage_followup", "persistence"):
        saved, computed = getattr(metrics, field), getattr(evidence, field)
        if saved != computed and (computed is None or saved != round(computed, 2)):
            errors.append(f"case.metrics.{field}")
    return errors


def _compare_db(report: CaseExportResponse, database: Path) -> list[str]:
    """Read one consistent snapshot without creating, seeding or migrating a database."""
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("BEGIN")
        current = get_case_detail(conn, report.case.case_id)
    if current is None:
        return ["database.case_missing"]
    return [f"database.case.{key}" for key in type(current).model_fields
            if getattr(current, key) != getattr(report.case, key)]


def inspect_file(path: Path, reference: ExportBenchmark, database: Path | None = None) -> dict:
    """Return diagnostic paths only. Never echo reviewer notes or validation inputs."""
    result = {"file": path.name, "passed": False, "errors": []}
    try:
        data = path.read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        raw = _read_json(data)
        report = CaseExportResponse.model_validate_json(data, strict=True)
    except OSError:
        return {**result, "errors": ["file.unreadable"]}
    except (ValueError, RecursionError):
        return {**result, "errors": ["file.invalid_json_or_schema"]}
    errors = _benchmark_errors(report.benchmark, reference)
    if report.benchmark and report.benchmark.model_dump() != raw["benchmark"]:
        errors.append("benchmark.unexpected_fields")
    if report.model_dump(mode="json") != raw:
        errors.append("case.incomplete_snapshot")
    errors.extend(_case_errors(report))
    if database is not None:
        try:
            errors.extend(_compare_db(report, database))
        except (OSError, sqlite3.Error, ValueError, IndexError):
            errors.append("database.unavailable_or_invalid")
    return {**result, "case_id": report.case.case_id, "version": report.case.version,
            "decision_count": len(report.decision_history), "passed": not errors, "errors": errors}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+", help="Server JSON handovers")
    parser.add_argument("--db", type=Path, help="Compare with the current SQLite snapshot, read-only")
    args = parser.parse_args(argv)
    try:
        reference = checked_reference()
    except (OSError, ValueError):
        print(json.dumps({"passed": False, "errors": ["release.invalid_reference"]}))
        return 1
    results = [inspect_file(path, reference, args.db) for path in args.files]
    passed = all(row["passed"] for row in results)
    print(json.dumps({"passed": passed, "dataset_revision": reference.dataset_revision,
                      "database_requested": args.db is not None, "files": results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
