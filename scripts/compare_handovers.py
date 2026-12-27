"""Compare two downloaded JSON handovers, oldest first, without a running API.

Run python -m scripts.compare_handovers earlier.json later.json
Add --json for structured output. Exit 1 flags altered or removed history.
This compares supplied files only and cannot establish authenticity.
"""

import argparse
import json
from pathlib import Path


def unpack(report):
    if not isinstance(report, dict) or not isinstance(report.get("case"), dict):
        raise ValueError("Expected a JSON case handover")
    case = report["case"]
    case_id = case.get("case_id")
    history = report.get("decision_history")
    if not isinstance(case_id, str) or not case_id.strip() or not isinstance(history, list):
        raise ValueError("Missing case ID or decision history")
    if case.get("decisions", history) != history:
        raise ValueError("Case and handover decision histories disagree")
    decisions = {}
    for row in history:
        if not isinstance(row, dict) or row.get("case_id") != case_id:
            raise ValueError("Decision does not belong to this case")
        key = row.get("decision_id")
        if type(key) is not int or key <= 0 or key in decisions:
            raise ValueError("Missing, invalid or repeated decision ID")
        decisions[key] = row
    return case, decisions


def compare(earlier, later):
    before, old = unpack(earlier)
    after, new = unpack(later)
    if before["case_id"] != after["case_id"]:
        raise ValueError("Choose exports for the same case")
    fields = ("source_id", "version", "queue_state", "priority_score", "frames",
              "metrics", "alerts", "protected_area", "nearby_fire_count", "missing_inputs")
    changes = {}
    for field in fields:
        if before.get(field) == after.get(field) and (field in before) == (field in after):
            continue
        if field in ("metrics", "frames", "alerts", "missing_inputs"):
            changes[field] = "updated"
        else:
            changes[field] = [before.get(field, "(missing)"), after.get(field, "(missing)")]
    modified = {}
    for key, row in old.items():
        if key in new and new[key] != row:
            modified[key] = sorted(k for k in row.keys() | new[key].keys()
                                   if k not in row or k not in new[key] or row[k] != new[key][k])
    return {
        "case_id": before["case_id"],
        "evidence_changes": changes,
        "added_decisions": [key for key in new if key not in old],
        "removed_decisions": [key for key in old if key not in new],
        "modified_decision_fields": modified,
        "history_preserved": list(new.items())[:len(old)] == list(old.items()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(*(json.loads(p.read_text(encoding="utf-8-sig"))
                           for p in (args.earlier, args.later)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for field, value in result.items():
            print(field.replace("_", " ").capitalize(), json.dumps(value), sep="  ")
        if not result["history_preserved"]:
            print("Warning: earlier decisions were edited, removed, reordered or displaced.")
    return 0 if result["history_preserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
