"""Build a separate, allowlisted report without copying arbitrary input fields."""

import argparse
import json
from html import escape
from pathlib import Path

ACTIONS = {
    "escalate": "Escalate",
    "monitor": "Monitor",
    "request_imagery": "Request imagery",
    "dismiss": "Dismiss",
}
QUEUES = {
    "ranked": "Ranked",
    "open_review": "Open review",
    "needs_clearer_imagery": "Needs clearer imagery",
}
NOTICE = (
    "Privacy-reduced summary for human review. Demo decisions may be simulated. "
    "Satellite change alone cannot establish illegal activity. "
    "Review for possible identification before sharing."
)


def number(value, low, high):
    if value is None:
        return None
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError("Invalid numeric field")
    return float(value)


def reduce_report(source, profile="public"):
    if profile not in ("public", "regional"):
        raise ValueError("Invalid privacy profile")
    if not isinstance(source, dict) or not isinstance(source.get("case"), dict):
        raise ValueError("Expected a Forest Guard JSON handover")
    case = source["case"]
    history = source.get("decision_history")
    case_id = case.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip() or not isinstance(history, list):
        raise ValueError("Missing case ID or decision history")
    if "decisions" in case and case["decisions"] != history:
        raise ValueError("Conflicting decision histories")
    queue = case.get("queue_state")
    metrics = case.get("metrics") or {}
    if not isinstance(queue, str) or queue not in QUEUES or not isinstance(metrics, dict):
        raise ValueError("Invalid queue or metrics")

    # No user-provided strings, nested metadata, file paths or identifiers are copied.
    reviewers = {}
    decisions = []
    for row in history:
        if not isinstance(row, dict) or row.get("case_id") != case_id:
            raise ValueError("Decision belongs to a different case")
        action = row.get("action")
        name = row.get("reviewer")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError("Unknown decision")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Missing reviewer")
        alias = reviewers.setdefault(name.strip(), f"Reviewer {len(reviewers)+1:02d}")
        decisions.append({"reviewer": alias, "action": ACTIONS[action]})

    summary = {
        "case": "Public case 001",
        "profile": profile,
        "queue": QUEUES[queue],
        "priority_out_of_100": number(case.get("priority_score"), 0, 100) if queue == "ranked" else None,
        "decisions": decisions,
        "notice": NOTICE,
    }
    for key in ("coverage_ab", "coverage_followup", "persistence"):
        value = number(metrics.get(key), 0, 1)
        summary[key + "_percent"] = None if value is None else round(100 * value)
    if profile == "regional":
        lat = number(case.get("latitude"), -90, 90)
        lon = number(case.get("longitude"), -180, 180)
        if lat is not None and lon is not None:
            summary["approximate_degrees"] = [round(lat, 1), round(lon, 1)]
    return summary


def render_html(report):
    fields = []
    for key, value in report.items():
        if key in ("notice", "decisions"):
            continue
        label = key.replace("_", " ").capitalize()
        text = "Unavailable" if value is None else str(value)
        fields.append(f"<dt>{escape(label)}</dt><dd>{escape(text)}</dd>")
    rows = "".join(
        f"<li>{escape(row['reviewer'])} · {escape(row['action'])}</li>"
        for row in report["decisions"]
    )
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Demeter · Review summary</title>
<style>
body{{font:16px/1.55 system-ui;color:#173c30;max-width:42rem;padding:5%;margin:auto}}
dt{{font-weight:600}}dd{{margin:0 0 .6rem}}p{{background:#ecf4ed;padding:1rem}}
</style>
<body><strong>DEMETER / FOREST GUARD</strong><h1>Review summary</h1>
<dl>{''.join(fields)}</dl><h2>Decision history</h2>
<ol>{rows or '<li>No decisions recorded</li>'}</ol>
<p>{escape(report['notice'])}</p></body></html>"""


def publish(source, destination, profile="public"):
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    report = reduce_report(data, profile)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    page = render_html(report)
    # Require an entirely new directory to prevent accidental overwrites or mixing
    # an original handover with the reduced files intended for distribution.
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "summary.json").write_text(encoded + "\n", encoding="utf-8")
    (destination / "summary.html").write_text(page, encoding="utf-8")
    location = "rounded to 0.1 degree" if "approximate_degrees" in report else "removed"
    print(f"Created {report['profile']} summary from original handover.")
    print(f"Coordinates {location}. Reviewer names replaced with report-local aliases.")
    print("Removed case IDs, source details, dates, reasons, notes and unlisted metadata.")
    print(f"Kept {len(report['decisions'])} decisions. Review both files before sharing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Downloaded Forest Guard JSON handover")
    parser.add_argument("destination", type=Path, help="New output directory")
    parser.add_argument("--profile", choices=("public", "regional"), default="public")
    args = parser.parse_args()
    try:
        publish(args.source, args.destination, args.profile)
    except FileExistsError:
        parser.error("Choose a new destination directory. Existing files are protected.")
    except (OSError, ValueError, OverflowError):
        parser.error("Could not read, validate or write the handover. Check input and permissions.")


if __name__ == "__main__":
    main()
