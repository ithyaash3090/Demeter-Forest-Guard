"""JSON and standalone HTML handover report builders for Demeter cases."""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from .db import get_case_detail, get_connection
from .models import (
    CaseDetailResponse,
    CaseExportResponse,
    CasePredictionRecord,
    DecisionRecord,
    ExportBenchmark,
    FrameRecord,
    PriorityBreakdownItem,
    ReviewerFeedbackRecord,
    SourceAlertRecord,
)

# Keep the API independent of training packages and local checkpoints.
_REFERENCE = ExportBenchmark.model_validate_json(
    Path(__file__).with_name("forest_change_benchmark.json").read_bytes()
)

DEFAULT_EXPORT_DISCLAIMER = (
    "Satellite observations and model/RGB scores support human triage only; "
    "field verification or external evidence is required for legal conclusions."
)

QUEUE_LABELS = {
    "ranked": "Ranked",
    "needs_clearer_imagery": "Needs clearer imagery",
    "open_review": "Open review",
}

ACTION_LABELS = {
    "escalate": "Escalate",
    "monitor": "Monitor",
    "request_imagery": "Request clearer imagery",
    "dismiss": "Dismiss",
}


_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_export_stem(case_id: str) -> str:
    """Return a path- and header-safe filename stem for a case handover export."""
    cleaned = _SAFE_STEM_RE.sub("_", case_id.strip()).strip("._")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Unsafe export case identifier: {case_id!r}")
    return cleaned


def utc_export_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp for export snapshots."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _derive_model_version(
    case: CaseDetailResponse,
    predictions: list[CasePredictionRecord] | None = None,
) -> str:
    if predictions:
        latest = predictions[-1]
        return f"{latest.model_name}@{latest.model_version}"
    if case.model_score is not None:
        return "uncalibrated_change_score_fallback"
    return "imagery_only"


def _build_export_exclusions(case: CaseDetailResponse) -> list[str]:
    metrics = case.metrics
    exclusions: list[str] = []
    if metrics.coverage_ab is not None and metrics.coverage_ab < 1.0:
        excluded_ab = (1.0 - metrics.coverage_ab) * 100.0
        exclusions.append(
            f"A∩B tile exclusions: {excluded_ab:.1f}% masked by clouds, shadows, or nodata."
        )
    if metrics.flagged is not None and metrics.visible is not None:
        if metrics.flagged > metrics.visible:
            unobserved = metrics.flagged - metrics.visible
            exclusions.append(
                f"Follow-up visibility exclusions: {unobserved} flagged pixel(s) obscured in C (never counted as stable forest)."
            )
        elif metrics.flagged == 0:
            exclusions.append(
                "Zero flagged pixels in A∩B comparison; retained for explicit review rather than auto-dismissal."
            )
    elif metrics.flagged is not None and metrics.visible is None:
        exclusions.append(
            f"Follow-up C observation unavailable; {metrics.flagged} flagged pixel(s) awaiting clearer follow-up (never auto-dismissed)."
        )
    if case.missing_inputs:
        exclusions.append(
            f"Missing ranking inputs excluded from normalization: {', '.join(case.missing_inputs)}."
        )
    if case.coverage_breakdown and case.coverage_breakdown.hold_reasons:
        for reason in case.coverage_breakdown.hold_reasons:
            if reason not in exclusions:
                exclusions.append(reason)
    if not exclusions:
        exclusions.append("No pixel or input exclusions reported in saved case metrics.")
    return exclusions


def _build_uncertainty_summary(
    case: CaseDetailResponse,
    model_version: str,
) -> str:
    parts: list[str] = []
    if case.confidence_available and case.calibrated_confidence is not None:
        parts.append(
            f"Calibrated probability ({case.calibrated_confidence * 100.0:.1f}%) from {model_version}; threshold uncertainty remains outside the benchmark split."
        )
    else:
        note = case.confidence_note or "Calibrated local confidence is unavailable; raw scores do not express probability."
        parts.append(f"Uncalibrated indicator ({model_version}): {note}")
    if case.hectares is None:
        parts.append("Hectare estimate withheld because ground pixel scale is unverified.")
    if case.queue_state != "ranked":
        parts.append(f"Case is held in '{QUEUE_LABELS.get(case.queue_state, case.queue_state)}' due to evidence quality limits.")
    return " ".join(parts)


def build_case_export(
    case: CaseDetailResponse,
    *,
    reviewer_feedback: list[ReviewerFeedbackRecord] | None = None,
    predictions: list[CasePredictionRecord] | None = None,
    exported_at: str | None = None,
    disclaimer: str = DEFAULT_EXPORT_DISCLAIMER,
) -> CaseExportResponse:
    """Assemble the canonical JSON handover export payload for a case."""
    ordered_decisions = sorted(case.decisions, key=lambda item: item.decision_id)
    ordered_feedback = sorted(reviewer_feedback or [], key=lambda item: item.feedback_id)
    model_version = _derive_model_version(case, predictions)
    exclusions = _build_export_exclusions(case)
    uncertainty_summary = _build_uncertainty_summary(case, model_version)
    return CaseExportResponse(
        exported_at=exported_at or utc_export_timestamp(),
        case=case,
        decision_history=ordered_decisions,
        model_version=model_version,
        uncertainty_summary=uncertainty_summary,
        exclusions=exclusions,
        reviewer_feedback=ordered_feedback,
        benchmark=_REFERENCE.model_copy(deep=True),
        disclaimer=disclaimer,
    )


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _fmt_pct(fraction: float | None) -> str:
    if fraction is None:
        return "Unavailable"
    return f"{fraction * 100.0:.1f}%"


def _render_alert_rows(alerts: list[SourceAlertRecord]) -> str:
    if not alerts:
        return "<p>No grouped source alerts recorded.</p>"
    rows: list[str] = []
    for alert in alerts:
        coords = (
            f"{alert.latitude:.5f}, {alert.longitude:.5f}"
            if alert.latitude is not None and alert.longitude is not None
            else "Unavailable"
        )
        px = str(alert.changed_pixels) if alert.changed_pixels is not None else "Unavailable"
        rows.append(
            "<tr>"
            f"<td>{_esc(alert.source_alert_id)}</td>"
            f"<td>{_esc(alert.source)}</td>"
            f"<td>{_esc(alert.alert_date.isoformat())}</td>"
            f"<td>{_esc(coords)}</td>"
            f"<td>{_esc(px)}</td>"
            "</tr>"
        )
    return (
        "<table>"
        "<thead><tr><th>Alert ID</th><th>Source</th><th>Alert Date</th><th>Coordinates</th><th>Flagged px</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _render_frame_rows(frames: list[FrameRecord]) -> str:
    if not frames:
        return "<p>Acquisitions unavailable.</p>"
    role_names = {"A": "Baseline (A)", "B": "Observation (B)", "C": "Follow-up (C)"}
    rows: list[str] = []
    for frame in frames:
        dims = f"{frame.grid.size[0]} x {frame.grid.size[1]}"
        scale = f"{frame.grid.pixel_size_m:.1f} m" if frame.grid.pixel_size_m else "Unknown scale"
        rows.append(
            "<tr>"
            f"<td>{_esc(role_names.get(frame.role, frame.role))}</td>"
            f"<td>{_esc(frame.acquired.isoformat())}</td>"
            f"<td><code>{_esc(frame.stac_id or 'Scene ID unavailable')}</code></td>"
            f"<td>{_esc(frame.grid.crs)} ({_esc(dims)}, {_esc(scale)})</td>"
            "</tr>"
        )
    return (
        "<table>"
        "<thead><tr><th>Role</th><th>Acquired</th><th>Scene ID</th><th>Grid</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _render_asset_manifest(case: CaseDetailResponse) -> str:
    """Keep georeferencing and relative paths available in the offline report."""
    if not case.frames:
        return ""
    evidence = case.model_dump(mode="json", include={"case_id", "version", "frames", "overlays"})
    data = json.dumps(evidence, indent=2, ensure_ascii=False, allow_nan=False)
    return (
        "<details><summary>Image paths, overlays and grid transforms</summary>"
        "<p>Paths are relative to the case directory. Each grid lists width and height "
        "in pixels and the six affine coefficients in raster order.</p>"
        f'<pre id="imagery-manifest" style="white-space:pre-wrap;overflow-wrap:anywhere">{_esc(data)}</pre>'
        "</details>"
    )


def _render_priority_section(case: CaseDetailResponse) -> str:
    if case.queue_state != "ranked" or case.priority_score is None:
        return (
            f"<p><strong>Priority:</strong> Unranked ({_esc(QUEUE_LABELS.get(case.queue_state, case.queue_state))}).</p>"
        )

    raw_note = (
        f" ({case.raw_priority_points}/{case.available_priority_max} available points)"
        if case.raw_priority_points is not None
        else ""
    )
    parts = [
        f"<p><strong>Investigation Priority:</strong> {_esc(case.priority_score)}/{_esc(case.priority_max)}{_esc(raw_note)}</p>"
    ]
    if case.missing_inputs:
        parts.append(
            f"<p><strong>Missing inputs:</strong> {_esc(', '.join(case.missing_inputs))}</p>"
        )

    items: list[PriorityBreakdownItem] = case.priority_breakdown
    if items:
        rows = []
        for item in items:
            score_text = f"{item.awarded}/{item.max_points}" if item.available and item.awarded is not None else "Excluded"
            rows.append(
                "<tr>"
                f"<td>{_esc(item.factor)}</td>"
                f"<td>{_esc(score_text)}</td>"
                f"<td>{_esc(item.detail or 'Unavailable')}</td>"
                "</tr>"
            )
        parts.append(
            "<table>"
            "<thead><tr><th>Factor</th><th>Points</th><th>Detail</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody>"
            "</table>"
        )
    return "".join(parts)


def _render_decisions(decisions: list[DecisionRecord]) -> str:
    if not decisions:
        return "<p>No reviewer decisions recorded.</p>"
    entries: list[str] = []
    for dec in decisions:
        action_label = ACTION_LABELS.get(dec.action, dec.action)
        notes_html = f"<p><strong>Notes:</strong> {_esc(dec.notes)}</p>" if dec.notes else ""
        entries.append(
            f'<article data-decision-id="{_esc(dec.decision_id)}" data-action="{_esc(dec.action)}">'
            f"<strong>#{_esc(dec.decision_id)} · {_esc(action_label)} · {_esc(dec.reviewer)}</strong>"
            f"<p><time datetime=\"{_esc(dec.created_at)}\">{_esc(dec.created_at)}</time> · "
            f"Evidence v{_esc(dec.evidence_version)}</p>"
            f"<p><strong>Reason:</strong> {_esc(dec.reason)}</p>"
            f"{notes_html}"
            "</article>"
        )
    return "".join(entries)


def _render_exclusions_and_uncertainty(export_payload: CaseExportResponse) -> str:
    items = "".join(f"<li>{_esc(item)}</li>" for item in export_payload.exclusions)
    exclusions_html = f"<ul>{items}</ul>" if items else "<p>No exclusions listed.</p>"
    return (
        f"<p><strong>Model Version:</strong> <code>{_esc(export_payload.model_version or 'Unavailable')}</code></p>"
        f"<p><strong>Uncertainty &amp; Limitations:</strong> {_esc(export_payload.uncertainty_summary or 'Unavailable')}</p>"
        f"<p><strong>Exclusions &amp; Unobserved Pixels:</strong></p>{exclusions_html}"
    )


def _render_feedback(feedback: list[ReviewerFeedbackRecord]) -> str:
    notice = (
        "<p class=\"meta\">Reviewer impressions and corrections below are stored strictly separate from ML training labels "
        "(<code>not_training_label=true</code>).</p>"
    )
    if not feedback:
        return notice + "<p>No reviewer feedback recorded.</p>"
    entries: list[str] = []
    for item in feedback:
        notes_html = f"<p><strong>Notes:</strong> {_esc(item.notes)}</p>" if item.notes else ""
        entries.append(
            f'<article data-feedback-id="{_esc(item.feedback_id)}" data-not-training-label="{_esc(str(item.not_training_label).lower())}">'
            f"<strong>#{_esc(item.feedback_id)} · {_esc(item.classification)} · {_esc(item.reviewer)}</strong>"
            f"<p><time datetime=\"{_esc(item.created_at)}\">{_esc(item.created_at)}</time> · "
            f"Evidence v{_esc(item.evidence_version)} · Not training label</p>"
            f"{notes_html}"
            "</article>"
        )
    return notice + "".join(entries)


def _render_benchmark(reference: ExportBenchmark | None) -> str:
    if reference is None:
        return ""
    rows = []
    for result in reference.models:
        values = (
            result.model_version, result.decision_threshold, result.iou, result.precision,
            result.recall, result.f1, result.false_positive_rate,
        )
        rows.append("<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in values) + "</tr>")
    notes = "".join(f"<li>{_esc(note)}</li>" for note in reference.limitations)
    return (
        f"<h2>{_esc(reference.dataset_id)} benchmark</h2>"
        f"<p>Held-out test set ({reference.split_counts['test']} pairs) · "
        f"Revision {_esc(reference.dataset_revision)}</p>"
        "<table><thead><tr><th>Detector</th><th>Threshold</th><th>IoU</th>"
        "<th>Precision</th><th>Recall</th><th>F1</th><th>False positive rate</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        f"<p>{_esc(reference.scope_limitation)}</p><ul>{notes}</ul>"
    )


def render_case_handover_html(export_payload: CaseExportResponse) -> str:
    """Render a standalone, CSP-hardened HTML handover report."""
    case = export_payload.case
    decisions = export_payload.decision_history
    metrics = case.metrics

    queue_label = QUEUE_LABELS.get(case.queue_state, case.queue_state)
    hectares_text = f"{case.hectares:.2f} ha" if case.hectares is not None else "Blank (unverified scale)"
    confidence_text = (
        f"{case.calibrated_confidence * 100.0:.1f}%"
        if case.confidence_available and case.calibrated_confidence is not None
        else f"Unavailable ({case.confidence_note or 'Change score only'})"
    )
    model_score_text = f"{case.model_score:.3f}" if case.model_score is not None else "Unavailable"
    coverage_note = (
        case.coverage_breakdown.explanation
        if case.coverage_breakdown is not None
        else "Coverage breakdown unavailable."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Demeter Handover · {_esc(case.case_id)}</title>
  <style>
    body {{ margin: auto; max-width: 56rem; padding: 2rem 1.25rem; font: 15px/1.55 system-ui, -apple-system, sans-serif; color: #163d32; background: #fbfdfb; overflow-wrap: anywhere; }}
    header {{ font-weight: 700; letter-spacing: 0.12em; color: #37715a; font-size: 0.8rem; text-transform: uppercase; }}
    h1 {{ margin: 0.3rem 0 0.25rem; line-height: 1.2; }}
    h2 {{ margin: 1.5rem 0 0.6rem; font-size: 1.1rem; border-top: 1px solid #bfd5c9; padding-top: 0.8rem; }}
    p {{ margin: 0.3rem 0; white-space: pre-wrap; }}
    aside {{ background: #edf5e8; border-left: 4px solid #37715a; padding: 0.9rem 1rem; border-radius: 6px; margin: 1rem 0; }}
    table {{ width: 100%; border-collapse: collapse; margin: 0.5rem 0 1rem; font-size: 0.92rem; }}
    th, td {{ text-align: left; padding: 0.45rem 0.55rem; border-bottom: 1px solid #dbe7df; vertical-align: top; }}
    th {{ color: #2b5947; font-weight: 600; background: #f2f7f3; }}
    article {{ margin-bottom: 1rem; padding: 0.6rem 0.9rem; border-left: 3px solid #7abb8f; background: #f6faf7; break-inside: avoid; }}
    .meta {{ color: #46685b; font-size: 0.92rem; }}
    @media print {{ body {{ padding: 0; background: #fff; }} }}
  </style>
</head>
<body>
  <header>Demeter · Forest Guard · Team Texperts (HLT-EI-13)</header>
  <h1>Case {_esc(case.case_id)} — {_esc(case.title)}</h1>
  <p class="meta">Queue: <strong>{_esc(queue_label)}</strong> · Evidence v{_esc(case.version)} · Source: {_esc(case.source)} ({_esc(case.source_id)})</p>
  <p class="meta">Primary alert date: {_esc(case.alert_date.isoformat())} · Exported: {_esc(export_payload.exported_at)}</p>
  <aside>{_esc(export_payload.disclaimer)}</aside>

  <h2>1. Evidence Coverage &amp; Persistence</h2>
  <table>
    <tbody>
      <tr><th>Usable A∩B Tile Coverage</th><td>{_esc(_fmt_pct(metrics.coverage_ab))}</td></tr>
      <tr><th>Follow-up Visibility (A∩C on flagged)</th><td>{_esc(_fmt_pct(metrics.coverage_followup))} ({_esc(metrics.visible)} / {_esc(metrics.flagged)} px)</td></tr>
      <tr><th>Persistence Rate</th><td>{_esc(_fmt_pct(metrics.persistence))} ({_esc(metrics.persistent)} / {_esc(metrics.visible)} px)</td></tr>
      <tr><th>Estimated Area</th><td>{_esc(hectares_text)}</td></tr>
      <tr><th>Raw Model / Change Score</th><td>{_esc(model_score_text)}</td></tr>
      <tr><th>Calibrated Confidence</th><td>{_esc(confidence_text)}</td></tr>
      <tr><th>Protected Area / Fire Context</th><td>{_esc(case.protected_area or 'Unknown / None recorded')} · {_esc(case.nearby_fire_count)} nearby fire detections</td></tr>
    </tbody>
  </table>
  <p>{_esc(coverage_note)}</p>

  <h2>2. Investigation Priority</h2>
  {_render_priority_section(case)}

  <h2>3. Grouped Alert Reports ({_esc(len(case.alerts))})</h2>
  {_render_alert_rows(case.alerts)}

  <h2>4. Imagery Acquisitions (A / B / C)</h2>
  {_render_frame_rows(case.frames)}
  {_render_asset_manifest(case)}

  <h2>5. Exclusions &amp; Uncertainty</h2>
  {_render_exclusions_and_uncertainty(export_payload)}

  <h2>6. Decision History ({_esc(len(decisions))})</h2>
  {_render_decisions(decisions)}

  <h2>7. Reviewer Feedback (Separate from Training Labels) ({_esc(len(export_payload.reviewer_feedback))})</h2>
  {_render_feedback(export_payload.reviewer_feedback)}
  {_render_benchmark(export_payload.benchmark)}
</body>
</html>
"""


def write_handover_files(
    case: CaseDetailResponse,
    output_dir: Path | str,
    *,
    exported_at: str | None = None,
) -> dict[str, Path]:
    """Write deterministic JSON and HTML handover artifacts for a case into output_dir."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_export_stem(case.case_id)
    if stem != case.case_id:
        raise ValueError(f"Case identifier cannot be safely written as filename: {case.case_id!r}")
    payload = build_case_export(case, exported_at=exported_at)

    json_path = (target_dir / f"{stem}-handover.json").resolve()
    html_path = (target_dir / f"{stem}-handover.html").resolve()
    if target_dir not in json_path.parents or target_dir not in html_path.parents:
        raise ValueError("Export output path escaped target directory")

    json_path.write_bytes((payload.model_dump_json(indent=2) + "\n").encode("utf-8"))
    html_path.write_bytes(render_case_handover_html(payload).encode("utf-8"))
    return {"json": json_path, "html": html_path}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to export a SQLite case to JSON and HTML handover files."""
    parser = argparse.ArgumentParser(description="Export Demeter case handover reports.")
    parser.add_argument("case_id", help="Case identifier to export (e.g., BR051)")
    parser.add_argument("--db", type=Path, default=Path("build/demeter.sqlite3"))
    parser.add_argument("--out", type=Path, default=Path("build/exports"))
    args = parser.parse_args(argv)

    with get_connection(args.db) as conn:
        case = get_case_detail(conn, args.case_id)
    if case is None:
        raise SystemExit(f"Case '{args.case_id}' not found in {args.db}")

    written = write_handover_files(case, args.out)
    print(f"Exported {case.case_id}: json={written['json']} html={written['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
