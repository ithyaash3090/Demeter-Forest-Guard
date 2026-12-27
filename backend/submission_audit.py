"""Hackathon submission metadata, documentation link, and deployment URL audit."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from .models import SubmissionAuditReport, SubmissionCheckItem

REPO_ROOT = Path(__file__).resolve().parents[1]
TEAM_NAME = "Team Texperts"
PROBLEM_ID = "HLT-EI-13"
CATEGORY = "Environmental Innovation"
TEAM_LEAD = "Ithyaash S"
CANONICAL_REPO_URL = "https://github.com/ithyaash3090/Demeter-Forest-Guard"

REQUIRED_MEMBER_HANDLES: tuple[str, ...] = (
    "@ithyaash3090",
    "@pranavprasad25",
    "@AnonymoushackDwrks",
    "@bavanvrmk",
)
MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
EXTERNAL_URL_RE = re.compile(r"https?://[^\s)>\"'`]+")


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_http_url(url: str) -> bool:
    """Return True if url is a syntactically valid HTTP(S) URL with network location."""
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc) and "." in parsed.netloc


def audit_markdown_relative_links(markdown_paths: list[Path]) -> tuple[int, list[str]]:
    """Verify every relative file link inside key submission docs resolves on disk."""
    checked = 0
    broken: list[str] = []
    for doc_path in markdown_paths:
        if not doc_path.is_file():
            broken.append(f"missing_doc:{doc_path.name}")
            continue
        text = doc_path.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK_RE.finditer(text):
            target = match.group(1).strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            rel = target.split("#", 1)[0].split("?", 1)[0]
            if not rel:
                continue
            checked += 1
            resolved = (doc_path.parent / rel).resolve()
            if not resolved.exists():
                broken.append(f"{doc_path.name} -> {target}")
    return checked, broken


def verify_external_urls(text_blobs: list[str]) -> tuple[int, list[str]]:
    """Validate syntax of all referenced external HTTPS/HTTP URLs in submission docs."""
    urls: list[str] = []
    for blob in text_blobs:
        for raw in EXTERNAL_URL_RE.findall(blob):
            cleaned = raw.rstrip(".,;:)")
            urls.append(cleaned)
    unique_urls = sorted(set(urls))
    invalid = [u for u in unique_urls if not validate_http_url(u)]
    return len(unique_urls), invalid


def run_submission_audit(
    root: Path = REPO_ROOT,
    *,
    record_conn: sqlite3.Connection | None = None,
) -> SubmissionAuditReport:
    """Audit README.md, ROADMAP.md, deployment configs, URLs, and Team Texperts metadata."""
    readme_path = root / "README.md"
    roadmap_path = root / "ROADMAP.md"
    agents_path = root / "AGENTS.md"
    vercel_path = root / "frontend" / "vercel.json"
    render_path = root / "render.yaml"
    dockerfile_path = root / "Dockerfile"
    ci_checks_path = root / ".github" / "workflows" / "ci-checks.yml"
    ci_path = root / ".github" / "workflows" / "ci.yml"

    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    roadmap_text = roadmap_path.read_text(encoding="utf-8") if roadmap_path.is_file() else ""
    agents_text = agents_path.read_text(encoding="utf-8") if agents_path.is_file() else ""

    checks: list[SubmissionCheckItem] = []

    identity_ok = (
        TEAM_NAME in readme_text
        and PROBLEM_ID in readme_text
        and CATEGORY in readme_text
        and TEAM_LEAD in readme_text
        and PROBLEM_ID in roadmap_text
        and TEAM_NAME in roadmap_text
    )
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-IDENTITY-01",
            category="identity",
            passed=identity_ok,
            detail=f"{TEAM_NAME} ({PROBLEM_ID}, {CATEGORY}) & Lead {TEAM_LEAD} verified in README/ROADMAP",
        )
    )

    members_ok = all(handle in readme_text for handle in REQUIRED_MEMBER_HANDLES) and all(
        name in roadmap_text for name in ("Ithyaash S", "Pranav Prasad K", "Dwaragesh K", "Bavan Vijaya Raja M K")
    )
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-ROSTER-02",
            category="roster",
            passed=members_ok,
            detail="All 4 Team Texperts member handles and roles verified",
        )
    )

    task_ids = [f"P{phase}-T{task}" for phase in range(1, 8) for task in range(1, 5)]
    phases_ok = all(tid in roadmap_text for tid in task_ids) and "28 PRs" in roadmap_text
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-ROADMAP-03",
            category="roadmap",
            passed=phases_ok,
            detail=f"All {len(task_ids)} tasks (P1-T1..P7-T4) and 28-PR/member schedule present",
        )
    )

    url_count, invalid_urls = verify_external_urls([readme_text, roadmap_text])
    urls_ok = CANONICAL_REPO_URL in roadmap_text or CANONICAL_REPO_URL in readme_text
    urls_ok = urls_ok and url_count >= 5 and not invalid_urls
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-URLS-04",
            category="urls",
            passed=urls_ok,
            detail=f"{url_count} external URLs checked, invalid={len(invalid_urls)}",
        )
    )

    links_checked, broken_links = audit_markdown_relative_links(
        [readme_path, roadmap_path, root / "backend" / "README.md", root / "backend" / "ARCHITECTURE.md"]
    )
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-LINKS-05",
            category="links",
            passed=links_checked > 0 and not broken_links,
            detail=f"{links_checked} relative doc links verified, broken={len(broken_links)}",
        )
    )

    vercel_valid = False
    if vercel_path.is_file():
        vercel_data = json.loads(vercel_path.read_text(encoding="utf-8"))
        vercel_valid = vercel_data.get("outputDirectory") == "dist"
    deploy_ok = (
        vercel_valid
        and render_path.is_file()
        and dockerfile_path.is_file()
        and (root / "api" / "index.py").is_file()
        and "healthCheckPath: /health" in render_path.read_text(encoding="utf-8")
        and ci_checks_path.is_file()
        and ci_path.is_file()
    )
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-DEPLOY-06",
            category="deployment",
            passed=deploy_ok,
            detail="Vercel, Render, Dockerfile, API gateway, and CI workflows aligned",
        )
    )

    attribution_ok = (
        "Copernicus Sentinel" in readme_text
        and "Global Forest Watch" in readme_text
        and "Forest-Change" in readme_text
        and ("ChatGPT" in readme_text or "Codex" in readme_text)
        and "Never auto-dismiss an alert" in agents_text
    )
    checks.append(
        SubmissionCheckItem(
            check_id="SUB-ETHICS-07",
            category="attribution",
            passed=attribution_ok,
            detail="Dataset attributions, AI assistance disclosure, and no-auto-dismiss guardrails verified",
        )
    )

    metadata_sha = hashlib.sha256(
        (readme_text + "\n---\n" + roadmap_text).encode("utf-8")
    ).hexdigest()
    passed_count = sum(1 for item in checks if item.passed)
    failed_count = len(checks) - passed_count
    all_passed = failed_count == 0

    if record_conn is not None:
        record_conn.execute(
            """
            INSERT INTO submission_audits (
                team_name, problem_id, category, metadata_sha256,
                checks_passed, total_checks, all_passed, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                TEAM_NAME,
                PROBLEM_ID,
                CATEGORY,
                metadata_sha,
                passed_count,
                len(checks),
                1 if all_passed else 0,
                _now_iso(),
            ),
        )

    return SubmissionAuditReport(
        team_name=TEAM_NAME,
        problem_id=PROBLEM_ID,
        category=CATEGORY,
        team_lead=TEAM_LEAD,
        repo_url=CANONICAL_REPO_URL,
        metadata_sha256=metadata_sha,
        total_checks=len(checks),
        passed_checks=passed_count,
        failed_checks=failed_count,
        relative_links_checked=links_checked,
        broken_links=broken_links,
        checks=checks,
        all_passed=all_passed,
    )
