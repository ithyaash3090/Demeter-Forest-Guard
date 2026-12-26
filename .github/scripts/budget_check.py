"""Budget quality check for Demeter - Forest Guard PRs and main branch."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = int(os.environ.get("BUDGET_MAX_FILE_BYTES", str(5 * 1024 * 1024)))  # 5 MB
MAX_PR_PAYLOAD_BYTES = int(os.environ.get("BUDGET_MAX_PR_BYTES", str(20 * 1024 * 1024)))  # 20 MB
MAX_REPO_BYTES = int(os.environ.get("BUDGET_MAX_REPO_BYTES", str(100 * 1024 * 1024)))  # 100 MB
MAX_PR_FILES = int(os.environ.get("BUDGET_MAX_PR_FILES", "150"))
MAX_PR_ADDED_LINES = int(os.environ.get("BUDGET_MAX_PR_ADDED_LINES", "8000"))

FORBIDDEN_PATH_PARTS = {
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

FORBIDDEN_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".DS_Store",
    "Thumbs.db",
    "credentials.json",
}

FORBIDDEN_EXTENSIONS = {".pyc", ".pyo", ".pem", ".key"}

LOCKFILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
}


def run_git(args: list[str]) -> str:
    """Run a git command and return stripped stdout."""
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def list_workspace_files() -> list[Path]:
    """Return tracked and non-ignored untracked files in the repository."""
    tracked = run_git(["ls-files", "-z"]).split("\0")
    untracked = run_git(["ls-files", "--others", "--exclude-standard", "-z"]).split("\0")
    seen: set[str] = set()
    files: list[Path] = []
    for raw in [*tracked, *untracked]:
        if not raw or raw in seen:
            continue
        seen.add(raw)
        path = Path(raw)
        if path.is_file():
            files.append(path)
    return files


def check_forbidden_and_size(files: list[Path]) -> tuple[list[str], int]:
    """Validate file paths against forbidden artifacts and size limits."""
    errors: list[str] = []
    total_bytes = 0

    for path in files:
        parts = set(path.parts)
        if parts & FORBIDDEN_PATH_PARTS:
            errors.append(f"Forbidden build/environment path committed: {path.as_posix()}")
        if path.name in FORBIDDEN_FILENAMES:
            errors.append(f"Forbidden sensitive or OS file committed: {path.as_posix()}")
        if path.suffix.lower() in FORBIDDEN_EXTENSIONS:
            errors.append(f"Forbidden file extension committed: {path.as_posix()}")

        size = path.stat().st_size
        total_bytes += size
        if size > MAX_FILE_BYTES:
            mb = size / (1024 * 1024)
            limit_mb = MAX_FILE_BYTES / (1024 * 1024)
            errors.append(
                f"File exceeds single-file budget ({mb:.2f} MB > {limit_mb:.2f} MB): {path.as_posix()}"
            )

    if total_bytes > MAX_REPO_BYTES:
        mb = total_bytes / (1024 * 1024)
        limit_mb = MAX_REPO_BYTES / (1024 * 1024)
        errors.append(f"Repository payload exceeds budget ({mb:.2f} MB > {limit_mb:.2f} MB)")

    return errors, total_bytes


def check_pr_diff_budget(base_ref: str) -> tuple[list[str], dict[str, int]]:
    """Validate PR file count, added line count, and changed payload size against base_ref."""
    errors: list[str] = []
    stats = {"changed_files": 0, "added_lines": 0, "payload_bytes": 0}

    diff_target = f"origin/{base_ref}...HEAD"
    try:
        numstat = run_git(["diff", "--numstat", diff_target])
    except RuntimeError:
        diff_target = f"origin/{base_ref}"
        numstat = run_git(["diff", "--numstat", diff_target])

    changed_paths: list[Path] = []
    for line in numstat.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        added_str, _deleted_str, rel_path = parts
        stats["changed_files"] += 1
        file_path = Path(rel_path)
        changed_paths.append(file_path)

        if added_str != "-" and file_path.name not in LOCKFILES:
            stats["added_lines"] += int(added_str)

    for path in changed_paths:
        if path.is_file():
            stats["payload_bytes"] += path.stat().st_size

    if stats["changed_files"] > MAX_PR_FILES:
        errors.append(
            f"PR changes too many files ({stats['changed_files']} > {MAX_PR_FILES}). Split into smaller task PRs."
        )
    if stats["added_lines"] > MAX_PR_ADDED_LINES:
        errors.append(
            f"PR adds too many non-lockfile lines ({stats['added_lines']} > {MAX_PR_ADDED_LINES})."
        )
    if stats["payload_bytes"] > MAX_PR_PAYLOAD_BYTES:
        mb = stats["payload_bytes"] / (1024 * 1024)
        limit_mb = MAX_PR_PAYLOAD_BYTES / (1024 * 1024)
        errors.append(f"PR changed file payload exceeds budget ({mb:.2f} MB > {limit_mb:.2f} MB).")

    pr_title = os.environ.get("PR_TITLE", "").strip()
    if pr_title:
        if len(pr_title) < 5:
            errors.append("PR title is too short (must be at least 5 characters).")
        upper_title = pr_title.upper()
        if "WIP" in upper_title or "DO NOT MERGE" in upper_title:
            errors.append(f"PR title indicates work-in-progress: '{pr_title}'")

    return errors, stats


def write_summary(lines: list[str]) -> None:
    """Append Markdown lines to GITHUB_STEP_SUMMARY if configured."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    files = list_workspace_files()
    errors, total_repo_bytes = check_forbidden_and_size(files)

    base_ref = os.environ.get("GITHUB_BASE_REF", "").strip()
    pr_stats: dict[str, int] | None = None
    if base_ref:
        pr_errors, pr_stats = check_pr_diff_budget(base_ref)
        errors.extend(pr_errors)

    repo_kb = total_repo_bytes / 1024
    summary_lines = [
        "### Budget Quality Check",
        f"- Tracked/workspace files checked: **{len(files)}**",
        f"- Total repository payload: **{repo_kb:.1f} KB** (budget: {MAX_REPO_BYTES / (1024 * 1024):.0f} MB)",
    ]
    if pr_stats is not None:
        summary_lines.extend(
            [
                f"- PR changed files: **{pr_stats['changed_files']}** (budget: {MAX_PR_FILES})",
                f"- PR added non-lockfile lines: **{pr_stats['added_lines']}** (budget: {MAX_PR_ADDED_LINES})",
                f"- PR changed payload: **{pr_stats['payload_bytes'] / 1024:.1f} KB** (budget: {MAX_PR_PAYLOAD_BYTES / (1024 * 1024):.0f} MB)",
            ]
        )

    if errors:
        summary_lines.append("- Result: **FAILED**")
        for err in errors:
            summary_lines.append(f"  - {err}")
        write_summary(summary_lines)
        print("Budget Quality Check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    summary_lines.append("- Result: **PASSED**")
    write_summary(summary_lines)
    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
