"""Repository and code CI quality check for Demeter - Forest Guard."""

from __future__ import annotations

import compileall
import json
import os
import re
import subprocess
import sys
from pathlib import Path

CONFLICT_PATTERNS = [
    re.compile(r"^<<<<<<<\s"),
    re.compile(r"^=======\s*$"),
    re.compile(r"^>>>>>>>\s"),
]

MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)")
REQUIRED_DOCS = ("README.md", "ROADMAP.md")


def list_workspace_files() -> list[Path]:
    """Return tracked and non-ignored untracked files in the repository."""
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], capture_output=True, text=True, check=True
    ).stdout.split("\0")
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")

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


def check_required_docs() -> list[str]:
    """Ensure core repository documentation exists and is non-empty."""
    errors: list[str] = []
    for doc in REQUIRED_DOCS:
        path = Path(doc)
        if not path.is_file():
            errors.append(f"Missing required documentation file: {doc}")
        elif path.stat().st_size == 0:
            errors.append(f"Required documentation file is empty: {doc}")
    return errors


def check_conflict_markers(files: list[Path]) -> list[str]:
    """Detect unresolved Git merge conflict markers in text files."""
    errors: list[str] = []
    for path in files:
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if any(pattern.match(line) for pattern in CONFLICT_PATTERNS):
                errors.append(f"Merge conflict marker in {path.as_posix()}:{lineno}")
    return errors


def check_json_and_yaml(files: list[Path]) -> list[str]:
    """Validate syntax of JSON files and YAML files (when PyYAML is available)."""
    errors: list[str] = []
    try:
        import yaml  # type: ignore
    except ImportError:
        yaml = None

    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".json":
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON in {path.as_posix()}: {exc}")
        elif suffix in {".yml", ".yaml"} and yaml is not None:
            try:
                yaml.safe_load(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Invalid YAML in {path.as_posix()}: {exc}")
    return errors


def check_markdown_links(files: list[Path]) -> list[str]:
    """Verify local relative Markdown links resolve to existing files."""
    errors: list[str] = []
    for path in files:
        if path.suffix.lower() != ".md":
            continue
        in_fence = False
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("````"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            for target in MARKDOWN_LINK_RE.findall(line):
                if target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                    continue
                rel_target = target.split("#", 1)[0].split("?", 1)[0]
                if not rel_target:
                    continue
                resolved = (path.parent / rel_target).resolve()
                if not resolved.exists():
                    errors.append(
                        f"Broken relative link in {path.as_posix()}:{lineno} -> {target}"
                    )
    return errors


def check_python_syntax(files: list[Path]) -> tuple[list[str], int]:
    """Compile all Python files in the workspace to catch syntax errors."""
    errors: list[str] = []
    py_files = [path for path in files if path.suffix.lower() == ".py"]
    for py_file in py_files:
        if not compileall.compile_file(str(py_file), quiet=1):
            errors.append(f"Python syntax/compile error in {py_file.as_posix()}")
    return errors, len(py_files)


def write_summary(lines: list[str]) -> None:
    """Append Markdown lines to GITHUB_STEP_SUMMARY if configured."""
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    files = list_workspace_files()
    errors: list[str] = []

    errors.extend(check_required_docs())
    errors.extend(check_conflict_markers(files))
    errors.extend(check_json_and_yaml(files))
    errors.extend(check_markdown_links(files))
    py_errors, py_count = check_python_syntax(files)
    errors.extend(py_errors)

    summary_lines = [
        "### CI Quality Check (Core & Docs)",
        f"- Files scanned: **{len(files)}** (Python files compiled: **{py_count}**)",
        "- Checks: required docs, conflict markers, JSON/YAML syntax, Markdown links, Python compile",
    ]

    if errors:
        summary_lines.append("- Result: **FAILED**")
        for err in errors:
            summary_lines.append(f"  - {err}")
        write_summary(summary_lines)
        print("CI Quality Check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    summary_lines.append("- Result: **PASSED**")
    write_summary(summary_lines)
    print("\n".join(summary_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
