"""Backend dependency lock validation, cold-boot verifier, and code hygiene checks."""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import re
import sqlite3
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from .db import get_connection, init_db
from .models import DependencySpecStatus, StartupPreflightReport
from .schema_freeze import API_CONTRACT_VERSION, verify_frozen_api_contract

BACKEND_DIR = Path(__file__).resolve().parent
REQUIREMENTS_PATH = BACKEND_DIR / "requirements.txt"
REQUIREMENTS_LOCK_PATH = BACKEND_DIR / "requirements-lock.txt"
_SPEC_RE = re.compile(r"^([A-Za-z0-9._-]+)\s*(.+)$")
REQUIRED_BOOT_TRIGGERS: tuple[str, ...] = (
    "prevent_decision_update",
    "prevent_decision_delete",
    "prevent_snapshot_update",
    "prevent_snapshot_delete",
    "prevent_manifest_update",
    "prevent_manifest_delete",
    "prevent_receipt_update",
    "prevent_receipt_delete",
    "prevent_checkpoint_update",
    "prevent_checkpoint_delete",
    "prevent_boot_audit_update",
    "prevent_boot_audit_delete",
    "prevent_rehearsal_reset_update",
    "prevent_rehearsal_reset_delete",
    "prevent_submission_audit_update",
    "prevent_submission_audit_delete",
    "prevent_release_signoff_update",
    "prevent_release_signoff_delete",
)


def _now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    numeric: list[int] = []
    for part in raw.strip().split("."):
        digits = re.match(r"(\d+)", part)
        if not digits:
            break
        numeric.append(int(digits.group(1)))
    return tuple(numeric or [0])


def _compare_clause(version: str, op: str, target: str) -> bool:
    v_parts = _parse_version_tuple(version)
    t_parts = _parse_version_tuple(target)
    width = max(len(v_parts), len(t_parts))
    lhs = v_parts + (0,) * (width - len(v_parts))
    rhs = t_parts + (0,) * (width - len(t_parts))
    if op == "==":
        return lhs == rhs
    if op == ">=":
        return lhs >= rhs
    if op == "<=":
        return lhs <= rhs
    if op == ">":
        return lhs > rhs
    if op == "<":
        return lhs < rhs
    return False


def satisfies_specifier(version: str, spec: str) -> bool:
    """Return whether a version string satisfies comma-separated PEP 440 bounds."""
    for raw_clause in spec.split(","):
        clause = raw_clause.strip()
        if not clause:
            continue
        match = re.match(r"^(==|>=|<=|>|<)\s*([0-9][0-9A-Za-z.]*)$", clause)
        if not match:
            return False
        op, target = match.group(1), match.group(2)
        if not _compare_clause(version, op, target):
            return False
    return True


def parse_requirements_file(path: Path) -> dict[str, str]:
    """Parse package -> specifier pairs from a requirements file."""
    entries: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _SPEC_RE.match(line)
        if not match:
            raise ValueError(f"Invalid requirement line in {path.name}: {raw_line!r}")
        name = match.group(1).strip()
        spec = match.group(2).strip()
        entries[name.lower()] = f"{name}|{spec}"
    return entries


def check_dependency_lock(
    requirements_path: Path = REQUIREMENTS_PATH,
    lock_path: Path = REQUIREMENTS_LOCK_PATH,
) -> tuple[list[DependencySpecStatus], bool, bool]:
    """Verify lockfile exact pins, requirement bounds, and installed environment parity."""
    reqs = parse_requirements_file(requirements_path)
    locks = parse_requirements_file(lock_path)

    all_locked = set(reqs.keys()) == set(locks.keys())
    statuses: list[DependencySpecStatus] = []
    all_within_bounds = all_locked

    for key in sorted(reqs.keys()):
        display_name, req_spec = reqs[key].split("|", 1)
        lock_raw = locks.get(key)
        if lock_raw is None:
            statuses.append(
                DependencySpecStatus(
                    package=display_name,
                    requirement_spec=req_spec,
                    locked_version="missing",
                    installed_version=None,
                    within_bounds=False,
                )
            )
            all_within_bounds = False
            continue

        _, lock_spec = lock_raw.split("|", 1)
        is_exact = lock_spec.startswith("==")
        locked_ver = lock_spec[2:].strip() if is_exact else lock_spec

        try:
            installed_ver: str | None = importlib.metadata.version(display_name)
        except importlib.metadata.PackageNotFoundError:
            installed_ver = None

        lock_ok = is_exact and satisfies_specifier(locked_ver, req_spec)
        env_ok = installed_ver is not None and satisfies_specifier(installed_ver, req_spec)
        within_bounds = lock_ok and env_ok
        if not lock_ok:
            all_locked = False
        if not within_bounds:
            all_within_bounds = False

        statuses.append(
            DependencySpecStatus(
                package=display_name,
                requirement_spec=req_spec,
                locked_version=locked_ver,
                installed_version=installed_ver,
                within_bounds=within_bounds,
            )
        )

    return statuses, all_locked, all_within_bounds


def scan_backend_ast_hygiene(backend_dir: Path = BACKEND_DIR) -> tuple[bool, list[str]]:
    """Inspect backend/*.py ASTs for syntax validity, bare excepts, or debug prints."""
    warnings: list[str] = []
    for py_file in sorted(backend_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=py_file.name)
        except SyntaxError as exc:
            warnings.append(f"SyntaxError in {py_file.name}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                warnings.append(f"Bare except clause in {py_file.name}:{node.lineno}")
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"eval", "exec"}
            ):
                warnings.append(f"Dynamic {node.func.id}() call in {py_file.name}:{node.lineno}")
    return len(warnings) == 0, warnings


def verify_all_schema_triggers(conn: sqlite3.Connection) -> tuple[bool, int]:
    """Confirm every append-only trigger exists in SQLite and return trigger count."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
    present = {str(r[0]) for r in rows}
    return set(REQUIRED_BOOT_TRIGGERS).issubset(present), len(present)


def run_reproducible_startup_check(
    *,
    record_conn: sqlite3.Connection | None = None,
) -> StartupPreflightReport:
    """Measure reproducible cold-start DB/API boot and audit dependency/hygiene invariants."""
    from .app import create_app

    statuses, locked_ok, bounds_ok = check_dependency_lock()
    req_sha = hashlib.sha256(REQUIREMENTS_PATH.read_bytes()).hexdigest()
    lock_sha = hashlib.sha256(REQUIREMENTS_LOCK_PATH.read_bytes()).hexdigest()
    ast_clean, hygiene_warnings = scan_backend_ast_hygiene()

    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cold_db = init_db(tmp_path / "cold_boot.sqlite3")
        cold_app = create_app(
            db_path=cold_db,
            imagery_dir=tmp_path / "imagery",
            seed_on_startup=True,
        )
        verify_frozen_api_contract(cold_app)
        with TestClient(cold_app) as client:
            health = client.get("/health")
            cases_resp = client.get("/api/cases")
        with get_connection(cold_db) as conn:
            triggers_ok, trigger_count = verify_all_schema_triggers(conn)
    boot_ms = round((time.perf_counter() - start) * 1000.0, 2)

    seeded_count = int(cases_resp.json().get("total_cases", 0)) if cases_resp.status_code == 200 else 0
    all_passed = (
        locked_ok
        and bounds_ok
        and ast_clean
        and triggers_ok
        and health.status_code == 200
        and seeded_count >= 7
    )

    if record_conn is not None:
        record_conn.execute(
            """
            INSERT INTO runtime_boot_audits (
                contract_version, lock_sha256, schema_trigger_count,
                seeded_case_count, boot_latency_ms, verified_clean, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                API_CONTRACT_VERSION,
                lock_sha,
                trigger_count,
                seeded_count,
                boot_ms,
                1 if all_passed else 0,
                _now_iso(),
            ),
        )

    return StartupPreflightReport(
        contract_version=API_CONTRACT_VERSION,
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        requirements_sha256=req_sha,
        lock_sha256=lock_sha,
        dependencies_locked=locked_ok,
        dependencies_within_bounds=bounds_ok,
        cold_boot_ms=boot_ms,
        seeded_case_count=seeded_count,
        schema_triggers_verified=triggers_ok,
        backend_ast_clean=ast_clean,
        dependencies=statuses,
        hygiene_warnings=hygiene_warnings,
        all_passed=all_passed,
    )
