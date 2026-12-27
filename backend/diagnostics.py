"""CORS configuration, CPU-only latency benchmarking, and memory diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from .db import get_connection, list_cases

if TYPE_CHECKING:
    from fastapi import FastAPI

DEFAULT_LATENCY_BUDGET_MS = 250.0
DEFAULT_MEMORY_BUDGET_MB = 128.0


@dataclass(frozen=True)
class EndpointLatencyStats:
    """Latency percentiles (ms) for a single API route on CPU."""

    endpoint: str
    iterations: int
    p50_ms: float
    p95_ms: float
    max_ms: float


@dataclass(frozen=True)
class CpuDiagnosticsReport:
    """CPU-only latency and memory footprint benchmark report."""

    python_version: str
    platform_system: str
    cpu_count: int
    peak_traced_mb: float
    current_traced_mb: float
    db_size_bytes: int
    total_cases: int
    latency_budget_ms: float
    memory_budget_mb: float
    within_latency_budget: bool
    within_memory_budget: bool
    endpoints: tuple[EndpointLatencyStats, ...]

    @property
    def all_passed(self) -> bool:
        return self.within_latency_budget and self.within_memory_budget


def parse_allowed_origins(raw: str | None = None) -> list[str]:
    """Parse comma-separated CORS origins from env or explicit configuration."""
    value = os.getenv("DEMETER_ALLOWED_ORIGINS", "*") if raw is None else raw
    origins = [item.strip() for item in value.split(",") if item.strip()]
    return origins or ["*"]


def configure_cors(app: FastAPI, allowed_origins: list[str] | None = None) -> list[str]:
    """Configure CORS middleware cleanly for wildcard or explicit origins."""
    origins = allowed_origins if allowed_origins is not None else parse_allowed_origins()
    allow_credentials = "*" not in origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )
    app.state.allowed_origins = origins
    return origins


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(0, math.ceil((pct / 100.0) * len(sorted_values)) - 1)
    return round(sorted_values[min(rank, len(sorted_values) - 1)], 3)


def measure_api_cpu_and_memory(
    db_path: Path | str | None = None,
    imagery_dir: Path | str | None = None,
    *,
    iterations: int = 12,
    latency_budget_ms: float = DEFAULT_LATENCY_BUDGET_MS,
    memory_budget_mb: float = DEFAULT_MEMORY_BUDGET_MB,
) -> CpuDiagnosticsReport:
    """Measure CPU-only request latency and traced memory footprint across core routes."""
    from .app import create_app

    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        resolved_db = Path(db_path) if db_path is not None else tmp_root / "diag.sqlite3"
        resolved_img = Path(imagery_dir) if imagery_dir is not None else tmp_root / "imagery"

        tracemalloc.start()
        try:
            app = create_app(db_path=resolved_db, imagery_dir=resolved_img)
            client = TestClient(app)

            # Warm up startup DB initialization & seed before timing steady-state requests
            warmup = client.get("/api/cases")
            if warmup.status_code != 200:
                raise RuntimeError(f"Warmup failed with HTTP {warmup.status_code}")

            routes = (
                ("/health", {}),
                ("/api/cases", {}),
                ("/api/cases/BR051", {}),
                ("/api/cases/BR021/export", {}),
                ("/api/cases/BR021/export", {"format": "html"}),
                ("/api/pipeline/five-cases", {}),
            )

            stats_list: list[EndpointLatencyStats] = []
            for path, params in routes:
                samples: list[float] = []
                for _ in range(iterations):
                    t0 = time.perf_counter()
                    resp = client.get(path, params=params)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status_code != 200:
                        raise RuntimeError(f"Diagnostic probe failed for {path}: {resp.status_code}")
                    samples.append(elapsed_ms)
                samples.sort()
                label = f"{path}?format=html" if params.get("format") == "html" else path
                stats_list.append(
                    EndpointLatencyStats(
                        endpoint=label,
                        iterations=iterations,
                        p50_ms=_percentile(samples, 50.0),
                        p95_ms=_percentile(samples, 95.0),
                        max_ms=round(samples[-1], 3),
                    )
                )

            current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        with get_connection(resolved_db) as conn:
            total_cases = list_cases(conn).total_cases
        db_size_bytes = resolved_db.stat().st_size if resolved_db.is_file() else 0

    peak_mb = round(peak_bytes / (1024 * 1024), 3)
    current_mb = round(current_bytes / (1024 * 1024), 3)
    within_latency = all(item.p95_ms <= latency_budget_ms for item in stats_list)
    within_memory = peak_mb <= memory_budget_mb

    return CpuDiagnosticsReport(
        python_version=platform.python_version(),
        platform_system=platform.system(),
        cpu_count=os.cpu_count() or 1,
        peak_traced_mb=peak_mb,
        current_traced_mb=current_mb,
        db_size_bytes=db_size_bytes,
        total_cases=total_cases,
        latency_budget_ms=latency_budget_ms,
        memory_budget_mb=memory_budget_mb,
        within_latency_budget=within_latency,
        within_memory_budget=within_memory,
        endpoints=tuple(stats_list),
    )


def get_live_runtime_diagnostics(app: FastAPI, db_path: Path) -> dict:
    """Collect lightweight live runtime diagnostics without resetting tracemalloc."""
    with get_connection(db_path) as conn:
        listing = list_cases(conn)
    db_bytes = db_path.stat().st_size if db_path.is_file() else 0
    return {
        "status": "ok",
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "cpu_count": os.cpu_count() or 1,
        "allowed_origins": list(getattr(app.state, "allowed_origins", ["*"])),
        "db_size_bytes": db_bytes,
        "total_cases": listing.total_cases,
        "queue_counts": {
            "ranked": len(listing.ranked),
            "needs_clearer_imagery": len(listing.needs_clearer_imagery),
            "open_review": len(listing.open_review),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for CPU-only latency and memory diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args(argv)
    report = measure_api_cpu_and_memory(iterations=args.iterations)
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
