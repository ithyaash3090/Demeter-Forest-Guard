"""Stress-testing DBSCAN clustering and multi-site ranking stability after 5 cases pass."""

from __future__ import annotations

import random
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

from .clustering import AlertPoint, group_alerts_dbscan
from .db import get_connection, init_db, list_cases, seed_default_cases
from .models import ClusteringStressMetrics, RankingStressReport
from .pipeline import (
    FIVE_CASE_EXPECTED_QUEUES,
    evaluate_five_case_readiness,
    ingest_case_payload,
)
from .qa_fixtures import build_independent_utm_grid


def _cluster_signature(clusters: list) -> list[tuple]:
    return sorted(
        (
            tuple(sorted(a.source_alert_id for a in cluster.alerts)),
            cluster.distinct_date_count,
            cluster.is_singleton,
            round(cluster.center_lat, 6),
            round(cluster.center_lon, 6),
        )
        for cluster in clusters
    )


def run_clustering_stress_test(alert_count: int = 180) -> ClusteringStressMetrics:
    """Verify DBSCAN permutation invariance and same-date flood immunity across large batches."""
    if alert_count < 20:
        raise ValueError("alert_count must be >= 20 for clustering stress test")

    start = time.perf_counter()
    base_date = date(2026, 6, 1)
    alerts: list[AlertPoint] = []

    # 10 same-day flood pins at one dense site must count as only 1 distinct report date
    for idx in range(10):
        alerts.append(
            AlertPoint(
                source_alert_id=f"FLOOD-DAY1-{idx:02d}",
                source="GFW",
                alert_date="2026-06-01",
                latitude=-3.2000 + (idx * 0.0001),
                longitude=-55.1000 + (idx * 0.0001),
            )
        )
    # One follow-up pin 5 days later turns the same-day flood cluster into exactly 2 distinct dates
    alerts.append(
        AlertPoint(
            source_alert_id="FLOOD-DAY6",
            source="PRODES",
            alert_date="2026-06-06",
            latitude=-3.2005,
            longitude=-55.1005,
        )
    )

    remaining = alert_count - len(alerts)
    for idx in range(remaining):
        group_idx = idx // 3
        member_idx = idx % 3
        is_isolated = idx >= remaining - 15
        if is_isolated:
            lat = -12.0 - (idx * 0.15)
            lon = -62.0 - (idx * 0.15)
        else:
            lat = -4.0 - (group_idx * 0.08) - (member_idx * 0.0005)
            lon = -56.0 - (group_idx * 0.08) - (member_idx * 0.0005)
        day_offset = (member_idx * 4) % 14
        alerts.append(
            AlertPoint(
                source_alert_id=f"STRESS-PT-{idx:04d}",
                source="DETER" if idx % 2 else "GFW",
                alert_date=(base_date + timedelta(days=day_offset + (group_idx % 5))).isoformat(),
                latitude=lat,
                longitude=lon,
            )
        )

    forward_clusters = group_alerts_dbscan(alerts, radius_m=500.0, window_days=14)
    reversed_clusters = group_alerts_dbscan(list(reversed(alerts)), radius_m=500.0, window_days=14)

    rng = random.Random(42)
    shuffled = list(alerts)
    rng.shuffle(shuffled)
    shuffled_clusters = group_alerts_dbscan(shuffled, radius_m=500.0, window_days=14)

    forward_sig = _cluster_signature(forward_clusters)
    permutation_invariant = (
        forward_sig == _cluster_signature(reversed_clusters)
        and forward_sig == _cluster_signature(shuffled_clusters)
    )

    flood_cluster = next(
        (c for c in forward_clusters if any(a.source_alert_id == "FLOOD-DAY6" for a in c.alerts)),
        None,
    )
    duplicate_flood_isolated = (
        flood_cluster is not None
        and len(flood_cluster.alerts) == 11
        and flood_cluster.distinct_date_count == 2
    )

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return ClusteringStressMetrics(
        alert_count=len(alerts),
        cluster_count=len(forward_clusters),
        singleton_count=sum(1 for c in forward_clusters if c.is_singleton),
        duplicate_flood_isolated=duplicate_flood_isolated,
        permutation_invariant=permutation_invariant,
        duration_ms=elapsed_ms,
    )


def _build_extended_site_payloads(site_count: int) -> list[dict]:
    payloads: list[dict] = []
    for idx in range(1, site_count + 1):
        zone_epsg = f"EPSG:{32719 + (idx % 4)}"
        grid = build_independent_utm_grid(
            crs=zone_epsg,
            easting=420000.0 + idx * 1000.0,
            northing=8900000.0 + idx * 1000.0,
        )
        mode = idx % 4
        if mode == 1:
            # Clear ranked site with known context
            metrics = {
                "coverage_ab": 0.94,
                "coverage_followup": 0.91,
                "persistence": round(0.72 + (idx % 5) * 0.04, 2),
                "flagged": 220 + idx * 15,
                "visible": 200 + idx * 12,
                "persistent": 160 + idx * 10,
                "state": "eligible",
            }
            protected_area = "Reserva Extrativista" if idx % 2 else "Outside reserve"
            overlap = bool(idx % 2)
            model_score = round(0.65 + (idx % 4) * 0.07, 2)
        elif mode == 2:
            # Clear ranked site with missing protected_area (tests normalization)
            metrics = {
                "coverage_ab": 0.92,
                "coverage_followup": 0.87,
                "persistence": 0.82,
                "flagged": 180 + idx * 8,
                "visible": 157 + idx * 7,
                "persistent": 130 + idx * 5,
                "state": "eligible",
            }
            protected_area = None
            overlap = None
            model_score = round(0.71 + (idx % 3) * 0.05, 2)
        elif mode == 3:
            # <70% cloud hold site
            metrics = {
                "coverage_ab": 0.93,
                "coverage_followup": 0.62,
                "persistence": 0.80,
                "flagged": 160,
                "visible": 99,
                "persistent": 79,
                "state": "needs_clearer_imagery",
            }
            protected_area = None
            overlap = None
            model_score = 0.80
        else:
            # Empty initial mask -> must stay open_review
            metrics = {
                "coverage_ab": 0.96,
                "coverage_followup": 0.95,
                "persistence": None,
                "flagged": 0,
                "visible": 0,
                "persistent": 0,
                "state": "open_review",
            }
            protected_area = None
            overlap = None
            model_score = None

        payloads.append(
            {
                "case_id": f"STRESS-SITE-{idx:02d}",
                "site_id": f"STRESS-SITE-{idx:02d}",
                "title": f"Expanded validation site {idx:02d}",
                "source": "Sentinel-2 L2A",
                "source_id": f"STRESS-SRC-{idx:02d}",
                "version": 1,
                "alert_date": "2025-07-10",
                "latitude": -5.0 - idx * 0.2,
                "longitude": -57.0 - idx * 0.2,
                "model_score": model_score,
                "confidence_available": False,
                "protected_area": protected_area,
                "protected_area_overlap": overlap,
                "nearby_fire_count": idx % 3,
                "metrics": metrics,
                "frames": [
                    {
                        "role": "A",
                        "acquired": "2024-07-01",
                        "grid": dict(grid),
                        "image": f"/evidence/STRESS-SITE-{idx:02d}/A.png",
                        "valid": f"/evidence/STRESS-SITE-{idx:02d}/A-valid.png",
                    },
                    {
                        "role": "B",
                        "acquired": "2025-07-01",
                        "grid": dict(grid),
                        "image": f"/evidence/STRESS-SITE-{idx:02d}/B.png",
                        "valid": f"/evidence/STRESS-SITE-{idx:02d}/B-valid.png",
                    },
                    {
                        "role": "C",
                        "acquired": "2026-07-01",
                        "grid": dict(grid),
                        "image": f"/evidence/STRESS-SITE-{idx:02d}/C.png",
                        "valid": f"/evidence/STRESS-SITE-{idx:02d}/C-valid.png",
                    },
                ],
                "alerts": [
                    {
                        "source_alert_id": f"STRESS-A-{idx:02d}-1",
                        "source": "GFW",
                        "alert_date": "2025-07-10",
                        "latitude": -5.0 - idx * 0.2,
                        "longitude": -57.0 - idx * 0.2,
                        "changed_pixels": metrics["flagged"],
                    }
                ],
            }
        )
    return payloads


def _primary_five_snapshot(listing) -> dict[str, tuple[str, float | None]]:
    found: dict[str, tuple[str, float | None]] = {}
    for queue_name in ("ranked", "needs_clearer_imagery", "open_review"):
        for item in getattr(listing, queue_name):
            if item.case_id in FIVE_CASE_EXPECTED_QUEUES:
                found[item.case_id] = (item.queue_state, item.priority_score)
    return found


def run_ranking_stability_stress_test(
    site_count: int = 16,
    alert_count: int = 180,
) -> RankingStressReport:
    """Verify five-case pre-gate, then stress-test clustering and ranking stability."""
    if site_count < 4:
        raise ValueError("site_count must be >= 4")

    start = time.perf_counter()
    clustering_metrics = run_clustering_stress_test(alert_count=alert_count)
    extra_payloads = _build_extended_site_payloads(site_count)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db_forward = init_db(tmp_path / "forward.sqlite3")
        db_reverse = init_db(tmp_path / "reverse.sqlite3")
        imagery_dir = tmp_path / "imagery"

        with get_connection(db_forward) as conn:
            seed_default_cases(conn, imagery_dir=imagery_dir)
            initial_readiness = evaluate_five_case_readiness(conn)
            five_passed_first = all(
                item.queue_matches and item.export_ready for item in initial_readiness
            )
            before_five = _primary_five_snapshot(list_cases(conn))
            for payload in extra_payloads:
                ingest_case_payload(conn, payload)
            forward_listing = list_cases(conn)

        with get_connection(db_reverse) as conn:
            seed_default_cases(conn, imagery_dir=imagery_dir)
            for payload in reversed(extra_payloads):
                ingest_case_payload(conn, payload)
            reverse_listing = list_cases(conn)

    forward_ranked_order = [
        (item.case_id, item.priority_score) for item in forward_listing.ranked
    ]
    reverse_ranked_order = [
        (item.case_id, item.priority_score) for item in reverse_listing.ranked
    ]
    scores_monotonic = all(
        (forward_listing.ranked[i].priority_score or 0.0)
        >= (forward_listing.ranked[i + 1].priority_score or 0.0)
        for i in range(len(forward_listing.ranked) - 1)
    )
    ranked_deterministic = (
        forward_ranked_order == reverse_ranked_order and scores_monotonic
    )
    after_five = _primary_five_snapshot(forward_listing)
    primary_five_preserved = before_five == after_five and len(after_five) == 5

    queue_counts = {
        "ranked": len(forward_listing.ranked),
        "needs_clearer_imagery": len(forward_listing.needs_clearer_imagery),
        "open_review": len(forward_listing.open_review),
    }
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    all_passed = (
        five_passed_first
        and ranked_deterministic
        and primary_five_preserved
        and clustering_metrics.permutation_invariant
        and clustering_metrics.duplicate_flood_isolated
    )
    return RankingStressReport(
        five_cases_passed_first=five_passed_first,
        extra_sites_ingested=len(extra_payloads),
        total_cases_after_expansion=forward_listing.total_cases,
        ranked_order_deterministic=ranked_deterministic,
        primary_five_preserved=primary_five_preserved,
        queue_counts=queue_counts,
        clustering=clustering_metrics,
        duration_ms=elapsed_ms,
        all_passed=all_passed,
    )


def format_stress_markdown(report: RankingStressReport) -> str:
    """Render stress suite results as a concise Markdown summary."""
    lines = [
        "## Phase 6 Extended-Site Clustering & Ranking Stress Report",
        "",
        f"- **Five-case pre-gate:** {'PASS' if report.five_cases_passed_first else 'FAIL'}",
        f"- **Extra sites ingested:** {report.extra_sites_ingested} (total DB cases: {report.total_cases_after_expansion})",
        f"- **Ranking deterministic & monotonic:** {report.ranked_order_deterministic}",
        f"- **Primary 5 cases preserved:** {report.primary_five_preserved}",
        f"- **DBSCAN permutation invariant:** {report.clustering.permutation_invariant} ({report.clustering.alert_count} alerts -> {report.clustering.cluster_count} clusters)",
        f"- **Same-date flood isolated:** {report.clustering.duplicate_flood_isolated}",
        f"- **Elapsed:** {report.duration_ms} ms",
    ]
    return "\n".join(lines)
