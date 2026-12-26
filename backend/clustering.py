"""Spatial-temporal DBSCAN alert grouping (500 m radius, 14-day window)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

EARTH_RADIUS_M = 6_371_000.0
DEFAULT_RADIUS_M = 500.0
DEFAULT_WINDOW_DAYS = 14


@dataclass(frozen=True)
class AlertPoint:
    """Single georeferenced alert report input to clustering."""

    source_alert_id: str
    source: str
    alert_date: str
    latitude: float
    longitude: float
    changed_pixels: int | None = None
    ndvi_drop: float | None = None
    site_id: str | None = None


@dataclass(frozen=True)
class AlertCluster:
    """Grouped alert cluster or retained isolated singleton alert."""

    cluster_id: str
    alerts: tuple[AlertPoint, ...]
    distinct_dates: tuple[str, ...]
    distinct_date_count: int
    center_lat: float
    center_lon: float
    first_alert_date: str
    last_alert_date: str
    is_singleton: bool


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _are_neighbors(
    left: AlertPoint,
    right: AlertPoint,
    left_date: date,
    right_date: date,
    radius_m: float,
    window_days: int,
) -> bool:
    if abs((left_date - right_date).days) > window_days:
        return False
    return haversine_meters(left.latitude, left.longitude, right.latitude, right.longitude) <= radius_m


def group_alerts_dbscan(
    alerts: list[AlertPoint],
    radius_m: float = DEFAULT_RADIUS_M,
    window_days: int = DEFAULT_WINDOW_DAYS,
    min_samples: int = 2,
) -> list[AlertCluster]:
    """Group nearby alerts via spatial-temporal DBSCAN while retaining isolated singletons.

    Two alerts are neighbors when separated by at most ``radius_m`` meters and
    ``window_days`` calendar days. Points that do not join any dense cluster are
    retained as single-alert clusters (``is_singleton=True``). Duplicate reports
    on the same date are grouped together without inflating ``distinct_date_count``.
    """
    if not alerts:
        return []
    if radius_m <= 0 or window_days < 0 or min_samples < 1:
        raise ValueError("Invalid DBSCAN clustering parameters")

    ordered = sorted(
        alerts,
        key=lambda item: (item.alert_date, item.source_alert_id, item.latitude, item.longitude),
    )
    parsed_dates = [date.fromisoformat(item.alert_date) for item in ordered]
    n = len(ordered)

    adjacency: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        adjacency[i].append(i)
        for j in range(i + 1, n):
            if _are_neighbors(
                ordered[i],
                ordered[j],
                parsed_dates[i],
                parsed_dates[j],
                radius_m,
                window_days,
            ):
                adjacency[i].append(j)
                adjacency[j].append(i)

    labels = [-1] * n  # -1 = unvisited, -2 = noise (singleton), >= 0 = cluster id
    cluster_idx = 0

    for idx in range(n):
        if labels[idx] != -1:
            continue
        neighbors = adjacency[idx]
        if len(neighbors) < min_samples:
            labels[idx] = -2
            continue

        labels[idx] = cluster_idx
        queue = list(neighbors)
        pos = 0
        while pos < len(queue):
            curr = queue[pos]
            pos += 1
            if labels[curr] == -2:
                labels[curr] = cluster_idx
            elif labels[curr] == -1:
                labels[curr] = cluster_idx
                curr_neighbors = adjacency[curr]
                if len(curr_neighbors) >= min_samples:
                    for nxt in curr_neighbors:
                        if labels[nxt] in (-1, -2):
                            queue.append(nxt)
        cluster_idx += 1

    grouped: dict[int, list[AlertPoint]] = {}
    singletons: list[AlertPoint] = []
    for idx, label in enumerate(labels):
        if label == -2:
            singletons.append(ordered[idx])
        else:
            grouped.setdefault(label, []).append(ordered[idx])

    raw_groups: list[tuple[list[AlertPoint], bool]] = [
        (members, len(members) == 1) for members in grouped.values()
    ]
    for solo in singletons:
        raw_groups.append(([solo], True))

    raw_groups.sort(
        key=lambda entry: (
            min(m.alert_date for m in entry[0]),
            entry[0][0].source_alert_id,
        )
    )

    clusters: list[AlertCluster] = []
    for seq, (members, is_singleton) in enumerate(raw_groups, start=1):
        distinct_dates = tuple(sorted({m.alert_date for m in members}))
        center_lat = round(sum(m.latitude for m in members) / len(members), 6)
        center_lon = round(sum(m.longitude for m in members) / len(members), 6)
        clusters.append(
            AlertCluster(
                cluster_id=f"CLU-{seq:03d}",
                alerts=tuple(members),
                distinct_dates=distinct_dates,
                distinct_date_count=len(distinct_dates),
                center_lat=center_lat,
                center_lon=center_lon,
                first_alert_date=distinct_dates[0],
                last_alert_date=distinct_dates[-1],
                is_singleton=is_singleton,
            )
        )
    return clusters
