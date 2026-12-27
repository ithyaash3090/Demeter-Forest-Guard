"""Paired error analysis for the verified Forest-Change CPU replay."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ml.release import PairTiming


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def __add__(self, other: Counts) -> Counts:
        return Counts(self.tp + other.tp, self.fp + other.fp,
                      self.tn + other.tn, self.fn + other.fn)

    def metrics(self) -> dict:
        def ratio(n: int, d: int) -> float | None:
            return n / d if d else None

        return {
            "tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
            "iou": ratio(self.tp, self.tp + self.fp + self.fn),
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
            "false_positive_rate": ratio(self.fp, self.fp + self.tn),
        }


def _index(rows: list[PairTiming]) -> dict[tuple[str, str], Counts]:
    indexed = {}
    for row in rows:
        key = row.group_id, row.pair_id
        if not all(key) or key in indexed:
            raise ValueError("Missing or duplicate CPU pair identity")
        indexed[key] = Counts(row.tp, row.fp, row.tn, row.fn)
    return indexed


def _compare(rgb: Counts, unet: Counts) -> dict:
    a, b = rgb.metrics(), unet.metrics()
    delta = None if a["f1"] is None or b["f1"] is None else b["f1"] - a["f1"]
    return {"rgb": a, "unet": b, "f1_delta": delta}


def build_review(rgb_pairs: list[PairTiming], unet_pairs: list[PairTiming]) -> dict:
    """Pool counts before computing rates. Never resample individual linked images."""
    rgb, unet = _index(rgb_pairs), _index(unet_pairs)
    if not rgb or rgb.keys() != unet.keys():
        raise ValueError("Both detectors must cover the same nonempty set of linked pairs")

    grouped = defaultdict(list)
    pairs = []
    for key in sorted(rgb):
        a, b = rgb[key], unet[key]
        if (a.tp + a.fn, a.tn + a.fp) != (b.tp + b.fn, b.tn + b.fp):
            raise ValueError("Paired detectors have different label totals")
        group, pair = key
        grouped[group].append(key)
        pairs.append({
            "group_id": group, "pair_id": pair, **_compare(a, b),
            "zero_overlap": b.tp == 0 and b.fn > 0,
        })

    def pool(keys):
        return _compare(sum((rgb[k] for k in keys), Counts()),
                        sum((unet[k] for k in keys), Counts()))

    groups = []
    for group, keys in grouped.items():
        other = [k for k in rgb if k[0] != group]
        groups.append({
            "group_id": group, "pair_count": len(keys), **pool(keys),
            "without_group": pool(other) if other else None,
        })
    pairs.sort(key=lambda row: (-row["unet"]["fn"], row["group_id"], row["pair_id"]))
    return {
        "pooled": pool(rgb.keys()),
        "groups": groups,
        "pairs": pairs,
        "zero_overlap_pairs": sum(row["zero_overlap"] for row in pairs),
        "lower_f1_pairs": sum(row["f1_delta"] is not None and row["f1_delta"] < 0 for row in pairs),
    }


def review_markdown(review: dict) -> list[str]:
    def score(value):
        return "n/a" if value is None else f"{value:.4f}"

    lines = [
        "", "## CPU replay by linked group", "",
        f"U-Net had lower F1 on {review['lower_f1_pairs']} pairs and missed all "
        f"labelled change on {review['zero_overlap_pairs']} pairs.",
        "The final column pools the remaining pairs after removing the entire named group.",
        "This measures sensitivity to group composition. It is not a confidence interval.",
        "",
        "| Group | Pairs | RGB F1 | U-Net F1 | U-Net misses | F1 gap without group (U-Net minus RGB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in review["groups"]:
        rest = group["without_group"]
        gap = rest["f1_delta"] if rest else None
        lines.append(
            f"| {group['group_id']} | {group['pair_count']} | {score(group['rgb']['f1'])} | "
            f"{score(group['unet']['f1'])} | {group['unet']['fn']:,} | {score(gap)} |"
        )
    return lines


def render_review(report: dict) -> str:
    """Embed only verified counts, identifiers and provenance, never images or paths."""
    data = {
        "review": report["cpu"]["error_review"],
        "revision": report["dataset_revision"],
        "profile": report["cpu"]["report_sha256"],
        "scope": report["scope_limitation"],
        "drift": {name: model["cpu_pixel_delta"] for name, model in report["models"].items()},
    }
    # Prevent embedded text from terminating the inert JSON script element.
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("error_review.html").read_text(encoding="utf-8")
    return template.replace("{{REVIEW_DATA}}", payload)
