"""Forest-Change dataset loader with linked-group and split-isolation checks."""

from __future__ import annotations

import hashlib
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Mapping

from ml.config import FOREST_CHANGE_LINKED_GROUPS, FOREST_CHANGE_SPLIT_COUNTS

SplitName = Literal["train", "val", "test"]
SPLIT_ORDER: tuple[SplitName, ...] = ("train", "val", "test")
IMAGE_ROLES: tuple[str, ...] = ("A", "B", "label")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff"})


class SplitIsolationError(ValueError):
    """Raised when a dataset split violates count, pairing, or leakage guardrails."""


@dataclass(frozen=True)
class DatasetPair:
    """One paired (A, B, label) sample inside a train, val, or test split."""

    pair_id: str
    split: SplitName
    group_id: str
    path_a: str
    path_b: str
    path_label: str
    sha256_a: str | None = None
    sha256_b: str | None = None


@dataclass(frozen=True)
class DatasetSplitManifest:
    """Validated split manifest for the Forest-Change benchmark dataset."""

    dataset_id: str
    source_path: str
    splits: dict[SplitName, list[DatasetPair]] = field(default_factory=dict)
    linked_groups: int = 0
    group_map_provided: bool = False
    isolated_from_brazil_sites: bool = True

    @property
    def counts(self) -> tuple[int, int, int]:
        """Return (train, val, test) pair counts."""
        return (
            len(self.splits.get("train", ())),
            len(self.splits.get("val", ())),
            len(self.splits.get("test", ())),
        )

    def summary(self) -> dict[str, object]:
        """Return a JSON-serializable summary of split counts and isolation metadata."""
        return {
            "dataset_id": self.dataset_id,
            "source_path": self.source_path,
            "counts": {
                "train": len(self.splits.get("train", ())),
                "val": len(self.splits.get("val", ())),
                "test": len(self.splits.get("test", ())),
            },
            "linked_groups": self.linked_groups,
            "group_map_provided": self.group_map_provided,
            "isolated_from_brazil_sites": self.isolated_from_brazil_sites,
        }


def _is_ignored_entry(entry_path: str) -> bool:
    parts = Path(entry_path.replace("\\", "/")).parts
    if any(part == "__MACOSX" or part == ".DS_Store" for part in parts):
        return True
    name = parts[-1] if parts else ""
    return name.startswith("._")


def _extract_split_role_and_stem(entry_path: str) -> tuple[SplitName, str, str] | None:
    """Parse an archive or filesystem path into (split, role, stem) if it is a pair image."""
    if _is_ignored_entry(entry_path):
        return None
    normalized = entry_path.replace("\\", "/")
    parts = Path(normalized).parts
    suffix = Path(normalized).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        return None

    for idx, part in enumerate(parts[:-2]):
        if part in SPLIT_ORDER and parts[idx + 1] in IMAGE_ROLES:
            split: SplitName = part  # type: ignore[assignment]
            role = parts[idx + 1]
            stem = Path(parts[-1]).stem
            return split, role, stem
    return None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_split_isolation(
    manifest: DatasetSplitManifest,
    *,
    expected_counts: tuple[int, int, int] | None = FOREST_CHANGE_SPLIT_COUNTS,
    expected_groups: int | None = FOREST_CHANGE_LINKED_GROUPS,
    require_zero_hash_overlap: bool = True,
) -> None:
    """Verify split counts, linked-group separation, and cross-split image-hash isolation."""
    if expected_counts is not None and manifest.counts != expected_counts:
        raise SplitIsolationError(
            f"{manifest.dataset_id} split counts must be {expected_counts}, got {manifest.counts}"
        )

    seen_groups: dict[str, SplitName] = {}
    seen_hashes: dict[str, tuple[SplitName, str]] = {}

    for split in SPLIT_ORDER:
        for pair in manifest.splits.get(split, ()):
            prior_split = seen_groups.get(pair.group_id)
            if prior_split is not None and prior_split != split:
                raise SplitIsolationError(
                    f"Linked group '{pair.group_id}' leaks across splits: "
                    f"{prior_split} and {split} (pair '{pair.pair_id}')"
                )
            seen_groups[pair.group_id] = split

            if require_zero_hash_overlap:
                for role, digest in (("A", pair.sha256_a), ("B", pair.sha256_b)):
                    if not digest:
                        continue
                    prior = seen_hashes.get(digest)
                    if prior is not None and prior[0] != split:
                        raise SplitIsolationError(
                            f"Image hash {digest[:12]} leaks across splits: "
                            f"{prior[0]}:{prior[1]} and {split}:{pair.pair_id} ({role})"
                        )
                    seen_hashes[digest] = (split, pair.pair_id)

    if manifest.group_map_provided and expected_groups is not None:
        if len(seen_groups) != expected_groups:
            raise SplitIsolationError(
                f"{manifest.dataset_id} must preserve all {expected_groups} linked groups, "
                f"found {len(seen_groups)}"
            )


def _build_manifest_from_index(
    source_path: str,
    indexed: dict[SplitName, dict[str, dict[str, str]]],
    hash_reader,
    *,
    dataset_id: str,
    group_map: Mapping[str, str] | None,
    expected_counts: tuple[int, int, int] | None,
    expected_groups: int | None,
    check_image_hashes: bool,
) -> DatasetSplitManifest:
    splits: dict[SplitName, list[DatasetPair]] = {split: [] for split in SPLIT_ORDER}
    group_ids: set[str] = set()

    for split in SPLIT_ORDER:
        stems = sorted(indexed.get(split, {}).keys())
        for stem in stems:
            roles = indexed[split][stem]
            missing = [role for role in IMAGE_ROLES if role not in roles]
            if missing:
                raise SplitIsolationError(
                    f"Incomplete pair '{stem}' in split '{split}': missing roles {missing}"
                )
            if group_map is not None:
                group_id = group_map.get(stem) or group_map.get(f"{split}/{stem}")
                if not group_id:
                    raise SplitIsolationError(
                        f"Pair '{stem}' in split '{split}' is missing from group_map"
                    )
            else:
                group_id = f"{split}:{stem}"
            group_ids.add(group_id)

            sha_a = hash_reader(roles["A"]) if check_image_hashes else None
            sha_b = hash_reader(roles["B"]) if check_image_hashes else None
            splits[split].append(
                DatasetPair(
                    pair_id=stem,
                    split=split,
                    group_id=group_id,
                    path_a=roles["A"],
                    path_b=roles["B"],
                    path_label=roles["label"],
                    sha256_a=sha_a,
                    sha256_b=sha_b,
                )
            )

    manifest = DatasetSplitManifest(
        dataset_id=dataset_id,
        source_path=source_path,
        splits=splits,
        linked_groups=len(group_ids),
        group_map_provided=group_map is not None,
        isolated_from_brazil_sites=True,
    )
    verify_split_isolation(
        manifest,
        expected_counts=expected_counts,
        expected_groups=expected_groups,
        require_zero_hash_overlap=check_image_hashes,
    )
    return manifest


def _index_and_run_with_reader(
    path: Path,
    fn: Callable[[dict[SplitName, dict[str, dict[str, str]]], Callable[[str], bytes]], DatasetSplitManifest],
) -> DatasetSplitManifest:
    """Index split/role/stem entries from a zip archive or directory and invoke ``fn``."""
    if not path.exists():
        raise FileNotFoundError(f"Forest-Change source path not found: {path}")

    indexed: dict[SplitName, dict[str, dict[str, str]]] = {split: {} for split in SPLIT_ORDER}

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                parsed = _extract_split_role_and_stem(name)
                if parsed is None:
                    continue
                split, role, stem = parsed
                indexed[split].setdefault(stem, {})[role] = name

            return fn(indexed, archive.read)

    if path.is_dir():
        for file_path in sorted(path.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(path).as_posix()
            parsed = _extract_split_role_and_stem(rel)
            if parsed is None:
                continue
            split, role, stem = parsed
            indexed[split].setdefault(stem, {})[role] = str(file_path)

        return fn(indexed, lambda member_path: Path(member_path).read_bytes())

    raise SplitIsolationError(f"Unsupported Forest-Change source path: {path}")


def load_forest_change_manifest(
    source_path: Path | str,
    group_map: Mapping[str, str] | None = None,
    *,
    dataset_id: str = "Forest-Change",
    expected_counts: tuple[int, int, int] | None = FOREST_CHANGE_SPLIT_COUNTS,
    expected_groups: int | None = FOREST_CHANGE_LINKED_GROUPS,
    check_image_hashes: bool = True,
) -> DatasetSplitManifest:
    """Load and validate Forest-Change splits from a zip archive or extracted directory."""
    path = Path(source_path)

    def _run(
        indexed: dict[SplitName, dict[str, dict[str, str]]],
        read_bytes: Callable[[str], bytes],
    ) -> DatasetSplitManifest:
        return _build_manifest_from_index(
            str(path),
            indexed,
            lambda member: _sha256_bytes(read_bytes(member)),
            dataset_id=dataset_id,
            group_map=group_map,
            expected_counts=expected_counts,
            expected_groups=expected_groups,
            check_image_hashes=check_image_hashes,
        )

    return _index_and_run_with_reader(path, _run)


def _discover_connected_groups(
    raw_pairs: list[DatasetPair],
) -> list[list[DatasetPair]]:
    """Group pairs into connected components whenever they share an A or B image hash."""
    if not raw_pairs:
        return []

    parent = list(range(len(raw_pairs)))

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    hash_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, pair in enumerate(raw_pairs):
        for digest in (pair.sha256_a, pair.sha256_b):
            if digest:
                hash_to_indices[digest].append(idx)

    for indices in hash_to_indices.values():
        first = indices[0]
        for other in indices[1:]:
            union(first, other)

    by_root: dict[int, list[DatasetPair]] = defaultdict(list)
    for idx, pair in enumerate(raw_pairs):
        by_root[find(idx)].append(pair)

    components: list[list[DatasetPair]] = []
    for members in by_root.values():
        components.append(sorted(members, key=lambda p: (p.split, p.pair_id)))
    components.sort(key=lambda comp: (-len(comp), comp[0].pair_id))
    return components


def _partition_groups_exact(
    components: list[list[DatasetPair]],
    target_counts: tuple[int, int, int],
) -> list[SplitName]:
    """Deterministically partition intact linked groups into exact (train, val, test) sizes."""
    target_train, target_val, target_test = target_counts
    total_pairs = sum(len(comp) for comp in components)
    if total_pairs != sum(target_counts):
        raise SplitIsolationError(
            f"Cannot partition {total_pairs} pairs into target counts {target_counts}"
        )

    # Maximize affinity with original archive split labels while satisfying exact counts.
    affinities: list[tuple[int, int, int]] = []
    for comp in components:
        tr = sum(1 for p in comp if p.split == "train")
        va = sum(1 for p in comp if p.split == "val")
        te = sum(1 for p in comp if p.split == "test")
        affinities.append((tr, va, te))

    dp: dict[tuple[int, int], tuple[int, list[SplitName]]] = {(0, 0): (0, [])}
    for idx, comp in enumerate(components):
        size = len(comp)
        aff_tr, aff_va, aff_te = affinities[idx]
        next_dp: dict[tuple[int, int], tuple[int, list[SplitName]]] = {}

        def _consider(
            key: tuple[int, int],
            score: int,
            seq: list[SplitName],
        ) -> None:
            prior = next_dp.get(key)
            if prior is None or score > prior[0]:
                next_dp[key] = (score, seq)

        for (v_sum, t_sum), (score, seq) in dp.items():
            _consider((v_sum, t_sum), score + aff_tr, [*seq, "train"])
            if v_sum + size <= target_val:
                _consider((v_sum + size, t_sum), score + aff_va, [*seq, "val"])
            if t_sum + size <= target_test:
                _consider((v_sum, t_sum + size), score + aff_te, [*seq, "test"])
        dp = next_dp

    solution = dp.get((target_val, target_test))
    if solution is None:
        sizes = [len(comp) for comp in components]
        raise SplitIsolationError(
            f"No exact partition of {len(components)} linked groups (sizes={sizes}) "
            f"matches target split counts {target_counts}"
        )
    return solution[1]


def load_group_isolated_forest_change_manifest(
    source_path: Path | str,
    *,
    dataset_id: str = "Forest-Change",
    target_counts: tuple[int, int, int] = FOREST_CHANGE_SPLIT_COUNTS,
    expected_groups: int | None = FOREST_CHANGE_LINKED_GROUPS,
) -> DatasetSplitManifest:
    """Load Forest-Change and partition linked photograph groups without cross-split leakage.

    Connected components of shared ``A``/``B`` SHA-256 image hashes are kept intact
    so no photograph crosses ``train``, ``val``, or ``test`` splits, then packed
    deterministically into ``target_counts`` (default ``(232, 49, 53)``).
    """
    path = Path(source_path)

    def _run(
        indexed: dict[SplitName, dict[str, dict[str, str]]],
        read_bytes: Callable[[str], bytes],
    ) -> DatasetSplitManifest:
        raw_pairs: list[DatasetPair] = []
        for split in SPLIT_ORDER:
            for stem in sorted(indexed.get(split, {}).keys()):
                roles = indexed[split][stem]
                missing = [role for role in IMAGE_ROLES if role not in roles]
                if missing:
                    raise SplitIsolationError(
                        f"Incomplete pair '{stem}' in split '{split}': missing roles {missing}"
                    )
                raw_pairs.append(
                    DatasetPair(
                        pair_id=stem,
                        split=split,
                        group_id="unassigned",
                        path_a=roles["A"],
                        path_b=roles["B"],
                        path_label=roles["label"],
                        sha256_a=_sha256_bytes(read_bytes(roles["A"])),
                        sha256_b=_sha256_bytes(read_bytes(roles["B"])),
                    )
                )

        components = _discover_connected_groups(raw_pairs)
        if expected_groups is not None and len(components) != expected_groups:
            raise SplitIsolationError(
                f"{dataset_id} must preserve all {expected_groups} linked groups, "
                f"discovered {len(components)}"
            )

        assignments = _partition_groups_exact(components, target_counts)
        splits: dict[SplitName, list[DatasetPair]] = {split: [] for split in SPLIT_ORDER}
        seen_ids: dict[SplitName, set[str]] = {split: set() for split in SPLIT_ORDER}

        for comp_idx, (comp, target_split) in enumerate(
            zip(components, assignments), start=1
        ):
            group_id = f"group_{comp_idx:02d}"
            for pair in comp:
                pair_id = pair.pair_id
                if pair_id in seen_ids[target_split]:
                    pair_id = f"{pair.split}_{pair.pair_id}"
                seen_ids[target_split].add(pair_id)
                splits[target_split].append(
                    DatasetPair(
                        pair_id=pair_id,
                        split=target_split,
                        group_id=group_id,
                        path_a=pair.path_a,
                        path_b=pair.path_b,
                        path_label=pair.path_label,
                        sha256_a=pair.sha256_a,
                        sha256_b=pair.sha256_b,
                    )
                )

        for split in SPLIT_ORDER:
            splits[split].sort(key=lambda item: (item.group_id, item.pair_id))

        manifest = DatasetSplitManifest(
            dataset_id=dataset_id,
            source_path=str(path),
            splits=splits,
            linked_groups=len(components),
            group_map_provided=True,
            isolated_from_brazil_sites=True,
        )
        verify_split_isolation(
            manifest,
            expected_counts=target_counts,
            expected_groups=expected_groups,
            require_zero_hash_overlap=True,
        )
        return manifest

    return _index_and_run_with_reader(path, _run)
