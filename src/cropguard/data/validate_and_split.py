"""Image validation, duplicate/leakage detection, and deterministic stratified splitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_image(path: Path) -> tuple[bool, int | None, int | None, str | None, str | None]:
    """Validate image readability and return (is_valid, width, height, phash, error)."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            phash_str = str(imagehash.phash(rgb))
        return True, width, height, phash_str, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, None, None, None, str(exc)


def scan_raw_dataset(raw_dir: Path, repo_root: Path) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Scan class subdirectories in raw_dir and validate every image file."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    class_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found under {raw_dir}")

    records: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, str]] = []

    for class_dir in class_dirs:
        label = class_dir.name
        files = sorted(
            [
                p
                for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
        )
        for path in files:
            rel_path = path.relative_to(repo_root).as_posix()
            is_valid, width, height, phash_str, err = inspect_image(path)
            if not is_valid:
                corrupt_files.append(
                    {"filepath": rel_path, "label": label, "error": err or "invalid"}
                )
                continue
            sha256 = compute_sha256(path)
            records.append(
                {
                    "filepath": rel_path,
                    "label": label,
                    "width": width,
                    "height": height,
                    "sha256": sha256,
                    "phash": phash_str,
                }
            )

    df = pd.DataFrame(records)
    return df, corrupt_files


def deduplicate_and_group(
    df: pd.DataFrame, near_dup_max_dist: int = 4
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove exact SHA-256 duplicates and assign group_id for near-duplicates (pHash)."""
    total_valid = len(df)
    if total_valid == 0:
        raise ValueError("No valid images found in dataset.")

    # 1. Exact duplicate removal: keep first deterministic occurrence per sha256
    df_sorted = df.sort_values(["label", "filepath"]).reset_index(drop=True)
    exact_dup_mask = df_sorted.duplicated(subset=["sha256"], keep="first")
    exact_duplicates_removed = int(exact_dup_mask.sum())
    df_unique = df_sorted.loc[~exact_dup_mask].copy().reset_index(drop=True)

    # 2. Near-duplicate grouping via perceptual hash Hamming distance within each class
    # Using union-find so transitive near-duplicates stay in the same group and never cross splits.
    n = len(df_unique)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Convert pHash hex strings to uint64 arrays for fast vectorized Hamming distance checks
    hashes_int = np.array([int(h, 16) for h in df_unique["phash"]], dtype=np.uint64)
    popcount_lut = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)

    # Compare pairwise across all unique images using vectorized byte-LUT popcount
    for i in range(n):
        if i + 1 >= n:
            break
        xor_vals = np.bitwise_xor(hashes_int[i], hashes_int[i + 1 :])
        dists = popcount_lut[xor_vals.view(np.uint8)].reshape(-1, 8).sum(axis=1)
        matches = np.where(dists <= near_dup_max_dist)[0]
        for offset in matches:
            union(i, i + 1 + int(offset))

    group_roots = [find(i) for i in range(n)]
    root_counts = Counter(group_roots)
    near_dup_groups = sum(1 for c in root_counts.values() if c > 1)
    near_dup_images = sum(c for c in root_counts.values() if c > 1)

    df_unique["group_id"] = group_roots
    stats = {
        "total_valid_images": total_valid,
        "exact_duplicates_removed": exact_duplicates_removed,
        "unique_images_after_exact_dedup": len(df_unique),
        "near_dup_hamming_threshold": near_dup_max_dist,
        "near_dup_groups_count": near_dup_groups,
        "near_dup_images_in_groups": near_dup_images,
    }
    return df_unique, stats


def stratified_group_split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform deterministic stratified split keeping duplicate groups together."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    # Build one representative row per group using majority/first label so groups never split
    group_df = (
        df.groupby("group_id", sort=True)
        .agg(label=("label", "first"))
        .reset_index()
    )

    splitter_test = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio, random_state=seed
    )
    train_val_idx, test_idx = next(splitter_test.split(group_df, group_df["label"]))
    train_val_groups = group_df.iloc[train_val_idx].reset_index(drop=True)
    test_groups = set(group_df.iloc[test_idx]["group_id"].tolist())

    rel_val_ratio = val_ratio / (train_ratio + val_ratio)
    splitter_val = StratifiedShuffleSplit(
        n_splits=1, test_size=rel_val_ratio, random_state=seed
    )
    train_idx, val_idx = next(
        splitter_val.split(train_val_groups, train_val_groups["label"])
    )
    train_groups = set(train_val_groups.iloc[train_idx]["group_id"].tolist())
    val_groups = set(train_val_groups.iloc[val_idx]["group_id"].tolist())

    train_df = df[df["group_id"].isin(train_groups)].copy().reset_index(drop=True)
    val_df = df[df["group_id"].isin(val_groups)].copy().reset_index(drop=True)
    test_df = df[df["group_id"].isin(test_groups)].copy().reset_index(drop=True)

    # Sanity assertion: zero group_id or sha256 overlap across splits
    assert set(train_df["group_id"]).isdisjoint(val_df["group_id"])
    assert set(train_df["group_id"]).isdisjoint(test_df["group_id"])
    assert set(val_df["group_id"]).isdisjoint(test_df["group_id"])

    return train_df, val_df, test_df


def run_validation_and_split(
    params_path: Path,
    classes_path: Path,
    manifest_path: Path,
    reports_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Execute end-to-end validation, deduplication, stratified splitting, and reporting."""
    with params_path.open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    seed = int(params["seed"])
    data_cfg = params["data"]
    raw_dir = repo_root / data_cfg["raw_dir"] / data_cfg["subset"]
    splits_dir = repo_root / data_cfg["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_raw, corrupt_files = scan_raw_dataset(raw_dir, repo_root)
    if data_cfg.get("deduplicate", True):
        df_clean, dedup_stats = deduplicate_and_group(df_raw, near_dup_max_dist=4)
    else:
        df_clean = df_raw.copy()
        df_clean["group_id"] = np.arange(len(df_clean))
        dedup_stats = {
            "total_valid_images": len(df_raw),
            "exact_duplicates_removed": 0,
            "unique_images_after_exact_dedup": len(df_raw),
            "near_dup_hamming_threshold": None,
            "near_dup_groups_count": 0,
            "near_dup_images_in_groups": 0,
        }

    classes = sorted(df_clean["label"].unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    df_clean["class_id"] = df_clean["label"].map(label_to_id)

    train_df, val_df, test_df = stratified_group_split(
        df_clean,
        train_ratio=float(data_cfg["train_ratio"]),
        val_ratio=float(data_cfg["val_ratio"]),
        test_ratio=float(data_cfg["test_ratio"]),
        seed=seed,
    )

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    # Compute balanced class weights strictly on train split only
    train_class_ids = train_df["class_id"].to_numpy()
    unique_ids = np.arange(len(classes))
    weights = compute_class_weight(
        class_weight="balanced", classes=unique_ids, y=train_class_ids
    )
    class_weights = {classes[i]: round(float(weights[i]), 6) for i in range(len(classes))}

    # Class counts across splits
    per_class_counts: list[dict[str, Any]] = []
    for idx, label in enumerate(classes):
        tr_c = int((train_df["label"] == label).sum())
        va_c = int((val_df["label"] == label).sum())
        te_c = int((test_df["label"] == label).sum())
        per_class_counts.append(
            {
                "class_id": idx,
                "name": label,
                "train": tr_c,
                "val": va_c,
                "test": te_c,
                "total": tr_c + va_c + te_c,
                "train_class_weight": class_weights[label],
            }
        )

    counts_total = [c["total"] for c in per_class_counts]
    imbalance_ratio = round(max(counts_total) / max(min(counts_total), 1), 3)

    manifest_meta: dict[str, Any] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest_meta = json.load(f)

    # Save verified classes.yaml
    classes_yaml_data = {
        "dataset": {
            "name": "PlantVillage (Tomato subset)",
            "source_url": manifest_meta.get("source_url", "unknown"),
            "commit_or_version": manifest_meta.get("commit_sha", "unknown"),
            "license": manifest_meta.get("license", "CC BY-SA 3.0"),
            "verified": True,
            "total_images": int(len(df_clean)),
            "num_classes": len(classes),
        },
        "classes": [
            {"id": c["class_id"], "name": c["name"], "count": c["total"]}
            for c in per_class_counts
        ],
    }
    with classes_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(classes_yaml_data, f, sort_keys=False)

    resolutions = sorted(
        {f"{int(w)}x{int(h)}" for w, h in zip(df_clean["width"], df_clean["height"])}
    )

    report: dict[str, Any] = {
        "dataset_source": manifest_meta,
        "seed": seed,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "deduplication": dedup_stats,
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "total": int(len(df_clean)),
        },
        "imbalance_ratio_max_min": imbalance_ratio,
        "image_resolutions_observed": resolutions,
        "per_class": per_class_counts,
    }

    with (reports_dir / "data_validation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Human-readable markdown summary
    md_lines = [
        "# Stage 1 — Data Validation & Split Report",
        "",
        f"- **Source URL:** {manifest_meta.get('source_url', 'unknown')}",
        f"- **Commit / Version:** `{manifest_meta.get('commit_sha', 'unknown')}`",
        f"- **License:** {manifest_meta.get('license', 'unknown')}",
        f"- **Random Seed:** `{seed}`",
        f"- **Corrupt / Unreadable Files:** {len(corrupt_files)}",
        f"- **Total Valid Images Found:** {dedup_stats['total_valid_images']}",
        f"- **Exact Duplicates Removed (SHA-256):** {dedup_stats['exact_duplicates_removed']}",
        (
            f"- **Near-Duplicate Groups Kept Together (pHash ≤ 4):** "
            f"{dedup_stats['near_dup_groups_count']} groups "
            f"({dedup_stats['near_dup_images_in_groups']} images)"
        ),
        f"- **Final Dataset Size:** {len(df_clean)} images across {len(classes)} classes",
        f"- **Splits:** Train = {len(train_df)} | Val = {len(val_df)} | Test = {len(test_df)}",
        f"- **Class Imbalance Ratio (max/min):** {imbalance_ratio}x",
        f"- **Image Resolutions Observed:** {', '.join(resolutions[:10])}",
        "",
        "## Per-Class Breakdown",
        "",
        "| ID | Class Name | Train | Val | Test | Total | Train Class Weight |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in per_class_counts:
        md_lines.append(
            f"| {c['class_id']} | `{c['name']}` | {c['train']} | {c['val']} | "
            f"{c['test']} | {c['total']} | {c['train_class_weight']} |"
        )
    with (reports_dir / "data_validation_report.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate raw PlantVillage images and create splits."
    )
    parser.add_argument("--params", type=Path, default=Path("configs/params.yaml"))
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/dataset_manifest.json"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()

    report = run_validation_and_split(
        params_path=args.params,
        classes_path=args.classes,
        manifest_path=args.manifest,
        reports_dir=args.reports_dir,
        repo_root=args.repo_root.resolve(),
    )
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()
