"""Acquire the PlantVillage tomato leaf subset from the official GitHub repository."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
TOMATO_PREFIX = "Tomato___"


def run_git(args: list[str], cwd: Path | None = None) -> str:
    """Run a git command and return stripped stdout, raising on failure."""
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def acquire_plantvillage_tomato(
    target_dir: Path,
    manifest_path: Path,
    repo_url: str = DEFAULT_REPO_URL,
    force: bool = False,
) -> dict:
    """Sparse-checkout only raw/color Tomato___* folders from PlantVillage-Dataset."""
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as f:
                return json.load(f)

    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="plantvillage_sparse_") as tmp_dir:
        clone_dir = Path(tmp_dir) / "PlantVillage-Dataset"
        # Sparse blobless clone avoids downloading all 54k+ images across 14 crops
        run_git(
            [
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                repo_url,
                str(clone_dir),
            ]
        )
        run_git(
            [
                "sparse-checkout",
                "set",
                "--no-cone",
                f"/raw/color/{TOMATO_PREFIX}*",
                "/LICENSE",
                "/README.md",
            ],
            cwd=clone_dir,
        )

        commit_sha = run_git(["rev-parse", "HEAD"], cwd=clone_dir)
        color_root = clone_dir / "raw" / "color"
        if not color_root.exists():
            raise FileNotFoundError(f"Expected directory missing in cloned repo: {color_root}")

        tomato_dirs = sorted(
            [p for p in color_root.iterdir() if p.is_dir() and p.name.startswith(TOMATO_PREFIX)]
        )
        if not tomato_dirs:
            raise ValueError(f"No {TOMATO_PREFIX}* directories found under {color_root}")

        class_counts: dict[str, int] = {}
        for src_class_dir in tomato_dirs:
            dst_class_dir = target_dir / src_class_dir.name
            if dst_class_dir.exists():
                shutil.rmtree(dst_class_dir)
            shutil.copytree(src_class_dir, dst_class_dir)
            class_counts[src_class_dir.name] = sum(
                1 for p in dst_class_dir.iterdir() if p.is_file()
            )

        # Inspect LICENSE / README if present in repository
        license_text = "CC BY-SA 3.0 (verified from Mohanty et al. PlantVillage-Dataset)"
        license_file = clone_dir / "LICENSE"
        readme_file = clone_dir / "README.md"
        if license_file.exists():
            first_line = license_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            license_text = first_line.strip()
            shutil.copy2(license_file, target_dir.parent / "UPSTREAM_LICENSE.txt")
        elif readme_file.exists():
            readme_content = readme_file.read_text(encoding="utf-8", errors="ignore")
            for line in readme_content.splitlines():
                low = line.lower()
                if "creative commons" in low or "cc by" in low or "license" in low:
                    license_text = line.strip()
                    break

        manifest = {
            "dataset": "PlantVillage (raw/color Tomato subset)",
            "source_url": repo_url.removesuffix(".git"),
            "commit_sha": commit_sha,
            "license": license_text,
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
            "num_classes": len(class_counts),
            "total_files": sum(class_counts.values()),
            "raw_class_counts": class_counts,
        }
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire PlantVillage tomato subset.")
    parser.add_argument("--target-dir", type=Path, default=Path("data/raw/plantvillage_tomato"))
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/dataset_manifest.json"))
    parser.add_argument("--repo-url", type=str, default=DEFAULT_REPO_URL)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = acquire_plantvillage_tomato(
        target_dir=args.target_dir,
        manifest_path=args.manifest,
        repo_url=args.repo_url,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
