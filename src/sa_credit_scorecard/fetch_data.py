"""Dataset download via the Kaggle CLI (CC0, safe to fetch at build time)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from sa_credit_scorecard.data import DEFAULT_DATA_FILE

DATASET = "laotse/credit-risk-dataset"
RAW_DIR = DEFAULT_DATA_FILE.parent
TARGET_NAME = DEFAULT_DATA_FILE.name


def fetch(dataset: str = DATASET, dest_dir: Path = RAW_DIR) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / TARGET_NAME
    if target.exists():
        print(f"already present: {target}")
        return target
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "the kaggle CLI is not on PATH. Install it with `uv tool install kaggle`, "
            "put ~/.kaggle/kaggle.json in place, then re-run."
        )
    archive = dest_dir / "credit-risk-dataset.zip"
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset, "-p", str(dest_dir)],
        check=True,
    )
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest_dir)
    archive.unlink(missing_ok=True)
    if not target.exists():
        raise SystemExit(f"expected {TARGET_NAME} after extraction")
    return target


def main() -> int:
    print(f"dataset ready: {fetch()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
