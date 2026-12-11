"""Fetch the raw CSV from Kaggle.

Dataset: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
"""

from __future__ import annotations

import shutil
from pathlib import Path

KAGGLE_HANDLE = "maharshipandya/-spotify-tracks-dataset"


def download_dataset(target: Path, force: bool = False) -> Path:
    """Download the dataset (via kagglehub's cache) and copy the CSV to `target`."""
    if target.exists() and not force:
        return target

    import kagglehub  # imported lazily: only needed for this step

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_HANDLE, force_download=force))
    csvs = sorted(cache_dir.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in downloaded dataset at {cache_dir}")

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(csvs[0], target)
    return target
