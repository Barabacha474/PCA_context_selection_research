"""Download the WritingPrompts dataset from Hugging Face.

Thin wrapper around :class:`~pcadiv.data.adapters.WritingPromptsAdapter`,
kept for backward compatibility with existing tests and pipelines.
New code should use :func:`pcadiv.data.adapters.get_dataset_adapter`
directly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pcadiv.data.adapters import get_dataset_adapter

__all__ = ["load_writingprompts", "DEFAULT_CACHE"]


DEFAULT_CACHE = Path("data/raw/writingprompts.parquet")


def load_writingprompts(
    cache_path: str | Path = DEFAULT_CACHE,
    split: str = "train",
    limit: int | None = None,
    force_download: bool = False,
    hf_dataset: str = "euclaise/writingprompts",
) -> pd.DataFrame:
    """Load WritingPrompts, downloading on first use.

    Parameters
    ----------
    cache_path
        Where to store/load the materialised parquet.
    split
        HF split name.
    limit
        If given, truncate to the first ``limit`` stories after load.
    force_download
        Re-download and overwrite the cache even if it exists.
    hf_dataset
        HF dataset id. Override for forks/mirrors.

    Returns
    -------
    pandas.DataFrame
        Columns: ``story_id`` (int64), ``prompt`` (str), ``story`` (str).
    """
    adapter = get_dataset_adapter("writingprompts")
    return adapter.load(
        cache_path=cache_path,
        split=split,
        limit=limit,
        force_download=force_download,
        hf_dataset=hf_dataset,
    )