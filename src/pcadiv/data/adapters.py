"""Dataset adapters: turn arbitrary HF datasets into canonical form.

Each adapter knows how to fetch and reshape ONE source dataset into the
canonical schema the rest of the pipeline expects::

    story_id : int64   -- 0-based unique id
    story    : str     -- the text to be passageized
    prompt   : str     -- optional; if absent, ``passageize`` sets
                          ``prompt_id=None``

Adapters follow the same registry pattern as encoders/selectors:
``@register_dataset_adapter`` + ``get_dataset_adapter(name)`` +
``list_dataset_adapters()``.

Caching
-------
The base :meth:`load` method:
  * returns the cached parquet as-is if it exists and
    ``force_download=False``;
  * otherwise calls ``_download`` -> ``_to_canonical`` -> ``_finalise``,
    writes the parquet, and returns it.

This mirrors the pre-adapter ``load_writingprompts`` behaviour, so
existing caches continue to work unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

__all__ = [
    "BaseDatasetAdapter",
    "WritingPromptsAdapter",
    "ROCStoriesAdapter",
    "XStoryClozeAdapter",
    "LlamaShortStoriesAdapter",
    "register_dataset_adapter",
    "get_dataset_adapter",
    "list_dataset_adapters",
]


_REGISTRY: dict[str, type["BaseDatasetAdapter"]] = {}


def register_dataset_adapter(
    cls: type["BaseDatasetAdapter"],
) -> type["BaseDatasetAdapter"]:
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{cls.__name__}.name must be a non-empty string")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(
            f"dataset adapter name {name!r} is already registered"
        )
    _REGISTRY[name] = cls
    return cls


def get_dataset_adapter(name: str) -> "BaseDatasetAdapter":
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown dataset adapter {name!r}; "
            f"available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]()


def list_dataset_adapters() -> list[str]:
    return sorted(_REGISTRY)


class BaseDatasetAdapter:
    """Common load/cache logic. Subclasses implement _download + _to_canonical."""

    name: ClassVar[str]

    def load(
        self,
        cache_path: str | Path,
        split: str = "train",
        limit: int | None = None,
        force_download: bool = False,
        **params: Any,
    ) -> pd.DataFrame:
        """Load a dataset, using the parquet cache when possible.

        Parameters
        ----------
        cache_path
            Parquet file to read from / write to.
        split
            HF split (``"train"``, ``"validation"``, ...).
        limit
            If given, truncate to the first ``limit`` rows AFTER loading.
            Applied after cache read too, so the parquet on disk is
            always the full split.
        force_download
            Re-download even if the cache exists.
        **params
            Adapter-specific kwargs forwarded verbatim to ``_download``.
            Unknown keys raise ``TypeError`` (loud failure on config
            typos).
        """
        path = Path(cache_path)
        if path.exists() and not force_download:
            df = pd.read_parquet(path)
            if limit is not None:
                df = df.head(int(limit)).copy()
            return df

        try:
            from datasets import load_dataset
        except ImportError as e:
            raise ImportError(
                f"{self.__class__.__name__} requires the 'datasets' "
                'package. Install with: pip install -e ".[data]"'
            ) from e

        raw = self._download(load_dataset, split=split, **params)
        out = self._to_canonical(raw)
        out = self._finalise(out)

        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)

        if limit is not None:
            out = out.head(int(limit)).copy()
        return out

    def _download(self, load_dataset, split: str, **params: Any) -> pd.DataFrame:
        raise NotImplementedError

    def _to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def _finalise(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure canonical columns exist and are ordered."""
        out = df.copy()
        if "story" not in out.columns:
            raise KeyError(
                f"adapter {self.name!r}: canonical output must include "
                f"a 'story' column; got {list(out.columns)}"
            )
        if "story_id" not in out.columns:
            out.insert(0, "story_id", range(len(out)))
        out["story_id"] = out["story_id"].astype("int64")
        head = ["story_id"]
        if "prompt" in out.columns:
            head.append("prompt")
        head.append("story")
        rest = [c for c in out.columns if c not in head]
        return out[head + rest]


# ---------------------------------------------------------------------------
# Concrete adapters
# ---------------------------------------------------------------------------

@register_dataset_adapter
class WritingPromptsAdapter(BaseDatasetAdapter):
    """euclaise/writingprompts -- (prompt, story) pairs."""

    name = "writingprompts"

    def _download(
        self, load_dataset, split: str, *,
        hf_dataset: str = "euclaise/writingprompts",
    ) -> pd.DataFrame:
        return load_dataset(hf_dataset, split=split).to_pandas()

    def _to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = {"prompt", "story"} - set(df.columns)
        if missing:
            raise KeyError(
                f"WritingPrompts: missing columns {sorted(missing)}; "
                f"got {list(df.columns)}"
            )
        return df[["prompt", "story"]].copy()


@register_dataset_adapter
class ROCStoriesAdapter(BaseDatasetAdapter):
    """ROCStories -- short 5-sentence everyday stories.

    Handles both common layouts: a single ``text`` (or ``story``)
    column, or per-sentence columns like ``sentence1..sentence5``.
    """

    name = "rocstories"

    def _download(
        self, load_dataset, split: str, *,
        hf_dataset: str = "hamishivi/ROCStories",
    ) -> pd.DataFrame:
        return load_dataset(hf_dataset, split=split).to_pandas()

    def _to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("text", "story", "Story"):
            if col in df.columns:
                return pd.DataFrame({"story": df[col].astype(str)})
        sent_cols = [
            c for c in df.columns if c.lower().startswith("sentence")
        ]
        if sent_cols:
            joined = (
                df[sent_cols]
                .fillna("").astype(str)
                .agg(" ".join, axis=1)
                .str.strip()
            )
            return pd.DataFrame({"story": joined})
        raise KeyError(
            f"ROCStories: unrecognized layout, columns = {list(df.columns)}"
        )


@register_dataset_adapter
class XStoryClozeAdapter(BaseDatasetAdapter):
    name = "xstorycloze"

    def _download(
        self, load_dataset, split: str, *,
        hf_dataset: str = "juletxara/xstory_cloze",
        config_name: str = "en",
    ) -> pd.DataFrame:
        return load_dataset(
            hf_dataset, config_name, split=split
        ).to_pandas()

    def _to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [f"input_sentence_{i}" for i in range(1, 5)]
        if not all(c in df.columns for c in cols):
            raise KeyError(
                f"XStoryCloze: expected {cols}; got {list(df.columns)}"
            )
        joined = (
            df[cols]
            .fillna("").astype(str)
            .agg(" ".join, axis=1)
            .str.strip()
        )
        # drop raw story_id (UUID string) -- _finalise assigns int ids
        return pd.DataFrame({"story": joined})


@register_dataset_adapter
class TinyStoriesAdapter(BaseDatasetAdapter):
    """roneneldan/TinyStories -- synthetic short stories, column 'text'."""

    name = "tinystories"

    def _download(
        self, load_dataset, split: str, *,
        hf_dataset: str = "roneneldan/TinyStories",
    ) -> pd.DataFrame:
        return load_dataset(hf_dataset, split=split).to_pandas()

    def _to_canonical(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("text", "story"):
            if col in df.columns:
                return pd.DataFrame({"story": df[col].astype(str)})
        raise KeyError(
            f"TinyStories: unrecognized layout, columns = {list(df.columns)}"
        )