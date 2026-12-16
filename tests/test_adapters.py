"""Tests for dataset adapters -- contract + cache + canonical schema."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from pcadiv.data.adapters import (
    BaseDatasetAdapter,
    TinyStoriesAdapter,
    ROCStoriesAdapter,
    WritingPromptsAdapter,
    XStoryClozeAdapter,
    get_dataset_adapter,
    list_dataset_adapters,
    register_dataset_adapter,
)


# ---- registry contract ---------------------------------------------

def test_all_adapters_registered():
    names = set(list_dataset_adapters())
    assert {"writingprompts", "rocstories", "xstorycloze",
            "tinystories"} <= names


@pytest.mark.parametrize("name", [
    "writingprompts", "rocstories", "xstorycloze", "tinystories",
])
def test_get_returns_instance(name):
    a = get_dataset_adapter(name)
    assert isinstance(a, BaseDatasetAdapter)


def test_unknown_name_raises_with_available():
    with pytest.raises(KeyError, match="available"):
        get_dataset_adapter("nope")


def test_duplicate_name_raises():
    class Dup(BaseDatasetAdapter):
        name = "writingprompts"
        def _download(self, load_dataset, split, **kw): ...
        def _to_canonical(self, df): ...

    with pytest.raises(ValueError, match="already registered"):
        register_dataset_adapter(Dup)


# ---- canonical schema via _to_canonical ----------------------------

def test_writingprompts_canonical():
    raw = pd.DataFrame({
        "prompt": ["p0", "p1"],
        "story": ["s0", "s1"],
        "extra": [1, 2],
    })
    out = WritingPromptsAdapter()._finalise(
        WritingPromptsAdapter()._to_canonical(raw)
    )
    assert list(out.columns)[:3] == ["story_id", "prompt", "story"]
    assert out["story_id"].dtype == "int64"
    assert out["story_id"].tolist() == [0, 1]
    assert "extra" not in out.columns


def test_rocstories_single_text_column():
    raw = pd.DataFrame({"text": ["once upon a time", "another story"]})
    out = ROCStoriesAdapter()._finalise(
        ROCStoriesAdapter()._to_canonical(raw)
    )
    assert out["story"].tolist() == ["once upon a time", "another story"]
    assert "prompt" not in out.columns


def test_rocstories_sentence_columns():
    raw = pd.DataFrame({
        "sentence1": ["a"], "sentence2": ["b"],
        "sentence3": ["c"], "sentence4": ["d"],
        "sentence5": ["e"],
    })
    out = ROCStoriesAdapter()._finalise(
        ROCStoriesAdapter()._to_canonical(raw)
    )
    assert out["story"].tolist() == ["a b c d e"]


def test_rocstories_unknown_layout_raises():
    raw = pd.DataFrame({"foo": ["x"]})
    with pytest.raises(KeyError, match="ROCStories"):
        ROCStoriesAdapter()._to_canonical(raw)


def test_xstorycloze_joins_sentences():
    raw = pd.DataFrame({
        "input_sentence_1": ["s1"],
        "input_sentence_2": ["s2"],
        "input_sentence_3": ["s3"],
        "input_sentence_4": ["s4"],
        "other": ["x"],
    })
    out = XStoryClozeAdapter()._finalise(
        XStoryClozeAdapter()._to_canonical(raw)
    )
    assert out["story"].tolist() == ["s1 s2 s3 s4"]


def test_llama_stories_text_column():
    raw = pd.DataFrame({"text": ["story one"]})
    out = TinyStoriesAdapter()._finalise(
        TinyStoriesAdapter()._to_canonical(raw)
    )
    assert out["story"].tolist() == ["story one"]


# ---- cache behaviour (no network) ----------------------------------

class _MockAdapter(BaseDatasetAdapter):
    name = "_mock_for_tests"

    def __init__(self):
        self.n_downloads = 0

    def _download(self, load_dataset, split, **kw):
        self.n_downloads += 1
        return pd.DataFrame({"story": [f"s{i}" for i in range(10)]})

    def _to_canonical(self, df):
        return df


def test_cache_roundtrip_no_second_download(tmp_path):
    a = _MockAdapter()
    cache = tmp_path / "m.parquet"

    df1 = a.load(cache, split="train")
    assert a.n_downloads == 1
    assert len(df1) == 10
    assert list(df1.columns)[:2] == ["story_id", "story"]

    # second call: cache hit, no download
    df2 = a.load(cache, split="train")
    assert a.n_downloads == 1
    pd.testing.assert_frame_equal(df1, df2)


def test_force_download_recomputes(tmp_path):
    a = _MockAdapter()
    cache = tmp_path / "m.parquet"
    a.load(cache)
    assert a.n_downloads == 1
    a.load(cache, force_download=True)
    assert a.n_downloads == 2


def test_limit_truncates_after_cache_read(tmp_path):
    a = _MockAdapter()
    cache = tmp_path / "m.parquet"
    full = a.load(cache)
    assert len(full) == 10

    limited = a.load(cache, limit=3)
    assert len(limited) == 3
    # parquet on disk still has all 10
    assert len(pd.read_parquet(cache)) == 10


def test_limit_truncates_on_first_download(tmp_path):
    a = _MockAdapter()
    cache = tmp_path / "m.parquet"
    df = a.load(cache, limit=4)
    assert len(df) == 4
    # cache file has all 10, limit applied only at return
    assert len(pd.read_parquet(cache)) == 10


def test_story_id_is_zero_based_int64(tmp_path):
    a = _MockAdapter()
    df = a.load(tmp_path / "m.parquet")
    assert df["story_id"].dtype == "int64"
    assert df["story_id"].tolist() == list(range(10))


def test_missing_datasets_raises_import_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)
    a = WritingPromptsAdapter()
    with pytest.raises(ImportError, match="datasets"):
        a.load(
            tmp_path / "missing.parquet",
            force_download=True,
        )


def test_canonical_missing_story_raises(tmp_path):
    class BadAdapter(BaseDatasetAdapter):
        name = "_bad_for_tests"
        def _download(self, load_dataset, split, **kw):
            return pd.DataFrame({"not_story": ["x"]})
        def _to_canonical(self, df):
            return df

    with pytest.raises(KeyError, match="story"):
        BadAdapter().load(tmp_path / "bad.parquet")