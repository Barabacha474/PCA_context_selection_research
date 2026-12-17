"""Generate documentation/presentation plots for cross-dataset sweeps.

Reads the v2/v3 sweep artifacts (after the pass_anchor patch) and the
spectral summaries. Writes plots to results/figures/cross_dataset/.

Usage::

    python scripts/make_cross_dataset_plots.py
    python scripts/make_cross_dataset_plots.py --out-dir results/figures/my_dir
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pcadiv.analysis.plots import (
    plot_cross_dataset_delta,
    plot_delta_vs_reference,
    plot_diversity_vs_budget,
    plot_spectral_comparison,
    plot_threshold_vs_sqrtn,
)


# (label, sweep_name). Order matters: controls legend / palette order.
SWEEPS = [
    ("ROCStories v2", "rocstories_main_v2"),
    ("ROCStories v3", "rocstories_main_v3"),
    ("XStoryCloze",   "xstorycloze_main_v2"),
    ("TinyStories",   "tinystories_main_v2"),
]


def _read_sweep(metrics_dir: Path, name: str):
    """Return (agg, compare, meta) for a sweep name."""
    agg = pd.read_parquet(metrics_dir / f"{name}_agg.parquet")
    cmp = pd.read_parquet(metrics_dir / f"{name}_vs_fps.parquet")
    meta = json.loads((metrics_dir / f"{name}.meta.json").read_text())
    return agg, cmp, meta


def _read_spectral(spectral_root: Path, sub: str | None) -> dict:
    path = (
        spectral_root / sub / "summary.json"
        if sub
        else spectral_root / "summary.json"
    )
    return json.loads(path.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", default="results/metrics")
    p.add_argument("--spectral-dir", default="results/spectral")
    p.add_argument("--out-dir", default="results/figures/cross_dataset")
    args = p.parse_args()

    metrics_dir = Path(args.metrics_dir)
    spectral_dir = Path(args.spectral_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. per-dataset plots -------------------------------------
    datasets_data: list[tuple[str, pd.DataFrame, pd.DataFrame, dict]] = []
    for label, sweep in SWEEPS:
        try:
            agg, cmp, meta = _read_sweep(metrics_dir, sweep)
        except FileNotFoundError:
            print(f"[skip] {sweep}: artifact missing")
            continue
        datasets_data.append((label, agg, cmp, meta))

        safe = sweep.replace("_main", "")
        plot_diversity_vs_budget(
            agg, "vendi_score", out / f"vendi_{safe}.png",
            title=f"Vendi Score vs budget — {label}",
        )
        plot_delta_vs_reference(
            cmp, "vendi_score", out / f"delta_{safe}.png",
            title=f"Δ Vendi (method − fps) — {label}",
        )
        print(f"  wrote vendi_{safe}.png, delta_{safe}.png")

    # ---- 2. combined delta across datasets ------------------------
    if len(datasets_data) >= 2:
        plot_cross_dataset_delta(
            [(label, cmp) for label, _, cmp, _ in datasets_data],
            "vendi_score", out / "delta_combined.png",
        )
        print("  wrote delta_combined.png")

    # ---- 3. spectral comparison -----------------------------------
    spectral_specs = [
        ("WritingPrompts", None),         # results/spectral/summary.json
        ("XStoryCloze",    "xstorycloze"),
        ("ROCStories v3",  "rocstories"),
        ("TinyStories",    "tinystories"),
    ]
    spectral_pools: list[tuple[str, dict]] = []
    for label, sub in spectral_specs:
        try:
            summary = _read_spectral(spectral_dir, sub)
        except FileNotFoundError:
            print(f"[skip] spectral {label}: missing")
            continue
        spectral_pools.append((label, summary))
    if spectral_pools:
        plot_spectral_comparison(
            spectral_pools, out / "spectral_comparison.png"
        )
        print("  wrote spectral_comparison.png")

    # ---- 4. threshold scatter: Δ vs |S|/√N ------------------------
    rows: list[dict] = []
    for label, agg, cmp, meta in datasets_data:
        n_pool = int(meta["n_pool_passages"])
        sqrt_n = float(np.sqrt(n_pool))
        ipa = cmp[cmp["method"] == "iterative_pca"]
        for _, r in ipa.iterrows():
            sel_row = agg[
                (agg["method"] == "iterative_pca")
                & (agg["target_budget"] == r["target_budget"])
            ]
            n_sel = (
                float(sel_row["n_selected_mean"].iloc[0])
                if len(sel_row) else float("nan")
            )
            rows.append({
                "dataset": label,
                "sweep": meta["sweep_name"],
                "target_budget": int(r["target_budget"]),
                "n_pool": n_pool,
                "n_selected": n_sel,
                "sqrt_n": sqrt_n,
                "ratio": n_sel / sqrt_n if sqrt_n > 0 else float("nan"),
                "delta": float(r["vendi_score_delta"]),
                "ci_low": float(r["vendi_score_ci_low"]),
                "ci_high": float(r["vendi_score_ci_high"]),
                "sig": bool(
                    (r["vendi_score_ci_low"] > 0)
                    or (r["vendi_score_ci_high"] < 0)
                ),
            })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out / "threshold_scatter.csv", index=False)
        plot_threshold_vs_sqrtn(df, out / "threshold_scatter.png")
        print("  wrote threshold_scatter.png, threshold_scatter.csv")

    print(f"done: {out}")


if __name__ == "__main__":
    main()