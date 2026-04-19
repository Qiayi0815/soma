#!/usr/bin/env python3
"""Plot one protein-length histogram for pretrain_r-defined tiers 1-4."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/Library/Camille/soma/.mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/Library/Camille/soma")
SUMMARY_TSV = ROOT / "batch_results" / "af3_summary.tsv"
DIRECTION_TSV = ROOT / "olink3k_soma5k.tsv"
OUTPUT_DIR = ROOT / "plots" / "pretrain_tier_length_histograms"
OUTPUT_PNG = OUTPUT_DIR / "pretrain_tier_length_histogram_single.png"

TIER_ORDER = [1, 2, 3, 4]
TIER_LABELS = {
    1: "Tier 1 (pretrain_r ≥ 0.7)",
    2: "Tier 2 (0.4 ≤ pretrain_r < 0.7)",
    3: "Tier 3 (0.1 ≤ pretrain_r < 0.4)",
    4: "Tier 4 (pretrain_r < 0.1)",
}
TIER_COLORS = {
    1: "#1b9e77",
    2: "#377eb8",
    3: "#ff7f00",
    4: "#d62728",
}


def assign_tier(pretrain_r: pd.Series) -> pd.Series:
    return pd.cut(
        pretrain_r,
        bins=[float("-inf"), 0.1, 0.4, 0.7, float("inf")],
        labels=[4, 3, 2, 1],
        right=False,
        include_lowest=True,
    ).astype("Int64")


def load_data() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY_TSV, sep="\t", usecols=["protein", "manifest_sequence_length"])
    summary["protein"] = summary["protein"].astype(str).str.strip()
    summary["manifest_sequence_length"] = pd.to_numeric(summary["manifest_sequence_length"], errors="coerce")

    direction = pd.read_csv(DIRECTION_TSV, sep="\t", usecols=["protein", "pretrain_r"])
    direction["protein"] = direction["protein"].astype(str).str.strip('"')
    direction["pretrain_r"] = pd.to_numeric(direction["pretrain_r"], errors="coerce")
    direction["tier"] = assign_tier(direction["pretrain_r"])

    merged = summary.merge(direction, on="protein", how="inner")
    merged["tier"] = pd.to_numeric(merged["tier"], errors="coerce").astype("Int64")
    return merged.dropna(subset=["manifest_sequence_length", "tier"]).copy()


def rounded_bin_edges(max_length: float, step: int = 100) -> np.ndarray:
    upper = int(np.ceil(max_length / step) * step)
    upper = max(upper, step)
    return np.arange(0, upper + step, step)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    bins = rounded_bin_edges(df["manifest_sequence_length"].max())

    fig, ax = plt.subplots(figsize=(10, 6))
    for tier in TIER_ORDER:
        sub = df.loc[df["tier"] == tier, "manifest_sequence_length"]
        if sub.empty:
            continue
        ax.hist(
            sub,
            bins=bins,
            histtype="step",
            linewidth=2.2,
            color=TIER_COLORS[tier],
            label=f"{TIER_LABELS[tier]} (n={len(sub)})",
        )

    ax.set_title("Protein length distribution for pretrain_r-defined tiers")
    ax.set_xlabel("Protein length (aa)")
    ax.set_ylabel("Protein count")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote single histogram to {OUTPUT_PNG}")


if __name__ == "__main__":
    main()
