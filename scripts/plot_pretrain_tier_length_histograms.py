#!/usr/bin/env python3
"""Plot protein length histograms for pretrain_r-defined tiers 1-4."""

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
OUTPUT_DIR = ROOT / "plots" / "pretrain_tier_length_histograms"
OUTPUT_PNG = OUTPUT_DIR / "pretrain_tier_length_histograms.png"
OUTPUT_TSV = OUTPUT_DIR / "pretrain_tier_length_summary.tsv"

DIRECTIONS = {
    "olink3k_to_soma5k": ROOT / "olink3k_soma5k.tsv",
    "soma5k_to_olink3k": ROOT / "soma5k_olink3k (1).tsv",
}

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


def load_direction_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip('"')
    df["pretrain_r"] = pd.to_numeric(df["pretrain_r"], errors="coerce")
    df["tier"] = assign_tier(df["pretrain_r"])
    return df[["protein", "pretrain_r", "tier"]]


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", usecols=["protein", "manifest_sequence_length"])
    df["protein"] = df["protein"].astype(str).str.strip()
    df["manifest_sequence_length"] = pd.to_numeric(df["manifest_sequence_length"], errors="coerce")
    return df.dropna(subset=["manifest_sequence_length"])


def build_merged(summary_df: pd.DataFrame, direction_df: pd.DataFrame) -> pd.DataFrame:
    merged = summary_df.merge(direction_df, on="protein", how="inner")
    merged["tier"] = pd.to_numeric(merged["tier"], errors="coerce").astype("Int64")
    return merged.dropna(subset=["manifest_sequence_length", "tier"]).copy()


def rounded_bin_edges(max_length: float, step: int = 100) -> np.ndarray:
    upper = int(np.ceil(max_length / step) * step)
    upper = max(upper, step)
    return np.arange(0, upper + step, step)


def summarize_lengths(direction_label: str, df: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for tier in TIER_ORDER:
        sub = df[df["tier"] == tier]["manifest_sequence_length"]
        if sub.empty:
            rows.append(
                {
                    "direction": direction_label,
                    "tier": tier,
                    "tier_label": TIER_LABELS[tier],
                    "n": 0,
                    "min_length": np.nan,
                    "median_length": np.nan,
                    "mean_length": np.nan,
                    "max_length": np.nan,
                }
            )
            continue
        rows.append(
            {
                "direction": direction_label,
                "tier": tier,
                "tier_label": TIER_LABELS[tier],
                "n": int(sub.shape[0]),
                "min_length": float(sub.min()),
                "median_length": float(sub.median()),
                "mean_length": float(sub.mean()),
                "max_length": float(sub.max()),
            }
        )
    return rows


def plot_histograms(merged_tables: dict[str, pd.DataFrame]) -> None:
    max_length = max(df["manifest_sequence_length"].max() for df in merged_tables.values())
    bins = rounded_bin_edges(max_length)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    for ax, (direction_label, df) in zip(axes, merged_tables.items()):
        for tier in TIER_ORDER:
            sub = df[df["tier"] == tier]["manifest_sequence_length"]
            if sub.empty:
                continue
            ax.hist(
                sub,
                bins=bins,
                histtype="step",
                linewidth=2.0,
                color=TIER_COLORS[tier],
                label=f"{TIER_LABELS[tier]} (n={len(sub)})",
            )

        ax.set_title(direction_label.replace("_", " "))
        ax.set_xlabel("Protein length (aa)")
        ax.set_ylabel("Protein count")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=9, frameon=False)

    fig.suptitle("Protein length distributions for pretrain_r-defined tiers", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = load_summary(SUMMARY_TSV)

    merged_tables: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []
    for direction_label, path in DIRECTIONS.items():
        direction_df = load_direction_table(path)
        merged = build_merged(summary_df, direction_df)
        merged_tables[direction_label] = merged
        summary_rows.extend(summarize_lengths(direction_label, merged))

    plot_histograms(merged_tables)
    pd.DataFrame(summary_rows).to_csv(OUTPUT_TSV, sep="\t", index=False)

    print(f"Wrote histogram plot to {OUTPUT_PNG}")
    print(f"Wrote summary table to {OUTPUT_TSV}")


if __name__ == "__main__":
    main()
