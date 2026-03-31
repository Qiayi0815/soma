#!/usr/bin/env python3
"""Plot tier-wise AlphaFold 3 hard/soft structure summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TIER_COLORS = {
    "1": "#1b5e20",
    "2": "#1565c0",
    "3": "#ef6c00",
    "4": "#b71c1c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        default="/Library/Camille/soma/batch_results/af3_summary.tsv",
        help="Input AF3 summary TSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/batch_results/plots",
        help="Directory for generated plots.",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["tier"] = (
        pd.to_numeric(df["tier"], errors="coerce")
        .astype("Int64")
        .astype("string")
    )
    df = df[df["tier"].isin(["1", "2", "3", "4"])].copy()

    numeric_cols = [
        "manifest_sequence_length",
        "top_plddt_mean",
        "top_plddt_frac_ge_90",
        "top_plddt_frac_lt_50",
        "top_pae_mean",
        "top_fraction_disordered",
        "sample_plddt_mean_std",
        "softness_proxy",
        "rigidity_proxy",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def boxplot_panel(df: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("top_plddt_mean", "Top pLDDT Mean"),
        ("top_fraction_disordered", "Fraction Disordered"),
        ("top_pae_mean", "Top PAE Mean"),
        ("softness_proxy", "Softness Proxy"),
        ("rigidity_proxy", "Rigidity Proxy"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()

    for ax, (metric, title) in zip(axes, metrics):
        data = [df.loc[df["tier"] == tier, metric].dropna().to_list() for tier in ["1", "2", "3", "4"]]
        bp = ax.boxplot(
            data,
            patch_artist=True,
            tick_labels=["Tier1", "Tier2", "Tier3", "Tier4"],
            showfliers=False,
        )
        for patch, tier in zip(bp["boxes"], ["1", "2", "3", "4"]):
            patch.set(facecolor=TIER_COLORS[tier], alpha=0.7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    axes[-1].axis("off")
    fig.suptitle("AF3 Structural Hardness/Softness by Tier", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_panel(df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    panels = [
        ("top_fraction_disordered", "top_plddt_mean", "Disorder", "Top pLDDT Mean"),
        ("top_pae_mean", "top_plddt_mean", "Top PAE Mean", "Top pLDDT Mean"),
        ("softness_proxy", "rigidity_proxy", "Softness Proxy", "Rigidity Proxy"),
    ]

    for ax, (xcol, ycol, xlabel, ylabel) in zip(axes, panels):
        for tier in ["1", "2", "3", "4"]:
            sub = df[df["tier"] == tier]
            ax.scatter(
                sub[xcol],
                sub[ycol],
                s=18,
                alpha=0.55,
                c=TIER_COLORS[tier],
                label=f"Tier {tier}",
                edgecolors="none",
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("AF3 Tier-wise Structural Softness/Hardness Scatter Views", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def top_examples_plot(df: pd.DataFrame, output_path: Path) -> None:
    soft = (
        df.dropna(subset=["softness_proxy"])
        .sort_values("softness_proxy", ascending=False)
        .head(12)[["protein", "tier", "softness_proxy"]]
        .iloc[::-1]
    )
    rigid = (
        df.dropna(subset=["rigidity_proxy"])
        .sort_values("rigidity_proxy", ascending=False)
        .head(12)[["protein", "tier", "rigidity_proxy"]]
        .iloc[::-1]
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].barh(
        soft["protein"],
        soft["softness_proxy"],
        color=[TIER_COLORS[str(t)] for t in soft["tier"]],
        alpha=0.8,
    )
    axes[0].set_title("Softest Proteins")
    axes[0].set_xlabel("Softness Proxy")

    axes[1].barh(
        rigid["protein"],
        rigid["rigidity_proxy"],
        color=[TIER_COLORS[str(t)] for t in rigid["tier"]],
        alpha=0.8,
    )
    axes[1].set_title("Rigidest Proteins")
    axes[1].set_xlabel("Rigidity Proxy")

    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def ensure_length_bin(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["length_bin"] = pd.cut(
        out["manifest_sequence_length"],
        bins=[-1, 300, 800, float("inf")],
        labels=["short", "medium", "long"],
        right=False,
    )
    return out


def boxplot_by_length(df: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("top_plddt_mean", "Top pLDDT Mean"),
        ("top_fraction_disordered", "Fraction Disordered"),
        ("top_pae_mean", "Top PAE Mean"),
    ]
    df = ensure_length_bin(df)
    fig, axes = plt.subplots(3, 3, figsize=(14, 11))

    for row_idx, (metric, title) in enumerate(metrics):
        for col_idx, length_bin in enumerate(["short", "medium", "long"]):
            ax = axes[row_idx, col_idx]
            sub = df[df["length_bin"] == length_bin]
            data = [sub.loc[sub["tier"] == tier, metric].dropna().to_list() for tier in ["1", "2", "3", "4"]]
            bp = ax.boxplot(
                data,
                patch_artist=True,
                tick_labels=["Tier1", "Tier2", "Tier3", "Tier4"],
                showfliers=False,
            )
            for patch, tier in zip(bp["boxes"], ["1", "2", "3", "4"]):
                patch.set(facecolor=TIER_COLORS[tier], alpha=0.7)
            if row_idx == 0:
                ax.set_title(length_bin.capitalize())
            if col_idx == 0:
                ax.set_ylabel(title)
            ax.grid(axis="y", alpha=0.25)

    fig.suptitle("AF3 Metrics by Tier Within Length Bins", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_by_length(df: pd.DataFrame, output_path: Path) -> None:
    df = ensure_length_bin(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    for ax, length_bin in zip(axes, ["short", "medium", "long"]):
        sub = df[df["length_bin"] == length_bin]
        for tier in ["1", "2", "3", "4"]:
            tier_sub = sub[sub["tier"] == tier]
            ax.scatter(
                tier_sub["top_fraction_disordered"],
                tier_sub["top_plddt_mean"],
                s=18,
                alpha=0.55,
                c=TIER_COLORS[tier],
                label=f"Tier {tier}",
                edgecolors="none",
            )
        ax.set_title(length_bin.capitalize())
        ax.set_xlabel("Disorder")
        ax.set_ylabel("Top pLDDT Mean")
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Disorder vs pLDDT Within Length Bins", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def non_idr_boxplot_panel(df: pd.DataFrame, output_path: Path) -> None:
    filtered = df[df["top_fraction_disordered"] < 0.8].copy()
    boxplot_panel(filtered, output_path)


def non_idr_scatter_panel(df: pd.DataFrame, output_path: Path) -> None:
    filtered = df[df["top_fraction_disordered"] < 0.8].copy()
    scatter_panel(filtered, output_path)


def main() -> None:
    args = parse_args()
    df = load_data(Path(args.summary_tsv))
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    boxplot_panel(df, outdir / "af3_tier_boxplots.png")
    scatter_panel(df, outdir / "af3_tier_scatter.png")
    top_examples_plot(df, outdir / "af3_softest_rigidest_examples.png")
    boxplot_by_length(df, outdir / "af3_tier_boxplots_by_length.png")
    scatter_by_length(df, outdir / "af3_tier_scatter_by_length.png")
    non_idr_boxplot_panel(df, outdir / "af3_tier_boxplots_non_idr.png")
    non_idr_scatter_panel(df, outdir / "af3_tier_scatter_non_idr.png")

    print(f"Wrote plots to {outdir}")


if __name__ == "__main__":
    main()
