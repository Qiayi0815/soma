#!/usr/bin/env python3
"""Generate direction-specific AF3 feature scatter and violin plots by tier."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/Library/Camille/soma/.mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TIER_ORDER = [1, 2, 3, 4]
TIER_COLORS = {
    1: "#1b5e20",
    2: "#1565c0",
    3: "#ef6c00",
    4: "#b71c1c",
}
IMPORTANT_FEATURES = [
    "top_ranking_score",
    "top_ptm",
    "top_fraction_disordered",
    "top_plddt_mean",
    "top_plddt_frac_ge_90",
    "top_plddt_frac_lt_50",
    "top_pae_mean",
    "sample_plddt_mean_std",
    "sample_pae_mean_std",
    "softness_proxy",
    "rigidity_proxy",
]
LENGTH_BINS = ["short", "medium", "long"]
LENGTH_LABELS = {
    "short": "Short (<300 aa)",
    "medium": "Medium (300-799 aa)",
    "long": "Long (>=800 aa)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        default="/Library/Camille/soma/batch_results/af3_summary.tsv",
        help="AF3 summary TSV to plot.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/directional_af3_feature_plots",
        help="Root directory for direction-specific outputs.",
    )
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_direction_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip('"')
    df["tiers"] = pd.to_numeric(df["tiers"], errors="coerce")
    return df.rename(columns={"tiers": "direction_tier"})


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip()
    return df


def important_feature_columns(df: pd.DataFrame) -> list[str]:
    features: list[str] = []
    for col in IMPORTANT_FEATURES:
        if col not in df.columns:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().any():
            features.append(col)
    return features


def merge_direction(summary_df: pd.DataFrame, direction_df: pd.DataFrame) -> pd.DataFrame:
    merged = summary_df.merge(
        direction_df[["protein", "direction_tier"]],
        on="protein",
        how="inner",
    )
    merged["direction_tier"] = pd.to_numeric(merged["direction_tier"], errors="coerce").astype("Int64")
    merged = merged[merged["direction_tier"].isin(TIER_ORDER)].copy()
    merged["manifest_sequence_length"] = pd.to_numeric(merged["manifest_sequence_length"], errors="coerce")
    merged["length_bin"] = pd.cut(
        merged["manifest_sequence_length"],
        bins=[-1, 300, 800, float("inf")],
        labels=LENGTH_BINS,
        right=False,
    )
    return merged


def prepare_plot_df(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    plot_df = df.copy()
    plot_df[feature] = pd.to_numeric(plot_df[feature], errors="coerce")
    return plot_df.dropna(subset=["direction_tier", feature])


def draw_scatter(ax: plt.Axes, plot_df: pd.DataFrame, feature: str, title: str | None = None) -> None:
    rng = np.random.default_rng(7)

    for tier in TIER_ORDER:
        sub = plot_df.loc[plot_df["direction_tier"] == tier, feature]
        if sub.empty:
            continue
        jitter = rng.uniform(-0.15, 0.15, size=len(sub))
        ax.scatter(
            np.full(len(sub), tier, dtype=float) + jitter,
            sub.to_numpy(),
            s=18,
            alpha=0.6,
            color=TIER_COLORS[tier],
            edgecolors="none",
        )

    ax.set_xticks(TIER_ORDER, [f"Tier {tier}" for tier in TIER_ORDER])
    ax.set_xlabel("Tier")
    ax.set_ylabel(feature)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def scatter_plot(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    draw_scatter(ax, plot_df, feature, title=f"{feature} by tier")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_violin(ax: plt.Axes, plot_df: pd.DataFrame, feature: str, title: str | None = None) -> None:
    grouped = [plot_df.loc[plot_df["direction_tier"] == tier, feature].to_numpy() for tier in TIER_ORDER]
    if not any(len(values) for values in grouped):
        return

    violin = ax.violinplot(
        grouped,
        positions=TIER_ORDER,
        widths=0.8,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for body, tier in zip(violin["bodies"], TIER_ORDER):
        body.set_facecolor(TIER_COLORS[tier])
        body.set_edgecolor(TIER_COLORS[tier])
        body.set_alpha(0.55)
    violin["cmedians"].set_color("#111111")
    violin["cmedians"].set_linewidth(1.2)

    ax.set_xticks(TIER_ORDER, [f"Tier {tier}" for tier in TIER_ORDER])
    ax.set_xlabel("Tier")
    ax.set_ylabel(feature)
    if title:
        ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)


def violin_plot(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    draw_violin(ax, plot_df, feature, title=f"{feature} by tier")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_plot_by_length(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, length_bin in zip(axes, LENGTH_BINS):
        sub = plot_df[plot_df["length_bin"] == length_bin]
        draw_scatter(ax, sub, feature, title=LENGTH_LABELS[length_bin])
    fig.suptitle(f"{feature} by tier within length bins", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def violin_plot_by_length(df: pd.DataFrame, feature: str, output_path: Path) -> None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    for ax, length_bin in zip(axes, LENGTH_BINS):
        sub = plot_df[plot_df["length_bin"] == length_bin]
        draw_violin(ax, sub, feature, title=LENGTH_LABELS[length_bin])
    fig.suptitle(f"{feature} by tier within length bins", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def integrated_overall_panel(
    df: pd.DataFrame,
    features: list[str],
    output_path: Path,
    direction_label: str,
    plot_kind: str,
) -> None:
    fig, axes = plt.subplots(len(features), 1, figsize=(8, 4 * len(features)))
    if len(features) == 1:
        axes = np.array([axes])
    for row_idx, feature in enumerate(features):
        plot_df = prepare_plot_df(df, feature)
        ax = axes[row_idx]
        if plot_kind == "scatter":
            draw_scatter(ax, plot_df, feature, title=f"{feature}: scatter")
        else:
            draw_violin(ax, plot_df, feature, title=f"{feature}: violin")
    fig.suptitle(f"{direction_label}: integrated AF3 {plot_kind} panel", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def integrated_length_panel(
    df: pd.DataFrame,
    features: list[str],
    output_path: Path,
    direction_label: str,
    plot_kind: str,
) -> None:
    fig, axes = plt.subplots(len(features), len(LENGTH_BINS), figsize=(18, 4 * len(features)), sharey="row")
    if len(features) == 1:
        axes = np.array([axes])
    for row_idx, feature in enumerate(features):
        plot_df = prepare_plot_df(df, feature)
        for col_idx, length_bin in enumerate(LENGTH_BINS):
            ax = axes[row_idx, col_idx]
            sub = plot_df[plot_df["length_bin"] == length_bin]
            title = f"{feature}: {LENGTH_LABELS[length_bin]}"
            if plot_kind == "scatter":
                draw_scatter(ax, sub, feature, title=title)
            else:
                draw_violin(ax, sub, feature, title=title)
    fig.suptitle(f"{direction_label}: integrated {plot_kind} panel by length", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_direction_outputs(
    summary_df: pd.DataFrame,
    direction_label: str,
    direction_path: Path,
    output_root: Path,
) -> None:
    direction_df = load_direction_table(direction_path)
    merged = merge_direction(summary_df, direction_df)

    direction_dir = output_root / direction_label
    scatter_dir = direction_dir / "scatter_plots"
    violin_dir = direction_dir / "violin_plots"
    violin_length_dir = direction_dir / "violin_plots_by_length"
    panel_dir = direction_dir / "integrated_panels"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    violin_dir.mkdir(parents=True, exist_ok=True)
    violin_length_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    merged.to_csv(direction_dir / f"af3_summary_{direction_label}.tsv", sep="\t", index=False)

    features = important_feature_columns(merged)
    for feature in features:
        stem = sanitize_name(feature)
        scatter_plot(merged, feature, scatter_dir / f"{stem}_scatter.png")
        violin_plot(merged, feature, violin_dir / f"{stem}_violin.png")
        violin_plot_by_length(merged, feature, violin_length_dir / f"{stem}_violin_by_length.png")

    integrated_overall_panel(
        merged,
        features,
        panel_dir / "all_features_scatter_panel.png",
        direction_label,
        "scatter",
    )
    integrated_overall_panel(
        merged,
        features,
        panel_dir / "all_features_violin_panel.png",
        direction_label,
        "violin",
    )
    integrated_length_panel(
        merged,
        features,
        panel_dir / "all_features_violin_by_length_panel.png",
        direction_label,
        "violin",
    )

    summary_lines = [
        f"direction\t{direction_label}",
        f"input_tier_table\t{direction_path}",
        f"proteins_plotted\t{len(merged)}",
        f"numeric_features_plotted\t{len(features)}",
        f"length_bins\t{','.join(LENGTH_BINS)}",
    ]
    (direction_dir / "README.tsv").write_text("\n".join(summary_lines) + "\n")


def main() -> None:
    args = parse_args()
    summary_df = load_summary(Path(args.summary_tsv))
    output_root = Path(args.output_dir)

    directions = {
        "olink3k_to_soma5k": Path("/Library/Camille/soma/olink3k_soma5k.tsv"),
        "soma5k_to_olink3k": Path("/Library/Camille/soma/soma5k_olink3k (1).tsv"),
    }

    for label, path in directions.items():
        build_direction_outputs(summary_df, label, path, output_root)

    print(f"Wrote directional AF3 feature plots to {output_root}")


if __name__ == "__main__":
    main()
