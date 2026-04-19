#!/usr/bin/env python3
"""Generate AF3 feature plots using pretrain_r threshold-based tiers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/Library/Camille/soma/.mplconfig")

import pandas as pd

from plot_directional_af3_feature_plots import (
    LENGTH_BINS,
    IMPORTANT_FEATURES,
    build_direction_outputs,
    load_summary,
)


ROOT = Path("/Library/Camille/soma")
SUMMARY_TSV = ROOT / "batch_results" / "af3_summary.tsv"
OUTPUT_ROOT = ROOT / "results" / "pretrain_r_threshold_af3_feature_plots_0407"
MARKDOWN_OUT = OUTPUT_ROOT / "pretrain_r_threshold_af3_feature_presentation_0407.md"
PPTX_OUT = ROOT / "results" / "pretrain_r_threshold_af3_feature_presentation_0407.pptx"

DIRECTIONS = {
    "olink3k_to_soma5k": ROOT / "olink3k_soma5k.tsv",
    "soma5k_to_olink3k": ROOT / "soma5k_olink3k (1).tsv",
}

FEATURE_META = {
    "top_ranking_score": (
        "Top Ranking Score",
        "AF3's composite score for selecting the best model.",
        "Higher values mean the chosen model is more internally supported by AF3 confidence signals.",
    ),
    "top_ptm": (
        "Top pTM",
        "Confidence in the global fold and domain arrangement.",
        "Higher values mean more reliable whole-protein topology.",
    ),
    "top_fraction_disordered": (
        "Top Fraction Disordered",
        "Fraction of residues AF3 marks as disordered.",
        "Higher values indicate more flexibility or intrinsic disorder.",
    ),
    "top_plddt_mean": (
        "Top Mean pLDDT",
        "Average local confidence across residues.",
        "Higher values indicate stronger local structural confidence.",
    ),
    "top_plddt_frac_ge_90": (
        "Top pLDDT Fraction >= 90",
        "Fraction of residues in the very-high-confidence regime.",
        "Higher values indicate a larger rigid, well-defined core.",
    ),
    "top_plddt_frac_lt_50": (
        "Top pLDDT Fraction < 50",
        "Fraction of residues in the low-confidence regime.",
        "Higher values indicate more uncertain or flexible segments.",
    ),
    "top_pae_mean": (
        "Top Mean PAE",
        "Average predicted aligned error in the top model.",
        "Lower is better; higher values mean more long-range uncertainty.",
    ),
    "sample_plddt_mean_std": (
        "Sample Mean pLDDT SD",
        "Across-run variability of the sample-level mean pLDDT.",
        "Higher values mean less reproducible local-confidence outcomes.",
    ),
    "sample_pae_mean_std": (
        "Sample Mean PAE SD",
        "Across-run variability of the sample-level mean PAE.",
        "Higher values mean less reproducible global geometry.",
    ),
    "softness_proxy": (
        "Softness Proxy",
        "Composite score for disorder, low-confidence residues, and run-to-run instability.",
        "Higher values indicate softer and more weakly resolved structures.",
    ),
    "rigidity_proxy": (
        "Rigidity Proxy",
        "Composite score for compactness, high confidence, and low disorder.",
        "Higher values indicate more ordered and rigid structures.",
    ),
}


def load_threshold_tier_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip('"')
    df["pretrain_r"] = pd.to_numeric(df["pretrain_r"], errors="coerce")
    df["tiers"] = pd.cut(
        df["pretrain_r"],
        bins=[float("-inf"), 0.1, 0.4, 0.7, float("inf")],
        labels=[4, 3, 2, 1],
        right=False,
        include_lowest=True,
    ).astype("Int64")
    return df


def build_threshold_outputs(summary_df: pd.DataFrame, direction_label: str, direction_path: Path) -> None:
    direction_df = load_threshold_tier_table(direction_path)
    direction_dir = OUTPUT_ROOT / direction_label
    direction_dir.mkdir(parents=True, exist_ok=True)
    direction_df.to_csv(direction_dir / f"{direction_label}_pretrain_threshold_assignments.tsv", sep="\t", index=False)
    build_direction_outputs(summary_df, direction_label, direction_dir / f"{direction_label}_pretrain_threshold_assignments.tsv", OUTPUT_ROOT)


def image_rel(path: Path) -> str:
    return path.relative_to(OUTPUT_ROOT).as_posix()


def intro_slide() -> str:
    return "\n".join(
        [
            "# AF3 Pretrain-r Threshold Tier Analysis",
            "",
            "- Source tiers come from the `pretrain_r` column in each direction table.",
            "- Thresholds: Tier 1 = `pretrain_r >= 0.7`, Tier 2 = `0.4 <= pretrain_r < 0.7`, Tier 3 = `0.1 <= pretrain_r < 0.4`, Tier 4 = `pretrain_r < 0.1`.",
            "- Direction 1: `olink3k_to_soma5k` from `olink3k_soma5k.tsv`.",
            "- Direction 2: `soma5k_to_olink3k` from `soma5k_olink3k (1).tsv`.",
            "- Plot format follows the April 6 directional AF3 PowerPoint: scatter and violin by tier, plus violin-by-length.",
            "",
        ]
    )


def reading_slide() -> str:
    return "\n".join(
        [
            "# How To Read The Plots",
            "",
            "- X-axis: threshold-defined tier in the selected direction.",
            "- Y-axis: AF3 feature value from `batch_results/af3_summary.tsv`.",
            "- Scatter plots show protein-level spread within each tier.",
            "- Violin plots show the distribution shape within each tier.",
            "- Features linked to disorder, PAE, and variability tend to rise for softer proteins.",
            "- Features linked to pLDDT, pTM, and rigidity tend to rise for more ordered proteins.",
            "",
        ]
    )


def proxy_slide() -> str:
    return "\n".join(
        [
            "# Proxy Definitions",
            "",
            "- `softness_proxy` = `top_fraction_disordered + top_plddt_frac_lt_50 + sample_plddt_mean_std / 10 + sample_pae_mean_std / 10`",
            "- `rigidity_proxy` = `top_plddt_frac_ge_90 + top_plddt_frac_ge_70 + top_ptm - top_fraction_disordered - top_plddt_frac_lt_50 - top_pae_mean / 31`",
            "",
        ]
    )


def length_slide() -> str:
    return "\n".join(
        [
            "# Length Groups",
            "",
            "- `short`: `<300 aa`",
            "- `medium`: `300-799 aa`",
            "- `long`: `>=800 aa`",
            f"- By-length plots use the same {', '.join(LENGTH_BINS)} bins as the April 6 deck.",
            "",
        ]
    )


def integrated_panel_slide(direction: str, panel_name: str, title: str, caption: str) -> str:
    panel = OUTPUT_ROOT / direction / "integrated_panels" / panel_name
    return "\n".join(
        [
            f"# {title}: {direction}",
            "",
            f"![]({image_rel(panel)})" + "{width=8.8in}",
            "",
            f"- {caption}",
            "",
        ]
    )


def feature_definition_slide(feature: str) -> str:
    title, what, read = FEATURE_META[feature]
    return "\n".join([f"# {title}", "", f"- What it is: {what}", f"- How to read it: {read}", ""])


def feature_plot_slide(feature: str, direction: str) -> str:
    title, _, _ = FEATURE_META[feature]
    scatter = OUTPUT_ROOT / direction / "scatter_plots" / f"{feature}_scatter.png"
    violin = OUTPUT_ROOT / direction / "violin_plots" / f"{feature}_violin.png"
    return "\n".join(
        [
            f"# {title}: {direction}",
            "",
            f"![]({image_rel(scatter)})" + "{width=4.5in}",
            f"![]({image_rel(violin)})" + "{width=4.5in}",
            "",
        ]
    )


def feature_length_slide(feature: str, direction: str) -> str:
    title, _, _ = FEATURE_META[feature]
    violin = OUTPUT_ROOT / direction / "violin_plots_by_length" / f"{feature}_violin_by_length.png"
    return "\n".join(
        [
            f"# {title} By Length: {direction}",
            "",
            f"![]({image_rel(violin)})" + "{width=8.8in}",
            "",
        ]
    )


def build_markdown() -> str:
    sections = [intro_slide(), reading_slide(), proxy_slide(), length_slide()]
    for direction in DIRECTIONS:
        sections.extend(
            [
                integrated_panel_slide(
                    direction,
                    "all_features_scatter_panel.png",
                    "Integrated Scatter Panel",
                    "All reduced AF3 features combined into one overall scatter summary panel.",
                ),
                integrated_panel_slide(
                    direction,
                    "all_features_violin_panel.png",
                    "Integrated Violin Panel",
                    "All reduced AF3 features combined into one overall violin summary panel.",
                ),
                integrated_panel_slide(
                    direction,
                    "all_features_violin_by_length_panel.png",
                    "Integrated Violin By Length Panel",
                    "All reduced AF3 features shown as violin plots within short, medium, and long proteins.",
                ),
            ]
        )
    for feature in IMPORTANT_FEATURES:
        sections.append(feature_definition_slide(feature))
        for direction in DIRECTIONS:
            sections.append(feature_plot_slide(feature, direction))
            sections.append(feature_length_slide(feature, direction))
    return "\n".join(sections)


def build_pptx() -> None:
    subprocess.run(
        ["pandoc", MARKDOWN_OUT.name, "-t", "pptx", "-o", str(PPTX_OUT)],
        cwd=OUTPUT_ROOT,
        check=True,
    )


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_df = load_summary(SUMMARY_TSV)
    for direction_label, direction_path in DIRECTIONS.items():
        build_threshold_outputs(summary_df, direction_label, direction_path)
    MARKDOWN_OUT.write_text(build_markdown())
    build_pptx()
    print(f"Wrote plots to {OUTPUT_ROOT}")
    print(f"Wrote markdown to {MARKDOWN_OUT}")
    print(f"Wrote PowerPoint to {PPTX_OUT}")


if __name__ == "__main__":
    main()
