#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot integrated comparisons across robust, direction-dependent, and discordant groups."
    )
    parser.add_argument(
        "--input",
        default="/Library/Camille/soma/plots/directional_tier_analysis/af3_directional_tier_combined.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/directional_tier_analysis/integrated_group_comparison",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, sep="\t")

    group_map = {
        "robust_both_directions": "Both robust",
        "direction_dependent": "Direction-dependent",
        "discordant_both_directions": "Both discordant",
    }
    df = df[df["consensus_risk_label"].isin(["consensus_low_risk", "direction_dependent", "consensus_high_risk"])].copy()
    df["comparison_group"] = df["consensus_risk_label"].map(
        {
            "consensus_low_risk": "Both robust",
            "direction_dependent": "Direction-dependent",
            "consensus_high_risk": "Both discordant",
        }
    )

    group_order = ["Both robust", "Direction-dependent", "Both discordant"]
    mechanism_order = ["globular_stable", "compact_assay_biased", "core_loose", "long_chain_unstable"]

    comp_rows = []
    for group in group_order:
        sub = df[df["comparison_group"] == group]
        for mech in mechanism_order:
            comp_rows.append(
                {
                    "comparison_group": group,
                    "mechanism": mech,
                    "n": int((sub["mechanism"] == mech).sum()),
                    "frac": float((sub["mechanism"] == mech).mean()),
                }
            )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(outdir / "group_mechanism_composition.tsv", sep="\t", index=False)

    metric_summary = (
        df.groupby("comparison_group")
        .agg(
            n=("protein", "size"),
            mean_disorder=("top_fraction_disordered", "mean"),
            mean_ptm=("top_ptm", "mean"),
            mean_pae_far_minus_diag=("pae_far_minus_diag", "mean"),
            mean_risk=("irreconcilability_risk_score", "mean"),
        )
        .reset_index()
    )
    metric_summary["comparison_group"] = pd.Categorical(
        metric_summary["comparison_group"], categories=group_order, ordered=True
    )
    metric_summary = metric_summary.sort_values("comparison_group")
    metric_summary.to_csv(outdir / "group_metric_summary.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    x = np.arange(len(group_order))
    width = 0.18
    palette = {
        "globular_stable": "#2a9d8f",
        "compact_assay_biased": "#f4a261",
        "core_loose": "#457b9d",
        "long_chain_unstable": "#d62828",
    }
    for idx, mech in enumerate(mechanism_order):
        vals = [
            comp_df[(comp_df["comparison_group"] == group) & (comp_df["mechanism"] == mech)]["frac"].iloc[0]
            for group in group_order
        ]
        axes[0].bar(x + (idx - 1.5) * width, vals, width=width, label=mech, color=palette[mech])
    axes[0].set_xticks(x, group_order)
    axes[0].set_ylabel("Fraction within group")
    axes[0].set_title("Mechanism Composition Across Groups")
    axes[0].legend(frameon=False, fontsize=8)

    metrics = ["mean_disorder", "mean_ptm", "mean_pae_far_minus_diag"]
    metric_labels = ["Disorder", "pTM", "Far-diag PAE"]
    metric_colors = ["#264653", "#2a9d8f", "#e76f51"]
    for metric, label, color in zip(metrics, metric_labels, metric_colors):
        axes[1].plot(
            group_order,
            metric_summary.set_index("comparison_group").loc[group_order, metric],
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )
    axes[1].set_title("AF3 Metric Shift Across Groups")
    axes[1].set_ylabel("Mean value")
    axes[1].legend(frameon=False, fontsize=8)

    risk_data = [df[df["comparison_group"] == group]["irreconcilability_risk_score"].values for group in group_order]
    box = axes[2].boxplot(risk_data, tick_labels=group_order, patch_artist=True)
    for patch, color in zip(box["boxes"], ["#8ecae6", "#ffb703", "#d62828"]):
        patch.set_facecolor(color)
    axes[2].set_ylabel("Irreconcilability risk score")
    axes[2].set_title("Risk Distribution Across Groups")

    fig.tight_layout()
    fig.savefig(outdir / "directional_group_integrated_comparison.png", dpi=220)
    plt.close(fig)

    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
