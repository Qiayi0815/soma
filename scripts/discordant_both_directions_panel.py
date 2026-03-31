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
        description="Analyze consensus high-risk proteins discordant in both mapping directions."
    )
    parser.add_argument(
        "--combined-table",
        default="/Library/Camille/soma/plots/directional_tier_analysis/af3_directional_tier_combined.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/discordant_both_directions",
    )
    return parser.parse_args()


def pick_representatives(df: pd.DataFrame) -> pd.DataFrame:
    preferred = {
        "long_chain_unstable": ["GFAP", "MAPT", "NEFL", "HRC"],
        "core_loose": ["PILRA", "TNF", "VEGFB", "EFNB2"],
        "compact_assay_biased": ["IL10", "IL2", "PCNA", "AFP"],
    }
    rows = []
    for mechanism, names in preferred.items():
        sub = df[df["mechanism"] == mechanism].copy()
        if sub.empty:
            continue
        chosen = sub[sub["protein"].isin(names)].copy()
        if chosen.empty:
            chosen = sub.sort_values("irreconcilability_risk_score", ascending=False).head(4)
        else:
            chosen = chosen.sort_values("irreconcilability_risk_score", ascending=False)
        chosen["representative_rank"] = range(1, len(chosen) + 1)
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def make_plots(df: pd.DataFrame, reps: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    mech_counts = (
        df["mechanism"].value_counts()
        .reindex(["core_loose", "compact_assay_biased", "long_chain_unstable", "globular_stable"], fill_value=0)
    )
    colors = ["#457b9d", "#f4a261", "#d62828", "#2a9d8f"]
    axes[0].bar(mech_counts.index, mech_counts.values, color=colors)
    axes[0].set_title("Mechanism Composition")
    axes[0].set_ylabel("Protein count")
    axes[0].tick_params(axis="x", rotation=25)

    metrics = [
        ("top_fraction_disordered", "Fraction disordered"),
        ("top_ptm", "pTM"),
        ("pae_far_minus_diag", "Far-minus-diag PAE"),
    ]
    x = np.arange(len(metrics))
    mech_order = ["compact_assay_biased", "core_loose", "long_chain_unstable"]
    width = 0.22
    for i, mechanism in enumerate(mech_order):
        sub = df[df["mechanism"] == mechanism]
        vals = [sub[m].mean() for m, _ in metrics]
        axes[1].bar(x + (i - 1) * width, vals, width=width, label=mechanism)
    axes[1].set_xticks(x, [label for _, label in metrics])
    axes[1].set_title("Mechanism Metric Means")
    axes[1].legend(frameon=False, fontsize=8)

    mech_palette = {
        "compact_assay_biased": "#f4a261",
        "core_loose": "#457b9d",
        "long_chain_unstable": "#d62828",
        "globular_stable": "#2a9d8f",
    }
    for mechanism, sub in df.groupby("mechanism"):
        axes[2].scatter(
            sub["top_fraction_disordered"],
            sub["irreconcilability_risk_score"],
            s=18,
            alpha=0.6,
            label=mechanism,
            color=mech_palette.get(mechanism, "#666666"),
        )
    axes[2].set_xlabel("Fraction disordered")
    axes[2].set_ylabel("Irreconcilability risk score")
    axes[2].set_title("Consensus High-Risk Proteins")
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "discordant_both_directions_summary.png", dpi=200)
    plt.close(fig)

    if reps.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    panel_order = ["core_loose", "compact_assay_biased", "long_chain_unstable"]
    for ax, mechanism in zip(axes, panel_order):
        sub = reps[reps["mechanism"] == mechanism].copy()
        if sub.empty:
            ax.axis("off")
            continue
        sub = sub.sort_values("irreconcilability_risk_score", ascending=True)
        y = np.arange(len(sub))
        ax.barh(y, sub["irreconcilability_risk_score"], color=mech_palette.get(mechanism, "#666666"))
        ax.set_yticks(y, sub["protein"])
        ax.set_title(mechanism)
        ax.set_xlabel("Risk score")
        for yi, (_, row) in enumerate(sub.iterrows()):
            ax.text(
                row["irreconcilability_risk_score"] + 0.05,
                yi,
                f"d={row['top_fraction_disordered']:.2f}, pTM={row['top_ptm']:.2f}",
                va="center",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(output_dir / "discordant_both_directions_case_panel.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.combined_table, sep="\t")
    sub = df[df["direction_group"] == "discordant_both_directions"].copy()

    sub.to_csv(output_dir / "discordant_both_directions_table.tsv", sep="\t", index=False)

    mechanism_summary = (
        sub.groupby("mechanism")
        .agg(
            n=("protein", "size"),
            mean_risk=("irreconcilability_risk_score", "mean"),
            mean_fraction_disordered=("top_fraction_disordered", "mean"),
            mean_ptm=("top_ptm", "mean"),
            mean_pae_far_minus_diag=("pae_far_minus_diag", "mean"),
        )
        .reset_index()
        .sort_values("mean_risk", ascending=False)
    )
    mechanism_summary.to_csv(
        output_dir / "discordant_both_directions_mechanism_summary.tsv",
        sep="\t",
        index=False,
    )

    tier_pair_mechanism = (
        sub.groupby(["tier_pair", "mechanism"]).size().reset_index(name="n").sort_values(["tier_pair", "mechanism"])
    )
    tier_pair_mechanism.to_csv(
        output_dir / "discordant_both_directions_tier_pair_mechanism.tsv",
        sep="\t",
        index=False,
    )

    reps = pick_representatives(sub)
    reps.to_csv(output_dir / "discordant_both_directions_representatives.tsv", sep="\t", index=False)

    top_risk = sub.sort_values("irreconcilability_risk_score", ascending=False).head(100)
    top_risk.to_csv(output_dir / "discordant_both_directions_top_risk.tsv", sep="\t", index=False)

    make_plots(sub, reps, output_dir)

    print(f"Selected {len(sub)} consensus high-risk proteins")
    print(mechanism_summary.to_string(index=False))
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
