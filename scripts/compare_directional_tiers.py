#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare soma5k->olink3k and olink3k->soma5k tiers against AF3 mechanisms."
    )
    parser.add_argument(
        "--af3-mechanism-table",
        default="/Library/Camille/soma/plots/mechanism_classification/af3_mechanism_classification.tsv",
    )
    parser.add_argument(
        "--reverse-tier-table",
        default="/Library/Camille/soma/olink3k_soma5k.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/directional_tier_analysis",
    )
    return parser.parse_args()


def load_reverse_tiers(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows.append(
                {
                    "protein": row["protein"].strip('"'),
                    "reverse_tier": int(row["tiers"].strip('"')),
                    "reverse_model_r": float(row["model_r"]),
                    "reverse_posttrain_r": float(row["posttrain_r"]),
                    "reverse_testset_r": float(row["testset_r"]),
                }
            )
    return pd.DataFrame(rows)


def assign_direction_group(old_tier: int, new_tier: int) -> str:
    if old_tier <= 2 and new_tier <= 2:
        return "robust_both_directions"
    if old_tier >= 3 and new_tier >= 3:
        return "discordant_both_directions"
    if old_tier < new_tier:
        return "worse_in_olink3k_to_soma5k"
    return "worse_in_soma5k_to_olink3k"


def build_outputs(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    df["direction_group"] = [
        assign_direction_group(int(old), int(new))
        for old, new in zip(df["tier"], df["reverse_tier"])
    ]
    df["tier_pair"] = [f"{old}->{new}" for old, new in zip(df["tier"], df["reverse_tier"])]
    df["tier_delta"] = df["reverse_tier"] - df["tier"]
    df["direction_consensus"] = np.where(
        df["tier"] == df["reverse_tier"], "same", "changed"
    )
    df["consensus_risk_label"] = np.where(
        (df["tier"] >= 3) & (df["reverse_tier"] >= 3),
        "consensus_high_risk",
        np.where(
            (df["tier"] <= 2) & (df["reverse_tier"] <= 2),
            "consensus_low_risk",
            "direction_dependent",
        ),
    )

    combined_path = output_dir / "af3_directional_tier_combined.tsv"
    df.to_csv(combined_path, sep="\t", index=False)

    pair_counts = (
        df.groupby(["tier", "reverse_tier"]).size().reset_index(name="n").sort_values(["tier", "reverse_tier"])
    )
    pair_counts.to_csv(output_dir / "tier_pair_counts.tsv", sep="\t", index=False)

    summary = (
        df.groupby("direction_group")
        .agg(
            n=("protein", "size"),
            mean_irreconcilability_risk=("irreconcilability_risk_score", "mean"),
            mean_fraction_disordered=("top_fraction_disordered", "mean"),
            mean_ptm=("top_ptm", "mean"),
            mean_pae_far_minus_diag=("pae_far_minus_diag", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "direction_group_summary.tsv", sep="\t", index=False)

    mech_counts = (
        df.groupby(["direction_group", "mechanism"])
        .size()
        .reset_index(name="n")
        .sort_values(["direction_group", "mechanism"])
    )
    mech_counts.to_csv(output_dir / "direction_group_mechanism_counts.tsv", sep="\t", index=False)

    overall_mech_frac = df["mechanism"].value_counts(normalize=True).to_dict()
    enrich_rows = []
    for group, sub in df.groupby("direction_group"):
        mech_frac = sub["mechanism"].value_counts(normalize=True).to_dict()
        for mechanism in sorted(df["mechanism"].dropna().unique()):
            frac = mech_frac.get(mechanism, 0.0)
            background = overall_mech_frac.get(mechanism, 0.0)
            enrich_rows.append(
                {
                    "direction_group": group,
                    "mechanism": mechanism,
                    "observed_n": int((sub["mechanism"] == mechanism).sum()),
                    "group_n": len(sub),
                    "observed_frac": frac,
                    "background_frac": background,
                    "enrichment_ratio": (frac / background) if background else np.nan,
                }
            )
    enrich_df = pd.DataFrame(enrich_rows).sort_values(["direction_group", "mechanism"])
    enrich_df.to_csv(output_dir / "direction_group_mechanism_enrichment.tsv", sep="\t", index=False)

    changed = df[df["tier"] != df["reverse_tier"]].copy()
    changed = changed.sort_values("irreconcilability_risk_score", ascending=False)
    changed.to_csv(output_dir / "direction_changed_proteins.tsv", sep="\t", index=False)

    for label, sub in {
        "consensus_high_risk": df[df["consensus_risk_label"] == "consensus_high_risk"],
        "direction_dependent": df[df["consensus_risk_label"] == "direction_dependent"],
    }.items():
        top = sub.sort_values("irreconcilability_risk_score", ascending=False).head(50)
        top.to_csv(output_dir / f"{label}_top_risk.tsv", sep="\t", index=False)

    plot_direction_summary(df, pair_counts, summary, output_dir)


def plot_direction_summary(
    df: pd.DataFrame, pair_counts: pd.DataFrame, summary: pd.DataFrame, output_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    heat = np.zeros((4, 4), dtype=int)
    for _, row in pair_counts.iterrows():
        heat[int(row["tier"]) - 1, int(row["reverse_tier"]) - 1] = int(row["n"])
    im = axes[0].imshow(heat, cmap="Blues")
    axes[0].set_xticks(range(4), labels=["1", "2", "3", "4"])
    axes[0].set_yticks(range(4), labels=["1", "2", "3", "4"])
    axes[0].set_xlabel("olink3k->soma5k tier")
    axes[0].set_ylabel("soma5k->olink3k tier")
    axes[0].set_title("Directional Tier Agreement")
    for i in range(4):
        for j in range(4):
            axes[0].text(j, i, str(heat[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    group_order = [
        "robust_both_directions",
        "direction_dependent",
        "discordant_both_directions",
    ]
    group_map = {
        "robust_both_directions": df[df["consensus_risk_label"] == "consensus_low_risk"],
        "direction_dependent": df[df["consensus_risk_label"] == "direction_dependent"],
        "discordant_both_directions": df[df["consensus_risk_label"] == "consensus_high_risk"],
    }
    box_data = [group_map[g]["irreconcilability_risk_score"].dropna().values for g in group_order]
    axes[1].boxplot(box_data, tick_labels=["Both low", "Changed", "Both high"], patch_artist=True)
    for patch, color in zip(axes[1].artists, ["#8ecae6", "#ffb703", "#d62828"]):
        patch.set_facecolor(color)
    axes[1].set_ylabel("Irreconcilability risk score")
    axes[1].set_title("AF3 Risk by Directional Group")

    mech_order = [
        "globular_stable",
        "compact_assay_biased",
        "core_loose",
        "long_chain_unstable",
    ]
    consensus_groups = [
        ("Both low", df[df["consensus_risk_label"] == "consensus_low_risk"]),
        ("Changed", df[df["consensus_risk_label"] == "direction_dependent"]),
        ("Both high", df[df["consensus_risk_label"] == "consensus_high_risk"]),
    ]
    x = np.arange(len(consensus_groups))
    width = 0.18
    for idx, mechanism in enumerate(mech_order):
        vals = []
        for _, sub in consensus_groups:
            vals.append((sub["mechanism"] == mechanism).mean())
        axes[2].bar(x + (idx - 1.5) * width, vals, width=width, label=mechanism)
    axes[2].set_xticks(x, [name for name, _ in consensus_groups])
    axes[2].set_ylabel("Fraction within group")
    axes[2].set_title("Mechanism Composition")
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "directional_tier_summary.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    af3 = pd.read_csv(args.af3_mechanism_table, sep="\t")
    reverse = load_reverse_tiers(args.reverse_tier_table)
    merged = af3.merge(reverse, on="protein", how="inner")
    build_outputs(merged, Path(args.output_dir))
    print(f"Merged {len(merged)} proteins")
    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
