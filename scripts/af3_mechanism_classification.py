#!/usr/bin/env python3
"""Classify AF3 proteins into mechanism-inspired structural risk modes."""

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

MECH_COLORS = {
    "globular_stable": "#2e7d32",
    "compact_assay_biased": "#3949ab",
    "core_loose": "#fb8c00",
    "long_chain_unstable": "#c62828",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-tsv",
        default="/Library/Camille/soma/plots/tier4_analysis/irreconcilability_metric/af3_irreconcilability_metric_table.tsv",
        help="Input irreconcilability metric table.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/mechanism_classification",
        help="Directory for outputs.",
    )
    return parser.parse_args()


def classify_row(row: pd.Series) -> tuple[str, str]:
    tier = str(row["tier"])
    disorder = float(row["top_fraction_disordered"])
    ptm = float(row["top_ptm"])
    pae_far = float(row["pae_far_minus_diag"])
    risk = float(row["irreconcilability_risk_score"])
    plddt = float(row["top_plddt_mean"])

    structurally_stable = disorder < 0.2 and ptm >= 0.7 and pae_far < 12 and plddt >= 75
    long_chain_unstable = (disorder >= 0.5 and pae_far >= 18 and ptm <= 0.45) or risk >= 4.0
    compact_but_discordant = structurally_stable and tier in {"3", "4"}
    core_loose = (disorder >= 0.25 and pae_far >= 15 and ptm <= 0.65) or risk >= 0.5

    if long_chain_unstable:
        return "long_chain_unstable", "high disorder / weak fold / large far-vs-diag PAE gap"
    if compact_but_discordant:
        return "compact_assay_biased", "globular-like AF3 structure despite discordant tier label"
    if structurally_stable:
        return "globular_stable", "low disorder / high ptm / compact-like AF3 signature"
    if core_loose:
        return "core_loose", "folded core with flexible periphery / intermediate risk"
    return "core_loose", "default intermediate flexible class"


def enrichment_table(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    mech_sizes = df.groupby("mechanism").size()
    tier_sizes = df.groupby("tier").size()
    rows = []
    for mech, sub in df.groupby("mechanism"):
        for tier in ["1", "2", "3", "4"]:
            obs = int((sub["tier"] == tier).sum())
            mech_n = int(mech_sizes.loc[mech])
            tier_n = int(tier_sizes.loc[tier])
            rows.append(
                {
                    "mechanism": mech,
                    "tier": tier,
                    "observed_n": obs,
                    "mechanism_n": mech_n,
                    "observed_frac_within_mechanism": obs / mech_n,
                    "background_tier_frac": tier_n / total,
                    "enrichment_ratio": (obs / mech_n) / (tier_n / total),
                }
            )
    return pd.DataFrame(rows)


def summary_plot(df: pd.DataFrame, output_path: Path) -> None:
    order = ["1", "2", "3", "4"]
    mechs = ["globular_stable", "compact_assay_biased", "core_loose", "long_chain_unstable"]
    counts = (
        df.groupby(["tier", "mechanism"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=order, columns=mechs, fill_value=0)
    )
    props = counts.div(counts.sum(axis=1), axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    bottom = [0.0] * len(order)
    for mech in mechs:
        vals = props[mech].to_list()
        axes[0].bar(order, vals, bottom=bottom, color=MECH_COLORS[mech], label=mech)
        bottom = [b + v for b, v in zip(bottom, vals)]
    axes[0].set_title("Mechanism Composition Within Each Tier")
    axes[0].set_ylabel("Fraction")
    axes[0].legend(frameon=False, fontsize=8)

    data = [df.loc[df["tier"] == tier, "irreconcilability_risk_score"].dropna().to_list() for tier in order]
    bp = axes[1].boxplot(data, patch_artist=True, tick_labels=[f"Tier{t}" for t in order], showfliers=False)
    for patch, tier in zip(bp["boxes"], order):
        patch.set(facecolor=TIER_COLORS[tier], alpha=0.75)
    axes[1].set_title("Risk Score by Tier")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_tsv, sep="\t")
    df["tier"] = pd.to_numeric(df["tier"], errors="coerce").astype("Int64").astype("string")
    df = df[df["tier"].isin(["1", "2", "3", "4"])].copy()

    mechanisms = df.apply(classify_row, axis=1)
    df["mechanism"] = [m for m, _ in mechanisms]
    df["mechanism_rationale"] = [r for _, r in mechanisms]

    df.to_csv(outdir / "af3_mechanism_classification.tsv", sep="\t", index=False)
    enrichment_table(df).to_csv(outdir / "af3_tier_mechanism_enrichment.tsv", sep="\t", index=False)
    (
        df.groupby(["tier", "mechanism"])
        .size()
        .reset_index(name="n")
        .to_csv(outdir / "af3_tier_mechanism_counts.tsv", sep="\t", index=False)
    )
    summary_plot(df, outdir / "af3_tier_mechanism_summary.png")

    print(f"Classified {len(df)} proteins")
    print(df['mechanism'].value_counts().to_string())
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
