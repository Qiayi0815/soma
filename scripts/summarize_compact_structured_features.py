#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize structured UniProt features for discordant compact_assay_biased proteins."
    )
    parser.add_argument(
        "--input",
        default="/Library/Camille/soma/plots/compact_assay_biased_annotations/discordant_compact_assay_biased_structured_features.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/compact_assay_biased_annotations/structured_feature_summary",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, sep="\t").fillna("")

    cols = [
        "feature_signal_count",
        "feature_propep_count",
        "feature_chain_count",
        "feature_peptide_count",
        "feature_glyco_count",
        "feature_modres_count",
        "feature_lipid_count",
        "feature_disulfide_count",
        "feature_tm_count",
        "has_any_ptm_feature",
        "has_maturation_processing",
        "is_membrane_or_surface",
        "is_secreted_or_extracellular",
        "has_complex_assembly_signal",
        "kw_secreted",
        "kw_glycoprotein",
        "kw_membrane",
        "kw_receptor_complex",
        "kw_homodimer_oligomer",
    ]
    rows = []
    for col in cols:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0)
        rows.append(
            {
                "feature": col,
                "present_frac": float((vals > 0).mean()),
                "mean_value": float(vals.mean()),
            }
        )
    summary = pd.DataFrame(rows).sort_values("present_frac", ascending=False)
    summary.to_csv(outdir / "structured_feature_presence_summary.tsv", sep="\t", index=False)

    exemplar = df[
        df["protein"].isin(["IL10", "IL2", "PCNA", "AFP", "PILRA", "TNF", "GFAP", "NEFL"])
    ].copy()
    exemplar.to_csv(outdir / "structured_feature_exemplars.tsv", sep="\t", index=False)

    top = summary.head(10).sort_values("present_frac", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].barh(top["feature"], top["present_frac"], color="#457b9d")
    axes[0].set_xlabel("Fraction of proteins")
    axes[0].set_title("Top structured feature signals")

    exemplar_plot = exemplar[[
        "protein",
        "feature_glyco_count",
        "feature_disulfide_count",
        "feature_modres_count",
        "has_maturation_processing",
        "has_complex_assembly_signal",
    ]].copy()
    exemplar_plot = exemplar_plot.set_index("protein")
    exemplar_plot.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Selected exemplars")
    axes[1].set_ylabel("Count / binary flag")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(outdir / "structured_feature_summary.png", dpi=200)
    plt.close(fig)

    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
