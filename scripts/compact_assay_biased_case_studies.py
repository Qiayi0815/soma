#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CASE_PROTEINS = ["IL10", "IL2", "PCNA", "AFP"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate case-study summaries for compact_assay_biased exemplar proteins."
    )
    parser.add_argument(
        "--input",
        default="/Library/Camille/soma/plots/compact_assay_biased_annotations/structured_feature_summary/structured_feature_exemplars.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/compact_assay_biased_case_studies",
    )
    return parser.parse_args()


def infer_mechanism(row: pd.Series) -> str:
    protein = row["protein"]
    secreted = int(row.get("is_secreted_or_extracellular", 0)) > 0
    maturation = int(row.get("has_maturation_processing", 0)) > 0
    complex_signal = int(row.get("has_complex_assembly_signal", 0)) > 0
    glyco = int(pd.to_numeric(row.get("feature_glyco_count", 0), errors="coerce")) > 0
    modres = int(pd.to_numeric(row.get("feature_modres_count", 0), errors="coerce")) > 0
    disulfide = int(pd.to_numeric(row.get("feature_disulfide_count", 0), errors="coerce")) > 0

    if protein == "PCNA":
        return "stable trimeric core with strong complex-state and PTM dependence"
    if secreted and complex_signal and glyco:
        return "secreted stable fold but assay readout may shift across oligomeric / receptor-bound states"
    if secreted and maturation and (glyco or disulfide):
        return "secreted mature-chain form likely differs from the exact molecular proxy seen by each platform"
    if modres and complex_signal:
        return "stable fold with dense state-dependent interaction or modification surface"
    return "stable AF3 monomer but platform-specific proxy likely depends on local biochemical state"


def infer_bias_axis(row: pd.Series) -> str:
    protein = row["protein"]
    if protein in {"IL10", "IL2"}:
        return "secreted cytokine / mature extracellular form"
    if protein == "PCNA":
        return "trimerization plus replication-complex binding state"
    if protein == "AFP":
        return "secreted glycoprotein with alternative oligomeric forms"
    return "platform-specific molecular form"


def compact_feature_string(row: pd.Series) -> str:
    parts = []
    if int(row.get("feature_signal_count", 0)) > 0:
        parts.append("signal")
    if int(row.get("feature_propep_count", 0)) > 0:
        parts.append("propeptide")
    if int(row.get("feature_glyco_count", 0)) > 0:
        parts.append(f"glyco={int(row['feature_glyco_count'])}")
    if int(row.get("feature_modres_count", 0)) > 0:
        parts.append(f"modres={int(row['feature_modres_count'])}")
    if int(row.get("feature_disulfide_count", 0)) > 0:
        parts.append(f"disulfide={int(row['feature_disulfide_count'])}")
    if int(row.get("has_complex_assembly_signal", 0)) > 0:
        parts.append("complex")
    return ", ".join(parts)


def make_plot(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    plot_df = df.set_index("protein")
    metrics = ["top_ptm", "top_fraction_disordered", "irreconcilability_risk_score"]
    plot_df[metrics].plot(kind="bar", ax=axes[0])
    axes[0].set_title("AF3 profile")
    axes[0].set_ylabel("Value")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(frameon=False, fontsize=8)

    feature_cols = [
        "feature_glyco_count",
        "feature_modres_count",
        "feature_disulfide_count",
        "has_maturation_processing",
        "has_complex_assembly_signal",
    ]
    plot_df[feature_cols].plot(kind="bar", ax=axes[1])
    axes[1].set_title("Structured UniProt features")
    axes[1].set_ylabel("Count / binary flag")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "compact_assay_biased_case_panel.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, sep="\t").fillna(0)
    df = df[df["protein"].isin(CASE_PROTEINS)].copy()
    df["case_mechanism_summary"] = df.apply(infer_mechanism, axis=1)
    df["suspected_bias_axis"] = df.apply(infer_bias_axis, axis=1)
    df["key_feature_summary"] = df.apply(compact_feature_string, axis=1)

    cols = [
        "protein",
        "mechanism",
        "top_ptm",
        "top_fraction_disordered",
        "top_pae_mean",
        "irreconcilability_risk_score",
        "feature_signal_count",
        "feature_propep_count",
        "feature_chain_count",
        "feature_glyco_count",
        "feature_modres_count",
        "feature_disulfide_count",
        "has_maturation_processing",
        "has_complex_assembly_signal",
        "subcellular_location_text",
        "subunit_text",
        "key_feature_summary",
        "suspected_bias_axis",
        "case_mechanism_summary",
    ]
    summary = df[cols].copy()
    summary.to_csv(output_dir / "compact_assay_biased_case_summary.tsv", sep="\t", index=False)

    narrative_rows = []
    for _, row in summary.iterrows():
        narrative_rows.append(
            {
                "protein": row["protein"],
                "one_line_takeaway": (
                    f"{row['protein']} has stable AF3 fold metrics "
                    f"(pTM={row['top_ptm']:.2f}, disorder={row['top_fraction_disordered']:.2f}) "
                    f"but also shows {row['key_feature_summary']}; likely bias axis: {row['suspected_bias_axis']}."
                )
            }
        )
    pd.DataFrame(narrative_rows).to_csv(
        output_dir / "compact_assay_biased_case_takeaways.tsv", sep="\t", index=False
    )

    make_plot(df.set_index("protein", drop=False), output_dir)
    print(f"Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
