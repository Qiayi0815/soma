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
        description="Integrate UniProt-like annotations for compact_assay_biased proteins."
    )
    parser.add_argument(
        "--directional-table",
        default="/Library/Camille/soma/plots/directional_tier_analysis/af3_directional_tier_combined.tsv",
    )
    parser.add_argument(
        "--tier-template-dir",
        default="/Library/Camille/soma/alphafold3_inputs",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/compact_assay_biased_annotations",
    )
    return parser.parse_args()


def load_uniprot_templates(template_dir: Path) -> pd.DataFrame:
    paths = [
        template_dir / "tier1_sequence_template.with_uniprot_and_sequence.tsv",
        template_dir / "tier2_sequence_template.with_uniprot_and_sequence.tsv",
        template_dir / "tier3_sequence_template.with_uniprot_and_sequence.tsv",
        template_dir / "tier4_sequence_template.with_uniprot_and_sequence.tsv",
    ]
    frames = []
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        if "protein" not in df.columns:
            continue
        keep = [c for c in ["protein", "uniprot_id", "sequence", "description"] if c in df.columns]
        frames.append(df[keep].copy())
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["protein"], keep="first")
    return merged


def longest_hydrophobic_run(sequence: str) -> int:
    hydrophobic = set("AILMFWVYCG")
    best = cur = 0
    for aa in sequence:
        if aa in hydrophobic:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def annotate_row(row: pd.Series) -> pd.Series:
    desc = str(row.get("description", "")).lower()
    seq = str(row.get("sequence", ""))
    nterm = seq[:35]
    cterm = seq[35:]
    nterm_hydro = longest_hydrophobic_run(nterm)
    full_hydro = longest_hydrophobic_run(seq)

    has_signal_peptide_like = nterm_hydro >= 8
    has_tm_like = full_hydro >= 18
    is_secreted_like = has_signal_peptide_like and not (longest_hydrophobic_run(cterm) >= 18)

    return pd.Series(
        {
            "seq_len_from_template": len(seq) if seq else np.nan,
            "has_signal_peptide_like": int(has_signal_peptide_like),
            "has_tm_like": int(has_tm_like),
            "is_secreted_like": int(is_secreted_like),
            "has_cleaved_into": int("[cleaved into:" in desc),
            "mentions_glycoprotein": int("glycoprotein" in desc),
            "mentions_receptor": int("receptor" in desc),
            "mentions_antigen": int("antigen" in desc),
            "mentions_cytokine": int("interleukin" in desc or "cytokine" in desc or "chemokine" in desc),
            "mentions_subunit": int("subunit" in desc),
            "mentions_precursor": int("precursor" in desc or "pro-" in desc or "propeptide" in desc),
            "mentions_cd_antigen": int("cd antigen" in desc),
            "description_category": categorize_description(desc, has_tm_like, is_secreted_like),
        }
    )


def categorize_description(desc: str, has_tm_like: int, is_secreted_like: int) -> str:
    if "[cleaved into:" in desc:
        return "processed_precursor"
    if "receptor" in desc and has_tm_like:
        return "membrane_receptor"
    if "antigen" in desc and has_tm_like:
        return "surface_antigen"
    if is_secreted_like and ("interleukin" in desc or "chemokine" in desc or "growth factor" in desc):
        return "secreted_signaling"
    if is_secreted_like and "glycoprotein" in desc:
        return "secreted_glycoprotein"
    if has_tm_like:
        return "membrane_other"
    if is_secreted_like:
        return "secreted_other"
    return "intracellular_or_soluble"


def enrichment_table(df: pd.DataFrame, focus_label: str, background_label: str) -> pd.DataFrame:
    focus = df[df["analysis_group"] == focus_label].copy()
    background = df[df["analysis_group"] == background_label].copy()
    feature_cols = [
        "has_signal_peptide_like",
        "has_tm_like",
        "is_secreted_like",
        "has_cleaved_into",
        "mentions_glycoprotein",
        "mentions_receptor",
        "mentions_antigen",
        "mentions_cytokine",
        "mentions_subunit",
        "mentions_precursor",
        "mentions_cd_antigen",
    ]
    rows = []
    for col in feature_cols:
        f_frac = focus[col].mean() if len(focus) else np.nan
        b_frac = background[col].mean() if len(background) else np.nan
        rows.append(
            {
                "feature": col,
                "focus_n": len(focus),
                "background_n": len(background),
                "focus_frac": f_frac,
                "background_frac": b_frac,
                "enrichment_ratio": (f_frac / b_frac) if b_frac not in (0, np.nan) else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("enrichment_ratio", ascending=False)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    directional = pd.read_csv(args.directional_table, sep="\t")
    templates = load_uniprot_templates(Path(args.tier_template_dir))
    ann = templates.join(templates.apply(annotate_row, axis=1))
    merged = directional.merge(ann, on="protein", how="left")

    merged["analysis_group"] = np.where(
        (merged["direction_group"] == "discordant_both_directions")
        & (merged["mechanism"] == "compact_assay_biased"),
        "discordant_compact_assay_biased",
        np.where(
            merged["direction_group"] == "robust_both_directions",
            "robust_both_directions",
            "other",
        ),
    )

    merged.to_csv(outdir / "compact_assay_biased_annotation_table.tsv", sep="\t", index=False)

    focus = merged[merged["analysis_group"] == "discordant_compact_assay_biased"].copy()
    focus = focus.sort_values(["description_category", "protein"])
    focus.to_csv(outdir / "discordant_compact_assay_biased_proteins.tsv", sep="\t", index=False)

    summary = (
        focus.groupby("description_category")
        .agg(
            n=("protein", "size"),
            mean_ptm=("top_ptm", "mean"),
            mean_disorder=("top_fraction_disordered", "mean"),
            mean_risk=("irreconcilability_risk_score", "mean"),
        )
        .reset_index()
        .sort_values("n", ascending=False)
    )
    summary.to_csv(outdir / "compact_assay_biased_category_summary.tsv", sep="\t", index=False)

    enrich = enrichment_table(
        merged,
        focus_label="discordant_compact_assay_biased",
        background_label="robust_both_directions",
    )
    enrich.to_csv(outdir / "compact_assay_biased_vs_robust_enrichment.tsv", sep="\t", index=False)

    top_examples = focus[
        focus["protein"].isin(["IL10", "IL2", "PCNA", "AFP", "PILRA", "TNF", "GFAP", "NEFL"])
    ].copy()
    top_examples.to_csv(outdir / "selected_annotation_examples.tsv", sep="\t", index=False)

    make_plot(summary, enrich, outdir)
    print(f"Wrote outputs to {outdir}")


def make_plot(summary: pd.DataFrame, enrich: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    if not summary.empty:
        axes[0].bar(summary["description_category"], summary["n"], color="#f4a261")
        axes[0].set_title("compact_assay_biased Category Mix")
        axes[0].set_ylabel("Protein count")
        axes[0].tick_params(axis="x", rotation=28)

    top = enrich.sort_values("enrichment_ratio", ascending=False).head(8)
    axes[1].barh(top["feature"], top["enrichment_ratio"], color="#457b9d")
    axes[1].set_title("Enrichment vs Robust Both Directions")
    axes[1].set_xlabel("Enrichment ratio")

    fig.tight_layout()
    fig.savefig(outdir / "compact_assay_biased_annotation_summary.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
