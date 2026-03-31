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
        description="Compare UniProt structured features between compact_assay_biased and robust groups."
    )
    parser.add_argument("--focus", required=True, help="TSV with structured features for focus group.")
    parser.add_argument("--background", required=True, help="TSV with structured features for background group.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    focus = pd.read_csv(args.focus, sep="\t").fillna(0)
    background = pd.read_csv(args.background, sep="\t").fillna(0)

    compare_cols = [
        "has_any_ptm_feature",
        "feature_glyco_count",
        "feature_modres_count",
        "feature_disulfide_count",
        "has_maturation_processing",
        "feature_signal_count",
        "feature_propep_count",
        "feature_chain_count",
        "is_secreted_or_extracellular",
        "is_membrane_or_surface",
        "has_complex_assembly_signal",
        "kw_homodimer_oligomer",
        "kw_receptor_complex",
    ]

    rows = []
    for col in compare_cols:
        f = pd.to_numeric(focus[col], errors="coerce").fillna(0)
        b = pd.to_numeric(background[col], errors="coerce").fillna(0)
        f_frac = float((f > 0).mean())
        b_frac = float((b > 0).mean())
        rows.append(
            {
                "feature": col,
                "focus_n": len(focus),
                "background_n": len(background),
                "focus_present_frac": f_frac,
                "background_present_frac": b_frac,
                "enrichment_ratio": (f_frac / b_frac) if b_frac else float("nan"),
                "focus_mean_value": float(f.mean()),
                "background_mean_value": float(b.mean()),
            }
        )
    result = pd.DataFrame(rows).sort_values("enrichment_ratio", ascending=False)
    result.to_csv(outdir / "structured_feature_group_comparison.tsv", sep="\t", index=False)

    top = result.head(10).sort_values("enrichment_ratio", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].barh(top["feature"], top["enrichment_ratio"], color="#d62828")
    axes[0].set_xlabel("Enrichment ratio")
    axes[0].set_title("compact_assay_biased vs robust")

    x = range(len(compare_cols))
    axes[1].plot(x, result.set_index("feature").loc[compare_cols, "focus_present_frac"], marker="o", label="focus")
    axes[1].plot(x, result.set_index("feature").loc[compare_cols, "background_present_frac"], marker="o", label="robust")
    axes[1].set_xticks(list(x), compare_cols, rotation=30, ha="right")
    axes[1].set_ylabel("Fraction with feature")
    axes[1].set_title("Feature prevalence")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(outdir / "structured_feature_group_comparison.png", dpi=200)
    plt.close(fig)

    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
