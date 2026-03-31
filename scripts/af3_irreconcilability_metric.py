#!/usr/bin/env python3
"""Build a structure-based irreconcilability risk metric for AF3 proteins."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


TIER_COLORS = {
    "1": "#1b5e20",
    "2": "#1565c0",
    "3": "#ef6c00",
    "4": "#b71c1c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-tsv",
        default="/Library/Camille/soma/plots/tier4_analysis/af3_local_feature_table.tsv",
        help="Input AF3 local feature table.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/tier4_analysis/irreconcilability_metric",
        help="Directory for outputs.",
    )
    return parser.parse_args()


def zscore(series: pd.Series) -> pd.Series:
    mu = series.mean()
    sd = series.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - mu) / sd


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["tier"] = pd.to_numeric(df["tier"], errors="coerce").astype("Int64").astype("string")
    numeric = [
        "result_token_count",
        "top_fraction_disordered",
        "top_ptm",
        "plddt_low_run_max",
        "plddt_high_run_max",
        "pae_far_minus_diag",
        "top_pae_mean",
        "top_plddt_mean",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_metric(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["low_conf_span_frac"] = work["plddt_low_run_max"] / work["result_token_count"]
    work["high_conf_span_frac"] = work["plddt_high_run_max"] / work["result_token_count"]
    work["fold_instability"] = 1.0 - work["top_ptm"]

    metric_cols = [
        "top_fraction_disordered",
        "fold_instability",
        "low_conf_span_frac",
        "pae_far_minus_diag",
        "high_conf_span_frac",
    ]
    metric_df = work.dropna(subset=metric_cols).copy()

    metric_df["z_disorder"] = zscore(metric_df["top_fraction_disordered"])
    metric_df["z_fold_instability"] = zscore(metric_df["fold_instability"])
    metric_df["z_low_conf_span_frac"] = zscore(metric_df["low_conf_span_frac"])
    metric_df["z_pae_far_minus_diag"] = zscore(metric_df["pae_far_minus_diag"])
    metric_df["z_high_conf_span_frac"] = zscore(metric_df["high_conf_span_frac"])

    metric_df["irreconcilability_risk_score"] = (
        metric_df["z_disorder"]
        + metric_df["z_fold_instability"]
        + metric_df["z_low_conf_span_frac"]
        + metric_df["z_pae_far_minus_diag"]
        - metric_df["z_high_conf_span_frac"]
    )
    return metric_df


def tier_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in ["1", "2", "3", "4"]:
        sub = df[df["tier"] == tier]
        if sub.empty:
            continue
        rows.append(
            {
                "tier": tier,
                "n": len(sub),
                "risk_score_mean": sub["irreconcilability_risk_score"].mean(),
                "risk_score_median": sub["irreconcilability_risk_score"].median(),
                "fraction_disordered_mean": sub["top_fraction_disordered"].mean(),
                "ptm_mean": sub["top_ptm"].mean(),
                "low_conf_span_frac_mean": sub["low_conf_span_frac"].mean(),
                "high_conf_span_frac_mean": sub["high_conf_span_frac"].mean(),
                "pae_far_minus_diag_mean": sub["pae_far_minus_diag"].mean(),
            }
        )
    return pd.DataFrame(rows)


def write_representatives(df: pd.DataFrame, output_dir: Path) -> None:
    df.sort_values("irreconcilability_risk_score", ascending=False).head(40).to_csv(
        output_dir / "top_irreconcilable_candidates.tsv", sep="\t", index=False
    )
    df[df["tier"] == "4"].sort_values("irreconcilability_risk_score", ascending=False).head(40).to_csv(
        output_dir / "top_tier4_irreconcilable_candidates.tsv", sep="\t", index=False
    )
    selected = df[df["protein"].isin(["PILRA", "GFAP", "NEFL", "LEP"])].copy()
    selected.to_csv(output_dir / "selected_examples.tsv", sep="\t", index=False)


def make_plots(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    data = [df.loc[df["tier"] == tier, "irreconcilability_risk_score"].dropna().to_list() for tier in ["1", "2", "3", "4"]]
    bp = axes[0].boxplot(
        data,
        patch_artist=True,
        tick_labels=["Tier1", "Tier2", "Tier3", "Tier4"],
        showfliers=False,
    )
    for patch, tier in zip(bp["boxes"], ["1", "2", "3", "4"]):
        patch.set(facecolor=TIER_COLORS[tier], alpha=0.75)
    axes[0].set_title("Irreconcilability Risk Score by Tier")
    axes[0].grid(axis="y", alpha=0.25)

    for tier in ["1", "2", "3", "4"]:
        sub = df[df["tier"] == tier]
        axes[1].scatter(
            sub["top_fraction_disordered"],
            sub["top_ptm"],
            s=22,
            alpha=0.6,
            c=TIER_COLORS[tier],
            label=f"Tier {tier}",
            edgecolors="none",
        )
    axes[1].set_xlabel("Fraction Disordered")
    axes[1].set_ylabel("pTM")
    axes[1].set_title("Disorder vs Fold Stability")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "tier_irreconcilability_metric.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(args.input_tsv))
    metric_df = build_metric(df)
    metric_df.to_csv(outdir / "af3_irreconcilability_metric_table.tsv", sep="\t", index=False)
    tier_summary(metric_df).to_csv(outdir / "af3_irreconcilability_tier_summary.tsv", sep="\t", index=False)
    write_representatives(metric_df, outdir)
    make_plots(metric_df, outdir)

    tier4_vs_12 = metric_df[metric_df["tier"].isin(["1", "2", "4"])].copy()
    y = (tier4_vs_12["tier"] == "4").astype(int)
    auc_12 = roc_auc_score(y, tier4_vs_12["irreconcilability_risk_score"])

    tier4_vs_all = metric_df[metric_df["tier"].isin(["1", "2", "3", "4"])].copy()
    y_all = (tier4_vs_all["tier"] == "4").astype(int)
    auc_all = roc_auc_score(y_all, tier4_vs_all["irreconcilability_risk_score"])

    summary = pd.DataFrame(
        [
            {"comparison": "tier4_vs_tier1_2", "roc_auc": auc_12},
            {"comparison": "tier4_vs_all", "roc_auc": auc_all},
        ]
    )
    summary.to_csv(outdir / "af3_irreconcilability_auc.tsv", sep="\t", index=False)

    print(f"Built metric for {len(metric_df)} proteins")
    print(f"tier4 vs tier1+2 AUC = {auc_12:.3f}")
    print(f"tier4 vs all AUC = {auc_all:.3f}")
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
