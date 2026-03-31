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
        description="Quantify recoverability of discordant proteins by AF3-derived mechanism."
    )
    parser.add_argument(
        "--combined-table",
        default="/Library/Camille/soma/plots/directional_tier_analysis/af3_directional_tier_combined.tsv",
    )
    parser.add_argument(
        "--forward-table",
        default="/Library/Camille/soma/soma5k_olink3k (1).tsv",
    )
    parser.add_argument(
        "--reverse-table",
        default="/Library/Camille/soma/olink3k_soma5k.tsv",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/discordant_recoverability",
    )
    return parser.parse_args()


def load_metric_table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip('"') for c in df.columns]
    df["protein"] = df["protein"].astype(str).str.strip('"')
    return df


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    combined = pd.read_csv(args.combined_table, sep="\t")
    forward = load_metric_table(args.forward_table)
    reverse = load_metric_table(args.reverse_table)

    merged = combined.merge(
        forward[["protein", "model_r", "pretrain_r", "posttrain_r", "testset_r", "gain"]].rename(
            columns={
                "model_r": "forward_model_r",
                "pretrain_r": "forward_pretrain_r",
                "posttrain_r": "forward_posttrain_r",
                "testset_r": "forward_testset_r",
                "gain": "forward_gain_column",
            }
        ),
        on="protein",
        how="left",
    )
    merged = merged.merge(
        reverse[["protein", "pretrain_r"]].rename(columns={"pretrain_r": "reverse_pretrain_r"}),
        on="protein",
        how="left",
    )

    for prefix in ["forward", "reverse"]:
        merged[f"{prefix}_gain_vs_model"] = merged[f"{prefix}_posttrain_r"] - merged[f"{prefix}_model_r"]
        merged[f"{prefix}_gain_vs_pretrain"] = (
            merged[f"{prefix}_posttrain_r"] - merged[f"{prefix}_pretrain_r"]
        )

    merged.to_csv(outdir / "directional_recoverability_combined.tsv", sep="\t", index=False)

    direction_summary = (
        merged.groupby("direction_group")
        .agg(
            n=("protein", "size"),
            forward_gain_vs_model=("forward_gain_vs_model", "mean"),
            reverse_gain_vs_model=("reverse_gain_vs_model", "mean"),
            forward_gain_vs_pretrain=("forward_gain_vs_pretrain", "mean"),
            reverse_gain_vs_pretrain=("reverse_gain_vs_pretrain", "mean"),
            forward_testset_r=("forward_testset_r", "mean"),
            reverse_testset_r=("reverse_testset_r", "mean"),
        )
        .reset_index()
    )
    direction_summary.to_csv(outdir / "direction_group_recoverability.tsv", sep="\t", index=False)

    discordant = merged[merged["direction_group"] == "discordant_both_directions"].copy()
    mechanism_summary = (
        discordant.groupby("mechanism")
        .agg(
            n=("protein", "size"),
            forward_model_r=("forward_model_r", "mean"),
            forward_posttrain_r=("forward_posttrain_r", "mean"),
            forward_gain_vs_model=("forward_gain_vs_model", "mean"),
            reverse_model_r=("reverse_model_r", "mean"),
            reverse_posttrain_r=("reverse_posttrain_r", "mean"),
            reverse_gain_vs_model=("reverse_gain_vs_model", "mean"),
            forward_gain_vs_pretrain=("forward_gain_vs_pretrain", "mean"),
            reverse_gain_vs_pretrain=("reverse_gain_vs_pretrain", "mean"),
            forward_testset_r=("forward_testset_r", "mean"),
            reverse_testset_r=("reverse_testset_r", "mean"),
        )
        .reset_index()
        .sort_values("forward_gain_vs_model")
    )
    mechanism_summary.to_csv(outdir / "discordant_mechanism_recoverability.tsv", sep="\t", index=False)

    representative = discordant[
        discordant["protein"].isin(["PILRA", "GFAP", "NEFL", "MAPT", "TNF", "IL10", "IL2", "PCNA", "AFP"])
    ].copy()
    representative = representative.sort_values(["mechanism", "irreconcilability_risk_score"], ascending=[True, False])
    representative.to_csv(outdir / "discordant_representative_recoverability.tsv", sep="\t", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    mech_order = mechanism_summary["mechanism"].tolist()
    x = range(len(mech_order))
    axes[0].bar(x, mechanism_summary["forward_gain_vs_model"], width=0.4, label="forward")
    axes[0].bar(
        [i + 0.4 for i in x],
        mechanism_summary["reverse_gain_vs_model"],
        width=0.4,
        label="reverse",
    )
    axes[0].set_xticks([i + 0.2 for i in x], mech_order, rotation=20)
    axes[0].set_ylabel("posttrain - model")
    axes[0].set_title("Recoverability in Consensus High-Risk Proteins")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].legend(frameon=False)

    axes[1].bar(x, mechanism_summary["forward_testset_r"], width=0.4, label="forward")
    axes[1].bar(
        [i + 0.4 for i in x],
        mechanism_summary["reverse_testset_r"],
        width=0.4,
        label="reverse",
    )
    axes[1].set_xticks([i + 0.2 for i in x], mech_order, rotation=20)
    axes[1].set_ylabel("testset r")
    axes[1].set_title("Held-Out Correlation by Mechanism")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(outdir / "discordant_recoverability_summary.png", dpi=200)
    plt.close(fig)

    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
