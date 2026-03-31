#!/usr/bin/env python3
"""Feature engineering, PCA/manifold embedding, and clustering for AF3 summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


TIER_COLORS = {
    "1": "#1b5e20",
    "2": "#1565c0",
    "3": "#ef6c00",
    "4": "#b71c1c",
}

CLUSTER_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        default="/Library/Camille/soma/batch_results/af3_summary_length_adjusted.tsv",
        help="Input feature table.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/cluster_analysis",
        help="Directory for plots and tables.",
    )
    parser.add_argument(
        "--min-k",
        type=int,
        default=2,
        help="Minimum k to try for k-means.",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=6,
        help="Maximum k to try for k-means.",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["tier"] = pd.to_numeric(df["tier"], errors="coerce").astype("Int64").astype("string")
    df = df[df["tier"].isin(["1", "2", "3", "4"])].copy()

    numeric_cols = [
        "manifest_sequence_length",
        "plddt_lenbin_z",
        "pae_lenbin_z",
        "disorder_lenbin_z",
        "sample_plddt_mean_std",
        "sample_pae_mean_std",
        "top_ptm",
        "top_ranking_score",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["log_length"] = np.log10(df["manifest_sequence_length"])
    df["sample_stability_combo"] = (
        df["sample_plddt_mean_std"].fillna(df["sample_plddt_mean_std"].median())
        + df["sample_pae_mean_std"].fillna(df["sample_pae_mean_std"].median()) / 10.0
    )
    return df


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    feature_cols = [
        "log_length",
        "plddt_lenbin_z",
        "pae_lenbin_z",
        "disorder_lenbin_z",
        "sample_stability_combo",
        "top_ptm",
    ]
    work = df.dropna(subset=["plddt_lenbin_z", "pae_lenbin_z", "disorder_lenbin_z", "top_ptm"]).copy()
    scaler = StandardScaler()
    x = scaler.fit_transform(work[feature_cols])
    return work, x, feature_cols


def choose_k(x: np.ndarray, min_k: int, max_k: int) -> tuple[int, pd.DataFrame]:
    rows = []
    best_k = min_k
    best_score = -1.0
    upper = min(max_k, max(min_k, len(x) - 1))
    for k in range(min_k, upper + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = model.fit_predict(x)
        score = silhouette_score(x, labels)
        rows.append({"k": k, "silhouette_score": score, "inertia": model.inertia_})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, pd.DataFrame(rows)


def fit_embeddings(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(x)

    manifold_name = "TSNE"
    manifold_xy = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=min(30, max(5, len(x) // 50)),
        random_state=42,
    ).fit_transform(x)
    return pca_xy, manifold_xy, manifold_name


def cluster_enrichment_table(df: pd.DataFrame) -> pd.DataFrame:
    cluster_sizes = df.groupby("cluster").size().rename("cluster_n")
    tier_sizes = df.groupby("tier").size().rename("tier_n")
    total = len(df)

    rows = []
    for cluster, cluster_df in df.groupby("cluster"):
        for tier in ["1", "2", "3", "4"]:
            obs = int((cluster_df["tier"] == tier).sum())
            cluster_n = int(cluster_sizes.loc[cluster])
            tier_n = int(tier_sizes.loc[tier])
            expected = cluster_n * tier_n / total
            rows.append(
                {
                    "cluster": cluster,
                    "tier": tier,
                    "observed_n": obs,
                    "cluster_n": cluster_n,
                    "tier_n": tier_n,
                    "observed_frac_within_cluster": obs / cluster_n,
                    "background_tier_frac": tier_n / total,
                    "enrichment_ratio": (obs / cluster_n) / (tier_n / total),
                    "obs_minus_exp": obs - expected,
                }
            )
    return pd.DataFrame(rows)


def feature_summary_by_cluster(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    summary = df.groupby("cluster")[feature_cols].mean().reset_index()
    summary["n"] = df.groupby("cluster").size().values
    return summary


def scatter_plot(df: pd.DataFrame, xcol: str, ycol: str, color_col: str, palette: dict[str, str], output: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for key, sub in df.groupby(color_col):
        ax.scatter(
            sub[xcol],
            sub[ycol],
            s=24,
            alpha=0.65,
            c=palette.get(str(key), "#666666"),
            label=str(key),
            edgecolors="none",
        )
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, title=color_col)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(args.summary_tsv))
    work, x, feature_cols = build_feature_matrix(df)

    best_k, model_select = choose_k(x, args.min_k, args.max_k)
    kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=42)
    work["cluster"] = kmeans.fit_predict(x).astype(str)

    pca_xy, manifold_xy, manifold_name = fit_embeddings(x)
    work["pca1"] = pca_xy[:, 0]
    work["pca2"] = pca_xy[:, 1]
    work["manifold1"] = manifold_xy[:, 0]
    work["manifold2"] = manifold_xy[:, 1]

    cluster_palette = {str(i): CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in sorted(work["cluster"].astype(int).unique())}

    work.to_csv(outdir / "af3_cluster_assignments.tsv", sep="\t", index=False)
    model_select.to_csv(outdir / "af3_k_selection.tsv", sep="\t", index=False)
    cluster_enrichment_table(work).to_csv(outdir / "af3_cluster_tier_enrichment.tsv", sep="\t", index=False)
    feature_summary_by_cluster(work, feature_cols).to_csv(outdir / "af3_cluster_feature_means.tsv", sep="\t", index=False)

    scatter_plot(work, "pca1", "pca2", "tier", TIER_COLORS, outdir / "af3_pca_by_tier.png", "PCA Colored by Tier")
    scatter_plot(work, "pca1", "pca2", "cluster", cluster_palette, outdir / "af3_pca_by_cluster.png", "PCA Colored by Cluster")
    scatter_plot(
        work,
        "manifold1",
        "manifold2",
        "tier",
        TIER_COLORS,
        outdir / "af3_manifold_by_tier.png",
        f"{manifold_name} Colored by Tier",
    )
    scatter_plot(
        work,
        "manifold1",
        "manifold2",
        "cluster",
        cluster_palette,
        outdir / "af3_manifold_by_cluster.png",
        f"{manifold_name} Colored by Cluster",
    )

    print(f"Used {len(work)} proteins with complete engineered features")
    print(f"Selected k={best_k}")
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
