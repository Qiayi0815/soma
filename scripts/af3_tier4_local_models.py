#!/usr/bin/env python3
"""Extract local AF3 confidence features and model tier4-vs-rest structure differences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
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
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        default="/Library/Camille/soma/batch_results/af3_summary_length_adjusted.tsv",
        help="Input AF3 summary table with length-adjusted columns.",
    )
    parser.add_argument(
        "--results-dir",
        default="/Library/Camille/soma/batch_results",
        help="Root directory containing AF3 result folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/tier4_analysis",
        help="Directory for plots and output tables.",
    )
    parser.add_argument(
        "--max-confidence-bytes",
        type=int,
        default=50_000_000,
        help="Skip huge confidences.json files above this size when extracting local features.",
    )
    parser.add_argument(
        "--min-k",
        type=int,
        default=2,
        help="Minimum k to try for clustering.",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=6,
        help="Maximum k to try for clustering.",
    )
    return parser.parse_args()


def contiguous_run_features(mask: np.ndarray) -> tuple[float, float, float]:
    if mask.size == 0:
        return 0.0, 0.0, 0.0
    padded = np.concatenate(([False], mask, [False])).astype(int)
    changes = np.diff(padded)
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]
    lengths = ends - starts
    if lengths.size == 0:
        return 0.0, 0.0, 0.0
    return float(lengths.size), float(lengths.max()), float(lengths.mean())


def pae_local_features(pae: np.ndarray) -> dict[str, float]:
    n = pae.shape[0]
    if n == 0:
        return {}
    idx = np.arange(n)
    dist = np.abs(idx[:, None] - idx[None, :])
    diag_mask = dist <= 5
    far_mask = dist >= 20

    pae_flat = pae.ravel()
    row_means = pae.mean(axis=1)
    features = {
        "pae_std": float(np.std(pae_flat)),
        "pae_q90": float(np.quantile(pae_flat, 0.9)),
        "pae_low_frac_lt5": float(np.mean(pae_flat < 5)),
        "pae_high_frac_gt20": float(np.mean(pae_flat > 20)),
        "pae_row_mean_std": float(np.std(row_means)),
        "pae_row_mean_range": float(np.max(row_means) - np.min(row_means)),
        "pae_diag_mean": float(np.mean(pae[diag_mask])),
        "pae_far_mean": float(np.mean(pae[far_mask])) if np.any(far_mask) else float(np.mean(pae_flat)),
    }
    features["pae_far_minus_diag"] = features["pae_far_mean"] - features["pae_diag_mean"]
    row_low_mask = row_means < np.median(row_means)
    row_high_mask = row_means > np.quantile(row_means, 0.75)
    low_runs = contiguous_run_features(row_low_mask)
    high_runs = contiguous_run_features(row_high_mask)
    features["pae_row_low_run_count"] = low_runs[0]
    features["pae_row_low_run_max"] = low_runs[1]
    features["pae_row_high_run_count"] = high_runs[0]
    features["pae_row_high_run_max"] = high_runs[1]
    return features


def plddt_local_features(atom_plddts: np.ndarray) -> dict[str, float]:
    if atom_plddts.size == 0:
        return {}
    low_mask = atom_plddts < 50
    high_mask = atom_plddts >= 90
    low_runs = contiguous_run_features(low_mask)
    high_runs = contiguous_run_features(high_mask)
    bins = np.histogram(atom_plddts, bins=[0, 50, 70, 90, 101])[0].astype(float)
    probs = bins / bins.sum() if bins.sum() else np.zeros_like(bins)
    entropy = -np.sum(np.where(probs > 0, probs * np.log2(probs), 0.0))
    transitions = np.mean(low_mask[1:] != low_mask[:-1]) if atom_plddts.size > 1 else 0.0
    return {
        "plddt_atom_std": float(np.std(atom_plddts)),
        "plddt_atom_q10": float(np.quantile(atom_plddts, 0.1)),
        "plddt_atom_q90": float(np.quantile(atom_plddts, 0.9)),
        "plddt_low_run_count": low_runs[0],
        "plddt_low_run_max": low_runs[1],
        "plddt_low_run_mean": low_runs[2],
        "plddt_high_run_count": high_runs[0],
        "plddt_high_run_max": high_runs[1],
        "plddt_high_run_mean": high_runs[2],
        "plddt_state_entropy": float(entropy),
        "plddt_low_transition_rate": float(transitions),
    }


def extract_local_features(conf_path: Path) -> dict[str, float]:
    with conf_path.open() as handle:
        obj = json.load(handle)
    atom_plddts = np.array(obj.get("atom_plddts", []), dtype=float)
    pae = np.array(obj.get("pae", []), dtype=float)
    features: dict[str, float] = {}
    features.update(plddt_local_features(atom_plddts))
    features.update(pae_local_features(pae))
    return features


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["tier"] = pd.to_numeric(df["tier"], errors="coerce").astype("Int64").astype("string")
    df = df[df["tier"].isin(["1", "2", "3", "4"])].copy()
    for col in [
        "manifest_sequence_length",
        "plddt_lenbin_z",
        "pae_lenbin_z",
        "disorder_lenbin_z",
        "sample_plddt_mean_std",
        "sample_pae_mean_std",
        "top_ptm",
        "top_ranking_score",
        "top_fraction_disordered",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["length_bin"] = pd.cut(
        df["manifest_sequence_length"],
        bins=[-1, 300, 800, float("inf")],
        labels=["short", "medium", "long"],
        right=False,
    )
    df["is_tier4"] = (df["tier"] == "4").astype(int)
    df["is_non_idr"] = (df["top_fraction_disordered"] < 0.8).astype(int)
    df["log_length"] = np.log10(df["manifest_sequence_length"])
    return df


def local_feature_table(df: pd.DataFrame, results_dir: Path, max_confidence_bytes: int) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        conf_path = results_dir / row["protein"] / row["run_name"] / f"{row['run_name']}_confidences.json"
        out = {"protein": row["protein"], "run_name": row["run_name"]}
        if not conf_path.exists():
            rows.append(out)
            continue
        if max_confidence_bytes and conf_path.stat().st_size > max_confidence_bytes:
            rows.append(out)
            continue
        out.update(extract_local_features(conf_path))
        rows.append(out)
    return pd.DataFrame(rows)


def base_feature_cols() -> list[str]:
    return [
        "log_length",
        "plddt_lenbin_z",
        "pae_lenbin_z",
        "disorder_lenbin_z",
        "sample_plddt_mean_std",
        "sample_pae_mean_std",
        "top_ptm",
        "top_ranking_score",
    ]


def local_feature_cols(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in [
            "plddt_atom_std",
            "plddt_atom_q10",
            "plddt_atom_q90",
            "plddt_low_run_count",
            "plddt_low_run_max",
            "plddt_low_run_mean",
            "plddt_high_run_count",
            "plddt_high_run_max",
            "plddt_high_run_mean",
            "plddt_state_entropy",
            "plddt_low_transition_rate",
            "pae_std",
            "pae_q90",
            "pae_low_frac_lt5",
            "pae_high_frac_gt20",
            "pae_row_mean_std",
            "pae_row_mean_range",
            "pae_diag_mean",
            "pae_far_mean",
            "pae_far_minus_diag",
            "pae_row_low_run_count",
            "pae_row_low_run_max",
            "pae_row_high_run_count",
            "pae_row_high_run_max",
        ]
        if c in df.columns
    ]


def evaluate_binary_model(df: pd.DataFrame, features: list[str], subgroup_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.dropna(subset=["is_tier4"]).copy()
    x = work[features]
    y = work["is_tier4"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "logreg": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000)),
            ]
        ),
        "rf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(n_estimators=400, random_state=42)),
            ]
        ),
    }

    metric_rows = []
    importance_rows = []
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    for name, model in models.items():
        probs = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
        metric_rows.append(
            {
                "subgroup": subgroup_name,
                "model": name,
                "n": len(work),
                "tier4_frac": float(np.mean(y)),
                "roc_auc_cv": roc_auc_score(y, probs),
                "ap_cv": average_precision_score(y, probs),
            }
        )

        model.fit(x_train, y_train)
        if name == "rf":
            est = model.named_steps["model"]
            for feature, value in zip(features, est.feature_importances_):
                importance_rows.append(
                    {
                        "subgroup": subgroup_name,
                        "model": "rf_builtin",
                        "feature": feature,
                        "importance_mean": float(value),
                    }
                )

        perm = permutation_importance(
            model,
            x_test,
            y_test,
            scoring="roc_auc",
            n_repeats=15,
            random_state=42,
        )
        for feature, mean_imp, std_imp in zip(features, perm.importances_mean, perm.importances_std):
            importance_rows.append(
                {
                    "subgroup": subgroup_name,
                    "model": f"{name}_permutation",
                    "feature": feature,
                    "importance_mean": float(mean_imp),
                    "importance_std": float(std_imp),
                }
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(importance_rows)


def run_subgroup_models(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_frames = []
    importance_frames = []

    groups = {
        "all": df,
        "short": df[df["length_bin"] == "short"],
        "medium": df[df["length_bin"] == "medium"],
        "long": df[df["length_bin"] == "long"],
        "non_idr": df[df["top_fraction_disordered"] < 0.8],
    }
    for name, sub in groups.items():
        if sub["is_tier4"].nunique() < 2 or len(sub) < 60:
            continue
        metrics, importances = evaluate_binary_model(sub, features, name)
        metric_frames.append(metrics)
        importance_frames.append(importances)
    return pd.concat(metric_frames, ignore_index=True), pd.concat(importance_frames, ignore_index=True)


def choose_k(x: np.ndarray, min_k: int, max_k: int) -> tuple[int, pd.DataFrame]:
    rows = []
    best_k = min_k
    best_score = -1.0
    upper = min(max_k, max(min_k, len(x) - 1))
    for k in range(min_k, upper + 1):
        model = KMeans(n_clusters=k, n_init=25, random_state=42)
        labels = model.fit_predict(x)
        score = silhouette_score(x, labels)
        rows.append({"k": k, "silhouette_score": score, "inertia": model.inertia_})
        if score > best_score:
            best_score = score
            best_k = k
    return best_k, pd.DataFrame(rows)


def scatter_plot(df: pd.DataFrame, xcol: str, ycol: str, color_col: str, palette: dict[str, str], output: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.6))
    for key, sub in df.groupby(color_col):
        ax.scatter(
            sub[xcol],
            sub[ycol],
            s=22,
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


def cluster_enrichment(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    cluster_sizes = df.groupby("cluster").size()
    tier_sizes = df.groupby("tier").size()
    rows = []
    for cluster, sub in df.groupby("cluster"):
        for tier in ["1", "2", "3", "4"]:
            obs = int((sub["tier"] == tier).sum())
            cluster_n = int(cluster_sizes.loc[cluster])
            tier_n = int(tier_sizes.loc[tier])
            rows.append(
                {
                    "cluster": cluster,
                    "tier": tier,
                    "observed_n": obs,
                    "cluster_n": cluster_n,
                    "observed_frac_within_cluster": obs / cluster_n,
                    "background_tier_frac": tier_n / total,
                    "enrichment_ratio": (obs / cluster_n) / (tier_n / total),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary = load_summary(Path(args.summary_tsv))
    local = local_feature_table(summary, Path(args.results_dir), args.max_confidence_bytes)
    merged = summary.merge(local, on=["protein", "run_name"], how="left")
    merged.to_csv(outdir / "af3_local_feature_table.tsv", sep="\t", index=False)

    features = base_feature_cols() + local_feature_cols(merged)
    model_df = merged.copy()
    metrics, importances = run_subgroup_models(model_df, features)
    metrics.to_csv(outdir / "tier4_vs_rest_model_metrics.tsv", sep="\t", index=False)
    importances.sort_values(["subgroup", "model", "importance_mean"], ascending=[True, True, False]).to_csv(
        outdir / "tier4_vs_rest_feature_importance.tsv",
        sep="\t",
        index=False,
    )

    cluster_df = merged.dropna(subset=["is_tier4"]).copy()
    cluster_df = cluster_df.dropna(subset=["plddt_lenbin_z", "pae_lenbin_z", "disorder_lenbin_z", "top_ptm"]).copy()
    x = cluster_df[features].copy()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(imputer.fit_transform(x))

    best_k, k_table = choose_k(x_scaled, args.min_k, args.max_k)
    kmeans = KMeans(n_clusters=best_k, n_init=25, random_state=42)
    cluster_df["cluster"] = kmeans.fit_predict(x_scaled).astype(str)
    k_table.to_csv(outdir / "local_feature_k_selection.tsv", sep="\t", index=False)
    cluster_enrichment(cluster_df).to_csv(outdir / "local_feature_cluster_tier_enrichment.tsv", sep="\t", index=False)
    cluster_df.to_csv(outdir / "local_feature_cluster_assignments.tsv", sep="\t", index=False)

    pca = PCA(n_components=2, random_state=42)
    pca_xy = pca.fit_transform(x_scaled)
    tsne_xy = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=min(30, max(5, len(cluster_df) // 50)),
        random_state=42,
    ).fit_transform(x_scaled)
    cluster_df["pca1"] = pca_xy[:, 0]
    cluster_df["pca2"] = pca_xy[:, 1]
    cluster_df["manifold1"] = tsne_xy[:, 0]
    cluster_df["manifold2"] = tsne_xy[:, 1]
    cluster_df.to_csv(outdir / "local_feature_cluster_assignments.tsv", sep="\t", index=False)

    cluster_palette = {str(i): CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in sorted(cluster_df["cluster"].astype(int).unique())}
    scatter_plot(cluster_df, "pca1", "pca2", "tier", TIER_COLORS, outdir / "local_feature_pca_by_tier.png", "Local-Feature PCA by Tier")
    scatter_plot(cluster_df, "pca1", "pca2", "cluster", cluster_palette, outdir / "local_feature_pca_by_cluster.png", "Local-Feature PCA by Cluster")
    scatter_plot(cluster_df, "manifold1", "manifold2", "tier", TIER_COLORS, outdir / "local_feature_tsne_by_tier.png", "Local-Feature TSNE by Tier")
    scatter_plot(cluster_df, "manifold1", "manifold2", "cluster", cluster_palette, outdir / "local_feature_tsne_by_cluster.png", "Local-Feature TSNE by Cluster")

    print(f"Extracted local features for {len(local)} proteins")
    print(f"Model feature count: {len(features)}")
    print(f"Selected clustering k={best_k}")
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
