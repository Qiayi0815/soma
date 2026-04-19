#!/usr/bin/env python3
"""Tier / continuous correlation analysis of AF3 features against three prediction
correlation sources:

  * `pretrain_r`   — MESA Olink<->SomaScan correlation (symmetric across directions).
  * `nature2023_r` — Nature 2023 ST6 Iceland `olink_nonnorm_corr` (symmetric).
  * `posttrain_r`  — Direction-specific post-training correlation (asymmetric).
                     Tiers come pre-assigned in the shipped `tiers` column of
                     `olink3k_soma5k.tsv` / `soma5k_olink3k (1).tsv`.

For each (scope x correlation source):
  - Assign tiers (re-binned at 0.1/0.4/0.7 for symmetric sources; shipped as-is
    for posttrain_r).
  - Violin plots per feature, overall and stratified by length bin.
  - One-way ANOVA + Kruskal-Wallis across tiers.
  - Pearson + Spearman of feature vs continuous correlation value, overall
    and stratified by length bin.
  - Scatter panels (2x2: all + 3 length bins) per feature.
  - Final consolidated summary TSV covering every feature tested.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path("/Library/Camille/soma")
sys.path.insert(0, str(REPO_ROOT / ".pydeps"))

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


MERGE_DIR = REPO_ROOT / "results" / "nature2023_st6_merge"
SUMMARY_TSV = REPO_ROOT / "batch_results" / "af3_summary.tsv"
OUT_ROOT = REPO_ROOT / "results" / "correlation_tier_af3_features_0419"

MERGED_TABLE = MERGE_DIR / "olink3k_soma5k_min_olink_nonnorm_pval.tsv"  # symmetric sources
DIRECTION_TABLES = {
    "olink3k_to_soma5k": REPO_ROOT / "olink3k_soma5k.tsv",
    "soma5k_to_olink3k": REPO_ROOT / "soma5k_olink3k (1).tsv",
}

TIER_EDGES = [float("-inf"), 0.1, 0.4, 0.7, float("inf")]
TIER_LABELS = [4, 3, 2, 1]
TIER_ORDER = [1, 2, 3, 4]
TIER_COLORS = {
    1: "#1b5e20",
    2: "#1565c0",
    3: "#ef6c00",
    4: "#b71c1c",
}

IMPORTANT_FEATURES = [
    "top_ranking_score",
    "top_ptm",
    "top_fraction_disordered",
    "top_plddt_mean",
    "top_plddt_frac_ge_90",
    "top_plddt_frac_lt_50",
    "top_pae_mean",
    "sample_plddt_mean_std",
    "sample_pae_mean_std",
    "softness_proxy",
    "rigidity_proxy",
]

LENGTH_BINS = ["short", "medium", "long"]
LENGTH_LABELS = {
    "short": "Short (<300 aa)",
    "medium": "Medium (300-799 aa)",
    "long": "Long (>=800 aa)",
}


def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_TSV, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip()
    df["manifest_sequence_length"] = pd.to_numeric(df["manifest_sequence_length"], errors="coerce")
    df["length_bin"] = pd.cut(
        df["manifest_sequence_length"],
        bins=[-1, 300, 800, float("inf")],
        labels=LENGTH_BINS,
        right=False,
    )
    return df.drop(columns=["tier"], errors="ignore")


def assign_tier(series: pd.Series) -> pd.Series:
    return pd.cut(series, bins=TIER_EDGES, labels=TIER_LABELS, right=False, include_lowest=True).astype("Int64")


def available_features(df: pd.DataFrame) -> list[str]:
    out = []
    for col in IMPORTANT_FEATURES:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            out.append(col)
    return out


def build_source_frame_symmetric(column: str) -> pd.DataFrame:
    """Return protein, tier, corr_value using rebinning of the continuous correlation."""
    df = pd.read_csv(MERGED_TABLE, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip().str.strip('"')
    df[column] = pd.to_numeric(df[column], errors="coerce")
    work = df[["protein", column]].dropna(subset=[column]).copy()
    work["tier"] = assign_tier(work[column])
    work = work.rename(columns={column: "corr_value"})
    return work


def build_source_frame_directional_tier(direction_tsv: Path) -> pd.DataFrame:
    """Return protein + tier from the shipped `tiers` column. No continuous value."""
    df = pd.read_csv(direction_tsv, sep="\t")
    df.columns = [c.strip('"') for c in df.columns]
    df["protein"] = df["protein"].astype(str).str.strip().str.strip('"')
    df["tier"] = pd.to_numeric(df["tiers"], errors="coerce").astype("Int64")
    work = df[["protein", "tier"]].dropna(subset=["tier"]).copy()
    return work[work["tier"].isin(TIER_ORDER)]


TIER_PAIRS = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]


def significance_stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def pvalue_to_fmt(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.3f}"


def draw_violin(ax: plt.Axes, plot_df: pd.DataFrame, feature: str, title: str | None) -> None:
    grouped = [plot_df.loc[plot_df["tier"] == t, feature].dropna().to_numpy() for t in TIER_ORDER]
    counts = [len(g) for g in grouped]
    if not any(counts):
        ax.set_title(title or "")
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    positions = [t for t, g in zip(TIER_ORDER, grouped) if len(g)]
    data = [g for g in grouped if len(g)]
    parts = ax.violinplot(data, positions=positions, widths=0.8, showmeans=False, showmedians=True, showextrema=False)
    for body, pos in zip(parts["bodies"], positions):
        body.set_facecolor(TIER_COLORS[pos])
        body.set_edgecolor(TIER_COLORS[pos])
        body.set_alpha(0.55)
    parts["cmedians"].set_color("#111111")
    parts["cmedians"].set_linewidth(1.2)
    ax.set_xticks(TIER_ORDER, [f"T{t}\nn={c}" for t, c in zip(TIER_ORDER, counts)])
    ax.set_xlabel("Tier")
    ax.set_ylabel(feature)

    omnibus = tier_tests(plot_df, feature)
    pairwise = pairwise_tier_tests(plot_df, feature)

    annotate_significance_brackets(ax, data, positions, pairwise)

    header_bits = []
    if np.isfinite(omnibus["anova_p"]):
        header_bits.append(f"ANOVA p={pvalue_to_fmt(omnibus['anova_p'])}")
    if np.isfinite(omnibus["kruskal_p"]):
        header_bits.append(f"KW p={pvalue_to_fmt(omnibus['kruskal_p'])}")
    header = "  |  ".join(header_bits)
    full_title = title or ""
    if header:
        full_title = f"{full_title}\n{header}" if full_title else header
    if full_title:
        ax.set_title(full_title, fontsize=10)
    ax.grid(axis="y", alpha=0.25)


def annotate_significance_brackets(ax: plt.Axes, data: list[np.ndarray], positions: list[int], pairwise: list[dict]) -> None:
    """Draw brackets + stars for adjacent-tier pairs (1-2, 2-3, 3-4) using Mann-Whitney
    Bonferroni-corrected p-values, so the violin panel itself shows which adjacent-tier
    differences survive correction."""
    if not data:
        return
    flat = np.concatenate([d for d in data if len(d)])
    if not len(flat):
        return
    y_max = float(np.nanmax(flat))
    y_min = float(np.nanmin(flat))
    span = y_max - y_min if y_max > y_min else abs(y_max) + 1.0
    step = span * 0.08
    ymin_plot, ymax_plot = ax.get_ylim()
    bracket_y = max(y_max, ymax_plot) + step * 0.5

    by_pair = {(r["tier_a"], r["tier_b"]): r for r in pairwise}
    adjacent_pairs = [(1, 2), (2, 3), (3, 4)]
    for i, (a, b) in enumerate(adjacent_pairs):
        if a not in positions or b not in positions:
            continue
        rec = by_pair.get((a, b))
        if rec is None:
            continue
        p = rec.get("mwu_bonf_p")
        if p is None or not np.isfinite(p):
            continue
        stars = significance_stars(p)
        y = bracket_y + step * i
        ax.plot([a, a, b, b], [y, y + step * 0.2, y + step * 0.2, y], color="#444444", lw=0.9)
        ax.text((a + b) / 2, y + step * 0.3, stars, ha="center", va="bottom", fontsize=9, color="#222222")

    ax.set_ylim(ymin_plot, bracket_y + step * (len(adjacent_pairs) + 0.8))


def draw_scatter_continuous(ax: plt.Axes, plot_df: pd.DataFrame, feature: str, corr_label: str, title: str | None) -> None:
    x = plot_df["corr_value"].to_numpy()
    y = plot_df[feature].to_numpy()
    colors = [TIER_COLORS[int(t)] if pd.notna(t) else "#888888" for t in plot_df["tier"].to_numpy()]
    ax.scatter(x, y, s=14, alpha=0.55, c=colors, edgecolors="none")
    if len(x) >= 3 and np.std(x) > 0 and np.std(y) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(np.nanmin(x), np.nanmax(x), 50)
        ax.plot(xs, slope * xs + intercept, color="#111111", linewidth=1.0, alpha=0.8)
    for edge in [0.1, 0.4, 0.7]:
        ax.axvline(edge, color="#555555", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_xlabel(corr_label)
    ax.set_ylabel(feature)
    if title:
        ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)


def tier_tests(plot_df: pd.DataFrame, feature: str) -> dict:
    groups = [plot_df.loc[plot_df["tier"] == t, feature].dropna().to_numpy() for t in TIER_ORDER]
    groups = [g for g in groups if len(g) >= 2]
    result = {
        "anova_f": np.nan,
        "anova_p": np.nan,
        "kruskal_h": np.nan,
        "kruskal_p": np.nan,
        "tiers_used_for_tests": len(groups),
    }
    if len(groups) >= 2:
        try:
            f = stats.f_oneway(*groups)
            result["anova_f"] = float(f.statistic)
            result["anova_p"] = float(f.pvalue)
        except Exception:
            pass
        try:
            k = stats.kruskal(*groups)
            result["kruskal_h"] = float(k.statistic)
            result["kruskal_p"] = float(k.pvalue)
        except Exception:
            pass
    return result


def pairwise_tier_tests(plot_df: pd.DataFrame, feature: str) -> list[dict]:
    """Pairwise between-tier comparisons. Parametric: Tukey HSD (family-wise corrected).
    Non-parametric: Mann-Whitney U with Bonferroni correction across the 6 pairs."""
    group_values = {t: plot_df.loc[plot_df["tier"] == t, feature].dropna().to_numpy() for t in TIER_ORDER}
    usable = [t for t in TIER_ORDER if len(group_values[t]) >= 2]
    rows: list[dict] = []

    tukey_mat = None
    if len(usable) >= 2:
        try:
            tukey_res = stats.tukey_hsd(*[group_values[t] for t in usable])
            tukey_mat = {
                (usable[i], usable[j]): float(tukey_res.pvalue[i, j])
                for i in range(len(usable)) for j in range(len(usable))
            }
        except Exception:
            tukey_mat = None

    n_pairs_tested = sum(1 for a, b in TIER_PAIRS if a in usable and b in usable)
    for a, b in TIER_PAIRS:
        row = {
            "tier_a": a,
            "tier_b": b,
            "n_a": int(len(group_values[a])),
            "n_b": int(len(group_values[b])),
            "tukey_p": np.nan,
            "mwu_u": np.nan,
            "mwu_p": np.nan,
            "mwu_bonf_p": np.nan,
            "mwu_bonf_stars": "",
            "median_a": float(np.median(group_values[a])) if len(group_values[a]) else np.nan,
            "median_b": float(np.median(group_values[b])) if len(group_values[b]) else np.nan,
        }
        if a in usable and b in usable:
            if tukey_mat is not None:
                row["tukey_p"] = tukey_mat.get((a, b), np.nan)
            try:
                u = stats.mannwhitneyu(group_values[a], group_values[b], alternative="two-sided")
                row["mwu_u"] = float(u.statistic)
                row["mwu_p"] = float(u.pvalue)
                row["mwu_bonf_p"] = float(min(1.0, u.pvalue * max(1, n_pairs_tested)))
                row["mwu_bonf_stars"] = significance_stars(row["mwu_bonf_p"])
            except Exception:
                pass
        rows.append(row)
    return rows


def continuous_corr(plot_df: pd.DataFrame, feature: str) -> dict:
    sub = plot_df[[feature, "corr_value"]].dropna()
    out = {
        "n": int(len(sub)),
        "pearson_r": np.nan,
        "pearson_p": np.nan,
        "spearman_rho": np.nan,
        "spearman_p": np.nan,
    }
    if len(sub) >= 3 and sub[feature].nunique() > 1 and sub["corr_value"].nunique() > 1:
        pr = stats.pearsonr(sub["corr_value"], sub[feature])
        sr = stats.spearmanr(sub["corr_value"], sub[feature])
        out["pearson_r"] = float(pr.statistic)
        out["pearson_p"] = float(pr.pvalue)
        out["spearman_rho"] = float(sr.statistic)
        out["spearman_p"] = float(sr.pvalue)
    return out


def tier_count_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["tier"].value_counts().reindex(TIER_ORDER, fill_value=0).astype(int)
    rows = []
    for t in TIER_ORDER:
        rows.append({"tier": int(t), "n_overall": int(counts.loc[t])})
        for lb in LENGTH_BINS:
            n = int(((df["tier"] == t) & (df["length_bin"] == lb)).sum())
            rows[-1][f"n_{lb}"] = n
    return pd.DataFrame(rows)


def violin_panel(df: pd.DataFrame, feature: str, out_path: Path, label: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    draw_violin(axes[0, 0], df, feature, title=f"all ({label})")
    for ax, lb in zip(axes.flat[1:], LENGTH_BINS):
        sub = df[df["length_bin"] == lb]
        draw_violin(ax, sub, feature, title=LENGTH_LABELS[lb])
    fig.suptitle(f"{feature} by tier — overall + length strata", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def continuous_panel(df: pd.DataFrame, feature: str, corr_label: str, label: str, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    draw_scatter_continuous(axes[0, 0], df, feature, corr_label, title=f"all ({label})")
    for ax, lb in zip(axes.flat[1:], LENGTH_BINS):
        sub = df[df["length_bin"] == lb]
        draw_scatter_continuous(ax, sub, feature, corr_label, title=LENGTH_LABELS[lb])
    fig.suptitle(f"Continuous: {feature} vs {corr_label}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze_scope(
    summary_df: pd.DataFrame,
    source_frame: pd.DataFrame,
    scope: str,
    source_key: str,
    corr_label: str,
) -> pd.DataFrame:
    combined = summary_df.merge(source_frame, on="protein", how="inner")
    has_continuous = "corr_value" in combined.columns

    out_dir = OUT_ROOT / scope / source_key
    violin_dir = out_dir / "violin_plots_by_tier_and_length"
    violin_dir.mkdir(parents=True, exist_ok=True)
    scatter_dir = out_dir / "scatter_continuous_by_length"
    if has_continuous:
        scatter_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(out_dir / "tier_assignments_with_features.tsv", sep="\t", index=False)
    tier_count_table(combined).to_csv(out_dir / "tier_counts.tsv", sep="\t", index=False)

    rows: list[dict] = []
    pairwise_rows: list[dict] = []

    def record_pairwise(feature: str, length_bin: str, sub_df: pd.DataFrame) -> None:
        for rec in pairwise_tier_tests(sub_df, feature):
            pairwise_rows.append({
                "scope": scope,
                "source": source_key,
                "source_label": corr_label,
                "feature": feature,
                "length_bin": length_bin,
                **rec,
            })

    for feature in available_features(combined):
        feat_df = combined.dropna(subset=[feature, "tier"]).copy()
        feat_df[feature] = pd.to_numeric(feat_df[feature], errors="coerce")

        violin_panel(feat_df, feature, violin_dir / f"{feature}_violin_by_tier_length.png", corr_label)
        if has_continuous:
            continuous_panel(combined.dropna(subset=[feature, "corr_value"]), feature, corr_label,
                             corr_label, scatter_dir / f"{feature}_continuous_by_length.png")

        overall_tier = tier_tests(feat_df, feature)
        overall_cont = continuous_corr(combined, feature) if has_continuous else {
            "n": int(feat_df[feature].notna().sum()),
            "pearson_r": np.nan, "pearson_p": np.nan,
            "spearman_rho": np.nan, "spearman_p": np.nan,
        }
        rows.append({
            "scope": scope,
            "source": source_key,
            "source_label": corr_label,
            "feature": feature,
            "length_bin": "all",
            "n": int(feat_df[feature].notna().sum()),
            **overall_tier,
            **overall_cont,
        })
        record_pairwise(feature, "all", feat_df)

        for lb in LENGTH_BINS:
            sub = feat_df[feat_df["length_bin"] == lb]
            tier_row = tier_tests(sub, feature)
            cont_row = continuous_corr(combined[combined["length_bin"] == lb], feature) if has_continuous else {
                "n": int(sub[feature].notna().sum()),
                "pearson_r": np.nan, "pearson_p": np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan,
            }
            rows.append({
                "scope": scope,
                "source": source_key,
                "source_label": corr_label,
                "feature": feature,
                "length_bin": lb,
                "n": int(sub[feature].notna().sum()),
                **tier_row,
                **cont_row,
            })
            record_pairwise(feature, lb, sub)

    summary_df_out = pd.DataFrame(rows)
    summary_df_out.to_csv(out_dir / "feature_statistics.tsv", sep="\t", index=False)
    pairwise_df = pd.DataFrame(pairwise_rows)
    pairwise_df.to_csv(out_dir / "pairwise_tier_tests.tsv", sep="\t", index=False)
    print(f"  wrote {len(summary_df_out)} feature-level rows + {len(pairwise_df)} pairwise rows -> {out_dir}")
    return summary_df_out, pairwise_df


STRUCTURAL_FEATURES = {
    "top_ptm", "top_fraction_disordered", "top_plddt_mean",
    "top_plddt_frac_ge_90", "top_plddt_frac_lt_50", "top_pae_mean",
    "softness_proxy", "rigidity_proxy",
}
VARIABILITY_FEATURES = {
    "sample_plddt_mean_std", "sample_pae_mean_std", "top_ranking_score",
}


def plot_pattern_overview(all_pairwise: list[pd.DataFrame]) -> None:
    """Produce two summary figures that visualize the finding:
    (1) A grid of heatmaps -log10(Bonf-MWU-p) across tier pairs x features, per scope/source.
    (2) A grouped bar chart comparing max -log10(p) across pairs for structural vs variability features.
    """
    df = pd.concat(all_pairwise, ignore_index=True)
    df = df[df["length_bin"] == "all"].copy()
    if df.empty:
        return
    df["pair"] = df["tier_a"].astype(str) + "v" + df["tier_b"].astype(str)
    df["neglog10_p"] = -np.log10(df["mwu_bonf_p"].clip(lower=1e-300))

    pair_order = ["1v2", "2v3", "3v4", "1v3", "2v4", "1v4"]
    feature_order = [
        "top_plddt_mean", "top_plddt_frac_ge_90", "top_plddt_frac_lt_50",
        "top_fraction_disordered", "top_pae_mean", "top_ptm",
        "softness_proxy", "rigidity_proxy",
        "top_ranking_score", "sample_plddt_mean_std", "sample_pae_mean_std",
    ]

    scope_source_pairs = df[["scope", "source"]].drop_duplicates().values.tolist()
    n = len(scope_source_pairs)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 8, nrows * 5.5), squeeze=False)
    for ax, (scope, source) in zip(axes.flat, scope_source_pairs):
        sub = df[(df["scope"] == scope) & (df["source"] == source)]
        mat = sub.pivot_table(index="feature", columns="pair", values="neglog10_p", aggfunc="first")
        mat = mat.reindex(index=feature_order, columns=pair_order)
        stars = sub.pivot_table(index="feature", columns="pair", values="mwu_bonf_stars", aggfunc="first").reindex(index=feature_order, columns=pair_order)
        im = ax.imshow(mat.values, cmap="viridis", vmin=0, vmax=8, aspect="auto")
        ax.set_xticks(range(len(pair_order)), pair_order)
        ax.set_yticks(range(len(feature_order)), feature_order)
        for i in range(len(feature_order)):
            for j in range(len(pair_order)):
                v = mat.values[i, j]
                txt = stars.values[i, j] if pd.notna(stars.values[i, j]) else ""
                color = "white" if (pd.isna(v) or v < 4) else "black"
                ax.text(j, i, txt if isinstance(txt, str) else "", ha="center", va="center",
                        color=color, fontsize=9)
        ax.set_title(f"{scope} / {source}", fontsize=11)
        ax.axvline(2.5, color="#ffffff", linewidth=1.2, alpha=0.7)
        ax.set_xlabel("Tier pair  (adjacent | skip-one | extreme)")
        fig.colorbar(im, ax=ax, shrink=0.8, label="-log10(Bonf MWU p)")
    for ax in axes.flat[n:]:
        ax.axis("off")
    fig.suptitle(
        "Pairwise tier separation (MWU, Bonferroni). Stars: *** p<0.001, ** p<0.01, * p<0.05, ns otherwise.\n"
        "Columns left of the white line are adjacent tiers; columns 2v4 and 1v4 are extreme comparisons.",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_ROOT / "pairwise_significance_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: max -log10 p per feature, split by source, grouped by structural/variability.
    agg = df.groupby(["source", "feature"], as_index=False)["neglog10_p"].max()
    agg["group"] = agg["feature"].apply(
        lambda f: "structural" if f in STRUCTURAL_FEATURES else ("variability/ranking" if f in VARIABILITY_FEATURES else "other")
    )
    sources = ["pretrain_r", "nature2023_r", "posttrain_tier"]
    fig, axes = plt.subplots(1, len(sources), figsize=(5 * len(sources), 6), sharey=True)
    for ax, src in zip(axes, sources):
        sub = agg[agg["source"] == src].copy()
        if sub.empty:
            ax.set_title(f"{src} (no data)")
            continue
        sub["_order_group"] = sub["group"].map({"structural": 0, "variability/ranking": 1, "other": 2})
        sub = sub.sort_values(["_order_group", "neglog10_p"], ascending=[True, False])
        colors = sub["group"].map({"structural": "#1565c0", "variability/ranking": "#b71c1c", "other": "#888888"})
        ax.barh(sub["feature"], sub["neglog10_p"], color=colors, edgecolor="none")
        ax.axvline(-np.log10(0.05), color="#ef6c00", linestyle="--", linewidth=0.8, label="p=0.05")
        ax.axvline(-np.log10(0.001), color="#b71c1c", linestyle="--", linewidth=0.8, label="p=0.001")
        ax.set_xlabel("max -log10(Bonf MWU p) across 6 tier pairs")
        ax.set_title(src)
        ax.invert_yaxis()
        if src == sources[0]:
            ax.legend(loc="lower right", fontsize=8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc="#1565c0"),
        plt.Rectangle((0, 0), 1, 1, fc="#b71c1c"),
    ]
    fig.suptitle("Per-feature best tier separation: structural features dominate the signal", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.legend(handles, ["structural", "variability / ranking"], loc="lower center", ncol=2, fontsize=10,
               bbox_to_anchor=(0.5, -0.02))
    fig.savefig(OUT_ROOT / "feature_max_significance_barchart.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: mean |effect| per pair: how strongly does each tier pair separate, averaged across structural features?
    struct = df[df["feature"].isin(STRUCTURAL_FEATURES)].copy()
    struct_mean = struct.groupby(["source", "pair"], as_index=False)["neglog10_p"].mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    bar_w = 0.25
    src_list = [s for s in sources if s in struct_mean["source"].unique()]
    pair_positions = np.arange(len(pair_order))
    for i, src in enumerate(src_list):
        vals = struct_mean[struct_mean["source"] == src].set_index("pair").reindex(pair_order)["neglog10_p"].values
        ax.bar(pair_positions + i * bar_w, vals, width=bar_w, label=src)
    ax.axhline(-np.log10(0.05), color="#ef6c00", linestyle="--", linewidth=0.8, label="p=0.05")
    ax.axvspan(-0.5, 2.5, color="#f0f0f0", alpha=0.4, zorder=0)
    ax.text(1.0, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1, "adjacent", ha="center", fontsize=9, alpha=0.7)
    ax.text(4.5, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1, "extreme", ha="center", fontsize=9, alpha=0.7)
    ax.set_xticks(pair_positions + bar_w, pair_order)
    ax.set_xlabel("Tier pair")
    ax.set_ylabel("mean -log10(Bonf MWU p)  across 8 structural features")
    ax.set_title("Where the signal lives: extreme tier pairs dominate, adjacent ones are flat")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "tier_pair_signal_structural_only.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote pattern-overview figures under {OUT_ROOT}")


def main() -> None:
    # Clean previously-generated duplicate outputs so the tree matches the new layout.
    for stale in ["olink3k_to_soma5k", "soma5k_to_olink3k", "shared"]:
        pass  # keep manual cleanup off; overwriting files is fine, new tree diverges.

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_df = load_summary()
    all_stats: list[pd.DataFrame] = []
    all_pairwise: list[pd.DataFrame] = []

    # Symmetric sources -> analyze once under "shared" scope.
    sym_configs = [
        ("pretrain_r", "pretrain_r", "MESA pretrain_r"),
        ("nature2023_r", "nature2023_st6_min_nonnorm_pval__olink_nonnorm_corr", "Nature2023 olink_nonnorm_corr"),
    ]
    for source_key, column, label in sym_configs:
        print(f"[shared] source={source_key}")
        frame = build_source_frame_symmetric(column)
        stats_df, pw_df = analyze_scope(summary_df, frame, "shared", source_key, label)
        if not stats_df.empty:
            all_stats.append(stats_df)
            all_pairwise.append(pw_df)

    # Directional shipped tiers (no continuous value used).
    for direction, path in DIRECTION_TABLES.items():
        print(f"[{direction}] source=posttrain_tier")
        frame = build_source_frame_directional_tier(path)
        stats_df, pw_df = analyze_scope(summary_df, frame, direction, "posttrain_tier", "posttrain_tier (shipped)")
        if not stats_df.empty:
            all_stats.append(stats_df)
            all_pairwise.append(pw_df)

    if all_stats:
        plot_pattern_overview(all_pairwise)
        combined = pd.concat(all_stats, ignore_index=True)
        combined.to_csv(OUT_ROOT / "all_features_summary.tsv", sep="\t", index=False)
        overall = combined[combined["length_bin"] == "all"][
            ["scope", "source", "feature", "n",
             "anova_f", "anova_p", "kruskal_h", "kruskal_p",
             "pearson_r", "pearson_p", "spearman_rho", "spearman_p"]
        ]
        overall.to_csv(OUT_ROOT / "all_features_summary_overall.tsv", sep="\t", index=False)

        pairwise_all = pd.concat(all_pairwise, ignore_index=True)
        pairwise_all.to_csv(OUT_ROOT / "all_pairwise_tier_tests.tsv", sep="\t", index=False)
        pairwise_overall = pairwise_all[pairwise_all["length_bin"] == "all"].copy()
        pairwise_overall["pair"] = pairwise_overall["tier_a"].astype(str) + "v" + pairwise_overall["tier_b"].astype(str)
        pairwise_overall.to_csv(OUT_ROOT / "all_pairwise_tier_tests_overall.tsv", sep="\t", index=False)

        stars_wide = pairwise_overall.pivot_table(
            index=["scope", "source", "feature"],
            columns="pair",
            values="mwu_bonf_stars",
            aggfunc="first",
        ).reindex(columns=["1v2", "1v3", "1v4", "2v3", "2v4", "3v4"])
        stars_wide.to_csv(OUT_ROOT / "all_pairwise_tier_tests_stars_wide.tsv", sep="\t")

        print(f"\nCombined summary rows: {len(combined)}  (overall-only rows: {len(overall)})")
        print(f"Pairwise rows: {len(pairwise_all)}  (overall-only rows: {len(pairwise_overall)})")
        print(f"Outputs under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
