#!/usr/bin/env python3
"""Generate an AF3-feature-grouped MD + PDF report.

For every AF3 feature, the report shows violin panels from all four
(correlation source, direction) combinations side-by-side with the
ANOVA / Kruskal-Wallis omnibus p-values and the pairwise Bonferroni-MWU
stars. Includes upfront sections explaining the features, the correlation
sources, and the statistical methodology, plus the pattern-overview figures
at the end.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path("/Library/Camille/soma")
sys.path.insert(0, str(REPO_ROOT / ".pydeps"))

import pandas as pd
import numpy as np

RESULTS_ROOT = REPO_ROOT / "results" / "correlation_tier_af3_features_0419"
OUT_MD = RESULTS_ROOT / "af3_feature_report.md"
OUT_PDF = RESULTS_ROOT / "af3_feature_report.pdf"

# (scope, source, display label) - fixed order for the 2x2 grid in each feature section.
SOURCE_PANELS = [
    ("shared", "pretrain_r", "pretrain_r (MESA, symmetric)"),
    ("shared", "nature2023_r", "nature2023_r (Iceland ST6, symmetric)"),
    ("olink3k_to_soma5k", "posttrain_tier", "posttrain_tier (olink -> soma)"),
    ("soma5k_to_olink3k", "posttrain_tier", "posttrain_tier (soma -> olink)"),
]

FEATURE_ORDER = [
    "top_plddt_mean",
    "top_plddt_frac_ge_90",
    "top_plddt_frac_lt_50",
    "top_fraction_disordered",
    "top_pae_mean",
    "top_ptm",
    "softness_proxy",
    "rigidity_proxy",
    "top_ranking_score",
    "sample_plddt_mean_std",
    "sample_pae_mean_std",
]

FEATURE_DOCS: dict[str, dict[str, str]] = {
    "top_plddt_mean": {
        "title": "top_plddt_mean",
        "definition": (
            "Average **pLDDT** (per-residue predicted local distance difference test) over every residue "
            "in the model AF3 chose as its top prediction. pLDDT ranges 0–100 and is AF3's estimate "
            "of how well the predicted local backbone matches the true structure."
        ),
        "interpretation": "Higher = more residues that AF3 is locally confident about (well-defined fold).",
    },
    "top_plddt_frac_ge_90": {
        "title": "top_plddt_frac_ge_90",
        "definition": "Fraction of residues in the top model with pLDDT >= 90 (AF3's *very high* confidence band).",
        "interpretation": "Higher = more rigid, very-high-confidence core residues.",
    },
    "top_plddt_frac_lt_50": {
        "title": "top_plddt_frac_lt_50",
        "definition": "Fraction of residues in the top model with pLDDT < 50 (AF3's *low* confidence band).",
        "interpretation": "Higher = more residues that AF3 itself flags as uncertain / likely disordered.",
    },
    "top_fraction_disordered": {
        "title": "top_fraction_disordered",
        "definition": (
            "Fraction of residues AF3 classifies as disordered in the top model using the pLDDT-based "
            "disorder call (standard AF3 output column)."
        ),
        "interpretation": "Higher = more intrinsic disorder.",
    },
    "top_pae_mean": {
        "title": "top_pae_mean",
        "definition": (
            "Mean of the **PAE** (Predicted Aligned Error) matrix for the top model. PAE measures the "
            "expected distance error (in Å) between any two residues after aligning one to the other's "
            "local frame — the smaller, the more reliable the long-range geometry."
        ),
        "interpretation": "Lower = more confident global topology and inter-domain arrangement.",
    },
    "top_ptm": {
        "title": "top_ptm",
        "definition": (
            "**pTM** (predicted TM-score) for the top model — AF3's scalar estimate of overall fold "
            "correctness on a 0–1 scale."
        ),
        "interpretation": "Higher = more reliable whole-protein topology.",
    },
    "softness_proxy": {
        "title": "softness_proxy  (derived)",
        "definition": (
            "Composite combining the disordered / low-confidence / run-to-run-variability signals:\n\n"
            "`softness_proxy = top_fraction_disordered + top_plddt_frac_lt_50 "
            "+ sample_plddt_mean_std / 10 + sample_pae_mean_std / 10`."
        ),
        "interpretation": "Higher = softer, less resolvable protein.",
    },
    "rigidity_proxy": {
        "title": "rigidity_proxy  (derived)",
        "definition": (
            "Composite combining high-confidence core fraction, fold reliability, and lack of disorder:\n\n"
            "`rigidity_proxy = top_plddt_frac_ge_90 + top_plddt_frac_ge_70 + top_ptm "
            "- top_fraction_disordered - top_plddt_frac_lt_50 - top_pae_mean / 31`."
        ),
        "interpretation": "Higher = more ordered, rigid core.",
    },
    "top_ranking_score": {
        "title": "top_ranking_score",
        "definition": (
            "AF3's internal composite that it uses to pick which of its 5 sampled models to report as "
            "the top. Combines pTM and other confidence signals."
        ),
        "interpretation": "Higher = AF3 is more internally confident about which model to return.",
    },
    "sample_plddt_mean_std": {
        "title": "sample_plddt_mean_std",
        "definition": (
            "Standard deviation of the per-sample mean pLDDT across the 5 AF3 random-seed samples "
            "for a given protein."
        ),
        "interpretation": "Higher = pLDDT is less reproducible run-to-run — a measure of *prediction noise*, not protein structure.",
    },
    "sample_pae_mean_std": {
        "title": "sample_pae_mean_std",
        "definition": "Standard deviation of the per-sample mean PAE across the 5 AF3 random-seed samples.",
        "interpretation": "Higher = global geometry is less reproducible across runs.",
    },
}

# Source documentation shown once near the top.
SOURCE_DOCS = [
    (
        "pretrain_r  (MESA; symmetric across directions)",
        "Pearson r between the Olink and SomaScan assays on the **MESA pre-training cohort**. "
        "Supplied in `olink3k_soma5k.tsv` / `soma5k_olink3k (1).tsv`. Because it is a simple "
        "Olink/SomaScan correlation, the value for a given protein is the **same in both directions** -- "
        "we analyse it once under `shared/`.  Tiers are re-binned on the fly at `r = 0.1 / 0.4 / 0.7`."
    ),
    (
        "nature2023_r  (Iceland ST6; symmetric)",
        "An **independent** pre-training-style correlation reported in Nature 2023 "
        "(Eldjarn *et al.*, *Large-scale plasma proteomics comparisons through genetics and disease associations*, "
        "<https://www.nature.com/articles/s41586-023-06563-x>). "
        "The paper correlates Olink Explore HT against SomaScan v4.1 on the **Icelandic deCODE dual-platform cohort** "
        "and ships the per-assay correlations in supplementary file **MOESM3 / Supplementary Table ST6**. "
        "Raw spreadsheet lives at `external_refs/nature_41586_2023_6563/41586_2023_6563_MOESM3_ESM.xlsx`, "
        "sheet `ST6_assay_correlations`. "
        "We align it to our protein list **by gene_name** (each row in ST6 is an Olink+SomaScan assay pair; "
        "when a gene has multiple assay pairs we keep the one with the smallest `olink_nonnorm_pval`, "
        "see `scripts/merge_nature2023_st6.py`), and the merged table is written to "
        "`results/nature2023_st6_merge/`. "
        "ST6 actually lists **two** Pearson r columns per pair:\n\n"
        "  - `olink_smpnorm_corr` -- SomaScan values are SMP-normalised (the vendor's recommended "
        "median-adjustment pipeline) before correlating with Olink.\n"
        "  - `olink_nonnorm_corr` -- SomaScan values are taken **without** SMP normalisation. The paper "
        "notes the median correlation is slightly higher without SMP.\n\n"
        "**We use `olink_nonnorm_corr`** because our downstream models are trained on non-SMP SomaScan "
        "values, which matches the `posttrain` pipeline we compare against. Symmetric across directions, "
        "so analysed once under `shared/`; tiers re-binned on the fly at `r = 0.1 / 0.4 / 0.7`."
    ),
    (
        "posttrain_tier  (shipped tiers; direction-specific)",
        "The **`tiers` column shipped directly** inside `olink3k_soma5k.tsv` and "
        "`soma5k_olink3k (1).tsv`. These reflect a post-training quality tiering done in the original "
        "pipeline (related to `posttrain_r` but not identical to a fixed-threshold rebinning). Because "
        "they are **direction-specific**, we analyse both `olink3k_to_soma5k` and `soma5k_to_olink3k` "
        "separately."
    ),
]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(RESULTS_ROOT / "all_features_summary_overall.tsv", sep="\t")
    summary_by_length = pd.read_csv(RESULTS_ROOT / "all_features_summary.tsv", sep="\t")
    pairwise = pd.read_csv(RESULTS_ROOT / "all_pairwise_tier_tests_overall.tsv", sep="\t")
    return summary, summary_by_length, pairwise


def fmt_p(p: float | str) -> str:
    try:
        v = float(p)
    except Exception:
        return "n/a"
    if not np.isfinite(v):
        return "n/a"
    if v < 1e-4:
        return f"{v:.1e}"
    return f"{v:.3f}"


def fmt_r(r: float | str) -> str:
    try:
        v = float(r)
    except Exception:
        return "--"
    if not np.isfinite(v):
        return "--"
    return f"{v:+.3f}"


# Only the two continuous sources carry a raw Pearson r / Spearman rho per protein.
CONTINUOUS_SOURCES = [
    ("shared", "pretrain_r", "pretrain_r (MESA)"),
    ("shared", "nature2023_r", "nature2023_r (Iceland ST6)"),
]
LENGTH_BINS = ["all", "short", "medium", "long"]


def pair_stars_row(pw: pd.DataFrame) -> str:
    """Return a short 'stars line' like '1v2 ns | 1v3 * | 1v4 *** | 2v3 ns | 2v4 ** | 3v4 ns'."""
    pairs_order = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    mapping = {(int(r.tier_a), int(r.tier_b)): r.mwu_bonf_stars for r in pw.itertuples()}
    return " | ".join(
        f"{a}v{b} **{mapping.get((a,b), 'n/a') or 'ns'}**" for a, b in pairs_order
    )


def rel_image(p: Path) -> str:
    """Return markdown-safe path (spaces encoded) relative to the MD file's directory."""
    return str(p.relative_to(RESULTS_ROOT).as_posix()).replace(" ", "%20")


def violin_path(scope: str, source: str, feature: str) -> Path:
    return RESULTS_ROOT / scope / source / "violin_plots_by_tier_and_length" / f"{feature}_violin_by_tier_length.png"


def scatter_path(scope: str, source: str, feature: str) -> Path:
    return RESULTS_ROOT / scope / source / "scatter_continuous_by_length" / f"{feature}_continuous_by_length.png"


# Only the two continuous sources have scatter plots; posttrain_tier is tier-only.
SCATTER_PANELS = [
    ("shared", "pretrain_r", "pretrain_r (MESA)"),
    ("shared", "nature2023_r", "nature2023_r (Iceland ST6)"),
]


def build_header() -> str:
    return (
        "---\n"
        "title: \"AF3 Feature Report: tier-based differentiation across three correlation sources\"\n"
        "geometry: margin=0.6in\n"
        "fontsize: 10pt\n"
        "colorlinks: true\n"
        "header-includes: |\n"
        "  \\usepackage{graphicx}\n"
        "  \\usepackage{float}\n"
        "  \\usepackage{caption}\n"
        "  \\usepackage{fontspec}\n"
        "  \\setmainfont{STIX Two Text}\n"
        "  \\setsansfont{Helvetica}\n"
        "  \\setmonofont{Menlo}\n"
        "  \\setlength{\\parskip}{2pt}\n"
        "  \\setlength{\\parindent}{0pt}\n"
        "  \\captionsetup{skip=2pt}\n"
        "---\n\n"
    )


def build_intro() -> str:
    return (
        "# 1. Overview\n\n"
        f"This report is **grouped by AF3 feature**. For each of the {len(FEATURE_ORDER)} "
        "AF3 structural / confidence features we compare them against cross-platform "
        "Olink--SomaScan correlation on the same proteins.\n\n"
        "**Three correlation sources -> four (source x direction) analysis panels:**\n\n"
        "1. `shared/pretrain_r` -- MESA Olink/SomaScan Pearson r (symmetric, **one panel**).\n"
        "2. `shared/nature2023_r` -- Nature 2023 Iceland ST6 `olink_nonnorm_corr` Pearson r (symmetric, **one panel**).\n"
        "3. `posttrain_tier` -- shipped tiers; direction-specific, so **two panels**: "
        "`olink3k_to_soma5k` (Olink -> SomaScan) and `soma5k_to_olink3k` (SomaScan -> Olink).\n\n"
        "**Per-feature panel content.** For each feature we show:\n\n"
        "  (a) a 2x2 violin grid (tier 1-4, length-stratified) covering the 4 panels above;\n"
        "  (b) a 1x2 scatter grid showing the continuous feature-vs-r relationship for the two "
        "continuous sources (`pretrain_r`, `nature2023_r`); `posttrain_tier` has no continuous value "
        "and is omitted from the scatter row.\n\n"
        "Every violin-panel title carries one-way ANOVA p and Kruskal-Wallis p; the brackets inside "
        "the violins carry Bonferroni-corrected Mann-Whitney stars for adjacent-tier comparisons. "
        "Below each feature we also print the **full 6-pair** pairwise summary (T1v2 through T3v4).\n\n"
        "**Document outline:**\n\n"
        "  1. Overview (this section).\n"
        "  2. The three correlation sources in detail.\n"
        "  3. AF3 feature definitions.\n"
        "  4. Statistics methodology (what a p-value means here).\n"
        f"  5. Per-feature panels ({len(FEATURE_ORDER)} features).\n"
        "  6. Pattern-overview findings.\n\n"
    )


def build_sources_section() -> str:
    lines = ["# 2. The three correlation sources\n"]
    for idx, (title, body) in enumerate(SOURCE_DOCS, start=1):
        lines.append(f"## 2.{idx} {title}\n")
        lines.append(body)
        lines.append("")
    lines.append("## 2.4 Tiering rule\n")
    lines.append(
        "**Continuous sources (`pretrain_r`, `nature2023_r`):** we re-bin the Pearson r on the fly:\n\n"
        "  - **T1** = r >= 0.7 (excellent)\n"
        "  - **T2** = 0.4 <= r < 0.7 (good)\n"
        "  - **T3** = 0.1 <= r < 0.4 (weak)\n"
        "  - **T4** = r < 0.1 (failing)\n\n"
        "**`posttrain_tier`:** the integer tier is read **as shipped** in `olink3k_soma5k.tsv` / "
        "`soma5k_olink3k (1).tsv`; no re-binning."
    )
    lines.append("")
    return "\n".join(lines)


def build_feature_methods() -> str:
    lines = ["# 3. AF3 features -- definitions\n"]
    lines.append(
        "All features come from [batch_results/af3_summary.tsv](../../batch_results/af3_summary.tsv), "
        "which aggregates AF3's per-sample outputs for each protein (5 sampled models per protein). "
        "We split the features into two families:\n\n"
        "- **Structural / confidence features** -- describe the intrinsic predicted structure "
        "(pLDDT, pTM, PAE, disorder fraction, composite softness/rigidity proxies).\n"
        "- **Prediction-noise features** -- describe run-to-run variability of AF3 itself "
        "(`sample_plddt_mean_std`, `sample_pae_mean_std`) and the internal ranking head "
        "(`top_ranking_score`).\n"
    )
    for idx, feat in enumerate(FEATURE_ORDER, start=1):
        meta = FEATURE_DOCS[feat]
        lines.append(f"## 3.{idx} `{meta['title']}`\n")
        lines.append(meta["definition"])
        lines.append("")
        lines.append(f"*Reading it:* {meta['interpretation']}")
        lines.append("")
    return "\n".join(lines)


def build_stats_section() -> str:
    return (
        "# 4. Statistics -- what we computed and what a p-value means here\n\n"
        "## 4.1 Intuition for a p-value\n\n"
        "A p-value answers: *\"If there were no real difference between the tiers, how often "
        "would we see a split at least this big just by chance?\"* So `p = 0.03` means a 3% "
        "false-alarm risk; `p = 1e-6` means one in a million. Conventionally `p < 0.05` is called "
        "\"significant\" -- but that is a threshold, not truth.\n\n"
        "**Star shorthand used throughout the figures and tables:**\n\n"
        "  - `***` = p < 0.001\n"
        "  - `**`  = p < 0.01\n"
        "  - `*`   = p < 0.05\n"
        "  - `ns`  otherwise\n\n"
        "## 4.2 Omnibus tests -- is there *any* difference across the 4 tiers?\n\n"
        "  1. *One-way ANOVA* (`scipy.stats.f_oneway`) -- parametric; compares the means of the four "
        "tiers assuming roughly normal, equal-variance data. Reported as `ANOVA p` in every violin "
        "panel title.\n"
        "  2. *Kruskal-Wallis H* (`scipy.stats.kruskal`) -- non-parametric counterpart; compares "
        "rank-sums instead of means, so it is not hurt by skewed or heavy-tailed data. Reported as "
        "`KW p`. When ANOVA and KW agree, the signal is real; when they disagree, trust KW because "
        "AF3 features like `top_fraction_disordered` are not normally distributed.\n\n"
        "## 4.3 Pairwise tests -- *which* tiers actually differ?\n\n"
        "An omnibus p-value only tells you *something* differs. To find *what*, we compare each of "
        "the 6 tier pairs (1v2, 1v3, 1v4, 2v3, 2v4, 3v4):\n\n"
        "  1. *Tukey HSD* (`scipy.stats.tukey_hsd`) -- parametric pairwise test that *family-wise "
        "controls* the error rate, so Tukey already accounts for the 6 comparisons.\n"
        "  2. *Mann-Whitney U* (`scipy.stats.mannwhitneyu`) -- non-parametric pairwise rank test. "
        "Because MWU on its own does not adjust for multiple tests, we multiply each raw p by 6 "
        "(**Bonferroni** correction) and call that `mwu_bonf_p`. Bonferroni is the most conservative "
        "correction -- if the Bonferroni-corrected p is still tiny, you can trust that specific pair.\n\n"
        "## 4.4 Continuous correlation (scatter row)\n\n"
        "For the two sources that keep the raw r value (`pretrain_r`, `nature2023_r`) we also compute:\n\n"
        "  1. *Pearson r* -- linear association between the AF3 feature and the cross-platform r.\n"
        "  2. *Spearman rho* -- the rank-based version; robust to non-linear monotone trends.\n\n"
        "Both are computed overall and within each length bin (short < 300 aa, medium 300-799 aa, "
        "long >= 800 aa). `posttrain_tier` has no continuous value, so its Pearson/Spearman columns "
        "are `NaN` by design. Each per-feature section below includes a dedicated *continuous-correlation* "
        "table that prints both r (signed) and its p-value for every (source x length bin) cell, so the "
        "scatter figures can be cross-checked against the exact numbers.\n\n"
        "## 4.5 Multiplicity across features\n\n"
        f"We have {len(FEATURE_ORDER)} AF3 features x 3 correlation sources, so strictly there are many "
        "tests. The report annotates plots with Bonferroni-corrected pairwise p-values, and relies on "
        "*consistency across sources* as the stronger evidence: a feature that looks significant in all "
        "three independent sources is very unlikely to be a false alarm.\n\n"
    )


def build_feature_section(
    feature: str,
    summary: pd.DataFrame,
    summary_by_length: pd.DataFrame,
    pairwise: pd.DataFrame,
    index: int,
) -> str:
    meta = FEATURE_DOCS[feature]
    lines = [f"## 5.{index} `{feature}`\n"]
    lines.append(f"*Definition.* {meta['definition']} *Reading.* {meta['interpretation']}")
    lines.append("")

    # Table 1: tier-based summary (source | n | ANOVA | KW | Pearson/Spearman p | pairwise stars)
    lines.append("\\footnotesize")
    lines.append("")
    lines.append("| Source / direction | n | ANOVA p | KW p | Pear/Spear p | 1v2 | 1v3 | 1v4 | 2v3 | 2v4 | 3v4 |")
    lines.append("|---|---:|---:|---:|---:|:-:|:-:|:-:|:-:|:-:|:-:|")
    pair_keys = [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]
    for scope, source, label in SOURCE_PANELS:
        s = summary[(summary.scope == scope) & (summary.source == source) & (summary.feature == feature)]
        if s.empty:
            n, ap, kp, cont = "n/a", "n/a", "n/a", "n/a"
        else:
            r = s.iloc[0]
            n = str(int(r["n"]))
            ap = fmt_p(r["anova_p"])
            kp = fmt_p(r["kruskal_p"])
            cont = (
                fmt_p(r["pearson_p"]) + " / " + fmt_p(r["spearman_p"])
                if pd.notna(r["pearson_p"]) else "--"
            )
        pw = pairwise[(pairwise.scope == scope) & (pairwise.source == source) & (pairwise.feature == feature)]
        if pw.empty:
            stars_cells = ["n/a"] * 6
        else:
            mapping = {(int(r.tier_a), int(r.tier_b)): r.mwu_bonf_stars for r in pw.itertuples()}
            stars_cells = [(mapping.get(k) or "ns") for k in pair_keys]
        lines.append(f"| {label} | {n} | {ap} | {kp} | {cont} | " + " | ".join(stars_cells) + " |")
    lines.append("")
    lines.append("\\normalsize")
    lines.append("")

    # Table 2: continuous correlation values (r, not just p) across length bins.
    # Only the two continuous sources have raw r; posttrain_tier is tier-only and is omitted.
    lines.append("*Continuous correlation (feature vs cross-platform r), by length bin -- each cell is `r (p)`:*")
    lines.append("")
    lines.append("\\footnotesize")
    lines.append("")
    lines.append(
        "| Source / statistic | all | short (<300 aa) | medium (300-799 aa) | long (>=800 aa) |"
    )
    lines.append("|---|:-:|:-:|:-:|:-:|")
    for scope, source, label in CONTINUOUS_SOURCES:
        sub = summary_by_length[
            (summary_by_length.scope == scope)
            & (summary_by_length.source == source)
            & (summary_by_length.feature == feature)
        ]
        by_bin = {row["length_bin"]: row for _, row in sub.iterrows()}
        pr_cells, sp_cells = [], []
        for b in LENGTH_BINS:
            row = by_bin.get(b)
            if row is None:
                pr_cells.append("--")
                sp_cells.append("--")
                continue
            pr_cells.append(f"{fmt_r(row['pearson_r'])} ({fmt_p(row['pearson_p'])})")
            sp_cells.append(f"{fmt_r(row['spearman_rho'])} ({fmt_p(row['spearman_p'])})")
        lines.append(f"| {label}: Pearson r | " + " | ".join(pr_cells) + " |")
        lines.append(f"| {label}: Spearman $\\rho$ | " + " | ".join(sp_cells) + " |")
    lines.append("")
    lines.append("\\normalsize")
    lines.append("")

    # Combined figure: 2x2 violins (top) + 1x2 scatters (bottom) in ONE [H] block so LaTeX
    # keeps them together on one page.
    lines.append("\\begin{figure}[H]")
    lines.append("\\centering")
    lines.append("{\\scriptsize\\textbf{Violin by tier and length}\\par}")
    lines.append("\\vspace{-0.3em}")
    for i, (scope, source, label) in enumerate(SOURCE_PANELS):
        path = violin_path(scope, source, feature)
        if not path.exists():
            continue
        rel = rel_image(path)
        lines.append(f"\\includegraphics[width=0.34\\textwidth]{{{rel}}}")
        if i % 2 == 1 and i != len(SOURCE_PANELS) - 1:
            lines.append("\\\\[0pt]")
    scatter_items = [
        (rel_image(scatter_path(s, src, feature)), src)
        for s, src, _ in SCATTER_PANELS
        if scatter_path(s, src, feature).exists()
    ]
    if scatter_items:
        lines.append("\\\\[4pt]")
        lines.append("{\\scriptsize\\textbf{Continuous scatter vs r, by length bin}\\par}")
        lines.append("\\vspace{-0.3em}")
        for rel, _ in scatter_items:
            lines.append(f"\\includegraphics[width=0.34\\textwidth]{{{rel}}}")
    lines.append(
        "\\caption*{\\scriptsize "
        "\\textbf{Top 2x2 (violin):} top-left pretrain\\_r | top-right nature2023\\_r | "
        "bottom-left posttrain\\_tier olink->soma | bottom-right posttrain\\_tier soma->olink. "
        "\\quad\\textbf{Bottom 1x2 (scatter):} left pretrain\\_r (MESA) | right nature2023\\_r "
        "(Iceland ST6); posttrain\\_tier has no continuous value.}"
    )
    lines.append("\\end{figure}")
    lines.append("")
    lines.append("\\clearpage")
    lines.append("")
    return "\n".join(lines)


def build_pattern_section() -> str:
    lines = ["# 6. Pattern-overview findings\n"]
    lines.append(
        "Two orthogonal patterns emerge when you look across features and tier pairs:\n\n"
        "1. **Distance beats adjacency.** Significant differences concentrate on the **extreme** "
        "tier pairs (1 vs 4 and 2 vs 4). Adjacent-tier pairs (1v2, 2v3, 3v4) are almost always "
        "`ns`. AF3 features don't change smoothly across tiers -- Tiers 1-3 look structurally similar "
        "and Tier 4 (r < 0.1, failing cross-platform correlation) is the outlier.\n\n"
        "2. **Intrinsic structure discriminates; prediction noise does not.** The eight structural "
        "features (pLDDT, disordered, PAE, pTM, softness/rigidity) separate T4 from T1/T2 at "
        "`**`-`***` level in all three correlation sources. The three **prediction-noise** features "
        "(`sample_plddt_mean_std`, `sample_pae_mean_std`, `top_ranking_score`) are `ns` in every "
        "pair. The proteins that fail cross-platform correlation aren't proteins where AF3 is confused "
        "between its seeds -- AF3 is self-consistent on them. They're proteins that really are more "
        "disordered and lower-confidence in their intrinsic structure.\n\n"
    )
    lines.append("## 6.1 Heatmap: -log10(Bonferroni MWU p) for every feature x tier pair x source\n")
    lines.append(f"![](pairwise_significance_heatmap.png){{width=100%}}\n")
    lines.append(
        "The vertical white line in each panel splits adjacent pairs (left) from extreme pairs (right). "
        "The bright band sits on the right of every panel, concentrated in the structural-feature rows at the top.\n"
    )

    lines.append("## 6.2 Best per-feature separation (max across the 6 tier pairs)\n")
    lines.append(f"![](feature_max_significance_barchart.png){{width=100%}}\n")
    lines.append(
        "Structural features (blue) cross the `p = 0.001` line in at least one pair for every source. "
        "Variability/ranking features (red) do not clear `p = 0.05`.\n"
    )

    lines.append("## 6.3 Where the signal lives: mean -log10(p) across structural features, per tier pair\n")
    lines.append(f"![](tier_pair_signal_structural_only.png){{width=100%}}\n")
    lines.append(
        "Adjacent tier pairs (left block) sit below `p = 0.05`. Extreme pairs `2v4` and `1v4` rise 2-4x higher, "
        "consistent across all three correlation sources.\n"
    )
    return "\n".join(lines)


def build_markdown() -> str:
    summary, summary_by_length, pairwise = load_inputs()
    parts = [
        build_header(),
        build_intro(),
        build_sources_section(),
        build_feature_methods(),
        build_stats_section(),
    ]
    parts.append("# 5. Per-feature panels\n")
    parts.append(
        "Each of the following subsections packs one feature onto a single page: definition, compact "
        "tier-based stats table (n + ANOVA / KW / Pearson-Spearman p + the 6 pairwise Bonferroni-MWU "
        "stars), a continuous-correlation table listing Pearson r and Spearman $\\rho$ (with p) across "
        "the four length bins for the two continuous sources, a 2x2 violin grid over the 4 (source x "
        "direction) panels, and a 1x2 scatter grid for the two continuous sources (`posttrain_tier` "
        "has no continuous value and is omitted from both the continuous-correlation table and the "
        "scatter).\n\n"
        "\\clearpage"
    )
    for idx, feat in enumerate(FEATURE_ORDER, start=1):
        parts.append(build_feature_section(feat, summary, summary_by_length, pairwise, idx))
    parts.append(build_pattern_section())
    return "\n".join(parts)


def write_pdf(md_path: Path, pdf_path: Path) -> None:
    env = os.environ.copy()
    # Make xelatex findable even if PATH is minimal
    env["PATH"] = env.get("PATH", "") + ":/usr/local/bin:/Library/TeX/texbin:/opt/homebrew/bin"
    cmd = [
        "pandoc",
        md_path.name,
        "-o", pdf_path.name,
        "--pdf-engine=xelatex",
        "-V", "geometry:margin=0.6in",
    ]
    subprocess.run(cmd, cwd=md_path.parent, check=True, env=env)


def main() -> None:
    md = build_markdown()
    OUT_MD.write_text(md)
    print(f"Wrote markdown: {OUT_MD}")
    write_pdf(OUT_MD, OUT_PDF)
    print(f"Wrote PDF: {OUT_PDF}")


if __name__ == "__main__":
    main()
