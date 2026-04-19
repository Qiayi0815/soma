#!/usr/bin/env python3
"""Build a PowerPoint with both directions on one slide per AF3 feature."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path("/Library/Camille/soma")
PLOT_ROOT = ROOT / "results" / "pretrain_r_threshold_af3_feature_plots_0407"
MARKDOWN_OUT = PLOT_ROOT / "pretrain_r_threshold_af3_feature_presentation_combined_0408.md"
PPTX_OUT = ROOT / "results" / "pretrain_r_threshold_af3_feature_presentation_combined_0408.pptx"

DIRECTIONS = [
    ("olink3k_to_soma5k", "Olink3k → Soma5k"),
    ("soma5k_to_olink3k", "Soma5k → Olink3k"),
]

FEATURE_META = {
    "top_ptm": (
        "Top pTM",
        "Confidence in the global fold and domain arrangement; higher means more reliable whole-protein topology.",
    ),
    "top_fraction_disordered": (
        "Top Fraction Disordered",
        "Fraction of residues AF3 marks as disordered; higher means more flexibility or intrinsic disorder.",
    ),
    "top_plddt_mean": (
        "Top Mean pLDDT",
        "Average local confidence across residues; higher means stronger local structural confidence.",
    ),
    "top_plddt_frac_ge_90": (
        "Top pLDDT Fraction ≥ 90",
        "Fraction of residues in the very-high-confidence regime; higher means a larger rigid core.",
    ),
    "top_plddt_frac_lt_50": (
        "Top pLDDT Fraction < 50",
        "Fraction of residues in the low-confidence regime; higher means more uncertain or flexible segments.",
    ),
    "top_pae_mean": (
        "Top Mean PAE",
        "Average predicted aligned error in the top model; lower is better and higher means more long-range uncertainty.",
    ),
    "sample_plddt_mean_std": (
        "Sample Mean pLDDT SD",
        "Across-run variability of the sample-level mean pLDDT; higher means less reproducible local-confidence outcomes.",
    ),
    "sample_pae_mean_std": (
        "Sample Mean PAE SD",
        "Across-run variability of the sample-level mean PAE; higher means less reproducible global geometry.",
    ),
    "softness_proxy": (
        "Softness Proxy",
        "Composite disorder / instability score; higher means softer and more weakly resolved structures.",
    ),
    "rigidity_proxy": (
        "Rigidity Proxy",
        "Composite compactness / confidence score; higher means more ordered and rigid structures.",
    ),
}


def rel(path: Path) -> str:
    return path.relative_to(PLOT_ROOT).as_posix()


def intro_slide() -> str:
    return "\n".join(
        [
            "# AF3 Pretrain-r Threshold Tier Analysis",
            "",
            "- Tiers are recomputed from `pretrain_r` using thresholds `0.1`, `0.4`, `0.7`.",
            "- Tier 1 = `pretrain_r >= 0.7`; Tier 2 = `0.4 <= pretrain_r < 0.7`; Tier 3 = `0.1 <= pretrain_r < 0.4`; Tier 4 = `pretrain_r < 0.1`.",
            "- Each feature now appears on a single slide with both directions together.",
            "- The prior ranking-score panel has been omitted from this deck.",
            "- Each slide shows scatter + violin plots for both directions.",
            "",
        ]
    )


def proxy_slide() -> str:
    return "\n".join(
        [
            "# Proxy Definitions",
            "",
            "- `softness_proxy` = `top_fraction_disordered + top_plddt_frac_lt_50 + sample_plddt_mean_std / 10 + sample_pae_mean_std / 10`",
            "- `rigidity_proxy` = `top_plddt_frac_ge_90 + top_plddt_frac_ge_70 + top_ptm - top_fraction_disordered - top_plddt_frac_lt_50 - top_pae_mean / 31`",
            "",
        ]
    )


def feature_slide(feature: str, title: str, explanation: str) -> str:
    olink_scatter = PLOT_ROOT / "olink3k_to_soma5k" / "scatter_plots" / f"{feature}_scatter.png"
    olink_violin = PLOT_ROOT / "olink3k_to_soma5k" / "violin_plots" / f"{feature}_violin.png"
    soma_scatter = PLOT_ROOT / "soma5k_to_olink3k" / "scatter_plots" / f"{feature}_scatter.png"
    soma_violin = PLOT_ROOT / "soma5k_to_olink3k" / "violin_plots" / f"{feature}_violin.png"

    for path in [olink_scatter, olink_violin, soma_scatter, soma_violin]:
        if not path.exists():
            raise FileNotFoundError(f"Missing plot: {path}")

    return "\n".join(
        [
            f"# {title}",
            "",
            f"- {explanation}",
            "",
            f"**{DIRECTIONS[0][1]} — scatter**  \\hfill  **{DIRECTIONS[0][1]} — violin**",
            "",
            f"![]({rel(olink_scatter)}){{width=4.35in}} ![]({rel(olink_violin)}){{width=4.35in}}",
            "",
            f"**{DIRECTIONS[1][1]} — scatter**  \\hfill  **{DIRECTIONS[1][1]} — violin**",
            "",
            f"![]({rel(soma_scatter)}){{width=4.35in}} ![]({rel(soma_violin)}){{width=4.35in}}",
            "",
        ]
    )


def build_markdown() -> str:
    sections = [intro_slide(), proxy_slide()]
    for feature, (title, explanation) in FEATURE_META.items():
        sections.append(feature_slide(feature, title, explanation))
    return "\n".join(sections)


def build_pptx() -> None:
    subprocess.run(
        ["pandoc", MARKDOWN_OUT.name, "-t", "pptx", "-o", str(PPTX_OUT)],
        cwd=PLOT_ROOT,
        check=True,
    )


def main() -> None:
    MARKDOWN_OUT.write_text(build_markdown())
    build_pptx()
    print(f"Wrote markdown to {MARKDOWN_OUT}")
    print(f"Wrote PowerPoint to {PPTX_OUT}")


if __name__ == "__main__":
    main()
