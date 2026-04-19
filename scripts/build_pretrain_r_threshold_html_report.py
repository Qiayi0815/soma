#!/usr/bin/env python3
"""Build a self-contained HTML report for pretrain_r threshold tiers."""

from __future__ import annotations

import argparse
import base64
import html
import io
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/Library/Camille/soma/.mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_directional_af3_feature_plots import (
    IMPORTANT_FEATURES,
    draw_scatter,
    draw_violin,
    important_feature_columns,
    load_summary,
    prepare_plot_df,
)


ROOT = Path("/Library/Camille/soma")
SUMMARY_TSV = ROOT / "batch_results" / "af3_summary.tsv"
DEFAULT_OUTPUT = ROOT / "results" / "pretrain_r_threshold_feature_report.html"

DIRECTIONS = {
    "olink3k_to_soma5k": ROOT / "olink3k_soma5k.tsv",
    "soma5k_to_olink3k": ROOT / "soma5k_olink3k (1).tsv",
}

FEATURE_META = {
    "top_ranking_score": (
        "Top Ranking Score",
        "AF3 composite ranking score for the selected top model.",
    ),
    "top_ptm": (
        "Top pTM",
        "Confidence in global fold and domain arrangement.",
    ),
    "top_fraction_disordered": (
        "Top Fraction Disordered",
        "Fraction of residues AF3 marks as disordered.",
    ),
    "top_plddt_mean": (
        "Top Mean pLDDT",
        "Average local confidence across residues.",
    ),
    "top_plddt_frac_ge_90": (
        "Top pLDDT Fraction ≥ 90",
        "Fraction of residues in the very-high-confidence regime.",
    ),
    "top_plddt_frac_lt_50": (
        "Top pLDDT Fraction < 50",
        "Fraction of residues in the low-confidence regime.",
    ),
    "top_pae_mean": (
        "Top Mean PAE",
        "Average predicted aligned error in the top model.",
    ),
    "sample_plddt_mean_std": (
        "Sample Mean pLDDT SD",
        "Across-run variability of sample-level mean pLDDT.",
    ),
    "sample_pae_mean_std": (
        "Sample Mean PAE SD",
        "Across-run variability of sample-level mean PAE.",
    ),
    "softness_proxy": (
        "Softness Proxy",
        "Composite score for disorder, low confidence, and instability.",
    ),
    "rigidity_proxy": (
        "Rigidity Proxy",
        "Composite score for high confidence, compactness, and order.",
    ),
}

TIER_DESCRIPTIONS = {
    1: "pretrain_r ≥ 0.7",
    2: "0.4 ≤ pretrain_r < 0.7",
    3: "0.1 ≤ pretrain_r < 0.4",
    4: "pretrain_r < 0.1",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-tsv", default=str(SUMMARY_TSV), help="AF3 summary TSV.")
    parser.add_argument("--output-html", default=str(DEFAULT_OUTPUT), help="Output HTML path.")
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def load_threshold_direction(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip('"')
    df["pretrain_r"] = pd.to_numeric(df["pretrain_r"], errors="coerce")
    df["direction_tier"] = pd.cut(
        df["pretrain_r"],
        bins=[float("-inf"), 0.1, 0.4, 0.7, float("inf")],
        labels=[4, 3, 2, 1],
        right=False,
        include_lowest=True,
    ).astype("Int64")
    return df


def merge_direction(summary_df: pd.DataFrame, direction_df: pd.DataFrame) -> pd.DataFrame:
    merged = summary_df.merge(
        direction_df[["protein", "pretrain_r", "direction_tier"]],
        on="protein",
        how="inner",
    )
    merged["direction_tier"] = pd.to_numeric(merged["direction_tier"], errors="coerce").astype("Int64")
    merged["pretrain_r"] = pd.to_numeric(merged["pretrain_r"], errors="coerce")
    return merged[merged["direction_tier"].isin([1, 2, 3, 4])].copy()


def figure_to_data_uri(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def scatter_data_uri(df: pd.DataFrame, feature: str) -> str | None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    draw_scatter(ax, plot_df, feature, title=f"{feature} by tier")
    fig.tight_layout()
    return figure_to_data_uri(fig)


def violin_data_uri(df: pd.DataFrame, feature: str) -> str | None:
    plot_df = prepare_plot_df(df, feature)
    if plot_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    draw_violin(ax, plot_df, feature, title=f"{feature} by tier")
    fig.tight_layout()
    return figure_to_data_uri(fig)


def tier_summary_table(df: pd.DataFrame) -> str:
    counts = (
        df.groupby("direction_tier", dropna=False)["protein"]
        .count()
        .reindex([1, 2, 3, 4], fill_value=0)
        .rename("proteins")
        .reset_index()
    )
    rows = []
    for row in counts.itertuples(index=False):
        tier = int(row.direction_tier)
        rows.append(
            "<tr>"
            f"<td>Tier {tier}</td>"
            f"<td>{html.escape(TIER_DESCRIPTIONS[tier])}</td>"
            f"<td>{row.proteins}</td>"
            "</tr>"
        )
    return (
        "<table>"
        "<thead><tr><th>Tier</th><th>Rule</th><th>Proteins</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def feature_section(direction_label: str, df: pd.DataFrame, feature: str) -> str:
    scatter_uri = scatter_data_uri(df, feature)
    violin_uri = violin_data_uri(df, feature)
    if not scatter_uri or not violin_uri:
        return ""

    pretty_name, description = FEATURE_META.get(feature, (feature, ""))
    section_id = sanitize_name(f"{direction_label}-{feature}")
    return f"""
    <section class="feature-card" id="{section_id}">
      <div class="feature-copy">
        <h3>{html.escape(pretty_name)}</h3>
        <p class="feature-code"><code>{html.escape(feature)}</code></p>
        <p>{html.escape(description)}</p>
      </div>
      <div class="plot-grid">
        <figure>
          <img src="{scatter_uri}" alt="{html.escape(pretty_name)} scatter plot for {html.escape(direction_label)}" />
          <figcaption>Scatter plot across threshold-defined tiers.</figcaption>
        </figure>
        <figure>
          <img src="{violin_uri}" alt="{html.escape(pretty_name)} violin plot for {html.escape(direction_label)}" />
          <figcaption>Violin plot across threshold-defined tiers.</figcaption>
        </figure>
      </div>
    </section>
    """


def direction_section(direction_label: str, merged: pd.DataFrame, features: list[str]) -> str:
    feature_blocks = "".join(feature_section(direction_label, merged, feature) for feature in features)
    return f"""
    <section class="direction-section">
      <h2>{html.escape(direction_label)}</h2>
      <p>
        Source table: <code>{html.escape(DIRECTIONS[direction_label].name)}</code>.
        Plotted proteins after AF3-summary merge: <strong>{len(merged)}</strong>.
      </p>
      {tier_summary_table(merged)}
      {feature_blocks}
    </section>
    """


def build_html(summary_df: pd.DataFrame) -> str:
    direction_blocks: list[str] = []
    for direction_label, path in DIRECTIONS.items():
        direction_df = load_threshold_direction(path)
        merged = merge_direction(summary_df, direction_df)
        features = important_feature_columns(merged)
        features = [feature for feature in IMPORTANT_FEATURES if feature in features]
        direction_blocks.append(direction_section(direction_label, merged, features))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pretrain-r Threshold AF3 Feature Report</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f7f7fb;
      --panel: #ffffff;
      --ink: #18202a;
      --muted: #566173;
      --accent: #1565c0;
      --border: #d8dfeb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.5;
    }}
    main {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 32px 24px 56px;
    }}
    .hero, .direction-section, .feature-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 10px 30px rgba(20, 31, 52, 0.05);
    }}
    .hero, .direction-section {{
      padding: 24px;
      margin-bottom: 24px;
    }}
    .hero h1, .direction-section h2, .feature-card h3 {{
      margin-top: 0;
    }}
    .meta-list {{
      padding-left: 1.2rem;
      color: var(--muted);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 16px 0 24px;
      overflow: hidden;
    }}
    th, td {{
      border-bottom: 1px solid var(--border);
      padding: 10px 12px;
      text-align: left;
    }}
    th {{
      background: #eef4fb;
    }}
    .feature-card {{
      padding: 20px;
      margin-top: 18px;
    }}
    .feature-copy {{
      margin-bottom: 16px;
    }}
    .feature-code {{
      color: var(--muted);
      margin-top: -4px;
    }}
    .plot-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px;
      align-items: start;
    }}
    figure {{
      margin: 0;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 14px;
      background: #fbfcff;
    }}
    img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 10px;
    }}
    figcaption {{
      font-size: 0.95rem;
      color: var(--muted);
      margin-top: 10px;
    }}
    code {{
      background: #f1f4f8;
      padding: 0.12rem 0.35rem;
      border-radius: 6px;
    }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <h1>Pretrain-r Threshold AF3 Feature Report</h1>
      <p>
        This report uses <code>pretrain_r</code> from <code>olink3k_soma5k.tsv</code> and
        <code>soma5k_olink3k (1).tsv</code> to assign four threshold-based tiers, then merges
        those assignments with AF3 feature summaries from <code>batch_results/af3_summary.tsv</code>.
      </p>
      <ul class="meta-list">
        <li>Tier 1: <code>pretrain_r ≥ 0.7</code></li>
        <li>Tier 2: <code>0.4 ≤ pretrain_r &lt; 0.7</code></li>
        <li>Tier 3: <code>0.1 ≤ pretrain_r &lt; 0.4</code></li>
        <li>Tier 4: <code>pretrain_r &lt; 0.1</code></li>
        <li>“Valuable features” are the repository’s AF3 <code>IMPORTANT_FEATURES</code> set.</li>
      </ul>
    </section>
    {''.join(direction_blocks)}
  </main>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    summary_df = load_summary(Path(args.summary_tsv))
    output_html = Path(args.output_html)
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(build_html(summary_df), encoding="utf-8")
    print(f"Wrote HTML report to {output_html}")


if __name__ == "__main__":
    main()
