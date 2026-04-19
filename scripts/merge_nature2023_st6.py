#!/usr/bin/env python3
"""Merge cohort protein table with Nature 2023 ST6 (Iceland dual-platform) assay rows.

Deduplication strategies for one gene -> many assays:
  min_olink_nonnorm_pval — pick the assay pair with smallest olink_nonnorm_pval (ties: seqid).
  max_abs_olink_smpnorm — pick the assay pair with largest |olink_smpnorm_corr| (legacy).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path("/Library/Camille/soma")
DEFAULT_ST6 = ROOT / "external_refs/nature_41586_2023_6563/41586_2023_6563_MOESM3_ESM.xlsx"
ST6_SHEET = "ST6_assay_correlations"
ST6_HEADER_ROW = 3  # 0-based: first column header row in XLSX


def load_st6(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=ST6_SHEET, header=ST6_HEADER_ROW)
    df.columns = [str(c).strip() for c in df.columns]
    if "gene_name" not in df.columns:
        raise ValueError(f"Expected gene_name in ST6 columns, got {list(df.columns)[:20]}...")
    return df


def dedupe_st6(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    if strategy == "min_olink_nonnorm_pval":
        work = df.copy()
        work["olink_nonnorm_pval"] = pd.to_numeric(work["olink_nonnorm_pval"], errors="coerce")
        work = work.sort_values(
            ["gene_name", "olink_nonnorm_pval", "seqid"],
            ascending=[True, True, True],
            na_position="last",
        )
        return work.groupby("gene_name", as_index=False).first()
    if strategy == "max_abs_olink_smpnorm":
        work = df.copy()
        work["olink_smpnorm_corr"] = pd.to_numeric(work["olink_smpnorm_corr"], errors="coerce")
        work["_abs_smp"] = work["olink_smpnorm_corr"].abs()
        work = work.sort_values(
            ["gene_name", "_abs_smp", "seqid"],
            ascending=[True, False, True],
            na_position="last",
        )
        out = work.groupby("gene_name", as_index=False).first()
        return out.drop(columns=["_abs_smp"], errors="ignore")
    raise ValueError(f"Unknown strategy: {strategy}")


def load_cohort(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["protein"] = df["protein"].astype(str).str.strip().str.strip('"')
    return df


def merge_tables(cohort: pd.DataFrame, st6_one: pd.DataFrame, strategy: str, col_prefix: str) -> pd.DataFrame:
    meta_cols = ["seqid", "oid", "uniprot", "target", "target_name", "gene_name"]
    value_cols = [
        "olink_nonnorm_corr",
        "olink_nonnorm_pval",
        "olink_smpnorm_corr",
        "olink_smpnorm_pval",
        "nonnorm_smpnorm_corr",
        "nonnorm_smpnorm_pval",
        "olink_panelset",
    ]
    keep = [c for c in meta_cols + value_cols if c in st6_one.columns]
    right = st6_one[keep].copy()
    rename = {c: f"{col_prefix}{c}" for c in keep}
    right = right.rename(columns=rename)
    out = cohort.merge(right, left_on="protein", right_on=f"{col_prefix}gene_name", how="left")
    out.insert(1, "nature2023_st6_dedupe_strategy", strategy)
    # Drop redundant gene_name copy if present
    gcol = f"{col_prefix}gene_name"
    if gcol in out.columns and "protein" in out.columns:
        out = out.drop(columns=[gcol])
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cohort-tsv",
        type=Path,
        default=ROOT / "olink3k_soma5k.tsv",
        help="Tab file with a protein column to merge on.",
    )
    p.add_argument("--st6-xlsx", type=Path, default=DEFAULT_ST6, help="Nature 2023 MOESM3 XLSX path.")
    p.add_argument(
        "--strategy",
        choices=("min_olink_nonnorm_pval", "max_abs_olink_smpnorm"),
        default="min_olink_nonnorm_pval",
        help="How to pick one row per gene_name when ST6 has multiple assays.",
    )
    p.add_argument(
        "--column-prefix",
        default=None,
        help="Prefix for ST6 columns in output (default depends on strategy).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output TSV path (default: results/nature2023_st6_merge/<cohort_basename>_<strategy>.tsv).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    st6 = load_st6(args.st6_xlsx)
    st6_one = dedupe_st6(st6, args.strategy)
    cohort = load_cohort(args.cohort_tsv)
    prefix = args.column_prefix
    if prefix is None:
        prefix = (
            "nature2023_st6_min_nonnorm_pval__"
            if args.strategy == "min_olink_nonnorm_pval"
            else "nature2023_st6_max_abs_corr__"
        )
    if not prefix.endswith("__"):
        prefix = prefix + "__"
    out = merge_tables(cohort, st6_one, args.strategy, prefix)
    out_path = args.output
    if out_path is None:
        out_dir = ROOT / "results" / "nature2023_st6_merge"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.cohort_tsv.stem.replace(" ", "_")
        out_path = out_dir / f"{stem}_{args.strategy}.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    n_hit = out[prefix + "seqid"].notna().sum()
    print(f"Wrote {out_path}  (rows={len(out)}, with ST6 match={int(n_hit)})")


if __name__ == "__main__":
    main()
