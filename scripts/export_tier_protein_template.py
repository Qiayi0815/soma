#!/usr/bin/env python3
"""Export a template table for one or more tiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier-table",
        default="/Library/Camille/soma/soma5k_olink3k (1).tsv",
        help="Path to the TSV containing `protein`, `tiers`, and `index` columns.",
    )
    parser.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        required=True,
        help="Tier numbers to export, for example `--tiers 1 2 3`.",
    )
    parser.add_argument("--output", required=True, help="Output TSV path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.tier_table, sep="\t")
    selected = (
        df.loc[df["tiers"].isin(args.tiers), ["protein", "tiers", "index"]]
        .sort_values(by=["tiers", "index"], ascending=[True, False])
        .rename(columns={"index": "rank_index", "tiers": "tier"})
        .assign(uniprot_id="", sequence="", description="")
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(output, sep="\t", index=False)
    print(f"Wrote {len(selected)} rows for tiers {sorted(set(args.tiers))} to {output}")


if __name__ == "__main__":
    main()
