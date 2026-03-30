#!/usr/bin/env python3
"""Export a template table for Tier 4 AlphaFold 3 sequence curation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT = Path("/Library/Camille/soma/soma5k_olink3k (1).tsv")
OUTPUT = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_template.tsv")


def main() -> None:
    df = pd.read_csv(INPUT, sep="\t")
    tier4 = (
        df.loc[df["tiers"] == 4, ["protein", "index"]]
        .sort_values(by="index", ascending=False)
        .rename(columns={"index": "rank_index"})
        .assign(uniprot_id="", sequence="", description="")
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tier4.to_csv(OUTPUT, sep="\t", index=False)
    print(f"Wrote {len(tier4)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
