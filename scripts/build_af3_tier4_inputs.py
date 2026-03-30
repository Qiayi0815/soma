#!/usr/bin/env python3
"""Build AlphaFold 3 JSON inputs for one or more tiers.

This script reads the tier table from `soma5k_olink3k (1).tsv`, filters rows
for the requested tiers, joins those rows against a user-provided sequence
manifest, and writes one AlphaFold 3 JSON file per target protein.

The sequence manifest must be a tab- or comma-delimited file with at least:
  - protein: symbol matching the TSV `protein` column
  - sequence: amino acid sequence

Optional columns:
  - uniprot_id
  - description
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tier-table",
        default="/Library/Camille/soma/soma5k_olink3k (1).tsv",
        help="Path to the soma tier table TSV.",
    )
    parser.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        default=[4],
        help="One or more tiers to build. Default: 4.",
    )
    parser.add_argument(
        "--sequence-manifest",
        required=True,
        help="CSV/TSV with columns `protein` and `sequence`.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/alphafold3_inputs/tier4_json",
        help="Directory where one AF3 JSON per protein will be written.",
    )
    parser.add_argument(
        "--dialect-version",
        type=int,
        default=4,
        help="AlphaFold 3 JSON version to emit. Default: 4.",
    )
    parser.add_argument(
        "--model-seed",
        type=int,
        nargs="+",
        default=[1],
        help="One or more AF3 model seeds. Default: 1.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write inputs for proteins with sequences and skip missing targets.",
    )
    parser.add_argument(
        "--replace-selenocysteine-with-cysteine",
        action="store_true",
        help="Replace `U` with `C` before writing AF3 JSONs.",
    )
    return parser.parse_args()


def detect_delimiter(path: Path) -> str:
    if path.suffix.lower() == ".tsv":
        return "\t"
    with path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
    try:
        return csv.Sniffer().sniff(sample).delimiter
    except csv.Error:
        return ","


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def validate_sequence(
    sequence: str,
    protein: str,
    replace_selenocysteine_with_cysteine: bool = False,
) -> str:
    sequence = str(sequence).strip().upper()
    if not sequence:
        raise ValueError(f"Empty sequence for protein {protein}")
    if replace_selenocysteine_with_cysteine:
        sequence = sequence.replace("U", "C")
    if re.search(r"[^ACDEFGHIKLMNPQRSTVWY]", sequence):
        raise ValueError(
            f"Sequence for protein {protein} contains non-canonical amino acids: {sequence}"
        )
    return sequence


def main() -> None:
    args = parse_args()

    tier_table = Path(args.tier_table)
    seq_manifest = Path(args.sequence_manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tiers_df = pd.read_csv(tier_table, sep="\t")
    selected_df = tiers_df.loc[tiers_df["tiers"].isin(args.tiers), ["protein", "tiers", "index"]].copy()
    selected_df["protein"] = selected_df["protein"].astype(str).str.strip()

    seq_df = pd.read_csv(seq_manifest, sep=detect_delimiter(seq_manifest))
    required = {"protein", "sequence"}
    missing_cols = required.difference(seq_df.columns)
    if missing_cols:
        raise ValueError(
            f"Sequence manifest is missing required columns: {sorted(missing_cols)}"
        )

    seq_df["protein"] = seq_df["protein"].astype(str).str.strip()
    merged = selected_df.merge(seq_df, on="protein", how="left", validate="one_to_many")

    missing_sequences = merged.loc[merged["sequence"].isna(), "protein"].tolist()
    if missing_sequences:
        missing_path = output_dir / "missing_sequences.txt"
        missing_path.write_text("\n".join(missing_sequences) + "\n", encoding="utf-8")
        if not args.allow_partial:
            raise SystemExit(
            f"Missing sequences for {len(missing_sequences)} proteins in tiers {sorted(args.tiers)}. "
            f"See {missing_path}."
        )
        merged = merged.loc[merged["sequence"].notna()].copy()

    manifest_rows = []
    for row in merged.to_dict(orient="records"):
        protein = row["protein"]
        raw_target_name = row.get("target_name")
        target_name = raw_target_name if pd.notna(raw_target_name) and str(raw_target_name).strip() else protein
        sequence = validate_sequence(
            row["sequence"],
            protein,
            replace_selenocysteine_with_cysteine=args.replace_selenocysteine_with_cysteine,
        )
        sequence_entry = {
            "protein": {
                "id": "A",
                "sequence": sequence,
                "description": row.get("description")
                or f"{protein} tier {row['tiers']} target"
                + (
                    f" ({row['uniprot_id']})"
                    if "uniprot_id" in row and pd.notna(row["uniprot_id"])
                    else ""
                ),
            }
        }
        json_doc = {
            "name": sanitize_name(str(target_name)),
            "modelSeeds": args.model_seed,
            "sequences": [sequence_entry],
            "dialect": "alphafold3",
            "version": args.dialect_version,
        }

        out_path = output_dir / f"{sanitize_name(str(target_name))}.json"
        out_path.write_text(json.dumps(json_doc, indent=2) + "\n", encoding="utf-8")
        manifest_rows.append(
            {
                "protein": protein,
                "target_name": target_name,
                "tier": row["tiers"],
                "rank_index": row["index"],
                "json_path": str(out_path),
                "sequence_length": len(sequence),
            }
        )

    tier_label = "_".join(str(tier) for tier in sorted(args.tiers))
    manifest_path = output_dir / f"tier{tier_label}_manifest.tsv"
    pd.DataFrame(manifest_rows).sort_values(
        by=["rank_index", "protein"], ascending=[False, True]
    ).to_csv(manifest_path, sep="\t", index=False)

    print(f"Wrote {len(manifest_rows)} AlphaFold 3 JSON files to {output_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
