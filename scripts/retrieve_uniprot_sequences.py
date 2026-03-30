#!/usr/bin/env python3
"""Retrieve UniProt protein sequences for resolved accessions."""

from __future__ import annotations

import argparse
import csv
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


CHUNK_SIZE = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input TSV with a `uniprot_id` column.")
    parser.add_argument("--output", required=True, help="Output TSV with sequences filled.")
    parser.add_argument("--unresolved", required=True, help="Output TSV for unresolved rows.")
    return parser.parse_args()


def chunked(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def fetch_uniprot_sequences(accessions: list[str]) -> list[dict]:
    accession_clause = " OR ".join(f"accession:{accession}" for accession in accessions)
    params = {
        "query": f"({accession_clause})",
        "format": "tsv",
        "fields": "accession,sequence,length,protein_name",
        "size": str(len(accessions)),
    }
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "codex-uniprot-sequence-fetcher/1.0",
            "Accept": "text/tab-separated-values",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        text = response.read().decode("utf-8")
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input, sep="\t").fillna("")
    resolved = df.loc[df["uniprot_id"].astype(str).str.strip() != ""].copy()

    accession_map: dict[str, dict] = {}
    accessions = resolved["uniprot_id"].astype(str).tolist()
    chunks = chunked(accessions, CHUNK_SIZE)
    for idx, chunk in enumerate(chunks, start=1):
        rows = fetch_uniprot_sequences(chunk)
        for row in rows:
            accession_map[row["Entry"]] = row
        print(f"Fetched sequence chunk {idx}/{len(chunks)}")

    merged_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    for row in df.to_dict(orient="records"):
        accession = str(row.get("uniprot_id", "")).strip()
        if accession:
            match = accession_map.get(accession)
            if match and match.get("Sequence", "").strip():
                row["sequence"] = match["Sequence"].strip()
                if not str(row.get("description", "")).strip():
                    row["description"] = match.get("Protein names", "").strip()
                row["sequence_length"] = int(match["Length"]) if match.get("Length", "").isdigit() else len(row["sequence"])
                row["sequence_status"] = "retrieved"
            else:
                row["sequence_status"] = "missing_sequence"
                unresolved_rows.append(
                    {
                        "protein": row["protein"],
                        "tier": row.get("tier", ""),
                        "uniprot_id": accession,
                        "issue": "missing_sequence",
                    }
                )
        else:
            row["sequence_status"] = "missing_uniprot_id"
            unresolved_rows.append(
                {
                    "protein": row["protein"],
                    "tier": row.get("tier", ""),
                    "uniprot_id": "",
                    "issue": "missing_uniprot_id",
                }
            )
        merged_rows.append(row)

    output = Path(args.output)
    unresolved = Path(args.unresolved)
    output.parent.mkdir(parents=True, exist_ok=True)
    unresolved.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(merged_rows)
    out_df.to_csv(output, sep="\t", index=False)
    pd.DataFrame(unresolved_rows).to_csv(unresolved, sep="\t", index=False)

    print(f"Wrote {output}")
    print(f"Wrote {unresolved}")
    print("Retrieved sequences:", int((out_df["sequence_status"] == "retrieved").sum()), "of", len(out_df))


if __name__ == "__main__":
    main()
