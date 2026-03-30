#!/usr/bin/env python3
"""Retrieve UniProt protein sequences for resolved Tier 4 targets."""

from __future__ import annotations

import csv
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


INPUT = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_template.with_uniprot.tsv")
OUTPUT = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_template.with_uniprot_and_sequence.tsv")
UNRESOLVED = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_unresolved.tsv")
CHUNK_SIZE = 100


def chunked(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def fetch_uniprot_sequences(accessions: list[str]) -> list[dict]:
    accession_clause = " OR ".join(f"accession:{accession}" for accession in accessions)
    query = f"({accession_clause})"
    params = {
        "query": query,
        "format": "tsv",
        "fields": ",".join(
            [
                "accession",
                "sequence",
                "length",
                "protein_name",
            ]
        ),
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
    df = pd.read_csv(INPUT, sep="\t").fillna("")
    resolved = df.loc[df["uniprot_id"].astype(str).str.strip() != ""].copy()
    accession_map: dict[str, dict] = {}

    accessions = resolved["uniprot_id"].astype(str).tolist()
    chunks = chunked(accessions, CHUNK_SIZE)
    for idx, chunk in enumerate(chunks, start=1):
        rows = fetch_uniprot_sequences(chunk)
        for row in rows:
            accession_map[row["Entry"]] = row
        print(f"Fetched sequence chunk {idx}/{len(chunks)}")

    unresolved_rows: list[dict] = []
    merged_rows: list[dict] = []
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
                        "uniprot_id": accession,
                        "issue": "missing_sequence",
                    }
                )
        else:
            row["sequence_status"] = "missing_uniprot_id"
            unresolved_rows.append(
                {
                    "protein": row["protein"],
                    "uniprot_id": "",
                    "issue": "missing_uniprot_id",
                }
            )
        merged_rows.append(row)

    out_df = pd.DataFrame(merged_rows)
    out_df.to_csv(OUTPUT, sep="\t", index=False)
    pd.DataFrame(unresolved_rows).to_csv(UNRESOLVED, sep="\t", index=False)

    print(f"Wrote {OUTPUT}")
    print(f"Wrote {UNRESOLVED}")
    print("Retrieved sequences:", int((out_df["sequence_status"] == "retrieved").sum()), "of", len(out_df))


if __name__ == "__main__":
    main()
