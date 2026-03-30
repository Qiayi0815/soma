#!/usr/bin/env python3
"""Retrieve reviewed human UniProt accessions for Tier 4 proteins."""

from __future__ import annotations

import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


INPUT = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_template.tsv")
OUTPUT = Path("/Library/Camille/soma/alphafold3_inputs/tier4_sequence_template.with_uniprot.tsv")
UNRESOLVED = Path("/Library/Camille/soma/alphafold3_inputs/tier4_uniprot_unresolved.tsv")

# These symbols collide with alias hits in UniProt reviewed human search.
# The chosen accessions are the entries whose primary gene symbol matches
# the Tier 4 protein symbol.
PREFERRED_ACCESSIONS = {
    "CLC": "Q05315",
    "RBP1": "P09455",
    "LRRN1": "Q6UXK5",
    "PTX3": "P26022",
    "GRP": "P07492",
    "CDH3": "P22223",
    "SIT1": "Q9Y3P8",
    "GAL": "P22466",
    "IL20": "Q9NYY1",
}


def fetch_uniprot_rows(symbol: str) -> list[dict]:
    query = f"(gene_exact:{symbol}) AND (organism_id:9606) AND (reviewed:true)"
    params = {
        "query": query,
        "format": "tsv",
        "fields": ",".join(
            [
                "accession",
                "gene_primary",
                "gene_names",
                "protein_name",
                "organism_name",
                "length",
            ]
        ),
        "size": "20",
    }
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "codex-uniprot-mapper/1.0",
            "Accept": "text/tab-separated-values",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        text = response.read().decode("utf-8")

    rows = list(csv.DictReader(text.splitlines(), delimiter="\t"))
    return rows


def dedupe_matches(matches: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped: list[dict] = []
    for match in matches:
        accession = match.get("Entry", "")
        if accession and accession not in seen:
            deduped.append(match)
            seen.add(accession)
    return deduped


def main() -> None:
    df = pd.read_csv(INPUT, sep="\t").fillna("")
    resolved_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    rows = df.to_dict(orient="records")
    for i, row in enumerate(rows, start=1):
        symbol = row["protein"].strip()
        matches = dedupe_matches(fetch_uniprot_rows(symbol))
        preferred_accession = PREFERRED_ACCESSIONS.get(symbol)
        if preferred_accession:
            matches = [match for match in matches if match.get("Entry") == preferred_accession] or matches
        if len(matches) == 1:
            match = matches[0]
            row["uniprot_id"] = match["Entry"]
            row["description"] = row["description"] or match["Protein names"]
            row["match_status"] = "unique_reviewed_human"
            row["match_count"] = 1
        else:
            row["match_status"] = "no_match" if len(matches) == 0 else "multiple_matches"
            row["match_count"] = len(matches)
            unresolved_rows.append(
                {
                    "protein": symbol,
                    "rank_index": row["rank_index"],
                    "match_status": row["match_status"],
                    "candidate_entries": json.dumps(matches, ensure_ascii=True),
                }
            )
        resolved_rows.append(row)
        if i % 25 == 0 or i == len(rows):
            print(f"Processed {i}/{len(rows)} proteins")

    out_df = pd.DataFrame(resolved_rows)
    out_df.to_csv(OUTPUT, sep="\t", index=False)
    pd.DataFrame(unresolved_rows).to_csv(UNRESOLVED, sep="\t", index=False)

    print(f"Wrote {OUTPUT}")
    print(f"Wrote {UNRESOLVED}")
    print(
        "Resolved uniquely:",
        int((out_df["match_status"] == "unique_reviewed_human").sum()),
        "of",
        len(out_df),
    )


if __name__ == "__main__":
    main()
