#!/usr/bin/env python3
"""Retrieve reviewed human UniProt accessions for a protein symbol table."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CHUNK_SIZE = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input TSV with a `protein` column.")
    parser.add_argument("--output", required=True, help="Output TSV with `uniprot_id` filled where possible.")
    parser.add_argument("--unresolved", required=True, help="Output TSV for unresolved symbols.")
    return parser.parse_args()


def fetch_uniprot_rows(symbol: str) -> list[dict]:
    query = f"(gene_exact:{symbol}) AND (organism_id:9606) AND (reviewed:true)"
    params = {
        "query": query,
        "format": "tsv",
        "fields": "accession,gene_names,protein_name,organism_name,length",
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
    return list(csv.DictReader(text.splitlines(), delimiter="\t"))


def dedupe_matches(matches: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped: list[dict] = []
    for match in matches:
        accession = match.get("Entry", "")
        if accession and accession not in seen:
            deduped.append(match)
            seen.add(accession)
    return deduped


def primary_symbol(match: dict) -> str:
    gene_names = match.get("Gene Names", "").strip()
    if not gene_names:
        return ""
    return gene_names.split()[0]


def chunked(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input, sep="\t").fillna("")

    symbols = [str(value).strip() for value in df["protein"].tolist()]
    matches_by_symbol: dict[str, list[dict]] = {symbol: [] for symbol in symbols}
    chunks = chunked(symbols, CHUNK_SIZE)

    for idx, chunk in enumerate(chunks, start=1):
        query = " OR ".join(f"gene_exact:{symbol}" for symbol in chunk)
        params = {
            "query": f"({query}) AND (organism_id:9606) AND (reviewed:true)",
            "format": "tsv",
            "fields": "accession,gene_names,protein_name,organism_name,length",
            "size": str(len(chunk) * 5),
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
        for match in rows:
            symbol = primary_symbol(match)
            if symbol in matches_by_symbol:
                matches_by_symbol[symbol].append(match)
        print(f"Fetched chunk {idx}/{len(chunks)}")

    resolved_rows: list[dict] = []
    unresolved_rows: list[dict] = []
    rows = df.to_dict(orient="records")
    for i, row in enumerate(rows, start=1):
        symbol = str(row["protein"]).strip()
        matches = dedupe_matches(matches_by_symbol.get(symbol, []))

        if len(matches) == 1:
            match = matches[0]
            row["uniprot_id"] = match["Entry"]
            row["description"] = row.get("description") or match.get("Protein names", "")
            row["match_status"] = "unique_reviewed_human"
            row["match_count"] = 1
        else:
            row["match_status"] = "no_match" if len(matches) == 0 else "multiple_matches"
            row["match_count"] = len(matches)
            unresolved_rows.append(
                {
                    "protein": symbol,
                    "tier": row.get("tier", ""),
                    "rank_index": row.get("rank_index", ""),
                    "match_status": row["match_status"],
                    "candidate_entries": json.dumps(matches, ensure_ascii=True),
                }
            )

        resolved_rows.append(row)
        if i % 50 == 0 or i == len(rows):
            print(f"Processed {i}/{len(rows)} proteins")

    output = Path(args.output)
    unresolved = Path(args.unresolved)
    output.parent.mkdir(parents=True, exist_ok=True)
    unresolved.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(resolved_rows)
    out_df.to_csv(output, sep="\t", index=False)
    pd.DataFrame(unresolved_rows).to_csv(unresolved, sep="\t", index=False)

    print(f"Wrote {output}")
    print(f"Wrote {unresolved}")
    print("Resolved uniquely:", int((out_df["match_status"] == "unique_reviewed_human").sum()), "of", len(out_df))


if __name__ == "__main__":
    main()
