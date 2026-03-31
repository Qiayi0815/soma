#!/usr/bin/env python3
"""Backfill confidence-derived AF3 metrics into an existing summary TSV."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        default="/Library/Camille/soma/batch_results/af3_summary.tsv",
        help="Existing AF3 summary TSV to update.",
    )
    parser.add_argument(
        "--output-tsv",
        default="",
        help="Output TSV path. Defaults to overwriting --summary-tsv.",
    )
    parser.add_argument(
        "--inputs-dir",
        default="/Library/Camille/soma/alphafold3_inputs",
        help="Root directory containing tier manifests.",
    )
    parser.add_argument(
        "--results-dir",
        default="/Library/Camille/soma/batch_results",
        help="Root directory containing AF3 result folders.",
    )
    parser.add_argument(
        "--protein",
        action="append",
        default=[],
        help="Only backfill the named protein symbol. Can be repeated.",
    )
    parser.add_argument(
        "--min-seq-len",
        type=int,
        default=0,
        help="Only backfill rows with manifest_sequence_length >= this value.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=0,
        help="Only backfill rows with manifest_sequence_length <= this value.",
    )
    parser.add_argument(
        "--max-confidence-bytes",
        type=int,
        default=0,
        help="Skip very large confidences.json files above this size. Disabled when 0.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of rows to backfill after filtering. Disabled when 0.",
    )
    return parser.parse_args()


def load_summarizer(script_path: Path):
    spec = importlib.util.spec_from_file_location("af3sum", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def parse_int(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def should_update(row: dict[str, str], requested: set[str], min_len: int, max_len: int) -> bool:
    protein = (row.get("protein") or "").upper()
    if requested and protein not in requested:
        return False
    seq_len = parse_int(row.get("manifest_sequence_length") or "")
    if min_len and seq_len < min_len:
        return False
    if max_len and seq_len > max_len:
        return False
    return True


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_tsv)
    output_path = Path(args.output_tsv) if args.output_tsv else summary_path
    summarizer = load_summarizer(Path("/Library/Camille/soma/scripts/summarize_af3_results.py"))
    tier_map = summarizer.load_tier_map(Path(args.inputs_dir))

    fieldnames, rows = read_rows(summary_path)
    requested = {protein.upper() for protein in args.protein}
    updated = 0

    for row in rows:
        if not should_update(row, requested, args.min_seq_len, args.max_seq_len):
            continue
        protein = row["protein"]
        target_dir = Path(args.results_dir) / protein / row["run_name"]
        if not target_dir.exists():
            print(f"[skip] {protein}: missing result directory {target_dir}", flush=True)
            continue

        fresh = summarizer.collect_row(target_dir, tier_map, args.max_confidence_bytes)
        for key in fieldnames:
            if key in fresh:
                row[key] = summarizer.format_value(fresh[key])
        updated += 1
        print(f"[updated] {protein}", flush=True)
        if args.limit and updated >= args.limit:
            break

    write_rows(output_path, fieldnames, rows)
    print(f"Wrote {updated} updated rows to {output_path}", flush=True)


if __name__ == "__main__":
    main()
