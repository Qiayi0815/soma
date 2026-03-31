#!/usr/bin/env python3
"""Summarize AlphaFold 3 batch results into a tabular per-protein report."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        default="/Library/Camille/soma/batch_results",
        help="Root directory containing AF3 output folders.",
    )
    parser.add_argument(
        "--inputs-dir",
        default="/Library/Camille/soma/alphafold3_inputs",
        help="Root directory containing tier manifests.",
    )
    parser.add_argument(
        "--output",
        default="/Library/Camille/soma/batch_results/af3_summary.tsv",
        help="Output TSV path.",
    )
    parser.add_argument(
        "--protein",
        action="append",
        default=[],
        help="Limit summarization to a specific protein symbol. Can be repeated.",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=0,
        help="Skip proteins longer than this manifest sequence length. Disabled when set to 0.",
    )
    parser.add_argument(
        "--max-confidence-bytes",
        type=int,
        default=50_000_000,
        help=(
            "Skip parsing large confidences.json files above this size and leave "
            "heavy confidence-derived columns blank. Set to 0 to disable."
        ),
    )
    return parser.parse_args()


def safe_mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def safe_median(values: list[float]) -> float | None:
    return median(values) if values else None


def safe_std(values: list[float]) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return 0.0
    return pstdev(values)


def read_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def load_tier_map(inputs_dir: Path) -> dict[str, dict[str, str | int]]:
    tier_map: dict[str, dict[str, str | int]] = {}
    for manifest in sorted(inputs_dir.glob("tier*_json*/tier*_manifest.tsv")):
        with manifest.open() as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                protein = (row.get("protein") or "").strip()
                if not protein:
                    continue
                tier_text = (row.get("tier") or "").strip()
                seq_len_text = (row.get("sequence_length") or "").strip()
                info: dict[str, str | int] = {
                    "tier": int(tier_text) if tier_text else "",
                    "sequence_length": int(seq_len_text) if seq_len_text else "",
                    "manifest": str(manifest),
                }
                tier_map[protein] = info
    return tier_map


def summarize_confidences(conf_path: Path) -> dict[str, float | int | None]:
    confidences = read_json(conf_path)
    atom_plddts = confidences.get("atom_plddts", [])
    pae = confidences.get("pae", [])
    token_count = len(confidences.get("token_res_ids", []))
    pae_count = sum(len(row) for row in pae) if pae else 0
    pae_sum = sum(sum(row) for row in pae) if pae else 0.0
    pae_min = min((min(row) for row in pae if row), default=None)
    pae_max = max((max(row) for row in pae if row), default=None)
    plddt_mean = safe_mean(atom_plddts)
    plddt_median = safe_median(atom_plddts)

    return {
        "token_count": token_count,
        "atom_count": len(atom_plddts),
        "plddt_mean": plddt_mean,
        "plddt_median": plddt_median,
        "plddt_frac_ge_90": sum(v >= 90 for v in atom_plddts) / len(atom_plddts) if atom_plddts else None,
        "plddt_frac_ge_70": sum(v >= 70 for v in atom_plddts) / len(atom_plddts) if atom_plddts else None,
        "plddt_frac_lt_50": sum(v < 50 for v in atom_plddts) / len(atom_plddts) if atom_plddts else None,
        "pae_mean": (pae_sum / pae_count) if pae_count else None,
        "pae_median": None,
        "pae_min": pae_min,
        "pae_max": pae_max,
    }


def summarize_sample(sample_dir: Path) -> dict[str, float | int | None]:
    summary = read_json(sample_dir / "summary_confidences.json")
    confidence_metrics = summarize_confidences(sample_dir / "confidences.json")
    return {
        "ranking_score": summary.get("ranking_score"),
        "ptm": summary.get("ptm"),
        "fraction_disordered": summary.get("fraction_disordered"),
        "has_clash": summary.get("has_clash"),
        **confidence_metrics,
    }


def format_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def blank_confidence_metrics() -> dict[str, float | int | None]:
    return {
        "token_count": None,
        "atom_count": None,
        "plddt_mean": None,
        "plddt_median": None,
        "plddt_frac_ge_90": None,
        "plddt_frac_ge_70": None,
        "plddt_frac_lt_50": None,
        "pae_mean": None,
        "pae_median": None,
        "pae_min": None,
        "pae_max": None,
    }


def maybe_summarize_confidences(conf_path: Path, max_confidence_bytes: int) -> tuple[dict[str, float | int | None], bool]:
    if max_confidence_bytes and conf_path.stat().st_size > max_confidence_bytes:
        return blank_confidence_metrics(), True
    return summarize_confidences(conf_path), False


def collect_row(
    target_dir: Path,
    tier_map: dict[str, dict[str, str | int]],
    max_confidence_bytes: int,
) -> dict[str, object]:
    protein = target_dir.parent.name
    run_name = target_dir.name
    info = tier_map.get(protein, {})

    top_summary = read_json(target_dir / f"{run_name}_summary_confidences.json")
    top_conf_path = target_dir / f"{run_name}_confidences.json"
    top_conf_metrics, top_conf_skipped = maybe_summarize_confidences(top_conf_path, max_confidence_bytes)

    sample_dirs = sorted(path for path in target_dir.glob("seed-*") if path.is_dir())
    sample_metrics = []
    skipped_sample_confidence_count = 0
    for path in sample_dirs:
        summary = read_json(path / "summary_confidences.json")
        confidence_metrics, skipped = maybe_summarize_confidences(path / "confidences.json", max_confidence_bytes)
        if skipped:
            skipped_sample_confidence_count += 1
        sample_metrics.append(
            {
                "ranking_score": summary.get("ranking_score"),
                "ptm": summary.get("ptm"),
                "fraction_disordered": summary.get("fraction_disordered"),
                "has_clash": summary.get("has_clash"),
                **confidence_metrics,
            }
        )

    row: dict[str, object] = {
        "protein": protein,
        "run_name": run_name,
        "tier": info.get("tier", ""),
        "manifest_sequence_length": info.get("sequence_length", ""),
        "result_token_count": top_conf_metrics["token_count"] or info.get("sequence_length", ""),
        "sample_count": len(sample_metrics),
        "top_confidence_bytes": top_conf_path.stat().st_size,
        "top_confidences_skipped": int(top_conf_skipped),
        "sample_confidences_skipped_count": skipped_sample_confidence_count,
        "top_ranking_score": top_summary.get("ranking_score"),
        "top_ptm": top_summary.get("ptm"),
        "top_fraction_disordered": top_summary.get("fraction_disordered"),
        "top_has_clash": top_summary.get("has_clash"),
        "top_plddt_mean": top_conf_metrics["plddt_mean"],
        "top_plddt_median": top_conf_metrics["plddt_median"],
        "top_plddt_frac_ge_90": top_conf_metrics["plddt_frac_ge_90"],
        "top_plddt_frac_ge_70": top_conf_metrics["plddt_frac_ge_70"],
        "top_plddt_frac_lt_50": top_conf_metrics["plddt_frac_lt_50"],
        "top_pae_mean": top_conf_metrics["pae_mean"],
        "top_pae_median": top_conf_metrics["pae_median"],
        "top_pae_min": top_conf_metrics["pae_min"],
        "top_pae_max": top_conf_metrics["pae_max"],
    }

    metrics_to_aggregate = [
        "ranking_score",
        "ptm",
        "fraction_disordered",
        "has_clash",
        "plddt_mean",
        "plddt_frac_ge_90",
        "plddt_frac_ge_70",
        "plddt_frac_lt_50",
        "pae_mean",
        "pae_median",
    ]
    for metric in metrics_to_aggregate:
        values = [sample[metric] for sample in sample_metrics if sample.get(metric) is not None]
        row[f"sample_{metric}_mean"] = safe_mean(values)
        row[f"sample_{metric}_std"] = safe_std(values)
        row[f"sample_{metric}_min"] = min(values) if values else None
        row[f"sample_{metric}_max"] = max(values) if values else None

    row["softness_proxy"] = (
        (
            (row["top_fraction_disordered"] or 0.0)
            + (row["top_plddt_frac_lt_50"] or 0.0)
            + ((row["sample_plddt_mean_std"] or 0.0) / 10.0)
            + ((row["sample_pae_mean_std"] or 0.0) / 10.0)
        )
        if sample_metrics and row["top_plddt_frac_lt_50"] is not None
        else None
    )
    row["rigidity_proxy"] = (
        (
            (row["top_plddt_frac_ge_90"] or 0.0)
            + (row["top_plddt_frac_ge_70"] or 0.0)
            + (row["top_ptm"] or 0.0)
            - (row["top_fraction_disordered"] or 0.0)
            - (row["top_plddt_frac_lt_50"] or 0.0)
            - ((row["top_pae_mean"] or 0.0) / 31.0)
        )
        if sample_metrics and row["top_plddt_frac_ge_90"] is not None and row["top_pae_mean"] is not None
        else None
    )
    return row


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    inputs_dir = Path(args.inputs_dir)
    output_path = Path(args.output)
    tier_map = load_tier_map(inputs_dir)
    requested = {protein.upper() for protein in args.protein}

    rows: list[dict[str, object]] = []
    for protein_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        protein_name = protein_dir.name.upper()
        if requested and protein_name not in requested:
            continue
        info = tier_map.get(protein_name, {})
        manifest_length = int(info.get("sequence_length") or 0)
        if args.max_seq_len and manifest_length and manifest_length > args.max_seq_len:
            continue
        target_dirs = [path for path in protein_dir.iterdir() if path.is_dir()]
        for target_dir in target_dirs:
            expected_summary = target_dir / f"{target_dir.name}_summary_confidences.json"
            expected_conf = target_dir / f"{target_dir.name}_confidences.json"
            if not expected_summary.exists() or not expected_conf.exists():
                continue
            rows.append(collect_row(target_dir, tier_map, args.max_confidence_bytes))

    if not rows:
        raise SystemExit(f"No AF3 result folders found under {results_dir}")

    fieldnames = list(rows[0].keys())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(value) for key, value in row.items()})

    print(f"Wrote {len(rows)} summarized AF3 results to {output_path}")


if __name__ == "__main__":
    main()
