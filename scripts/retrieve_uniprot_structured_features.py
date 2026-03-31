#!/usr/bin/env python3
"""Retrieve structured UniProt JSON feature annotations for a protein table."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input TSV with `protein` and `uniprot_id` columns.")
    parser.add_argument("--output", required=True, help="Output TSV with structured feature columns.")
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="Directory to cache raw UniProt JSON responses.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.15,
        help="Sleep between requests to avoid hammering the UniProt API.",
    )
    return parser.parse_args()


def fetch_entry(accession: str, cache_dir: Path) -> dict:
    cache_path = cache_dir / f"{accession}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())

    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "codex-uniprot-structured-features/1.0",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = response.read().decode("utf-8")
    cache_path.write_text(payload)
    return json.loads(payload)


def feature_type_counts(entry: dict) -> Counter:
    counts: Counter = Counter()
    for feature in entry.get("features", []):
        ftype = str(feature.get("type", "")).strip()
        if ftype:
            counts[ftype] += 1
    return counts


def comment_texts(entry: dict, comment_type: str) -> list[str]:
    texts: list[str] = []
    for comment in entry.get("comments", []):
        if comment.get("commentType") != comment_type:
            continue
        if comment_type == "SUBCELLULAR LOCATION":
            for loc in comment.get("subcellularLocations", []):
                location = loc.get("location", {})
                if location.get("value"):
                    texts.append(str(location["value"]))
                topology = loc.get("topology", {})
                if topology.get("value"):
                    texts.append(str(topology["value"]))
        elif comment_type == "SUBUNIT":
            for block in comment.get("texts", []):
                value = block.get("value")
                if value:
                    texts.append(str(value))
    return texts


def keyword_names(entry: dict) -> list[str]:
    return [str(x.get("name", "")) for x in entry.get("keywords", []) if x.get("name")]


def parse_entry(accession: str, entry: dict) -> dict:
    counts = feature_type_counts(entry)
    subcellular = " | ".join(comment_texts(entry, "SUBCELLULAR LOCATION"))
    subunit = " | ".join(comment_texts(entry, "SUBUNIT"))
    keywords = keyword_names(entry)
    kw_lower = [k.lower() for k in keywords]
    subcell_lower = subcellular.lower()
    subunit_lower = subunit.lower()

    return {
        "uniprot_id": accession,
        "feature_signal_count": counts.get("Signal", 0),
        "feature_transit_count": counts.get("Transit peptide", 0),
        "feature_propep_count": counts.get("Propeptide", 0),
        "feature_chain_count": counts.get("Chain", 0),
        "feature_peptide_count": counts.get("Peptide", 0),
        "feature_glyco_count": counts.get("Glycosylation", 0),
        "feature_modres_count": counts.get("Modified residue", 0),
        "feature_lipid_count": counts.get("Lipidation", 0),
        "feature_disulfide_count": counts.get("Disulfide bond", 0),
        "feature_tm_count": counts.get("Transmembrane", 0),
        "feature_topodom_count": counts.get("Topological domain", 0),
        "feature_domain_count": counts.get("Domain", 0),
        "feature_repeat_count": counts.get("Repeat", 0),
        "feature_motif_count": counts.get("Motif", 0),
        "feature_region_count": counts.get("Region", 0),
        "subcellular_location_text": subcellular,
        "subunit_text": subunit,
        "kw_secreted": int(any("secreted" in k for k in kw_lower) or "secreted" in subcell_lower),
        "kw_glycoprotein": int(any("glycoprotein" in k for k in kw_lower)),
        "kw_cytokine": int(any("cytokine" in k for k in kw_lower)),
        "kw_membrane": int(any("membrane" in k for k in kw_lower) or "membrane" in subcell_lower),
        "kw_cell_membrane": int("cell membrane" in subcell_lower),
        "kw_extracellular": int("extracellular" in subcell_lower or "secreted" in subcell_lower),
        "kw_receptor_complex": int("receptor" in subunit_lower or "complex" in subunit_lower),
        "kw_homodimer_oligomer": int(
            any(token in subunit_lower for token in ["homodimer", "heterodimer", "oligomer", "complex"])
        ),
    }


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input, sep="\t").fillna("")
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    accessions = sorted(
        {
            str(acc).strip()
            for acc in df["uniprot_id"].tolist()
            if str(acc).strip() and str(acc).strip().lower() != "nan"
        }
    )

    rows = []
    for idx, accession in enumerate(accessions, start=1):
        try:
            entry = fetch_entry(accession, cache_dir)
            rows.append(parse_entry(accession, entry))
        except urllib.error.HTTPError as exc:
            rows.append({"uniprot_id": accession, "fetch_error": f"http_{exc.code}"})
        except Exception as exc:  # pragma: no cover - defensive
            rows.append({"uniprot_id": accession, "fetch_error": str(exc)})
        if idx % 20 == 0 or idx == len(accessions):
            print(f"Fetched {idx}/{len(accessions)} UniProt entries")
        time.sleep(args.sleep_seconds)

    feat_df = pd.DataFrame(rows)
    merged = df.merge(feat_df, on="uniprot_id", how="left")

    # Composite flags useful for compact_assay_biased mechanism interpretation.
    merged["has_any_ptm_feature"] = (
        (merged["feature_glyco_count"].fillna(0) > 0)
        | (merged["feature_modres_count"].fillna(0) > 0)
        | (merged["feature_lipid_count"].fillna(0) > 0)
        | (merged["feature_disulfide_count"].fillna(0) > 0)
    ).astype(int)
    merged["has_maturation_processing"] = (
        (merged["feature_signal_count"].fillna(0) > 0)
        | (merged["feature_propep_count"].fillna(0) > 0)
        | (merged["feature_peptide_count"].fillna(0) > 0)
        | (merged["feature_chain_count"].fillna(0) > 1)
    ).astype(int)
    merged["is_membrane_or_surface"] = (
        (merged["feature_tm_count"].fillna(0) > 0)
        | (merged["kw_membrane"].fillna(0) > 0)
        | (merged["kw_cell_membrane"].fillna(0) > 0)
    ).astype(int)
    merged["is_secreted_or_extracellular"] = (
        (merged["kw_secreted"].fillna(0) > 0)
        | (merged["kw_extracellular"].fillna(0) > 0)
        | (merged["feature_signal_count"].fillna(0) > 0)
    ).astype(int)
    merged["has_complex_assembly_signal"] = (
        (merged["kw_receptor_complex"].fillna(0) > 0)
        | (merged["kw_homodimer_oligomer"].fillna(0) > 0)
    ).astype(int)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output, sep="\t", index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
