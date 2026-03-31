#!/usr/bin/env python3
"""Analyze the local structural environment around PILRA residue 78."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, NeighborSearch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        default="/Library/Camille/soma/batch_results/PILRA/pilra",
        help="Directory containing PILRA AF3 outputs.",
    )
    parser.add_argument(
        "--output-dir",
        default="/Library/Camille/soma/plots/pilra_res78",
        help="Directory for outputs.",
    )
    return parser.parse_args()


def residue_plddt(residues, atom_plddts):
    counts = [len([a for a in r.get_atoms()]) for r in residues]
    vals = []
    i = 0
    for c in counts:
        vals.append(float(np.mean(atom_plddts[i : i + c])))
        i += c
    return np.array(vals)


def main() -> None:
    args = parse_args()
    base = Path(args.base_dir)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    conf = json.loads((base / "pilra_confidences.json").read_text())
    atom_plddts = np.array(conf["atom_plddts"], dtype=float)
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("PILRA", base / "pilra_model.cif")
    residues = [r for r in structure.get_residues() if r.id[0] == " "]
    res_plddt = residue_plddt(residues, atom_plddts)

    target = residues[77]
    target_atoms = list(target.get_atoms())
    ns = NeighborSearch(list(structure.get_atoms()))
    neighbors = ns.search_all(5.0, level="R")
    records = []
    seen = set()
    for a in target_atoms:
        for atom in ns.search(a.coord, 5.0, level="A"):
            parent = atom.get_parent()
            if parent == target or parent.id[0] != " ":
                continue
            resseq = parent.id[1]
            key = resseq
            if key in seen:
                continue
            min_dist = min(np.linalg.norm(a.coord - b.coord) for a in target_atoms for b in parent.get_atoms())
            records.append(
                {
                    "neighbor_resseq": resseq,
                    "neighbor_resname": parent.resname,
                    "min_atom_distance": float(min_dist),
                    "neighbor_residue_plddt": float(res_plddt[resseq - 1]),
                }
            )
            seen.add(key)
    neigh_df = pd.DataFrame(records).sort_values("min_atom_distance")
    neigh_df.to_csv(outdir / "pilra_res78_neighbors.tsv", sep="\t", index=False)

    seq = json.loads((base / "pilra_data.json").read_text())["sequences"][0]["protein"]["sequence"]
    context = []
    for idx in range(68, 89):
        context.append(
            {
                "resseq": idx,
                "aa": seq[idx - 1],
                "resname": residues[idx - 1].resname,
                "residue_plddt": float(res_plddt[idx - 1]),
            }
        )
    context_df = pd.DataFrame(context)
    context_df.to_csv(outdir / "pilra_res78_local_profile.tsv", sep="\t", index=False)

    summary = pd.DataFrame(
        [
            {
                "target_resseq": 78,
                "target_resname": target.resname,
                "sequence_letter_at_78": seq[77],
                "sequence_letter_at_74": seq[73],
                "target_residue_plddt": float(res_plddt[77]),
                "window_68_88_mean_plddt": float(context_df["residue_plddt"].mean()),
                "neighbor_count_within_5A": len(neigh_df),
            }
        ]
    )
    summary.to_csv(outdir / "pilra_res78_summary.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(context_df["resseq"], context_df["residue_plddt"], marker="o")
    ax.axvline(78, color="red", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Residue Index")
    ax.set_ylabel("Residue-level pLDDT")
    ax.set_title("PILRA Local pLDDT Profile Around Residue 78")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "pilra_res78_local_profile.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Residue 78 in current model: {target.resname} / sequence letter {seq[77]}")
    print(f"Wrote outputs to {outdir}")


if __name__ == "__main__":
    main()
