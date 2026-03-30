#!/usr/bin/env python3
"""Run AlphaFold 3 over a manifest of JSON inputs."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to tier4_manifest.tsv.")
    parser.add_argument(
        "--af3-root",
        required=True,
        help="Path to the local AlphaFold 3 repository checkout.",
    )
    parser.add_argument(
        "--db-dir",
        required=True,
        help="Path to the AlphaFold 3 databases directory.",
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the AlphaFold 3 model parameters directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for AlphaFold 3 outputs.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip targets whose output directory already exists and is non-empty.",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra argument passed through to run_alphafold.py. Can be repeated.",
    )
    return parser.parse_args()


def output_exists(target_dir: Path) -> bool:
    return target_dir.exists() and any(target_dir.iterdir())


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest, sep="\t")
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    run_script = Path(args.af3_root) / "run_alphafold.py"
    if not run_script.exists():
        raise FileNotFoundError(f"Could not find {run_script}")

    env = os.environ.copy()
    env.setdefault("TF_FORCE_UNIFIED_MEMORY", "1")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

    for row in manifest.to_dict(orient="records"):
        protein = row["protein"]
        input_json = Path(row["json_path"])
        target_dir = output_root / protein
        if args.skip_existing and output_exists(target_dir):
            print(f"[skip] {protein}: output exists at {target_dir}")
            continue

        cmd = [
            "python3",
            str(run_script),
            f"--json_path={input_json}",
            f"--model_dir={args.model_dir}",
            f"--db_dir={args.db_dir}",
            f"--output_dir={target_dir}",
        ]
        cmd.extend(args.extra_arg)

        print(f"[run] {protein}")
        print("      " + " ".join(shlex.quote(part) for part in cmd))
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
