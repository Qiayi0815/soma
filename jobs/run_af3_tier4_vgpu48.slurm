#!/usr/bin/env bash
#SBATCH --job-name=af3-tier4
#SBATCH --output=/Library/Camille/soma/logs/af3-tier4-%j.out
#SBATCH --error=/Library/Camille/soma/logs/af3-tier4-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --partition=vgpu-48gb

set -euo pipefail

mkdir -p /Library/Camille/soma/logs

# Edit these paths for your environment.
AF3_ROOT="${AF3_ROOT:-/path/to/alphafold3}"
DB_DIR="${DB_DIR:-/path/to/af3_databases}"
MODEL_DIR="${MODEL_DIR:-/path/to/af3_models}"
MANIFEST_TSV="${MANIFEST_TSV:-/Library/Camille/soma/alphafold3_inputs/tier4_json/tier4_manifest.tsv}"
OUTPUT_DIR="${OUTPUT_DIR:-/Library/Camille/soma/af3_runs/tier4}"

# Optional environment setup examples:
# source ~/.bashrc
# conda activate alphafold3
# module load cuda/12.2

bash /Library/Camille/soma/jobs/run_af3_tier4_vgpu48.sh \
  "${AF3_ROOT}" \
  "${DB_DIR}" \
  "${MODEL_DIR}" \
  "${MANIFEST_TSV}" \
  "${OUTPUT_DIR}" \
  --extra-arg=--run_data_pipeline=true \
  --extra-arg=--run_inference=true
