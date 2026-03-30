#!/usr/bin/env bash
set -euo pipefail

# Example usage:
#   bash jobs/run_af3_tier4_vgpu48.sh \
#     /path/to/alphafold3 \
#     /path/to/af3_databases \
#     /path/to/af3_models \
#     /Library/Camille/soma/alphafold3_inputs/tier4_json/tier4_manifest.tsv \
#     /Library/Camille/soma/af3_runs/tier4

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 AF3_ROOT DB_DIR MODEL_DIR MANIFEST_TSV OUTPUT_DIR [EXTRA_AF3_ARGS...]" >&2
  exit 1
fi

AF3_ROOT=$1
DB_DIR=$2
MODEL_DIR=$3
MANIFEST_TSV=$4
OUTPUT_DIR=$5
shift 5

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TF_FORCE_UNIFIED_MEMORY="${TF_FORCE_UNIFIED_MEMORY:-1}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.95}"
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_triton_gemm=false}"

python3 /Library/Camille/soma/scripts/run_af3_manifest.py \
  --manifest "${MANIFEST_TSV}" \
  --af3-root "${AF3_ROOT}" \
  --db-dir "${DB_DIR}" \
  --model-dir "${MODEL_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --skip-existing \
  "$@"
