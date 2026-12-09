#!/bin/bash
#SBATCH -N 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 2-00:00:00
#SBATCH -o slurm-%j.mpac_eval.out
#SBATCH -e slurm-%j.mpac_eval.err
#SBATCH --job-name=mpac_eval

set -euo pipefail

# Submit from the repository root (or pass REPO_DIR via --export).
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO_DIR}/.venv/bin/activate"

# Optional experiment config (see configs/). Values passed with --export take precedence.
if [ -n "${CONFIG:-}" ]; then
    case "${CONFIG}" in /*) _cfg="${CONFIG}" ;; *) _cfg="${REPO_DIR}/${CONFIG}" ;; esac
    source "${_cfg}"
    echo "Loaded config: ${_cfg}"
fi

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}}"

PY_SCRIPT="${REPO_DIR}/experiments/scripts/run_mpac_evaluation.py"

# ── Configurable via --export at sbatch time ──────────────────────────────
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
BITS="${BITS:-32}"
NUM_TRIALS="${NUM_TRIALS:-1000}"
GAMMA="${GAMMA:-0.25}"
DELTA="${DELTA:-1.0}"
SEEDING_SCHEME="${SEEDING_SCHEME:-lefthash}"
BASE="${BASE:-2}"
CHECKPOINTS="${CHECKPOINTS:-50-100-150-200-250-300}"

MODEL_TAG="$(echo "${MODEL}" | tr '/' '_' | tr '[:upper:]' '[:lower:]')"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/experiments/results/mpac/${MODEL_TAG}_b${BITS}}"

cd "${REPO_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo "================================================"
echo "Job ID:         ${SLURM_JOB_ID}"
echo "Node:           ${SLURMD_NODENAME}"
echo "Python:         $(which python)"
echo "Model:          ${MODEL}"
echo "Bits:           ${BITS}"
echo "Trials:         ${NUM_TRIALS}"
echo "Gamma:          ${GAMMA}"
echo "Delta:          ${DELTA}"
echo "Seeding scheme: ${SEEDING_SCHEME}"
echo "Base:           ${BASE}"
echo "Checkpoints:    ${CHECKPOINTS}"
echo "Output dir:     ${OUTPUT_DIR}"
echo "================================================"

echo "Start time: $(date)"
START=$(date +%s)

time python "${PY_SCRIPT}" \
  --model          "${MODEL}"          \
  --bits           "${BITS}"           \
  --num-trials     "${NUM_TRIALS}"     \
  --gamma          "${GAMMA}"          \
  --delta          "${DELTA}"          \
  --seeding-scheme "${SEEDING_SCHEME}" \
  --base           "${BASE}"           \
  --checkpoints    "${CHECKPOINTS}"    \
  --output-dir     "${OUTPUT_DIR}"

END=$(date +%s)
echo "End time:   $(date)"
echo "Total wall time: $(( (END - START) / 3600 ))h $(( ((END - START) % 3600) / 60 ))m $(( (END - START) % 60 ))s"
