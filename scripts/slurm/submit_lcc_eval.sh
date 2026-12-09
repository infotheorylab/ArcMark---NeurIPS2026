#!/bin/bash
#SBATCH -N 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o slurm-%j.lcc_eval.out
#SBATCH -e slurm-%j.lcc_eval.err
#SBATCH --job-name=lcc_eval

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

PY_SCRIPT="${REPO_DIR}/experiments/scripts/run_lcc_evaluation.py"

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
BITS="${BITS:-16}"
NUM_TRIALS="${NUM_TRIALS:-200}"
GENERATION_LENGTH="${GENERATION_LENGTH:-64}"
PROMPT_LENGTH="${PROMPT_LENGTH:-256}"
LANGUAGE="${LANGUAGE:-python}"

MODEL_TAG="$(echo "${MODEL}" | tr '/' '_' | tr '[:upper:]' '[:lower:]')"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/experiments/results/lcc/${MODEL_TAG}_b${BITS}_${LANGUAGE}}"

cd "${REPO_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo "================================================"
echo "Job ID:            ${SLURM_JOB_ID}"
echo "Node:              ${SLURMD_NODENAME}"
echo "Model:             ${MODEL}"
echo "Bits:              ${BITS}"
echo "Trials:            ${NUM_TRIALS}"
echo "Generation length: ${GENERATION_LENGTH}"
echo "Prompt length:     ${PROMPT_LENGTH}"
echo "Language:          ${LANGUAGE}"
echo "Output dir:        ${OUTPUT_DIR}"
echo "================================================"

echo "Start time: $(date)"
START=$(date +%s)

time python "${PY_SCRIPT}" \
  --model              "${MODEL}"             \
  --bits               "${BITS}"              \
  --num-trials         "${NUM_TRIALS}"        \
  --generation-length  "${GENERATION_LENGTH}" \
  --prompt-length      "${PROMPT_LENGTH}"     \
  --language           "${LANGUAGE}"          \
  --output-dir         "${OUTPUT_DIR}"

END=$(date +%s)
echo "End time:   $(date)"
echo "Total wall time: $(( (END - START) / 3600 ))h $(( ((END - START) % 3600) / 60 ))m $(( (END - START) % 60 ))s"
