#!/bin/bash
#SBATCH -N 1
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 2-00:00:00
#SBATCH -o slurm-%j.arcmark_eval.out
#SBATCH -e slurm-%j.arcmark_eval.err
#SBATCH --job-name=arcmark_eval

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

PY_SCRIPT="${REPO_DIR}/experiments/scripts/run_evaluation_all_attack.py"

# ── Configurable via --export at sbatch time ──────────────────────────────
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
BITS="${BITS:-8}"
CODEBOOK="${CODEBOOK:-hash_column}"
NUM_TRIALS="${NUM_TRIALS:-1000}"
METHODS="${METHODS:-arcmark bimark}"
BIMARK_DELTA_TILDE="${BIMARK_DELTA_TILDE:-1}"
SIDE_INFO_MODE="${SIDE_INFO_MODE:-normalized}"
NUM_KEYS="${NUM_KEYS:-256}"
CHECKPOINTS="${CHECKPOINTS:-50-100-150-200-250-300}"
CONTEXT_WIDTH="${CONTEXT_WIDTH:-3}"
HASH_KEYS="${HASH_KEYS:-true}"
ATTACKS="${ATTACKS:-none french german chinese}"
ATTACK_RATIOS="${ATTACK_RATIOS:-0.1 0.2 0.3}"

# Derive a short tag for output dir if caller didn't override.
MODEL_TAG="$(echo "${MODEL}" | tr '/' '_' | tr '[:upper:]' '[:lower:]')"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/experiments/results/all_attack/${MODEL_TAG}_b${BITS}}"

cd "${REPO_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo "================================================"
echo "Job ID:         ${SLURM_JOB_ID}"
echo "Node:           ${SLURMD_NODENAME}"
echo "Python:         $(which python)"
echo "Model:          ${MODEL}"
echo "Bits:           ${BITS}"
echo "Codebook:       ${CODEBOOK}"
echo "Trials:         ${NUM_TRIALS}"
echo "Methods:        ${METHODS}"
echo "BiMark delta:   ${BIMARK_DELTA_TILDE}"
echo "Side info mode: ${SIDE_INFO_MODE}"
echo "Num keys:       ${NUM_KEYS}"
echo "Checkpoints:    ${CHECKPOINTS}"
echo "Context width:  ${CONTEXT_WIDTH}"
echo "Hash keys:      ${HASH_KEYS}"
echo "Attack(s):      ${ATTACKS}"
echo "Attack ratios:  ${ATTACK_RATIOS}"
echo "Output dir:     ${OUTPUT_DIR}"
echo "================================================"

python -c "import sys; print(sys.executable)"

echo "Start time: $(date)"
START=$(date +%s)

time python "${PY_SCRIPT}" \
  --model              "${MODEL}"              \
  --bits               "${BITS}"               \
  --codebook           "${CODEBOOK}"           \
  --num-trials         "${NUM_TRIALS}"         \
  --methods            ${METHODS}              \
  --bimark-delta-tilde "${BIMARK_DELTA_TILDE}" \
  --side-info-mode     "${SIDE_INFO_MODE}"     \
  --checkpoints        "${CHECKPOINTS}"        \
  --context-width      "${CONTEXT_WIDTH}"      \
  --attacks            ${ATTACKS}              \
  --attack-ratios      ${ATTACK_RATIOS}        \
  --output-dir         "${OUTPUT_DIR}"         \
  --num-keys           "${NUM_KEYS}"           \
  $( [[ "${HASH_KEYS}" == "false" ]] && echo "--no-hash-keys" )

END=$(date +%s)
echo "End time:   $(date)"
echo "Total wall time: $(( (END - START) / 3600 ))h $(( ((END - START) % 3600) / 60 ))m $(( (END - START) % 60 ))s"
