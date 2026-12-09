#!/bin/bash
#SBATCH --job-name=zerobit_det
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-zerobit-%j.out

# Submit from the repository root (or pass REPO_DIR via --export).
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO_DIR}/.venv/bin/activate"

# Optional experiment config (see configs/). Values passed with --export take precedence.
if [ -n "${CONFIG:-}" ]; then
    case "${CONFIG}" in /*) _cfg="${CONFIG}" ;; *) _cfg="${REPO_DIR}/${CONFIG}" ;; esac
    source "${_cfg}"
    echo "Loaded config: ${_cfg}"
fi
cd "${REPO_DIR}"

MODEL="${MODEL:-Qwen/Qwen3-8B}"
NUM_TRIALS="${NUM_TRIALS:-1000}"
LENGTHS="${LENGTHS:-50,100,150,200,250}"
MODEL_TAG="$(echo "${MODEL}" | tr '/' '_' | tr '[:upper:]' '[:lower:]')"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/experiments/results/zerobit/${MODEL_TAG}}"
mkdir -p "${OUTPUT_DIR}"

python experiments/scripts/run_zerobit_detection.py \
    --model "${MODEL}" \
    --num-trials "${NUM_TRIALS}" \
    --lengths "${LENGTHS}" \
    --output-dir "${OUTPUT_DIR}"
