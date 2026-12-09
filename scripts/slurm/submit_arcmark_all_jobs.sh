#!/bin/bash
# Submit 12 jobs: 3 paper models × 4 payload sizes for run_evaluation_all_attack.py.
# Run from anywhere; jobs are submitted from the repository root.
# Paper settings come from configs/main_eval.env.

set -euo pipefail

cd "$(dirname "$0")/../.."   # repository root

JOBS=()
# Paper models x payloads (1-4 bytes = 8/16/24/32 bits)
for M in "meta-llama/Llama-3.1-8B-Instruct" "Qwen/Qwen3-8B" "mistralai/Mistral-7B-Instruct-v0.3"; do
    for B in 8 16 24 32; do JOBS+=("${M}:${B}"); done
done

for entry in "${JOBS[@]}"; do
    MODEL="${entry%:*}"
    B="${entry##*:}"
    echo "Submitting: MODEL=${MODEL}  BITS=${B}"
    sleep 1
    TRIALS=1000; [ "${B}" = "32" ] && TRIALS=500   # paper: 500 trials for 4-byte payloads
    sbatch \
        --export=ALL,CONFIG=configs/main_eval.env,MODEL="${MODEL}",BITS="${B}",NUM_TRIALS="${TRIALS}" \
        scripts/slurm/submit_arcmark_eval_all.sh
done

echo "All ${#JOBS[@]} jobs submitted. Check with: squeue -u \$USER"
