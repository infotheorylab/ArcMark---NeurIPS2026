#!/bin/bash
# Submit 6 MPAC jobs: 2 models × 3 bit sizes (16, 24, 32).
# Defaults from submit_mpac_eval.sh: gamma=0.25, delta=1.0, lefthash, base=2,
# 1000 trials, checkpoints 50..300.

set -euo pipefail

cd "$(dirname "$0")/../.."   # repository root

MODELS=(
    "meta-llama/Llama-3.1-8B-Instruct"
    "Qwen/Qwen3-8B"
)
BITS=(16 24 32)

for MODEL in "${MODELS[@]}"; do
    for B in "${BITS[@]}"; do
        echo "Submitting: MODEL=${MODEL}  BITS=${B}"
        sleep 1
        sbatch \
            --export=ALL,CONFIG=configs/mpac.env,MODEL="${MODEL}",BITS="${B}" \
            scripts/slurm/submit_mpac_eval.sh
    done
done

echo "All 6 MPAC jobs submitted. Check with: squeue -u \$USER"
