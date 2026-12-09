#!/bin/bash
# Fetch the MPAC baseline (Yoo et al., 2024) used by
# experiments/scripts/run_mpac_evaluation.py. It is a third-party repository
# and is not vendored here; it is cloned into external/mpac and pinned to the
# commit used for the paper experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
MPAC_URL="https://github.com/bangawayoo/mb-lm-watermarking"
MPAC_COMMIT="07911026575f01400bc03d76a4f2aff498d0911f"
if [ ! -d external/mpac/.git ]; then
    mkdir -p external
    git clone "${MPAC_URL}" external/mpac
fi
git -C external/mpac checkout --quiet "${MPAC_COMMIT}"
echo "MPAC ready at external/mpac (commit ${MPAC_COMMIT})"
