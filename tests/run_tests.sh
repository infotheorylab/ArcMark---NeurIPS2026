#!/usr/bin/env bash
# ============================================================
# ArcMark Test Runner
# Runs fast and/or slow tests with timing and progress output.
# Legacy comparison tests are always excluded.
#
# Usage:
#   bash tests/run_tests.sh              # sync env + run all tests
#   bash tests/run_tests.sh --fast-only  # sync env + fast tests only
#   bash tests/run_tests.sh --slow-only  # sync env + slow tests only
#   bash tests/run_tests.sh --no-sync    # skip uv sync
# ============================================================

set -euo pipefail

# ── Flags ────────────────────────────────────────────────────
RUN_FAST=true
RUN_SLOW=true
DO_SYNC=true

for arg in "$@"; do
    case "$arg" in
        --fast-only) RUN_SLOW=false ;;
        --slow-only) RUN_FAST=false ;;
        --no-sync)   DO_SYNC=false ;;
        *)
            echo "Unknown flag: $arg"
            echo "Usage: bash tests/run_tests.sh [--fast-only] [--slow-only] [--no-sync]"
            exit 1
            ;;
    esac
done

# ── Resolve project root (parent of tests/) ─────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

IGNORE_LEGACY="--ignore=tests/test_legacy_comparison.py"
TOTAL_START=$SECONDS
FAST_EXIT=0
SLOW_EXIT=0

# ── Helper ───────────────────────────────────────────────────
banner() {
    echo ""
    echo "============================================================"
    echo "  $1"
    echo "============================================================"
    echo ""
}

format_time() {
    local secs=$1
    printf "%dm %02ds" $((secs / 60)) $((secs % 60))
}

# ── Environment sync ─────────────────────────────────────────
if $DO_SYNC; then
    banner "SYNCING UV ENVIRONMENT"
    uv sync
    echo ""
fi

# ── Environment info ─────────────────────────────────────────
banner "ENVIRONMENT"
echo "Project root : $PROJECT_ROOT"
echo "Python       : $(uv run python --version)"
uv run python -c "
import torch
print(f'PyTorch      : {torch.__version__}')
print(f'CUDA         : {torch.cuda.is_available()} ({torch.version.cuda or \"n/a\"})')
mps = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
print(f'MPS          : {mps}')
"
echo ""

# ── Fast tests ───────────────────────────────────────────────
if $RUN_FAST; then
    banner "FAST TESTS  (excluding legacy and slow)"
    FAST_START=$SECONDS

    set +e
    uv run pytest tests/ \
        -v \
        -m "not slow" \
        "$IGNORE_LEGACY" \
        --tb=short
    FAST_EXIT=$?
    set -e

    FAST_ELAPSED=$((SECONDS - FAST_START))
    echo ""
    if [ $FAST_EXIT -eq 0 ]; then
        echo ">>> Fast tests PASSED in $(format_time $FAST_ELAPSED)"
    else
        echo ">>> Fast tests FAILED in $(format_time $FAST_ELAPSED)"
    fi
fi

# ── Slow tests ───────────────────────────────────────────────
if $RUN_SLOW; then
    banner "SLOW TESTS  (model downloads may be required)"
    SLOW_START=$SECONDS

    set +e
    uv run pytest tests/ \
        -v \
        -s \
        -m "slow" \
        "$IGNORE_LEGACY" \
        --tb=short
    SLOW_EXIT=$?
    set -e

    SLOW_ELAPSED=$((SECONDS - SLOW_START))
    echo ""
    if [ $SLOW_EXIT -eq 0 ]; then
        echo ">>> Slow tests PASSED in $(format_time $SLOW_ELAPSED)"
    else
        echo ">>> Slow tests FAILED in $(format_time $SLOW_ELAPSED)"
    fi
fi

# ── Summary ──────────────────────────────────────────────────
TOTAL_ELAPSED=$((SECONDS - TOTAL_START))
banner "SUMMARY"

if $RUN_FAST; then
    STATUS="PASS"; [ $FAST_EXIT -ne 0 ] && STATUS="FAIL"
    echo "  Fast tests : $STATUS  ($(format_time $FAST_ELAPSED))"
fi
if $RUN_SLOW; then
    STATUS="PASS"; [ $SLOW_EXIT -ne 0 ] && STATUS="FAIL"
    echo "  Slow tests : $STATUS  ($(format_time $SLOW_ELAPSED))"
fi

echo ""
echo "  Total time : $(format_time $TOTAL_ELAPSED)"
echo ""

# Exit non-zero if either suite failed
if [ $FAST_EXIT -ne 0 ] || [ $SLOW_EXIT -ne 0 ]; then
    exit 1
fi
