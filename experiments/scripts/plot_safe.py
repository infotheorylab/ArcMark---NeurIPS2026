"""Plotting helpers that gracefully handle missing fonts on cluster nodes.

Some cluster nodes don't ship DejaVu Sans (matplotlib's default font),
which causes `fig.savefig()` or `fig.tight_layout()` to raise
`ValueError: Failed to find font DejaVu Sans`, halting an entire
evaluation pipeline AFTER the numerical results have been computed.

Importing this module once (at the top of any eval script that plots)
configures matplotlib to fall back to any available sans-serif font and
also provides `safe_savefig()` which never raises — it prints a warning
and moves on if plotting fails for any reason.
"""

from __future__ import annotations

import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ── Configure font fallback ───────────────────────────────────────────────
# Prefer DejaVu Sans if available, but also allow any of several common
# system sans-serif fonts so we don't crash on nodes that lack DejaVu.
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = [
    "DejaVu Sans",
    "Nimbus Sans",
    "Nimbus Sans L",
    "Liberation Sans",
    "Arial",
    "Helvetica",
    "sans-serif",
]
# Allow matplotlib to fall back rather than erroring out when it can't
# find the requested font.
matplotlib.rcParams["font.serif"] = matplotlib.rcParams["font.sans-serif"]


def safe_savefig(fig, path: Path | str, **kwargs) -> bool:
    """Save a matplotlib figure; log + return False on failure instead of raising.

    Use this instead of `fig.savefig(...)` in evaluation scripts so that a
    plot-time error (typically font-related) does not halt the script
    after the numerical results have already been saved.
    """
    try:
        fig.savefig(path, **kwargs)
        plt.close(fig)
        print(f"Plot saved: {path}")
        return True
    except Exception as e:
        plt.close(fig)
        print(f"[WARN] Plot FAILED ({path}): {type(e).__name__}: {e}")
        traceback.print_exc()
        return False
