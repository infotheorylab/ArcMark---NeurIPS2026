"""BiMark competitor watermark (Feng et al., 2025).

Reference: https://github.com/Kx-Feng/BiMark

Re-exports the fixed BiMark LogitsProcessor and decoder used in the
ArcMark vs BiMark evaluation (evaluate_arcmark_bimark.py), so the same
validated implementation can be used by the benchmark eval scripts.
"""

from bimark.processor import (
    BiMarkLogitsProcessor,
    CONTEXT_WIDTH,
    D_LAYERS,
    DELTA_TILDE,
    TOP_K,
    get_partition_masks,
)
from bimark.decoder import decode_bimark_prefix

__all__ = [
    "BiMarkLogitsProcessor",
    "CONTEXT_WIDTH",
    "D_LAYERS",
    "DELTA_TILDE",
    "TOP_K",
    "decode_bimark_prefix",
    "get_partition_masks",
]
