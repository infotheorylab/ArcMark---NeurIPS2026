"""BiMark decoder (majority vote over D_LAYERS partitions)."""

from __future__ import annotations

import numpy as np

from bimark.processor import CONTEXT_WIDTH, D_LAYERS, prf


def decode_bimark_prefix(
    tokens: list[int],
    n: int,
    k: int,
    vocab_size: int,
    partition_masks: list[np.ndarray],
    secret_key: int,
    context_width: int = CONTEXT_WIDTH,
) -> str:
    """Decode BiMark via majority vote over the first n watermarked tokens.

    Skips the first context_width tokens (matching BiMark encoder).
    """
    bit_counts = [[0, 0] for _ in range(k)]
    hist: set[tuple[int, ...]] = set()

    for t in range(context_width, n):
        ctx = tuple(tokens[t - context_width: t])

        if ctx in hist:
            continue
        hist.add(ctx)

        c_seed = prf(ctx, secret_key)
        bi_seed = prf(ctx, secret_key + 1)

        rng_c = np.random.default_rng(c_seed)
        c_list = rng_c.integers(0, 2, size=D_LAYERS)

        rng_bi = np.random.default_rng(bi_seed)
        bit_idx = int(rng_bi.integers(0, k))

        token_id = tokens[t]
        if token_id >= vocab_size:
            continue

        for layer in range(D_LAYERS):
            c = int(c_list[layer])
            in_mask = bool(partition_masks[layer][token_id])
            if (c == 1 and in_mask) or (c == 0 and not in_mask):
                bit_counts[bit_idx][0] += 1
            else:
                bit_counts[bit_idx][1] += 1

    decoded = ""
    for counts in bit_counts:
        if counts[0] > counts[1]:
            decoded += "0"
        elif counts[1] > counts[0]:
            decoded += "1"
        else:
            decoded += "x"
    return decoded
