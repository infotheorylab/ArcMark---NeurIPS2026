"""BiMark LogitsProcessor and vocabulary partition helpers.

Extracted from evaluate_arcmark_bimark.py. Matches the BiMark reference
implementation (Feng et al., 2025) with:
  * SHA-256 PRF over (context, key)
  * D_LAYERS=10 partitions (paper Table 2 / Eq. 3)
  * delta_tilde=1.0 base scaling
  * context_width=2, top_k=50
  * Skips first context_width tokens (no sufficient context)
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import torch
from transformers import LogitsProcessor


CONTEXT_WIDTH = 2
TOP_K = 50

# BiMark paper defaults
D_LAYERS = 10
PARTITION_SEEDS = list(range(D_LAYERS))
DELTA_TILDE = 1.0


def prf(context: tuple[int, ...], key: int) -> int:
    """SHA-256 pseudorandom function: (context, key) -> deterministic int."""
    buf = struct.pack("<q", key)
    for tok in context:
        buf += struct.pack("<q", tok)
    return struct.unpack("<Q", hashlib.sha256(buf).digest()[:8])[0]


_partition_cache: dict[int, list[np.ndarray]] = {}


def get_partition_masks(vocab_size: int) -> list[np.ndarray]:
    """Return D_LAYERS cached random bipartitions of the vocabulary."""
    if vocab_size not in _partition_cache:
        masks = []
        for seed in PARTITION_SEEDS:
            rng = np.random.default_rng(seed)
            mask = np.zeros(vocab_size, dtype=bool)
            mask[rng.choice(vocab_size, vocab_size // 2, replace=False)] = True
            masks.append(mask)
        _partition_cache[vocab_size] = masks
    return _partition_cache[vocab_size]


class BiMarkLogitsProcessor(LogitsProcessor):
    """BiMark LogitsProcessor matching the reference implementation."""

    def __init__(
        self,
        vocab_size: int,
        bits: str,
        prompt_length: int,
        partition_masks: list[np.ndarray],
        secret_key: int,
        context_width: int = CONTEXT_WIDTH,
        top_k: int = TOP_K,
        delta_tilde: float = DELTA_TILDE,
    ) -> None:
        self.vocab_size = vocab_size
        self.bits = bits
        self.k = len(bits)
        self.prompt_length = prompt_length
        self.partition_masks = partition_masks
        self.secret_key = secret_key
        self.context_width = context_width
        self.top_k = top_k
        self.delta_tilde = delta_tilde
        self._hist: set[tuple[int, ...]] = set()
        self._cnt: int = 0

    def _get_context(self, input_ids: torch.LongTensor) -> tuple[int, ...]:
        toks = input_ids[0, -self.context_width:].tolist()
        return tuple(toks)

    @torch.no_grad()
    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # BiMark skips the first context_width tokens (no context yet)
        if self._cnt < self.context_width:
            self._cnt += 1
            return scores
        self._cnt += 1

        ctx = self._get_context(input_ids)

        if ctx in self._hist:
            return scores
        self._hist.add(ctx)

        c_seed = prf(ctx, self.secret_key)
        bi_seed = prf(ctx, self.secret_key + 1)

        rng_c = np.random.default_rng(c_seed)
        c_list = rng_c.integers(0, 2, size=D_LAYERS)

        rng_bi = np.random.default_rng(bi_seed)
        bit_idx = int(rng_bi.integers(0, self.k))
        bit = int(self.bits[bit_idx])

        top_vals, top_idx = torch.topk(scores[0], self.top_k)
        probs = torch.softmax(top_vals, dim=-1).float().cpu().numpy()
        top_idx_np = top_idx.cpu().numpy()

        for layer in range(D_LAYERS):
            c = int(c_list[layer])
            mask_l = self.partition_masks[layer][top_idx_np]

            p0 = float(probs[mask_l].sum())
            p1 = float(probs[~mask_l].sum())
            if p0 < 1e-30 or p1 < 1e-30:
                continue

            delta_val = min(self.delta_tilde, (1.0 - p0) / p0)
            beta_val = delta_val * p0 / p1

            boost_true = (c == 1 and bit == 0) or (c == 0 and bit == 1)
            if boost_true:
                probs[mask_l] *= (1.0 + delta_val)
                probs[~mask_l] *= (1.0 - beta_val)
            else:
                probs[mask_l] *= (1.0 - delta_val)
                probs[~mask_l] *= (1.0 + beta_val)

        probs = np.maximum(probs, 0.0)
        s = probs.sum()
        probs = probs / s if s > 1e-30 else np.ones_like(probs) / len(probs)

        new_scores = torch.full(
            (1, self.vocab_size), float("-inf"),
            dtype=scores.dtype, device=scores.device,
        )
        new_scores[0, top_idx] = torch.tensor(
            np.log(probs + 1e-40), dtype=scores.dtype, device=scores.device,
        )
        return new_scores
