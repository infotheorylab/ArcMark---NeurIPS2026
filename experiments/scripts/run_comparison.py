#!/usr/bin/env python3
"""Unified ArcMark vs BiMark comparison on the same pipeline.

Uses the exact same infrastructure as run_experiment.py (ExperimentConfig,
iterate_prompts, set_seed, compute_perplexity, etc.) so that both methods
see identical prompts, messages, and seeds.

For each (bits, length) condition:
  1. Each trial draws a prompt from C4 and a random k-bit message.
  2. ArcMark generates watermarked text → decoded with decode_with_code.
  3. BiMark generates watermarked text → decoded with majority-vote.
  4. Baseline (no watermark) generates text for PPL reference.
  5. Perplexity is computed with arcmark.metrics.compute_perplexity.

BiMark encoder/decoder: reused from evaluate_arcmark_bimark.py (SHA-256 PRF,
D_LAYERS=10 partition scheme, δ̃=1.0 reweighting per paper Eq. 3).

ArcMark encoder/decoder: reused from the arcmark package (OT-based processor,
RandomLinearCode, decode_with_code).

Usage:
    # 8-bit, 20 trials, gpt2
    python experiments/scripts/run_comparison.py \\
        --model gpt2 --bits 8 --num-trials 20 --lengths 50,100,150,200,250,300

    # Quick smoke-test
    python experiments/scripts/run_comparison.py --quick
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import struct
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList

# ── path setup ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from arcmark import (
    ArcMarkConfig,
    ArcMarkLogitsProcessor,
    RandomLinearCode,
    compute_perplexity,
    decode_with_code,
)

from utils import (
    ExperimentConfig,
    get_device,
    iterate_prompts,
    load_model_and_tokenizer,
    model_short_name,
    set_seed,
)


# ═══════════════════════════════════════════════════════════════════════════
# BiMark components (from evaluate_arcmark_bimark.py — used as-is)
# ═══════════════════════════════════════════════════════════════════════════

# BiMark-specific hyperparameters (matching BiMark paper Eq. 3)
D_LAYERS = 10
PARTITION_SEEDS = list(range(D_LAYERS))
BIMARK_DELTA_TILDE = 1.0   # Paper: δ̃=1.0 (base scaling factor)
BIMARK_CONTEXT_WIDTH = 2   # Paper: 2-token sliding context window


def _prf(context: tuple[int, ...], key: int) -> int:
    """SHA-256 pseudorandom function: (context, key) → deterministic int."""
    buf = struct.pack("<q", key)
    for tok in context:
        buf += struct.pack("<q", tok)
    return struct.unpack("<Q", hashlib.sha256(buf).digest()[:8])[0]


_partition_cache: dict[int, list[np.ndarray]] = {}


def get_partition_masks(vocab_size: int) -> list[np.ndarray]:
    """Build vocabulary partition masks (cached per vocab_size)."""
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
    """BiMark LogitsProcessor (from evaluate_arcmark_bimark.py).

    Reweights token probabilities based on vocabulary partitions to embed
    one message bit per token position.
    """

    def __init__(
        self,
        vocab_size: int,
        bits: str,
        prompt_length: int,
        partition_masks: list[np.ndarray],
        secret_key: int,
        context_width: int,
        top_k: int,
        delta_tilde: float = BIMARK_DELTA_TILDE,
    ) -> None:
        self.vocab_size = vocab_size
        self.bits = bits
        self.k = len(bits)
        self.prompt_length = prompt_length
        self.partition_masks = partition_masks
        self.secret_key = secret_key
        self.context_width = context_width
        self.top_k = top_k
        self.delta_tilde = delta_tilde  # Paper δ̃ (base scaling factor)
        self._hist: set[tuple[int, ...]] = set()

    def _get_context(self, input_ids: torch.LongTensor) -> tuple[int, ...]:
        """Zero-padded context from watermarked tokens only."""
        wm = input_ids[0, self.prompt_length :].tolist()
        pad = max(0, self.context_width - len(wm))
        return tuple([0] * pad + wm[-self.context_width :])

    @torch.no_grad()
    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        ctx = self._get_context(input_ids)

        if ctx in self._hist:
            return scores
        self._hist.add(ctx)

        c_seed = _prf(ctx, self.secret_key)
        bi_seed = _prf(ctx, self.secret_key + 1)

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

            # Paper Eq. 3: δ₁ = min(δ̃, (1−τ)/τ), δ₀ = δ₁·τ/(1−τ)
            delta_val = min(self.delta_tilde, (1.0 - p0) / p0)
            beta_val = delta_val * p0 / p1

            boost_true = (c == 1 and bit == 0) or (c == 0 and bit == 1)
            if boost_true:
                probs[mask_l] *= 1.0 + delta_val
                probs[~mask_l] *= 1.0 - beta_val
            else:
                probs[mask_l] *= 1.0 - delta_val
                probs[~mask_l] *= 1.0 + beta_val

        probs = np.maximum(probs, 0.0)
        s = probs.sum()
        probs = probs / s if s > 1e-30 else np.ones_like(probs) / len(probs)

        new_scores = torch.full(
            (1, self.vocab_size),
            float("-inf"),
            dtype=scores.dtype,
            device=scores.device,
        )
        new_scores[0, top_idx] = torch.tensor(
            np.log(probs + 1e-40), dtype=scores.dtype, device=scores.device
        )
        return new_scores


def decode_bimark(
    tokens: list[int],
    k: int,
    vocab_size: int,
    partition_masks: list[np.ndarray],
    secret_key: int,
    context_width: int,
) -> str:
    """Decode BiMark via majority vote over watermarked tokens.

    Returns decoded bit string of length k.
    """
    bit_counts = [[0, 0] for _ in range(k)]
    hist: set[tuple[int, ...]] = set()

    for t in range(len(tokens)):
        raw = tokens[max(0, t - context_width) : t]
        pad = context_width - len(raw)
        ctx = tuple([0] * pad + raw)

        if ctx in hist:
            continue
        hist.add(ctx)

        c_seed = _prf(ctx, secret_key)
        bi_seed = _prf(ctx, secret_key + 1)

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
            decoded += str(random.randint(0, 1))  # tie-break randomly
    return decoded


# ═══════════════════════════════════════════════════════════════════════════
# Trial runners
# ═══════════════════════════════════════════════════════════════════════════

# ArcMark parameter configs (from run_experiment.py / paper)
BITS_CONFIGS = {
    3: {"num_messages": 8, "alphabet_size": 8, "num_keys": 32},
    8: {"num_messages": 256, "alphabet_size": 256, "num_keys": 1024},
    16: {"num_messages": 65536, "alphabet_size": 65536, "num_keys": 256},
}


@dataclass
class ComparisonTrialResult:
    """Result of one trial for both methods."""

    trial_idx: int
    k_bits: int
    generation_length: int
    sent_bits: str

    # ArcMark
    arc_recv_bits: str
    arc_match: bool
    arc_ppl: float

    # BiMark
    bi_recv_bits: str
    bi_match: bool
    bi_ppl: float

    # Baseline
    baseline_ppl: float


def int_to_bitstr(idx: int, k: int) -> str:
    """Convert integer to zero-padded binary string of length k."""
    return format(idx, f"0{k}b")


def bitstr_ber(a: str, b: str) -> float:
    """Bit error rate between two equal-length bit strings."""
    assert len(a) == len(b)
    return sum(x != y for x, y in zip(a, b)) / len(a)


def run_comparison_trial(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    config: ExperimentConfig,
    partition_masks: list[np.ndarray],
    trial_idx: int,
) -> ComparisonTrialResult:
    """Run one trial: ArcMark + BiMark + baseline on the same prompt/message."""
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    prompt_length = input_ids.shape[1]
    V = model.config.vocab_size
    k = config.bits

    # ── Sample random message (same for both methods) ─────────────────────
    rng = random.Random(config.watermark_seed + trial_idx)
    msg_idx = rng.randint(0, config.num_messages - 1)
    message_bits = int_to_bitstr(msg_idx, k)

    # ── ArcMark config ────────────────────────────────────────────────────
    arcmark_config = ArcMarkConfig(
        top_k=config.top_k,
        sinkhorn_reg=config.sinkhorn_reg,
        max_iter=config.max_iter,
        stop_thr=config.stop_thr,
        min_tokens=config.min_tokens,
        hash_keys=config.hash_keys,
        context_width=config.context_width,
    )

    code = RandomLinearCode.build(
        num_messages=config.num_messages,
        codeword_length=config.generation_length,
        alphabet_size=config.alphabet_size,
        seed=config.code_seed,
    )

    # ── ArcMark generation ────────────────────────────────────────────────
    codeword = code.encode(msg_idx)
    arc_proc = ArcMarkLogitsProcessor(
        vocab_size=V,
        alphabet_size=config.alphabet_size,
        num_keys=config.num_keys,
        seed=config.watermark_seed,
        phi=config.phi,
        temperature=config.temperature,
        config=arcmark_config,
    )
    arc_proc.set_trial(codeword=codeword, prompt_length=prompt_length)

    # Seed torch RNG so each method sees identical base randomness
    gen_seed = config.watermark_seed + trial_idx * 1000
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        arc_output = model.generate(
            input_ids,
            logits_processor=LogitsProcessorList([arc_proc]),
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    arc_wm = arc_output[0, prompt_length:]

    # ArcMark decode
    arc_result = decode_with_code(
        arc_wm.cpu(),
        vocab_size=V,
        num_keys=config.num_keys,
        seed=config.watermark_seed,
        code=code,
        phi=config.phi,
        scoring=config.scoring,
        config=arcmark_config,
    )
    arc_recv_bits = int_to_bitstr(arc_result.message_idx, k)
    arc_match = arc_recv_bits == message_bits

    # ArcMark perplexity
    arc_ppl = compute_perplexity(model, arc_output[0], prompt_length)

    # ── BiMark generation ─────────────────────────────────────────────────
    bi_proc = BiMarkLogitsProcessor(
        vocab_size=V,
        bits=message_bits,
        prompt_length=prompt_length,
        partition_masks=partition_masks,
        secret_key=config.watermark_seed,
        context_width=BIMARK_CONTEXT_WIDTH,
        top_k=config.top_k,
    )

    # Reset torch RNG so BiMark sees identical base randomness as ArcMark
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        bi_output = model.generate(
            input_ids,
            logits_processor=LogitsProcessorList([bi_proc]),
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    bi_wm = bi_output[0, prompt_length:].tolist()

    # BiMark decode
    bi_recv_bits = decode_bimark(
        bi_wm,
        k=k,
        vocab_size=V,
        partition_masks=partition_masks,
        secret_key=config.watermark_seed,
        context_width=BIMARK_CONTEXT_WIDTH,
    )
    bi_match = bi_recv_bits == message_bits

    # BiMark perplexity
    bi_ppl = compute_perplexity(model, bi_output[0], prompt_length)

    # ── Baseline (no watermark) ───────────────────────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        baseline_output = model.generate(
            input_ids,
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=config.top_k,
            pad_token_id=tokenizer.pad_token_id,
        )
    baseline_ppl = compute_perplexity(model, baseline_output[0], prompt_length)

    return ComparisonTrialResult(
        trial_idx=trial_idx,
        k_bits=k,
        generation_length=config.generation_length,
        sent_bits=message_bits,
        arc_recv_bits=arc_recv_bits,
        arc_match=arc_match,
        arc_ppl=arc_ppl,
        bi_recv_bits=bi_recv_bits,
        bi_match=bi_match,
        bi_ppl=bi_ppl,
        baseline_ppl=baseline_ppl,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Experiment runner
# ═══════════════════════════════════════════════════════════════════════════


def run_comparison(
    model,
    tokenizer,
    config: ExperimentConfig,
    partition_masks: list[np.ndarray],
) -> list[ComparisonTrialResult]:
    """Run all trials for one (bits, length) condition."""
    set_seed(config.watermark_seed)

    prompt_iter = iterate_prompts(
        tokenizer,
        prompt_length=config.prompt_length,
        subset=config.dataset_subset,
        seed=config.watermark_seed,
    )

    trials = []
    for trial_idx in tqdm(
        range(config.num_trials),
        desc=f"  {config.bits}b/{config.generation_length}tok",
    ):
        _, input_ids = next(prompt_iter)
        result = run_comparison_trial(
            model, tokenizer, input_ids, config, partition_masks, trial_idx
        )
        trials.append(result)

    return trials


def aggregate_comparison(trials: list[ComparisonTrialResult]) -> dict:
    """Compute aggregate metrics for one condition."""
    n = len(trials)
    if n == 0:
        return {}

    arc_matches = [float(t.arc_match) for t in trials]
    bi_matches = [float(t.bi_match) for t in trials]
    arc_bers = [bitstr_ber(t.sent_bits, t.arc_recv_bits) for t in trials]
    bi_bers = [bitstr_ber(t.sent_bits, t.bi_recv_bits) for t in trials]
    arc_ppls = [t.arc_ppl for t in trials]
    bi_ppls = [t.bi_ppl for t in trials]
    base_ppls = [t.baseline_ppl for t in trials]

    def mean(xs):
        return sum(xs) / len(xs)

    def sem(xs):
        if len(xs) <= 1:
            return 0.0
        m = mean(xs)
        var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return (var / len(xs)) ** 0.5

    return {
        "bits": trials[0].k_bits,
        "length": trials[0].generation_length,
        "num_trials": n,
        # ArcMark
        "arc_msg_accuracy": mean(arc_matches),
        "arc_msg_accuracy_sem": sem(arc_matches),
        "arc_ber": mean(arc_bers),
        "arc_ber_sem": sem(arc_bers),
        "arc_ppl": mean(arc_ppls),
        "arc_ppl_sem": sem(arc_ppls),
        # BiMark
        "bi_msg_accuracy": mean(bi_matches),
        "bi_msg_accuracy_sem": sem(bi_matches),
        "bi_ber": mean(bi_bers),
        "bi_ber_sem": sem(bi_bers),
        "bi_ppl": mean(bi_ppls),
        "bi_ppl_sem": sem(bi_ppls),
        # Baseline
        "baseline_ppl": mean(base_ppls),
        "baseline_ppl_sem": sem(base_ppls),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════


def plot_accuracy(all_results: list[dict], output_dir: Path, model_id: str) -> None:
    """Plot message accuracy vs generation length for both methods."""
    bits_set = sorted(set(r["bits"] for r in all_results))

    fig, axes = plt.subplots(1, len(bits_set), figsize=(7 * len(bits_set), 5), squeeze=False)

    for i, bits in enumerate(bits_set):
        ax = axes[0, i]
        subset = sorted([r for r in all_results if r["bits"] == bits], key=lambda r: r["length"])
        lengths = [r["length"] for r in subset]

        ax.errorbar(
            lengths,
            [r["arc_msg_accuracy"] for r in subset],
            yerr=[r["arc_msg_accuracy_sem"] for r in subset],
            marker="o", linewidth=2, capsize=3, label="ArcMark",
        )
        ax.errorbar(
            lengths,
            [r["bi_msg_accuracy"] for r in subset],
            yerr=[r["bi_msg_accuracy_sem"] for r in subset],
            marker="s", linewidth=2, linestyle="--", capsize=3, label="BiMark",
        )

        ax.set_xlabel("Generation length (tokens)", fontsize=12)
        ax.set_ylabel("Message accuracy", fontsize=12)
        ax.set_title(f"{bits}-bit (M={BITS_CONFIGS[bits]['num_messages']})", fontsize=13)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xticks(lengths)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"ArcMark vs BiMark — Message Accuracy ({model_id})", fontsize=14, y=1.02)
    fig.tight_layout()
    path = output_dir / "comparison_accuracy.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {path}")


def plot_perplexity(all_results: list[dict], output_dir: Path, model_id: str) -> None:
    """Plot perplexity vs generation length for both methods + baseline."""
    bits_set = sorted(set(r["bits"] for r in all_results))

    fig, axes = plt.subplots(1, len(bits_set), figsize=(7 * len(bits_set), 5), squeeze=False)

    for i, bits in enumerate(bits_set):
        ax = axes[0, i]
        subset = sorted([r for r in all_results if r["bits"] == bits], key=lambda r: r["length"])
        lengths = [r["length"] for r in subset]

        ax.errorbar(
            lengths,
            [r["arc_ppl"] for r in subset],
            yerr=[r["arc_ppl_sem"] for r in subset],
            marker="o", linewidth=2, capsize=3, label="ArcMark",
        )
        ax.errorbar(
            lengths,
            [r["bi_ppl"] for r in subset],
            yerr=[r["bi_ppl_sem"] for r in subset],
            marker="s", linewidth=2, linestyle="--", capsize=3, label="BiMark",
        )
        ax.errorbar(
            lengths,
            [r["baseline_ppl"] for r in subset],
            yerr=[r["baseline_ppl_sem"] for r in subset],
            marker="^", linewidth=2, linestyle=":", capsize=3, label="No watermark",
            color="gray",
        )

        ax.set_xlabel("Generation length (tokens)", fontsize=12)
        ax.set_ylabel("Perplexity", fontsize=12)
        ax.set_title(f"{bits}-bit (M={BITS_CONFIGS[bits]['num_messages']})", fontsize=13)
        ax.set_xticks(lengths)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"ArcMark vs BiMark — Perplexity ({model_id})", fontsize=14, y=1.02)
    fig.tight_layout()
    path = output_dir / "comparison_perplexity.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Unified ArcMark vs BiMark comparison"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="HuggingFace model")
    parser.add_argument("--num-trials", type=int, default=50, help="Trials per condition")
    parser.add_argument("--bits", type=str, default="8", help="Comma-separated bit sizes (3,8,16)")
    parser.add_argument(
        "--lengths", type=str, default="50,100,150,200,250,300",
        help="Comma-separated generation lengths",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--quick", action="store_true", help="Smoke-test: 3-bit, 5 trials, 50+100 tokens")
    args = parser.parse_args()

    if args.quick:
        args.model = "gpt2"
        args.bits = "3"
        args.num_trials = 5
        args.lengths = "50,100"

    bits_list = [int(b) for b in args.bits.split(",")]
    lengths_list = [int(l) for l in args.lengths.split(",")]

    for b in bits_list:
        if b not in BITS_CONFIGS:
            parser.error(f"Unsupported bit size {b}. Choose from {list(BITS_CONFIGS)}")

    # Output directory
    exp_dir = Path(__file__).parent.parent
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = exp_dir / "results" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    start_time = time.time()
    print(f"Loading model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)
    device = get_device()
    V = model.config.vocab_size
    print(f"Device: {device}  |  Vocab: {V}")

    partition_masks = get_partition_masks(V)

    # Banner
    print("=" * 60)
    print("ArcMark vs BiMark Comparison")
    print("=" * 60)
    print(f"Model:       {args.model}")
    print(f"Bits:        {bits_list}")
    print(f"Lengths:     {lengths_list}")
    print(f"Trials:      {args.num_trials}")
    print(f"Shared:      top_k=50, context_width=3, hash_keys=True")
    print(f"ArcMark:     sinkhorn_reg=0.05, scoring=linear")
    print(f"BiMark:      D={D_LAYERS}, delta_tilde={BIMARK_DELTA_TILDE}, context_width={BIMARK_CONTEXT_WIDTH}")
    print("-" * 60)

    all_results = []
    total = len(bits_list) * len(lengths_list)
    cond_idx = 0

    for bits in bits_list:
        bc = BITS_CONFIGS[bits]
        for length in lengths_list:
            cond_idx += 1
            print(f"\n[{cond_idx}/{total}] {bits}-bit, {length} tokens")

            config = ExperimentConfig(
                model_id=args.model,
                bits=bits,
                num_messages=bc["num_messages"],
                alphabet_size=bc["alphabet_size"],
                num_keys=bc["num_keys"],
                generation_length=length,
                num_trials=args.num_trials,
            )

            trials = run_comparison(model, tokenizer, config, partition_masks)
            agg = aggregate_comparison(trials)
            all_results.append(agg)

            print(
                f"  ArcMark: acc={agg['arc_msg_accuracy']:.3f} "
                f"BER={agg['arc_ber']:.4f}  PPL={agg['arc_ppl']:.2f}"
            )
            print(
                f"  BiMark:  acc={agg['bi_msg_accuracy']:.3f} "
                f"BER={agg['bi_ber']:.4f}  PPL={agg['bi_ppl']:.2f}"
            )
            print(f"  Baseline PPL={agg['baseline_ppl']:.2f}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = output_dir / f"{model_short_name(args.model)}_comparison.csv"
    fieldnames = [
        "bits", "length", "num_trials",
        "arc_msg_accuracy", "arc_msg_accuracy_sem", "arc_ber", "arc_ber_sem",
        "arc_ppl", "arc_ppl_sem",
        "bi_msg_accuracy", "bi_msg_accuracy_sem", "bi_ber", "bi_ber_sem",
        "bi_ppl", "bi_ppl_sem",
        "baseline_ppl", "baseline_ppl_sem",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"\nCSV saved: {csv_path}")

    # ── Save metadata ─────────────────────────────────────────────────────
    metadata = {
        "experiment": "arcmark_vs_bimark_comparison",
        "model": args.model,
        "num_trials": args.num_trials,
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "shared_params": {
            "top_k": 50,
            "context_width": 3,
            "hash_keys": True,
            "code_seed": 42,
            "watermark_seed": 2026,
        },
        "arcmark_params": {
            "sinkhorn_reg": 0.05,
            "max_iter": 1000,
            "stop_thr": 1e-6,
            "scoring": "linear",
            "phi": 0.0,
        },
        "bimark_params": {
            "d_layers": D_LAYERS,
            "delta_tilde": BIMARK_DELTA_TILDE,
            "context_width": BIMARK_CONTEXT_WIDTH,
        },
        "bits_tested": bits_list,
        "lengths_tested": lengths_list,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_accuracy(all_results, output_dir, args.model)
    plot_perplexity(all_results, output_dir, args.model)

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'bits':>4} {'length':>6}  {'ArcMark acc':>11} {'BiMark acc':>10}  "
          f"{'Arc PPL':>7} {'Bi PPL':>7} {'Base PPL':>8}")
    print("-" * 72)
    for r in all_results:
        print(
            f"{r['bits']:>4} {r['length']:>6}  "
            f"{r['arc_msg_accuracy']:>11.3f} {r['bi_msg_accuracy']:>10.3f}  "
            f"{r['arc_ppl']:>7.2f} {r['bi_ppl']:>7.2f} {r['baseline_ppl']:>8.2f}"
        )

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal time: {h:02d}:{m:02d}:{s:02d}")


if __name__ == "__main__":
    main()
