#!/usr/bin/env python3
"""Zero-bit watermark detection experiment (replicating BiMark Fig. 4).

Computes TPR@FPR=1% and perplexity vs. number of tokens for ArcMark and BiMark.

For each (model, length) condition:
  1. Generate N watermarked texts with 1-bit messages (zero-bit scenario).
  2. Generate N unwatermarked texts (baseline).
  3. Compute a continuous detection score for each text:
     - ArcMark: per-token best score (lower = more likely watermarked)
     - BiMark:  negative vote margin (lower = more likely watermarked)
  4. Sweep threshold to build ROC curve → extract TPR@FPR=1%.
  5. Record perplexity for watermarked and unwatermarked texts.

Usage:
    python experiments/scripts/run_zerobit_detection.py \
        --model meta-llama/Llama-3.1-8B --num-trials 200 \
        --lengths 25,75,125,175,225

    # Quick test
    python experiments/scripts/run_zerobit_detection.py --quick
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
from transformers import LogitsProcessorList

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

# ── Import BiMark components from run_comparison ──────────────────────────
from run_comparison import (
    BiMarkLogitsProcessor,
    D_LAYERS,
    BIMARK_DELTA_TILDE,
    BIMARK_CONTEXT_WIDTH,
    _prf,
    get_partition_masks,
)


# ═══════════════════════════════════════════════════════════════════════════
# BiMark detection score (vote margin)
# ═══════════════════════════════════════════════════════════════════════════


def bimark_detection_score(
    tokens: list[int],
    k: int,
    vocab_size: int,
    partition_masks: list[np.ndarray],
    secret_key: int,
    context_width: int,
) -> float:
    """Compute BiMark detection score based on aggregate vote margin.

    For zero-bit detection, we look at how strongly the decoded bits
    agree with the voting pattern. Higher margin = more likely watermarked.
    We return negative margin so that lower = more likely watermarked
    (consistent with ArcMark convention).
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

    # Aggregate margin: sum of |votes_for_winner - votes_for_loser| / total_votes
    # Normalized per bit position, then averaged.
    total_margin = 0.0
    for counts in bit_counts:
        total = counts[0] + counts[1]
        if total > 0:
            total_margin += abs(counts[0] - counts[1]) / total
    avg_margin = total_margin / max(k, 1)

    # Return negative margin so lower = more likely watermarked
    return -avg_margin


# ═══════════════════════════════════════════════════════════════════════════
# TPR@FPR computation
# ═══════════════════════════════════════════════════════════════════════════


def compute_tpr_at_fpr(
    wm_scores: list[float],
    nowm_scores: list[float],
    target_fpr: float = 0.01,
) -> float:
    """Compute TPR at a given FPR by sweeping threshold.

    Convention: lower score = more likely watermarked.
    A sample is declared watermarked if score <= threshold.

    Args:
        wm_scores: Detection scores for watermarked texts.
        nowm_scores: Detection scores for unwatermarked texts.
        target_fpr: Target false positive rate.

    Returns:
        TPR at the given FPR.
    """
    all_scores = sorted(set(wm_scores + nowm_scores))
    n_wm = len(wm_scores)
    n_nowm = len(nowm_scores)

    wm_arr = np.array(wm_scores)
    nowm_arr = np.array(nowm_scores)

    # Sweep from lowest to highest threshold
    best_tpr = 0.0
    for threshold in all_scores:
        fpr = float(np.mean(nowm_arr <= threshold))
        tpr = float(np.mean(wm_arr <= threshold))
        if fpr <= target_fpr:
            best_tpr = max(best_tpr, tpr)

    return best_tpr


# ═══════════════════════════════════════════════════════════════════════════
# Trial runners
# ═══════════════════════════════════════════════════════════════════════════

# 1-bit config for zero-bit detection scenario
ZEROBIT_CONFIG = {"num_messages": 2, "alphabet_size": 2, "num_keys": 32}


@dataclass
class DetectionTrialResult:
    """Result of one detection trial."""
    trial_idx: int
    is_watermarked: bool  # True = watermarked, False = unwatermarked
    arc_score: float      # ArcMark detection score (per-token, lower = wm)
    bi_score: float       # BiMark detection score (neg margin, lower = wm)
    arc_ppl: float
    bi_ppl: float
    baseline_ppl: float


def run_detection_trial(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    config: ExperimentConfig,
    partition_masks: list[np.ndarray],
    trial_idx: int,
    watermarked: bool,
) -> DetectionTrialResult:
    """Run one trial: generate text, compute detection scores and perplexity."""
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    prompt_length = input_ids.shape[1]
    V = model.config.vocab_size
    k = config.bits  # = 1

    gen_seed = config.watermark_seed + trial_idx * 1000

    if watermarked:
        # Sample random 1-bit message
        rng = random.Random(config.watermark_seed + trial_idx)
        msg_idx = rng.randint(0, config.num_messages - 1)
        msg_bits = format(msg_idx, f"0{k}b")

        # ── ArcMark watermarked generation ───────────────────────────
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

        torch.manual_seed(gen_seed)
        with torch.no_grad():
            arc_output = model.generate(
                input_ids,
                logits_processor=LogitsProcessorList([arc_proc]),
                max_new_tokens=config.generation_length,
                min_new_tokens=config.generation_length,
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        arc_wm_tokens = arc_output[0, prompt_length:]

        # ArcMark detection score: per-token best score
        arc_result = decode_with_code(
            arc_wm_tokens.cpu(),
            vocab_size=V,
            num_keys=config.num_keys,
            seed=config.watermark_seed,
            code=code,
            phi=config.phi,
            scoring=config.scoring,
            config=arcmark_config,
        )
        n_tokens = arc_wm_tokens.shape[0]
        arc_score = arc_result.best_score / n_tokens if n_tokens > 0 else float("inf")
        arc_ppl = compute_perplexity(model, arc_output[0], prompt_length)

        # ── BiMark watermarked generation ────────────────────────────
        bi_proc = BiMarkLogitsProcessor(
            vocab_size=V,
            bits=msg_bits,
            prompt_length=prompt_length,
            partition_masks=partition_masks,
            secret_key=config.watermark_seed,
            context_width=BIMARK_CONTEXT_WIDTH,
            top_k=config.top_k,
        )
        torch.manual_seed(gen_seed)
        with torch.no_grad():
            bi_output = model.generate(
                input_ids,
                logits_processor=LogitsProcessorList([bi_proc]),
                max_new_tokens=config.generation_length,
                min_new_tokens=config.generation_length,
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        bi_wm_tokens = bi_output[0, prompt_length:].tolist()

        bi_score = bimark_detection_score(
            bi_wm_tokens, k=k, vocab_size=V,
            partition_masks=partition_masks,
            secret_key=config.watermark_seed,
            context_width=BIMARK_CONTEXT_WIDTH,
        )
        bi_ppl = compute_perplexity(model, bi_output[0], prompt_length)

        # Baseline PPL (no watermark, same seed for reference)
        torch.manual_seed(gen_seed)
        with torch.no_grad():
            base_output = model.generate(
                input_ids,
                max_new_tokens=config.generation_length,
                min_new_tokens=config.generation_length,
                do_sample=True, temperature=1.0, top_k=config.top_k,
                pad_token_id=tokenizer.pad_token_id,
            )
        baseline_ppl = compute_perplexity(model, base_output[0], prompt_length)

    else:
        # ── Unwatermarked generation ─────────────────────────────────
        # Generate once, decode with both detectors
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

        torch.manual_seed(gen_seed)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=config.generation_length,
                min_new_tokens=config.generation_length,
                do_sample=True, temperature=1.0, top_k=config.top_k,
                pad_token_id=tokenizer.pad_token_id,
            )
        tokens_out = output[0, prompt_length:]

        # ArcMark score on unwatermarked text
        arc_result = decode_with_code(
            tokens_out.cpu(),
            vocab_size=V,
            num_keys=config.num_keys,
            seed=config.watermark_seed,
            code=code,
            phi=config.phi,
            scoring=config.scoring,
            config=arcmark_config,
        )
        n_tokens = tokens_out.shape[0]
        arc_score = arc_result.best_score / n_tokens if n_tokens > 0 else float("inf")

        # BiMark score on unwatermarked text
        bi_score = bimark_detection_score(
            tokens_out.tolist(), k=1, vocab_size=V,
            partition_masks=partition_masks,
            secret_key=config.watermark_seed,
            context_width=BIMARK_CONTEXT_WIDTH,
        )

        ppl = compute_perplexity(model, output[0], prompt_length)
        arc_ppl = ppl
        bi_ppl = ppl
        baseline_ppl = ppl

    return DetectionTrialResult(
        trial_idx=trial_idx,
        is_watermarked=watermarked,
        arc_score=arc_score,
        bi_score=bi_score,
        arc_ppl=arc_ppl,
        bi_ppl=bi_ppl,
        baseline_ppl=baseline_ppl,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Main experiment
# ═══════════════════════════════════════════════════════════════════════════


def run_zerobit_experiment(
    model,
    tokenizer,
    config: ExperimentConfig,
    partition_masks: list[np.ndarray],
    num_wm_trials: int,
    num_nowm_trials: int,
) -> dict:
    """Run zero-bit detection experiment for one length condition."""
    set_seed(config.watermark_seed)

    prompt_iter = iterate_prompts(
        tokenizer,
        prompt_length=config.prompt_length,
        subset=config.dataset_subset,
        seed=config.watermark_seed,
    )

    wm_trials = []
    nowm_trials = []

    # Watermarked trials
    for i in tqdm(range(num_wm_trials), desc=f"  WM {config.generation_length}tok"):
        _, input_ids = next(prompt_iter)
        result = run_detection_trial(
            model, tokenizer, input_ids, config,
            partition_masks, trial_idx=i, watermarked=True,
        )
        wm_trials.append(result)

    # Unwatermarked trials (use offset to get different prompts)
    for i in tqdm(range(num_nowm_trials), desc=f"  NoWM {config.generation_length}tok"):
        _, input_ids = next(prompt_iter)
        result = run_detection_trial(
            model, tokenizer, input_ids, config,
            partition_masks, trial_idx=num_wm_trials + i, watermarked=False,
        )
        nowm_trials.append(result)

    # Compute TPR@FPR=1%
    arc_wm_scores = [t.arc_score for t in wm_trials]
    arc_nowm_scores = [t.arc_score for t in nowm_trials]
    bi_wm_scores = [t.bi_score for t in wm_trials]
    bi_nowm_scores = [t.bi_score for t in nowm_trials]

    arc_tpr = compute_tpr_at_fpr(arc_wm_scores, arc_nowm_scores, target_fpr=0.01)
    bi_tpr = compute_tpr_at_fpr(bi_wm_scores, bi_nowm_scores, target_fpr=0.01)

    # Perplexity stats
    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0
    def sem(xs):
        if len(xs) <= 1:
            return 0.0
        m = mean(xs)
        var = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return (var / len(xs)) ** 0.5

    arc_ppls = [t.arc_ppl for t in wm_trials]
    bi_ppls = [t.bi_ppl for t in wm_trials]
    base_ppls = [t.baseline_ppl for t in wm_trials]

    return {
        "length": config.generation_length,
        "num_wm_trials": num_wm_trials,
        "num_nowm_trials": num_nowm_trials,
        "arc_tpr_at_fpr1": arc_tpr,
        "bi_tpr_at_fpr1": bi_tpr,
        "arc_ppl": mean(arc_ppls),
        "arc_ppl_sem": sem(arc_ppls),
        "bi_ppl": mean(bi_ppls),
        "bi_ppl_sem": sem(bi_ppls),
        "baseline_ppl": mean(base_ppls),
        "baseline_ppl_sem": sem(base_ppls),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting (Fig 4 style: 2x2 grid)
# ═══════════════════════════════════════════════════════════════════════════


def plot_fig4(all_results: list[dict], output_dir: Path, model_id: str) -> None:
    """Plot TPR@FPR=1% and perplexity vs token length (BiMark Fig 4 style)."""
    lengths = [r["length"] for r in all_results]

    fig, axes = plt.subplots(2, 1, figsize=(7, 9))

    # ── Top: TPR@FPR=1% ──────────────────────────────────────────────
    ax = axes[0]
    ax.plot(lengths, [r["arc_tpr_at_fpr1"] for r in all_results],
            marker="o", linewidth=2, label="ArcMark", color="#1f77b4")
    ax.plot(lengths, [r["bi_tpr_at_fpr1"] for r in all_results],
            marker="s", linewidth=2, linestyle="--", label="BiMark", color="#ff7f0e")
    ax.set_xlabel("Number of tokens", fontsize=12)
    ax.set_ylabel("TPR@FPR=1%", fontsize=12)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(lengths)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_title(f"Zero-bit Watermark Detection — {model_id}", fontsize=13)

    # ── Bottom: Perplexity ────────────────────────────────────────────
    ax = axes[1]
    ax.errorbar(lengths, [r["arc_ppl"] for r in all_results],
                yerr=[r["arc_ppl_sem"] for r in all_results],
                marker="o", linewidth=2, capsize=3, label="ArcMark", color="#1f77b4")
    ax.errorbar(lengths, [r["bi_ppl"] for r in all_results],
                yerr=[r["bi_ppl_sem"] for r in all_results],
                marker="s", linewidth=2, linestyle="--", capsize=3,
                label="BiMark", color="#ff7f0e")
    ax.errorbar(lengths, [r["baseline_ppl"] for r in all_results],
                yerr=[r["baseline_ppl_sem"] for r in all_results],
                marker="^", linewidth=2, linestyle=":", capsize=3,
                label="No watermark", color="gray")
    ax.set_xlabel("Number of tokens", fontsize=12)
    ax.set_ylabel("Perplexity", fontsize=12)
    ax.set_xticks(lengths)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = output_dir / f"zerobit_detection_{model_short_name(model_id)}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Zero-bit watermark detection (BiMark Fig. 4 replication)"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="HuggingFace model ID")
    parser.add_argument("--num-trials", type=int, default=200,
                        help="Number of watermarked trials per length (same count for unwatermarked)")
    parser.add_argument("--lengths", type=str, default="25,75,125,175,225",
                        help="Comma-separated generation lengths")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: gpt2, 20 trials, 25+75 tokens")
    args = parser.parse_args()

    if args.quick:
        args.model = "gpt2"
        args.num_trials = 20
        args.lengths = "25,75"

    lengths_list = [int(l) for l in args.lengths.split(",")]

    # Output directory
    exp_dir = Path(__file__).parent.parent
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = exp_dir / "results" / "zerobit_detection"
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
    print("Zero-bit Watermark Detection (BiMark Fig. 4)")
    print("=" * 60)
    print(f"Model:       {args.model}")
    print(f"Lengths:     {lengths_list}")
    print(f"WM trials:   {args.num_trials} per length")
    print(f"NoWM trials: {args.num_trials} per length")
    print(f"Bits:        1 (zero-bit detection)")
    print(f"Metric:      TPR@FPR=1%")
    print("-" * 60)

    all_results = []
    for idx, length in enumerate(lengths_list):
        print(f"\n[{idx+1}/{len(lengths_list)}] Length = {length} tokens")

        config = ExperimentConfig(
            model_id=args.model,
            bits=1,
            num_messages=ZEROBIT_CONFIG["num_messages"],
            alphabet_size=ZEROBIT_CONFIG["alphabet_size"],
            num_keys=ZEROBIT_CONFIG["num_keys"],
            generation_length=length,
            num_trials=args.num_trials,
        )

        results = run_zerobit_experiment(
            model, tokenizer, config, partition_masks,
            num_wm_trials=args.num_trials,
            num_nowm_trials=args.num_trials,
        )
        all_results.append(results)

        print(f"  ArcMark TPR@FPR=1%: {results['arc_tpr_at_fpr1']:.4f}  PPL: {results['arc_ppl']:.2f}")
        print(f"  BiMark  TPR@FPR=1%: {results['bi_tpr_at_fpr1']:.4f}  PPL: {results['bi_ppl']:.2f}")
        print(f"  Baseline PPL:       {results['baseline_ppl']:.2f}")

    # ── Save CSV ──────────────────────────────────────────────────────
    model_name = model_short_name(args.model)
    csv_path = output_dir / f"{model_name}_zerobit_detection.csv"
    fieldnames = [
        "length", "num_wm_trials", "num_nowm_trials",
        "arc_tpr_at_fpr1", "bi_tpr_at_fpr1",
        "arc_ppl", "arc_ppl_sem",
        "bi_ppl", "bi_ppl_sem",
        "baseline_ppl", "baseline_ppl_sem",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in fieldnames})
    print(f"\nCSV saved: {csv_path}")

    # ── Save metadata ─────────────────────────────────────────────────
    metadata = {
        "experiment": "zerobit_detection",
        "description": "Replication of BiMark Fig. 4: TPR@FPR=1% and perplexity",
        "model": args.model,
        "num_wm_trials": args.num_trials,
        "num_nowm_trials": args.num_trials,
        "bits": 1,
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "lengths_tested": lengths_list,
        "arcmark_params": {
            "num_messages": 2, "alphabet_size": 2, "num_keys": 32,
            "top_k": 50, "sinkhorn_reg": 0.05, "scoring": "linear",
            "hash_keys": True, "context_width": 3,
        },
        "bimark_params": {
            "d_layers": D_LAYERS, "delta_tilde": BIMARK_DELTA_TILDE,
            "context_width": BIMARK_CONTEXT_WIDTH,
        },
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Plot ──────────────────────────────────────────────────────────
    plot_fig4(all_results, output_dir, args.model)

    # ── Summary table ─────────────────────────────────────────────────
    print(f"\n{'length':>6}  {'Arc TPR@1%':>10} {'Bi TPR@1%':>10}  "
          f"{'Arc PPL':>7} {'Bi PPL':>7} {'Base PPL':>8}")
    print("-" * 65)
    for r in all_results:
        print(
            f"{r['length']:>6}  "
            f"{r['arc_tpr_at_fpr1']:>10.4f} {r['bi_tpr_at_fpr1']:>10.4f}  "
            f"{r['arc_ppl']:>7.2f} {r['bi_ppl']:>7.2f} {r['baseline_ppl']:>8.2f}"
        )

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal time: {h:02d}:{m:02d}:{s:02d}")


if __name__ == "__main__":
    main()
