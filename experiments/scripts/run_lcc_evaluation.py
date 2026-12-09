#!/usr/bin/env python3
"""Code completion evaluation for ArcMark watermarked text on the LCC dataset.

Tests whether watermarking degrades code completion quality by comparing
watermarked and unwatermarked generations against human-written ground truth
from Microsoft's LCC (Largely Commented Code) dataset.

Metrics: Exact Match (EM) and Edit Similarity (1 - normalized Levenshtein).

Usage:
    # Smoke test (gpt2, 3-bit, 10 trials, 32 tokens)
    python experiments/scripts/run_lcc_evaluation.py --quick

    # Full run (Python)
    python experiments/scripts/run_lcc_evaluation.py \\
        --model gpt2 --bits 8 --num-trials 200 --generation-length 64

    # Java
    python experiments/scripts/run_lcc_evaluation.py \\
        --model gpt2 --bits 8 --language java --num-trials 200

    # Larger model
    python experiments/scripts/run_lcc_evaluation.py \\
        --model Qwen/Qwen3-1.7B --bits 8 --num-trials 200 --generation-length 64
"""

from __future__ import annotations

import argparse
import csv
import json
import random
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
from datasets import load_dataset
from tqdm import tqdm

# ── path setup ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

# Font fallback + best-effort savefig (must import after path setup).
from plot_safe import safe_savefig  # noqa: E402

from arcmark import (
    ArcMarkConfig,
    ArcMarkLogitsProcessor,
    RandomLinearCode,
)

from bimark import (
    BiMarkLogitsProcessor,
    get_partition_masks,
)

from utils import (
    ExperimentConfig,
    get_device,
    load_model_and_tokenizer,
    model_short_name,
    set_seed,
)


# ═══════════════════════════════════════════════════════════════════════════
# ArcMark parameter configs (same as run_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════

BITS_CONFIGS = {
    3: {"num_messages": 8, "alphabet_size": 8, "num_keys": 32},
    8: {"num_messages": 256, "alphabet_size": 256, "num_keys": 1024},
    16: {"num_messages": 65536, "alphabet_size": 65536, "num_keys": 256},
}

LANGUAGE_DATASETS = {
    "python": "microsoft/LCC_python",
    "java": "microsoft/LCC_java",
    "csharp": "microsoft/LCC_csharp",
}


# ═══════════════════════════════════════════════════════════════════════════
# Metrics: Levenshtein distance, edit similarity, exact match
# ═══════════════════════════════════════════════════════════════════════════


def levenshtein_distance(s: str, t: str) -> int:
    """Levenshtein (edit) distance between two strings.

    Uses O(min(len(s), len(t))) space with the two-row DP approach.
    """
    if len(s) < len(t):
        return levenshtein_distance(t, s)
    if len(t) == 0:
        return len(s)

    prev_row = list(range(len(t) + 1))
    for i, sc in enumerate(s):
        curr_row = [i + 1]
        for j, tc in enumerate(t):
            cost = 0 if sc == tc else 1
            curr_row.append(min(
                curr_row[j] + 1,        # insert
                prev_row[j + 1] + 1,    # delete
                prev_row[j] + cost,     # substitute
            ))
        prev_row = curr_row
    return prev_row[-1]


def edit_similarity(pred: str, gold: str) -> float:
    """Edit similarity: 1 - levenshtein_distance / max(len(pred), len(gold))."""
    max_len = max(len(pred), len(gold))
    if max_len == 0:
        return 1.0
    return 1.0 - levenshtein_distance(pred, gold) / max_len


def exact_match(pred: str, gold: str) -> float:
    """Exact match after stripping whitespace."""
    return float(pred.strip() == gold.strip())


# ═══════════════════════════════════════════════════════════════════════════
# LCC dataset loader
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class LCCExample:
    """A single LCC code completion example."""
    context: str
    ground_truth: str


def load_lcc_examples(
    num_examples: int,
    language: str = "python",
    min_gt_length: int = 10,
    seed: int = 42,
) -> list[LCCExample]:
    """Load examples from the LCC dataset.

    Args:
        num_examples: Maximum number of examples to return.
        language: "python", "java", or "csharp".
        min_gt_length: Minimum character length of ground truth to include.
        seed: Random seed for shuffling candidates.

    Returns:
        List of LCCExample.
    """
    dataset_id = LANGUAGE_DATASETS[language]
    ds = load_dataset(dataset_id, split="test")

    candidates = []
    for ex in ds:
        gt = ex["gt"]
        if len(gt) < min_gt_length:
            continue
        candidates.append(LCCExample(
            context=ex["context"],
            ground_truth=gt,
        ))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_examples]


# ═══════════════════════════════════════════════════════════════════════════
# Trial runner
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class LCCTrialResult:
    """Result of one LCC evaluation trial."""
    trial_idx: int

    # Unwatermarked
    baseline_em: float
    baseline_edit_sim: float
    baseline_text: str

    # ArcMark watermarked
    wm_em: float
    wm_edit_sim: float
    wm_text: str

    # BiMark watermarked
    bi_em: float
    bi_edit_sim: float
    bi_text: str

    # Reference
    gold_text: str
    context_snippet: str


def run_lcc_trial(
    model,
    tokenizer,
    example: LCCExample,
    config: ExperimentConfig,
    trial_idx: int,
) -> LCCTrialResult:
    """Run one LCC code completion trial."""
    device = next(model.parameters()).device
    V = model.config.vocab_size

    # ── Tokenize context (use LAST prompt_length tokens) ─────────────────
    context_tokens = tokenizer.encode(
        example.context, add_special_tokens=False
    )
    # For code completion, the end of the context matters most
    if len(context_tokens) > config.prompt_length:
        prompt_tokens = context_tokens[-config.prompt_length:]
    else:
        prompt_tokens = context_tokens
    input_ids = torch.tensor([prompt_tokens], device=device)
    prompt_length = len(prompt_tokens)

    # ── Prepare ground truth for comparison ──────────────────────────────
    gt_tokens = tokenizer.encode(
        example.ground_truth, add_special_tokens=False
    )
    gt_tokens_truncated = gt_tokens[:config.generation_length]
    gold_text = tokenizer.decode(gt_tokens_truncated, skip_special_tokens=True)

    # ── ArcMark setup ────────────────────────────────────────────────────
    bc = BITS_CONFIGS[config.bits]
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
        num_messages=bc["num_messages"],
        codeword_length=config.generation_length,
        alphabet_size=bc["alphabet_size"],
        seed=config.code_seed,
    )

    rng = random.Random(config.watermark_seed + trial_idx)
    msg_idx = rng.randint(0, bc["num_messages"] - 1)
    codeword = code.encode(msg_idx)

    arc_proc = ArcMarkLogitsProcessor(
        vocab_size=V,
        alphabet_size=bc["alphabet_size"],
        num_keys=bc["num_keys"],
        seed=config.watermark_seed,
        phi=config.phi,
        temperature=config.temperature,
        config=arcmark_config,
    )
    arc_proc.set_trial(codeword=codeword, prompt_length=prompt_length)

    # ── BiMark setup (shares msg, secret_key, top_k with ArcMark) ────────
    message_bits = "".join(
        str(b) for b in code.int_to_bits(msg_idx).tolist()
    )
    partition_masks = get_partition_masks(V)
    bi_proc = BiMarkLogitsProcessor(
        vocab_size=V,
        bits=message_bits,
        prompt_length=prompt_length,
        partition_masks=partition_masks,
        secret_key=config.watermark_seed,
        context_width=2,
        top_k=config.top_k,
    )

    gen_seed = config.watermark_seed + trial_idx * 1000

    # ── ArcMark watermarked generation ───────────────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        wm_output = model.generate(
            input_ids,
            logits_processor=[arc_proc],
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    wm_text = tokenizer.decode(
        wm_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── BiMark watermarked generation (same seed) ────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        bi_output = model.generate(
            input_ids,
            logits_processor=[bi_proc],
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    bi_text = tokenizer.decode(
        bi_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── Unwatermarked generation (same seed) ─────────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        base_output = model.generate(
            input_ids,
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=config.top_k,
            pad_token_id=tokenizer.pad_token_id,
        )
    base_text = tokenizer.decode(
        base_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── Compute metrics ──────────────────────────────────────────────────
    # Truncate generated text to the same character length as ground truth
    # so that edit similarity is comparable across models with different
    # tokenizer efficiencies (e.g. Llama2 32K vocab vs Llama3 128K vocab).
    gt_char_len = len(gold_text)
    base_text_trunc = base_text[:gt_char_len]
    wm_text_trunc = wm_text[:gt_char_len]
    bi_text_trunc = bi_text[:gt_char_len]

    return LCCTrialResult(
        trial_idx=trial_idx,
        baseline_em=exact_match(base_text_trunc, gold_text),
        baseline_edit_sim=edit_similarity(base_text_trunc, gold_text),
        baseline_text=base_text,
        wm_em=exact_match(wm_text_trunc, gold_text),
        wm_edit_sim=edit_similarity(wm_text_trunc, gold_text),
        wm_text=wm_text,
        bi_em=exact_match(bi_text_trunc, gold_text),
        bi_edit_sim=edit_similarity(bi_text_trunc, gold_text),
        bi_text=bi_text,
        gold_text=gold_text,
        context_snippet=example.context[:200],
    )


# ═══════════════════════════════════════════════════════════════════════════
# Aggregation
# ═══════════════════════════════════════════════════════════════════════════


def sem(values: list[float]) -> float:
    """Standard error of the mean."""
    n = len(values)
    if n <= 1:
        return 0.0
    m = sum(values) / n
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    return (var / n) ** 0.5


def aggregate_lcc_results(trials: list[LCCTrialResult]) -> dict:
    """Compute aggregate LCC metrics."""
    n = len(trials)
    if n == 0:
        return {}

    mean = lambda xs: sum(xs) / len(xs)

    base_ems = [t.baseline_em for t in trials]
    base_edits = [t.baseline_edit_sim for t in trials]
    wm_ems = [t.wm_em for t in trials]
    wm_edits = [t.wm_edit_sim for t in trials]
    bi_ems = [t.bi_em for t in trials]
    bi_edits = [t.bi_edit_sim for t in trials]

    return {
        "num_trials": n,
        "baseline_em": mean(base_ems),
        "baseline_em_sem": sem(base_ems),
        "baseline_edit_sim": mean(base_edits),
        "baseline_edit_sim_sem": sem(base_edits),
        "wm_em": mean(wm_ems),
        "wm_em_sem": sem(wm_ems),
        "wm_edit_sim": mean(wm_edits),
        "wm_edit_sim_sem": sem(wm_edits),
        "bi_em": mean(bi_ems),
        "bi_em_sem": sem(bi_ems),
        "bi_edit_sim": mean(bi_edits),
        "bi_edit_sim_sem": sem(bi_edits),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════


def plot_lcc_results(
    agg: dict, output_dir: Path, model_id: str, bits: int, language: str
) -> None:
    """Bar chart comparing EM and Edit Similarity across conditions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    conditions = ["Unwatermarked", "ArcMark", "BiMark"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    # Exact Match
    em_vals = [agg["baseline_em"], agg["wm_em"], agg["bi_em"]]
    em_errs = [agg["baseline_em_sem"], agg["wm_em_sem"], agg["bi_em_sem"]]
    bars1 = ax1.bar(conditions, em_vals, yerr=em_errs, capsize=5, color=colors)
    ax1.set_ylabel("Exact Match", fontsize=12)
    ax1.set_title("Exact Match", fontsize=13)
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars1, em_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=10)

    # Edit Similarity
    es_vals = [agg["baseline_edit_sim"], agg["wm_edit_sim"], agg["bi_edit_sim"]]
    es_errs = [agg["baseline_edit_sim_sem"], agg["wm_edit_sim_sem"], agg["bi_edit_sim_sem"]]
    bars2 = ax2.bar(conditions, es_vals, yerr=es_errs, capsize=5, color=colors)
    ax2.set_ylabel("Edit Similarity", fontsize=12)
    ax2.set_title("Edit Similarity", fontsize=13)
    ax2.set_ylim(0, 1.05)
    for bar, val in zip(bars2, es_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=10)

    fig.suptitle(
        f"Code Completion Quality \u2014 {bits}-bit ({model_id}, LCC {language})",
        fontsize=14, y=1.02,
    )
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "lcc_evaluation.png", dpi=150, bbox_inches="tight")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Code completion evaluation for ArcMark on the LCC dataset"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="Generation model")
    parser.add_argument("--bits", type=int, default=8, help="Watermark bit size (3, 8, 16)")
    parser.add_argument("--num-trials", type=int, default=200, help="Number of LCC examples")
    parser.add_argument("--generation-length", type=int, default=64, help="Tokens to generate")
    parser.add_argument("--prompt-length", type=int, default=256, help="Prompt tokens from context")
    parser.add_argument("--language", type=str, default="python",
                        choices=["python", "java", "csharp"],
                        help="Programming language (python, java, csharp)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: gpt2, 3-bit, 10 trials, 32 tokens")
    args = parser.parse_args()

    if args.quick:
        args.model = "gpt2"
        args.bits = 3
        args.num_trials = 10
        args.generation_length = 32

    if args.bits not in BITS_CONFIGS:
        parser.error(f"Unsupported bit size {args.bits}. Choose from {list(BITS_CONFIGS)}")

    if args.language not in LANGUAGE_DATASETS:
        parser.error(f"Unsupported language {args.language}. Choose from {list(LANGUAGE_DATASETS)}")

    bc = BITS_CONFIGS[args.bits]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / "results" / "lcc_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # ── Load model ────────────────────────────────────────────────────────
    print(f"Loading generation model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)
    device = get_device()
    V = model.config.vocab_size
    print(f"Generation model on {device} (vocab={V})")

    # ── Load LCC examples ────────────────────────────────────────────────
    dataset_id = LANGUAGE_DATASETS[args.language]
    print(f"Loading {args.num_trials} examples from {dataset_id}...")
    examples = load_lcc_examples(
        num_examples=args.num_trials,
        language=args.language,
        min_gt_length=20,
        seed=2026,
    )
    print(f"Loaded {len(examples)} examples")

    # ── Config ────────────────────────────────────────────────────────────
    config = ExperimentConfig(
        model_id=args.model,
        bits=args.bits,
        num_messages=bc["num_messages"],
        alphabet_size=bc["alphabet_size"],
        num_keys=bc["num_keys"],
        generation_length=args.generation_length,
        prompt_length=args.prompt_length,
        num_trials=len(examples),
    )

    set_seed(config.watermark_seed)

    # ── Banner ────────────────────────────────────────────────────────────
    print("=" * 60)
    print("Code Completion Evaluation (LCC) \u2014 ArcMark")
    print("=" * 60)
    print(f"Generation model: {args.model}")
    print(f"Language:         {args.language}")
    print(f"Dataset:          {dataset_id}")
    print(f"Bits:             {args.bits}")
    print(f"Trials:           {len(examples)}")
    print(f"Generation len:   {args.generation_length} tokens")
    print(f"Prompt len:       {args.prompt_length} tokens")
    print("-" * 60)

    # ── Run trials ────────────────────────────────────────────────────────
    trials = []
    for i, example in enumerate(tqdm(examples, desc="LCC trials")):
        result = run_lcc_trial(model, tokenizer, example, config, trial_idx=i)
        trials.append(result)

    # ── Aggregate ─────────────────────────────────────────────────────────
    agg = aggregate_lcc_results(trials)

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'Condition':<25} {'EM':>8} {'EM SEM':>8} {'EditSim':>8} {'ES SEM':>8}")
    print("-" * 60)
    print(f"{'Unwatermarked gen':<25} {agg['baseline_em']:>8.3f} {agg['baseline_em_sem']:>8.3f} "
          f"{agg['baseline_edit_sim']:>8.3f} {agg['baseline_edit_sim_sem']:>8.3f}")
    print(f"{'ArcMark watermarked':<25} {agg['wm_em']:>8.3f} {agg['wm_em_sem']:>8.3f} "
          f"{agg['wm_edit_sim']:>8.3f} {agg['wm_edit_sim_sem']:>8.3f}")
    print(f"{'BiMark watermarked':<25} {agg['bi_em']:>8.3f} {agg['bi_em_sem']:>8.3f} "
          f"{agg['bi_edit_sim']:>8.3f} {agg['bi_edit_sim_sem']:>8.3f}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = output_dir / f"{model_short_name(args.model)}_lcc_evaluation.csv"
    fieldnames = [
        "num_trials",
        "baseline_em", "baseline_em_sem",
        "baseline_edit_sim", "baseline_edit_sim_sem",
        "wm_em", "wm_em_sem",
        "wm_edit_sim", "wm_edit_sim_sem",
        "bi_em", "bi_em_sem",
        "bi_edit_sim", "bi_edit_sim_sem",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({k: agg[k] for k in fieldnames})
    print(f"\nCSV saved: {csv_path}")

    # ── Save per-trial details ────────────────────────────────────────────
    details_path = output_dir / f"{model_short_name(args.model)}_lcc_details.json"
    details = []
    for t in trials:
        details.append({
            "trial_idx": t.trial_idx,
            "context_snippet": t.context_snippet,
            "gold_text": t.gold_text,
            "baseline_text": t.baseline_text,
            "baseline_em": t.baseline_em,
            "baseline_edit_sim": t.baseline_edit_sim,
            "wm_text": t.wm_text,
            "wm_em": t.wm_em,
            "wm_edit_sim": t.wm_edit_sim,
            "bi_text": t.bi_text,
            "bi_em": t.bi_em,
            "bi_edit_sim": t.bi_edit_sim,
        })
    with open(details_path, "w") as f:
        json.dump(details, f, indent=2)
    print(f"Details saved: {details_path}")

    # ── Save metadata ─────────────────────────────────────────────────────
    metadata = {
        "experiment": "lcc_code_completion_evaluation",
        "generation_model": args.model,
        "language": args.language,
        "dataset": dataset_id,
        "bits": args.bits,
        "generation_length": args.generation_length,
        "prompt_length": args.prompt_length,
        "num_trials": len(examples),
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "watermark_seed": config.watermark_seed,
        "code_seed": config.code_seed,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Plot (best-effort; do not halt the pipeline on plot failure) ──────
    try:
        plot_lcc_results(agg, output_dir, args.model, args.bits, args.language)
    except Exception as e:
        print(f"[WARN] plot_lcc_results failed: {type(e).__name__}: {e}")

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal time: {h:02d}:{m:02d}:{s:02d}")


if __name__ == "__main__":
    main()
