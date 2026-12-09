#!/usr/bin/env python3
"""Downstream QA evaluation for ArcMark watermarked text.

Tests whether watermarking degrades the downstream utility of generated text
by comparing extractive QA performance on:
  1. Original SQuAD passage (ground truth)
  2. Prompt + unwatermarked continuation (baseline generation)
  3. Prompt + ArcMark watermarked continuation

Uses SQuAD v2 passages as prompts and a pre-trained DistilBERT QA model
for answer extraction. Metrics: F1 score and exact match (EM).

Usage:
    # Smoke test (gpt2, 3-bit, 10 trials, 50 tokens)
    python experiments/scripts/run_qa_evaluation.py --quick

    # Full run
    python experiments/scripts/run_qa_evaluation.py \\
        --model gpt2 --bits 8 --num-trials 50 --generation-length 100

    # On a larger model
    python experiments/scripts/run_qa_evaluation.py \\
        --model Qwen/Qwen3-1.7B --bits 8 --num-trials 100 --generation-length 150
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import string
import sys
import time
from collections import Counter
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
from transformers import pipeline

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


# ═══════════════════════════════════════════════════════════════════════════
# SQuAD F1 / exact match metrics (standard SQuAD evaluation)
# ═══════════════════════════════════════════════════════════════════════════


def normalize_answer(s: str) -> str:
    """Lower text, remove punctuation, articles, and extra whitespace."""
    s = s.lower()
    # Remove articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # Remove punctuation
    s = "".join(ch for ch in s if ch not in string.punctuation)
    # Collapse whitespace
    s = " ".join(s.split())
    return s


def compute_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between predicted and gold answer."""
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if not gold_tokens:
        return float(not pred_tokens)
    if not pred_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_em(prediction: str, gold: str) -> float:
    """Exact match (after normalization)."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def best_score_over_golds(prediction: str, gold_answers: list[str], metric_fn) -> float:
    """Take max score over all gold answers (standard SQuAD evaluation)."""
    if not gold_answers:
        return 0.0
    return max(metric_fn(prediction, gold) for gold in gold_answers)


# ═══════════════════════════════════════════════════════════════════════════
# SQuAD dataset loader
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class SQuADExample:
    """A single SQuAD QA example."""
    context: str
    question: str
    gold_answers: list[str]


def load_squad_examples(
    num_examples: int,
    min_context_length: int = 200,
    seed: int = 42,
) -> list[SQuADExample]:
    """Load answerable SQuAD v2 examples with sufficiently long contexts."""
    ds = load_dataset("rajpurkar/squad_v2", split="validation")

    # Filter: answerable only, context long enough
    candidates = []
    for ex in ds:
        answers = ex["answers"]["text"]
        if not answers:  # skip unanswerable
            continue
        if len(ex["context"]) < min_context_length:
            continue
        candidates.append(SQuADExample(
            context=ex["context"],
            question=ex["question"],
            gold_answers=answers,
        ))

    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:num_examples]


# ═══════════════════════════════════════════════════════════════════════════
# Trial runner
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class QATrialResult:
    """Result of one QA evaluation trial."""
    trial_idx: int

    # Original passage (no generation)
    orig_f1: float
    orig_em: float
    orig_answer: str

    # Unwatermarked continuation
    baseline_f1: float
    baseline_em: float
    baseline_answer: str

    # ArcMark watermarked continuation
    wm_f1: float
    wm_em: float
    wm_answer: str

    # BiMark watermarked continuation
    bi_f1: float
    bi_em: float
    bi_answer: str

    gold_answers: list[str]
    question: str


def run_qa_trial(
    gen_model,
    gen_tokenizer,
    qa_pipeline,
    example: SQuADExample,
    config: ExperimentConfig,
    trial_idx: int,
) -> QATrialResult:
    """Run one QA trial: generate watermarked/unwatermarked, evaluate QA."""
    device = next(gen_model.parameters()).device
    V = gen_model.config.vocab_size

    # ── Tokenize context as prompt ────────────────────────────────────────
    context_tokens = gen_tokenizer.encode(
        example.context, add_special_tokens=False
    )
    # Use first prompt_length tokens as the prompt
    prompt_tokens = context_tokens[:config.prompt_length]
    prompt_text = gen_tokenizer.decode(prompt_tokens)
    input_ids = torch.tensor([prompt_tokens], device=device)
    prompt_length = len(prompt_tokens)

    # ── ArcMark setup ─────────────────────────────────────────────────────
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

    # ── BiMark setup ──────────────────────────────────────────────────────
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

    # ── ArcMark watermarked generation ────────────────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        wm_output = gen_model.generate(
            input_ids,
            logits_processor=[arc_proc],
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=gen_tokenizer.pad_token_id,
        )
    wm_continuation = gen_tokenizer.decode(
        wm_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── BiMark watermarked generation (same seed) ─────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        bi_output = gen_model.generate(
            input_ids,
            logits_processor=[bi_proc],
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            pad_token_id=gen_tokenizer.pad_token_id,
        )
    bi_continuation = gen_tokenizer.decode(
        bi_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── Unwatermarked generation (same seed) ──────────────────────────────
    torch.manual_seed(gen_seed)
    with torch.no_grad():
        base_output = gen_model.generate(
            input_ids,
            max_new_tokens=config.generation_length,
            min_new_tokens=config.generation_length,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            pad_token_id=gen_tokenizer.pad_token_id,
        )
    base_continuation = gen_tokenizer.decode(
        base_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── Build contexts ────────────────────────────────────────────────────
    original_context = example.context
    wm_context = prompt_text + wm_continuation
    bi_context = prompt_text + bi_continuation
    base_context = prompt_text + base_continuation

    # ── Run QA ────────────────────────────────────────────────────────────
    question = example.question
    golds = example.gold_answers

    orig_pred = qa_pipeline(question=question, context=original_context)
    wm_pred = qa_pipeline(question=question, context=wm_context)
    bi_pred = qa_pipeline(question=question, context=bi_context)
    base_pred = qa_pipeline(question=question, context=base_context)

    orig_ans = orig_pred["answer"]
    wm_ans = wm_pred["answer"]
    bi_ans = bi_pred["answer"]
    base_ans = base_pred["answer"]

    return QATrialResult(
        trial_idx=trial_idx,
        orig_f1=best_score_over_golds(orig_ans, golds, compute_f1),
        orig_em=best_score_over_golds(orig_ans, golds, compute_em),
        orig_answer=orig_ans,
        baseline_f1=best_score_over_golds(base_ans, golds, compute_f1),
        baseline_em=best_score_over_golds(base_ans, golds, compute_em),
        baseline_answer=base_ans,
        wm_f1=best_score_over_golds(wm_ans, golds, compute_f1),
        wm_em=best_score_over_golds(wm_ans, golds, compute_em),
        wm_answer=wm_ans,
        bi_f1=best_score_over_golds(bi_ans, golds, compute_f1),
        bi_em=best_score_over_golds(bi_ans, golds, compute_em),
        bi_answer=bi_ans,
        gold_answers=golds,
        question=question,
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


def aggregate_qa_results(trials: list[QATrialResult]) -> dict:
    """Compute aggregate QA metrics."""
    n = len(trials)
    if n == 0:
        return {}

    mean = lambda xs: sum(xs) / len(xs)

    orig_f1s = [t.orig_f1 for t in trials]
    orig_ems = [t.orig_em for t in trials]
    base_f1s = [t.baseline_f1 for t in trials]
    base_ems = [t.baseline_em for t in trials]
    wm_f1s = [t.wm_f1 for t in trials]
    wm_ems = [t.wm_em for t in trials]
    bi_f1s = [t.bi_f1 for t in trials]
    bi_ems = [t.bi_em for t in trials]

    return {
        "num_trials": n,
        "orig_f1": mean(orig_f1s),
        "orig_f1_sem": sem(orig_f1s),
        "orig_em": mean(orig_ems),
        "orig_em_sem": sem(orig_ems),
        "baseline_f1": mean(base_f1s),
        "baseline_f1_sem": sem(base_f1s),
        "baseline_em": mean(base_ems),
        "baseline_em_sem": sem(base_ems),
        "wm_f1": mean(wm_f1s),
        "wm_f1_sem": sem(wm_f1s),
        "wm_em": mean(wm_ems),
        "wm_em_sem": sem(wm_ems),
        "bi_f1": mean(bi_f1s),
        "bi_f1_sem": sem(bi_f1s),
        "bi_em": mean(bi_ems),
        "bi_em_sem": sem(bi_ems),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════


def plot_qa_results(agg: dict, output_dir: Path, model_id: str, bits: int) -> None:
    """Bar chart comparing F1 and EM across conditions."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    conditions = ["Original", "Unwatermarked", "ArcMark", "BiMark"]
    colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]

    # F1
    f1_vals = [agg["orig_f1"], agg["baseline_f1"], agg["wm_f1"], agg["bi_f1"]]
    f1_errs = [agg["orig_f1_sem"], agg["baseline_f1_sem"], agg["wm_f1_sem"], agg["bi_f1_sem"]]
    bars1 = ax1.bar(conditions, f1_vals, yerr=f1_errs, capsize=5, color=colors)
    ax1.set_ylabel("F1 Score", fontsize=12)
    ax1.set_title("F1 Score", fontsize=13)
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars1, f1_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=10)

    # EM
    em_vals = [agg["orig_em"], agg["baseline_em"], agg["wm_em"], agg["bi_em"]]
    em_errs = [agg["orig_em_sem"], agg["baseline_em_sem"], agg["wm_em_sem"], agg["bi_em_sem"]]
    bars2 = ax2.bar(conditions, em_vals, yerr=em_errs, capsize=5, color=colors)
    ax2.set_ylabel("Exact Match", fontsize=12)
    ax2.set_title("Exact Match", fontsize=13)
    ax2.set_ylim(0, 1.05)
    for bar, val in zip(bars2, em_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=10)

    fig.suptitle(
        f"Downstream QA Performance — {bits}-bit ({model_id})",
        fontsize=14, y=1.02,
    )
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "qa_evaluation.png", dpi=150, bbox_inches="tight")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Downstream QA evaluation for ArcMark watermarked text"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="Generation model")
    parser.add_argument("--bits", type=int, default=8, help="Watermark bit size (3, 8, 16)")
    parser.add_argument("--num-trials", type=int, default=50, help="Number of QA examples")
    parser.add_argument("--generation-length", type=int, default=100, help="Tokens to generate")
    parser.add_argument("--prompt-length", type=int, default=100, help="Prompt tokens from passage")
    parser.add_argument("--qa-model", type=str, default="distilbert-base-cased-distilled-squad",
                        help="HuggingFace QA model")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--quick", action="store_true", help="Smoke test: gpt2, 3-bit, 10 trials")
    args = parser.parse_args()

    if args.quick:
        args.model = "gpt2"
        args.bits = 3
        args.num_trials = 10
        args.generation_length = 50

    if args.bits not in BITS_CONFIGS:
        parser.error(f"Unsupported bit size {args.bits}. Choose from {list(BITS_CONFIGS)}")

    bc = BITS_CONFIGS[args.bits]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / "results" / "qa_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # ── Load models ───────────────────────────────────────────────────────
    print(f"Loading generation model: {args.model}")
    gen_model, gen_tokenizer = load_model_and_tokenizer(args.model)
    device = get_device()
    V = gen_model.config.vocab_size
    print(f"Generation model on {device} (vocab={V})")

    print(f"Loading QA model: {args.qa_model}")
    qa_pipe = pipeline("question-answering", model=args.qa_model, device="cpu")
    print("QA model ready")

    # ── Load SQuAD examples ───────────────────────────────────────────────
    print(f"Loading {args.num_trials} SQuAD examples...")
    examples = load_squad_examples(
        num_examples=args.num_trials,
        min_context_length=args.prompt_length * 4,  # rough char-to-token estimate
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
    print("Downstream QA Evaluation — ArcMark")
    print("=" * 60)
    print(f"Generation model: {args.model}")
    print(f"QA model:         {args.qa_model}")
    print(f"Bits:             {args.bits}")
    print(f"Trials:           {len(examples)}")
    print(f"Generation len:   {args.generation_length} tokens")
    print(f"Prompt len:       {args.prompt_length} tokens")
    print("-" * 60)

    # ── Run trials ────────────────────────────────────────────────────────
    trials = []
    for i, example in enumerate(tqdm(examples, desc="QA trials")):
        result = run_qa_trial(
            gen_model, gen_tokenizer, qa_pipe,
            example, config, trial_idx=i,
        )
        trials.append(result)

    # ── Aggregate ─────────────────────────────────────────────────────────
    agg = aggregate_qa_results(trials)

    # ── Summary table ─────────────────────────────────────────────────────
    print(f"\n{'Condition':<25} {'F1':>8} {'F1 SEM':>8} {'EM':>8} {'EM SEM':>8}")
    print("-" * 60)
    print(f"{'Original passage':<25} {agg['orig_f1']:>8.3f} {agg['orig_f1_sem']:>8.3f} "
          f"{agg['orig_em']:>8.3f} {agg['orig_em_sem']:>8.3f}")
    print(f"{'Unwatermarked gen':<25} {agg['baseline_f1']:>8.3f} {agg['baseline_f1_sem']:>8.3f} "
          f"{agg['baseline_em']:>8.3f} {agg['baseline_em_sem']:>8.3f}")
    print(f"{'ArcMark watermarked':<25} {agg['wm_f1']:>8.3f} {agg['wm_f1_sem']:>8.3f} "
          f"{agg['wm_em']:>8.3f} {agg['wm_em_sem']:>8.3f}")
    print(f"{'BiMark watermarked':<25} {agg['bi_f1']:>8.3f} {agg['bi_f1_sem']:>8.3f} "
          f"{agg['bi_em']:>8.3f} {agg['bi_em_sem']:>8.3f}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = output_dir / f"{model_short_name(args.model)}_qa_evaluation.csv"
    fieldnames = [
        "num_trials",
        "orig_f1", "orig_f1_sem", "orig_em", "orig_em_sem",
        "baseline_f1", "baseline_f1_sem", "baseline_em", "baseline_em_sem",
        "wm_f1", "wm_f1_sem", "wm_em", "wm_em_sem",
        "bi_f1", "bi_f1_sem", "bi_em", "bi_em_sem",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({k: agg[k] for k in fieldnames})
    print(f"\nCSV saved: {csv_path}")

    # ── Save per-trial details ────────────────────────────────────────────
    details_path = output_dir / f"{model_short_name(args.model)}_qa_details.json"
    details = []
    for t in trials:
        details.append({
            "trial_idx": t.trial_idx,
            "question": t.question,
            "gold_answers": t.gold_answers,
            "orig_answer": t.orig_answer,
            "orig_f1": t.orig_f1,
            "baseline_answer": t.baseline_answer,
            "baseline_f1": t.baseline_f1,
            "wm_answer": t.wm_answer,
            "wm_f1": t.wm_f1,
            "bi_answer": t.bi_answer,
            "bi_f1": t.bi_f1,
        })
    with open(details_path, "w") as f:
        json.dump(details, f, indent=2)
    print(f"Details saved: {details_path}")

    # ── Save metadata ─────────────────────────────────────────────────────
    metadata = {
        "experiment": "qa_downstream_evaluation",
        "generation_model": args.model,
        "qa_model": args.qa_model,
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

    # ── Plot (best-effort) ────────────────────────────────────────────────
    try:
        plot_qa_results(agg, output_dir, args.model, args.bits)
    except Exception as e:
        print(f"[WARN] plot_qa_results failed: {type(e).__name__}: {e}")

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal time: {h:02d}:{m:02d}:{s:02d}")


if __name__ == "__main__":
    main()
