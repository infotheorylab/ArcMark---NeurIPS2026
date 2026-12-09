#!/usr/bin/env python3
"""HumanEval functional correctness evaluation for ArcMark watermarked code.

Tests whether watermarking degrades the functional correctness of generated
code by comparing pass@k on OpenAI's HumanEval benchmark (164 Python problems
with unit tests).

For each problem, generates code completions with and without ArcMark
watermarking, executes them against the test harness, and reports pass@k.

Usage:
    # Smoke test (gpt2, 3-bit, 10 tasks, 128 tokens)
    python experiments/scripts/run_humaneval_evaluation.py --quick

    # Full run
    python experiments/scripts/run_humaneval_evaluation.py \\
        --model gpt2 --bits 8 --num-tasks 164 --generation-length 256

    # Code-capable model (recommended for meaningful pass@k)
    python experiments/scripts/run_humaneval_evaluation.py \\
        --model Qwen/Qwen2.5-Coder-1.5B --bits 8 --generation-length 512

    # pass@10 (10 samples per task)
    python experiments/scripts/run_humaneval_evaluation.py \\
        --model gpt2 --bits 8 --samples-per-task 10 --k 10
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import signal
import sys
import time
from collections import defaultdict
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


# ═══════════════════════════════════════════════════════════════════════════
# HumanEval dataset loader
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class HumanEvalTask:
    """A single HumanEval problem."""
    task_id: str
    prompt: str
    canonical_solution: str
    test: str
    entry_point: str


def load_humaneval_tasks(num_tasks: int = 164) -> list[HumanEvalTask]:
    """Load HumanEval problems from HuggingFace."""
    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = []
    for ex in ds:
        tasks.append(HumanEvalTask(
            task_id=ex["task_id"],
            prompt=ex["prompt"],
            canonical_solution=ex["canonical_solution"],
            test=ex["test"],
            entry_point=ex["entry_point"],
        ))
        if len(tasks) >= num_tasks:
            break
    return tasks


# ═══════════════════════════════════════════════════════════════════════════
# Completion truncation (standard HumanEval protocol)
# ═══════════════════════════════════════════════════════════════════════════

STOP_SEQUENCES = ["\nclass ", "\ndef ", "\n#", "\nif __name__"]


def truncate_completion(completion: str) -> str:
    """Truncate completion at the first stop sequence.

    The model may generate code beyond the target function (e.g., a new
    function definition, a class, or a main block). We truncate at the
    first occurrence of any stop sequence.
    """
    min_idx = len(completion)
    for stop in STOP_SEQUENCES:
        idx = completion.find(stop)
        if idx != -1 and idx < min_idx:
            min_idx = idx
    return completion[:min_idx]


# ═══════════════════════════════════════════════════════════════════════════
# Safe code execution with timeout
# ═══════════════════════════════════════════════════════════════════════════


class ExecutionTimeout(Exception):
    """Raised when code execution exceeds the timeout."""
    pass


def _timeout_handler(signum, frame):
    raise ExecutionTimeout("Code execution timed out")


def build_test_program(
    prompt: str,
    completion: str,
    test: str,
    entry_point: str,
) -> str:
    """Build complete test program from prompt + completion + test harness."""
    function_code = prompt + completion
    return function_code + "\n" + test + f"\ncheck({entry_point})\n"


def execute_code_with_timeout(
    code_string: str,
    timeout_seconds: float = 5.0,
) -> tuple[bool, str]:
    """Execute code string and return (passed, error_message).

    Uses signal.SIGALRM for timeout on Unix systems.
    Redirects stdin to /dev/null to prevent generated code with input()
    from blocking on user input.
    """
    import io
    import os

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(int(max(timeout_seconds, 1)))
    old_stdin = sys.stdin
    sys.stdin = io.StringIO("")  # block any input() calls
    try:
        exec_globals = {"__builtins__": __builtins__}
        exec(code_string, exec_globals)
        signal.alarm(0)
        return True, ""
    except ExecutionTimeout:
        return False, "Timeout"
    except Exception as e:
        signal.alarm(0)
        return False, f"{type(e).__name__}: {e}"
    finally:
        sys.stdin = old_stdin
        signal.signal(signal.SIGALRM, old_handler)
        signal.alarm(0)


# ═══════════════════════════════════════════════════════════════════════════
# Pass@k estimator
# ═══════════════════════════════════════════════════════════════════════════


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021).

    Args:
        n: Total number of samples for this task.
        c: Number of correct samples.
        k: k in pass@k.
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


# ═══════════════════════════════════════════════════════════════════════════
# Trial runner
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class HumanEvalSampleResult:
    """Result of one (task, sample) evaluation."""
    task_id: str
    sample_idx: int

    # ArcMark watermarked
    wm_truncated: str
    wm_passed: bool
    wm_error: str

    # Baseline
    baseline_truncated: str
    baseline_passed: bool
    baseline_error: str

    # BiMark watermarked
    bi_truncated: str
    bi_passed: bool
    bi_error: str


def run_humaneval_sample(
    model,
    tokenizer,
    task: HumanEvalTask,
    config: ExperimentConfig,
    task_idx: int,
    sample_idx: int,
    timeout: float = 5.0,
) -> HumanEvalSampleResult:
    """Generate and evaluate one (task, sample) pair."""
    device = next(model.parameters()).device
    V = model.config.vocab_size

    # ── Tokenize prompt ──────────────────────────────────────────────────
    prompt_tokens = tokenizer.encode(task.prompt, add_special_tokens=False)
    input_ids = torch.tensor([prompt_tokens], device=device)
    prompt_length = len(prompt_tokens)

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

    rng = random.Random(config.watermark_seed + task_idx * 1000 + sample_idx)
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

    gen_seed = config.watermark_seed + task_idx * 1000 + sample_idx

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
    wm_completion = tokenizer.decode(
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
    bi_completion = tokenizer.decode(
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
    baseline_completion = tokenizer.decode(
        base_output[0, prompt_length:], skip_special_tokens=True
    )

    # ── Truncate completions ─────────────────────────────────────────────
    wm_truncated = truncate_completion(wm_completion)
    bi_truncated = truncate_completion(bi_completion)
    baseline_truncated = truncate_completion(baseline_completion)

    # ── Build test programs and execute ──────────────────────────────────
    wm_program = build_test_program(
        task.prompt, wm_truncated, task.test, task.entry_point
    )
    bi_program = build_test_program(
        task.prompt, bi_truncated, task.test, task.entry_point
    )
    baseline_program = build_test_program(
        task.prompt, baseline_truncated, task.test, task.entry_point
    )

    wm_passed, wm_error = execute_code_with_timeout(wm_program, timeout)
    bi_passed, bi_error = execute_code_with_timeout(bi_program, timeout)
    baseline_passed, baseline_error = execute_code_with_timeout(
        baseline_program, timeout
    )

    return HumanEvalSampleResult(
        task_id=task.task_id,
        sample_idx=sample_idx,
        wm_truncated=wm_truncated,
        wm_passed=wm_passed,
        wm_error=wm_error,
        baseline_truncated=baseline_truncated,
        baseline_passed=baseline_passed,
        baseline_error=baseline_error,
        bi_truncated=bi_truncated,
        bi_passed=bi_passed,
        bi_error=bi_error,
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


def aggregate_humaneval_results(
    results: list[HumanEvalSampleResult],
    k: int = 1,
) -> dict:
    """Compute pass@k for watermarked and baseline conditions."""
    by_task: dict[str, list[HumanEvalSampleResult]] = defaultdict(list)
    for r in results:
        by_task[r.task_id].append(r)

    wm_pass_rates = []
    bi_pass_rates = []
    baseline_pass_rates = []

    for task_id in sorted(by_task.keys()):
        samples = by_task[task_id]
        n = len(samples)
        wm_correct = sum(1 for s in samples if s.wm_passed)
        bi_correct = sum(1 for s in samples if s.bi_passed)
        base_correct = sum(1 for s in samples if s.baseline_passed)

        actual_k = min(k, n)
        wm_pass_rates.append(pass_at_k(n, wm_correct, actual_k))
        bi_pass_rates.append(pass_at_k(n, bi_correct, actual_k))
        baseline_pass_rates.append(pass_at_k(n, base_correct, actual_k))

    n_tasks = len(by_task)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0

    samples_per_task = len(results) // n_tasks if n_tasks > 0 else 0

    return {
        "num_tasks": n_tasks,
        "k": k,
        "samples_per_task": samples_per_task,
        "baseline_pass_at_k": mean(baseline_pass_rates),
        "baseline_pass_at_k_sem": sem(baseline_pass_rates),
        "wm_pass_at_k": mean(wm_pass_rates),
        "wm_pass_at_k_sem": sem(wm_pass_rates),
        "bi_pass_at_k": mean(bi_pass_rates),
        "bi_pass_at_k_sem": sem(bi_pass_rates),
        "baseline_total_passed": sum(1 for r in results if r.baseline_passed),
        "wm_total_passed": sum(1 for r in results if r.wm_passed),
        "bi_total_passed": sum(1 for r in results if r.bi_passed),
        "total_samples": len(results),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════


def plot_humaneval_results(
    agg: dict, output_dir: Path, model_id: str, bits: int
) -> None:
    """Bar chart comparing pass@k between watermarked and unwatermarked."""
    fig, ax = plt.subplots(figsize=(8, 5))

    conditions = ["Unwatermarked", "ArcMark", "BiMark"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    k = agg["k"]
    vals = [agg["baseline_pass_at_k"], agg["wm_pass_at_k"], agg["bi_pass_at_k"]]
    errs = [agg["baseline_pass_at_k_sem"], agg["wm_pass_at_k_sem"], agg["bi_pass_at_k_sem"]]

    bars = ax.bar(conditions, vals, yerr=errs, capsize=5, color=colors)
    ax.set_ylabel(f"pass@{k}", fontsize=12)
    ax.set_title(
        f"HumanEval pass@{k} \u2014 {bits}-bit ({model_id})",
        fontsize=13,
    )
    y_max = max(vals) * 1.3 if max(vals) > 0 else 0.1
    ax.set_ylim(0, min(y_max, 1.05))
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.3f}",
            ha="center", fontsize=10,
        )

    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "humaneval_evaluation.png", dpi=150, bbox_inches="tight")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="HumanEval functional correctness evaluation for ArcMark"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="Generation model")
    parser.add_argument("--bits", type=int, default=8, help="Watermark bit size (3, 8, 16)")
    parser.add_argument("--num-tasks", type=int, default=164, help="Number of HumanEval tasks (max 164)")
    parser.add_argument("--samples-per-task", type=int, default=1,
                        help="Completions per task for pass@k")
    parser.add_argument("--k", type=int, default=1, help="k for pass@k metric")
    parser.add_argument("--generation-length", type=int, default=256,
                        help="Max new tokens per completion")
    parser.add_argument("--timeout", type=float, default=5.0,
                        help="Seconds per test execution")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--show-examples", type=int, default=0,
                        help="Print N example completions (watermarked vs unwatermarked)")
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: gpt2, 3-bit, 10 tasks, 128 tokens")
    args = parser.parse_args()

    if args.quick:
        args.model = "gpt2"
        args.bits = 3
        args.num_tasks = 10
        args.samples_per_task = 1
        args.generation_length = 128

    if args.bits not in BITS_CONFIGS:
        parser.error(f"Unsupported bit size {args.bits}. Choose from {list(BITS_CONFIGS)}")

    if args.k > args.samples_per_task:
        parser.error(f"k ({args.k}) must be <= samples-per-task ({args.samples_per_task})")

    bc = BITS_CONFIGS[args.bits]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / "results" / "humaneval_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    # ── Load model ────────────────────────────────────────────────────────
    print(f"Loading generation model: {args.model}")
    model, tokenizer = load_model_and_tokenizer(args.model)
    device = get_device()
    V = model.config.vocab_size
    print(f"Generation model on {device} (vocab={V})")

    # ── Load HumanEval tasks ─────────────────────────────────────────────
    print(f"Loading {args.num_tasks} HumanEval tasks...")
    tasks = load_humaneval_tasks(num_tasks=args.num_tasks)
    print(f"Loaded {len(tasks)} tasks")

    # ── Config ────────────────────────────────────────────────────────────
    config = ExperimentConfig(
        model_id=args.model,
        bits=args.bits,
        num_messages=bc["num_messages"],
        alphabet_size=bc["alphabet_size"],
        num_keys=bc["num_keys"],
        generation_length=args.generation_length,
        num_trials=len(tasks) * args.samples_per_task,
    )

    set_seed(config.watermark_seed)

    # ── Banner ────────────────────────────────────────────────────────────
    print("=" * 60)
    print("HumanEval Functional Correctness \u2014 ArcMark")
    print("=" * 60)
    print(f"Generation model: {args.model}")
    print(f"Bits:             {args.bits}")
    print(f"Tasks:            {len(tasks)}")
    print(f"Samples/task:     {args.samples_per_task}")
    print(f"k (pass@k):       {args.k}")
    print(f"Generation len:   {args.generation_length} tokens")
    print(f"Timeout:          {args.timeout}s")
    print("-" * 60)

    # ── Run trials ────────────────────────────────────────────────────────
    results = []
    for task_idx, task in enumerate(tqdm(tasks, desc="HumanEval tasks")):
        for sample_idx in range(args.samples_per_task):
            result = run_humaneval_sample(
                model, tokenizer, task, config,
                task_idx=task_idx,
                sample_idx=sample_idx,
                timeout=args.timeout,
            )
            results.append(result)

    # ── Show example completions ─────────────────────────────────────────
    if args.show_examples > 0:
        print(f"\n{'=' * 60}")
        print(f"Example Completions (first {args.show_examples} tasks)")
        print(f"{'=' * 60}")
        seen_tasks = set()
        shown = 0
        for r in results:
            if r.task_id in seen_tasks:
                continue
            seen_tasks.add(r.task_id)

            # Find the matching task for the prompt
            task_prompt = ""
            for t in tasks:
                if t.task_id == r.task_id:
                    task_prompt = t.prompt
                    break

            print(f"\n{'─' * 60}")
            print(f"Task: {r.task_id}")
            print(f"{'─' * 60}")
            print(f"PROMPT:")
            print(task_prompt.rstrip())
            print(f"\n>>> UNWATERMARKED ({'PASSED' if r.baseline_passed else 'FAILED'}):")
            print(r.baseline_truncated)
            print(f"\n>>> ARCMARK WATERMARKED ({'PASSED' if r.wm_passed else 'FAILED'}):")
            print(r.wm_truncated)
            print(f"\n>>> BIMARK WATERMARKED ({'PASSED' if r.bi_passed else 'FAILED'}):")
            print(r.bi_truncated)

            shown += 1
            if shown >= args.show_examples:
                break

    # ── Aggregate ─────────────────────────────────────────────────────────
    agg = aggregate_humaneval_results(results, k=args.k)

    # ── Summary table ─────────────────────────────────────────────────────
    k = args.k
    print(f"\n{'Condition':<25} {f'pass@{k}':>8} {f'p@{k} SEM':>8} {'Passed':>8} {'Total':>8}")
    print("-" * 60)
    print(f"{'Unwatermarked baseline':<25} {agg['baseline_pass_at_k']:>8.3f} "
          f"{agg['baseline_pass_at_k_sem']:>8.3f} "
          f"{agg['baseline_total_passed']:>8d} {agg['total_samples']:>8d}")
    print(f"{'ArcMark watermarked':<25} {agg['wm_pass_at_k']:>8.3f} "
          f"{agg['wm_pass_at_k_sem']:>8.3f} "
          f"{agg['wm_total_passed']:>8d} {agg['total_samples']:>8d}")
    print(f"{'BiMark watermarked':<25} {agg['bi_pass_at_k']:>8.3f} "
          f"{agg['bi_pass_at_k_sem']:>8.3f} "
          f"{agg['bi_total_passed']:>8d} {agg['total_samples']:>8d}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = output_dir / f"{model_short_name(args.model)}_humaneval_evaluation.csv"
    fieldnames = [
        "num_tasks", "k", "samples_per_task",
        "baseline_pass_at_k", "baseline_pass_at_k_sem",
        "wm_pass_at_k", "wm_pass_at_k_sem",
        "bi_pass_at_k", "bi_pass_at_k_sem",
        "baseline_total_passed", "wm_total_passed", "bi_total_passed", "total_samples",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({k_: agg[k_] for k_ in fieldnames})
    print(f"\nCSV saved: {csv_path}")

    # ── Save per-task details ─────────────────────────────────────────────
    details_path = output_dir / f"{model_short_name(args.model)}_humaneval_details.json"
    by_task: dict[str, list] = defaultdict(list)
    for r in results:
        by_task[r.task_id].append({
            "sample_idx": r.sample_idx,
            "baseline_passed": r.baseline_passed,
            "baseline_error": r.baseline_error,
            "baseline_truncated": r.baseline_truncated,
            "wm_passed": r.wm_passed,
            "wm_error": r.wm_error,
            "wm_truncated": r.wm_truncated,
            "bi_passed": r.bi_passed,
            "bi_error": r.bi_error,
            "bi_truncated": r.bi_truncated,
        })
    details = []
    for task in tasks:
        if task.task_id in by_task:
            details.append({
                "task_id": task.task_id,
                "entry_point": task.entry_point,
                "samples": by_task[task.task_id],
            })
    with open(details_path, "w") as f:
        json.dump(details, f, indent=2)
    print(f"Details saved: {details_path}")

    # ── Save metadata ─────────────────────────────────────────────────────
    metadata = {
        "experiment": "humaneval_functional_correctness",
        "generation_model": args.model,
        "dataset": "openai/openai_humaneval",
        "bits": args.bits,
        "generation_length": args.generation_length,
        "num_tasks": len(tasks),
        "samples_per_task": args.samples_per_task,
        "k": args.k,
        "timeout": args.timeout,
        "timestamp": datetime.now().isoformat(),
        "device": device,
        "watermark_seed": config.watermark_seed,
        "code_seed": config.code_seed,
    }
    with open(output_dir / "run_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # ── Plot (best-effort) ────────────────────────────────────────────────
    try:
        plot_humaneval_results(agg, output_dir, args.model, args.bits)
    except Exception as e:
        print(f"[WARN] plot_humaneval_results failed: {type(e).__name__}: {e}")

    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"\nTotal time: {h:02d}:{m:02d}:{s:02d}")


if __name__ == "__main__":
    main()
