#!/usr/bin/env python3
"""Standalone MPAC evaluation matching run_evaluation_all_attack.py metrics.

Uses Yoo et al.'s "Multi-bit Position-Allocated Coding" (MPAC) watermark from
https://github.com/bangawayoo/mb-lm-watermarking. Same C4 prompts, same
compute_perplexity, same CSV / plot format as run_evaluation_all_attack.py
so results drop into the same comparison directly.

Defaults: gamma=0.25, delta=1.0, seeding_scheme="lefthash", base=2.
Override via CLI flags; --bits sets message_length (and code_length).

No attacks — clean watermarked text only.

Usage:
    python run_mpac_evaluation.py --model meta-llama/Llama-3.1-8B-Instruct \
        --bits 32 --num-trials 100
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

# ── path setup ────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
_REPO = _HERE.parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_HERE))

# Configures matplotlib font fallback + provides safe_savefig.
from plot_safe import safe_savefig  # noqa: E402

# Import our utils BEFORE adding MPAC's path (MPAC also has a `utils` package).
from utils import load_model_and_tokenizer, model_short_name, set_seed  # noqa: E402

# MPAC lives under external/mpac/watermark_reliability_release/.
_MPAC_DIR = _REPO / "external" / "mpac" / "watermark_reliability_release"
sys.path.insert(0, str(_MPAC_DIR))

from mb_watermark_processor import (  # noqa: E402
    WatermarkLogitsProcessor,
    WatermarkDetector,
)


# ═══════════════════════════════════════════════════════════════════════════
# Constants — match run_evaluation_all_attack.py
# ═══════════════════════════════════════════════════════════════════════════
MAX_TOKENS        = 300
PROMPT_TOKENS     = 32
TOKEN_CHECKPOINTS = [50, 100, 150, 200, 250, 300]


def _get_vocab_size(model, tokenizer) -> int:
    if hasattr(model.config, "vocab_size") and model.config.vocab_size:
        return model.config.vocab_size
    if hasattr(model.config, "text_config") and hasattr(
        model.config.text_config, "vocab_size"
    ):
        return model.config.text_config.vocab_size
    return len(tokenizer)


def compute_perplexity(model, full_ids: torch.Tensor, prompt_length: int) -> float:
    """Single forward pass over prompt+gen; only generated tokens count."""
    try:
        device = next(model.parameters()).device
        ids    = full_ids.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(ids).logits
        shift_logits = logits[0, :-1, :]
        shift_labels = ids[0, 1:]
        gen_start    = prompt_length - 1
        if gen_start >= shift_labels.shape[0]:
            return float("inf")
        log_probs = F.log_softmax(shift_logits[gen_start:], dim=-1)
        token_nll = -log_probs[
            torch.arange(log_probs.shape[0]),
            shift_labels[gen_start:]
        ]
        return float(torch.exp(token_nll.mean()).item())
    except Exception:
        return float("inf")


def get_c4_prompts(tokenizer, n_examples: int) -> list[torch.Tensor]:
    ds = load_dataset("allenai/c4", "realnewslike", split="validation",
                      streaming=True)
    prompts = []
    for item in ds:
        ids = tokenizer.encode(item["text"], add_special_tokens=False)
        if len(ids) < PROMPT_TOKENS + MAX_TOKENS:
            continue
        prompts.append(torch.tensor([ids[:PROMPT_TOKENS]], dtype=torch.long))
        if len(prompts) >= n_examples:
            break
    return prompts


def _sem(values):
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    return (sum((x - mean) ** 2 for x in values) / (n - 1) / n) ** 0.5


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation loop
# ═══════════════════════════════════════════════════════════════════════════
def run_evaluation(model, tokenizer, prompts, k_bits: int,
                   gamma: float, delta: float, seeding_scheme: str,
                   base: int):
    vocab_list = list(tokenizer.get_vocab().values())
    device     = next(model.parameters()).device

    detector = WatermarkDetector(
        vocab=vocab_list, gamma=gamma, delta=delta,
        seeding_scheme=seeding_scheme,
        message_length=k_bits, code_length=k_bits,
        base=base,
        use_position_prf=True, use_fixed_position=False,
        device=device, tokenizer=tokenizer,
        normalizers=[],
        ignore_repeated_ngrams=False,
    )

    results = []
    for ex_idx, prompt_ids in enumerate(tqdm(prompts, desc="Evaluating")):
        # Random k-bit binary message (string of '0'/'1', length == k_bits)
        msg_rng = random.Random(ex_idx + 1000)
        gold_msg = "".join(msg_rng.choice("01") for _ in range(k_bits))

        prompt_on_device = prompt_ids.to(device)
        prompt_len       = prompt_ids.shape[1]

        # Fresh processor per example (state accumulates across calls)
        processor = WatermarkLogitsProcessor(
            vocab=vocab_list, gamma=gamma, delta=delta,
            seeding_scheme=seeding_scheme,
            message_length=k_bits, code_length=k_bits,
            base=base,
            use_position_prf=True, use_fixed_position=False,
            device=device,
        )
        processor.set_message(gold_msg)

        gen_seed = ex_idx + 42
        torch.manual_seed(gen_seed)
        with torch.no_grad():
            out = model.generate(
                prompt_on_device,
                max_new_tokens=MAX_TOKENS, min_new_tokens=MAX_TOKENS,
                do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                logits_processor=[processor],
                pad_token_id=tokenizer.eos_token_id,
            )

        full_ids   = out[0]
        gen_tokens = full_ids[prompt_len:].tolist()[:MAX_TOKENS]
        # Gold positions assigned to each generated token at gen time
        gold_positions = list(processor.bit_position_list[:MAX_TOKENS])

        for n in TOKEN_CHECKPOINTS:
            if len(gen_tokens) < n:
                continue
            tokens_n    = torch.tensor(gen_tokens[:n], dtype=torch.long,
                                       device=device)
            positions_n = gold_positions[:n]
            try:
                score_dict = detector.detect(
                    tokenized_text=tokens_n,
                    return_prediction=False,
                    return_scores=True,
                    convert_to_float=True,
                    message=gold_msg,
                    position=positions_n,
                    col_name="w_wm_output",
                )
                pred_msg = score_dict.get("pred_message", "") or ""
                pred_msg = pred_msg[:k_bits].ljust(k_bits, "0")
                match    = (pred_msg == gold_msg)
                bit_acc  = (sum(p == g for p, g in zip(pred_msg, gold_msg))
                            / k_bits)
            except Exception as e:
                print(f"[DETECT ERR] ex={ex_idx} n={n}: {type(e).__name__}: {e}")
                pred_msg = ""
                match    = False
                bit_acc  = 0.0

            ppl_ids = torch.cat([
                full_ids[:prompt_len],
                torch.tensor(gen_tokens[:n], dtype=torch.long,
                             device=full_ids.device),
            ])
            ppl = compute_perplexity(model, ppl_ids, prompt_len)

            results.append({
                "example":      ex_idx,
                "method":       "mpac",
                "n_tokens":     n,
                "match":        match,
                "bit_acc":      bit_acc,
                "ppl":          ppl,
                "attack":       "none",
                "attack_ratio": 0.0,
            })

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Save + plot
# ═══════════════════════════════════════════════════════════════════════════
def save_and_plot(results, output_dir: Path, model_id: str, k_bits: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Per-trial CSV ─────────────────────────────────────────────────────
    csv_path = output_dir / "eval_results_none.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "example", "method", "n_tokens", "match", "bit_acc", "ppl",
            "attack", "attack_ratio",
        ])
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"CSV saved: {csv_path}")

    # ── Aggregate ─────────────────────────────────────────────────────────
    agg: dict[int, dict[str, list]] = defaultdict(
        lambda: {"match": [], "bit_acc": [], "ppl": []}
    )
    for r in results:
        agg[r["n_tokens"]]["match"].append(float(r["match"]))
        agg[r["n_tokens"]]["bit_acc"].append(r["bit_acc"])
        if math.isfinite(r["ppl"]):
            agg[r["n_tokens"]]["ppl"].append(r["ppl"])

    # ── Summary CSV (mean ± SEM) ──────────────────────────────────────────
    summary_path = output_dir / "eval_summary_none.csv"
    with open(summary_path, "w", newline="") as f:
        sw = csv.DictWriter(f, fieldnames=[
            "method", "attack", "attack_ratio", "n_tokens", "n_samples",
            "match_rate", "match_sem",
            "bit_acc",   "bit_acc_sem",
            "ppl",       "ppl_sem",
        ])
        sw.writeheader()
        for n in sorted(agg.keys()):
            d         = agg[n]
            n_samples = len(d["match"])
            sw.writerow({
                "method": "mpac", "attack": "none", "attack_ratio": 0.0,
                "n_tokens": n, "n_samples": n_samples,
                "match_rate":  (sum(d["match"]) / n_samples) if n_samples else "",
                "match_sem":   _sem(d["match"]),
                "bit_acc":     (sum(d["bit_acc"]) / n_samples) if n_samples else "",
                "bit_acc_sem": _sem(d["bit_acc"]),
                "ppl":         (sum(d["ppl"]) / len(d["ppl"])) if d["ppl"] else "",
                "ppl_sem":     _sem(d["ppl"]) if d["ppl"] else "",
            })
    print(f"Summary CSV saved: {summary_path}")

    # ── Print summary table ───────────────────────────────────────────────
    print(f"\n[MPAC] {'n_tokens':>10} {'Match':>8} {'±SEM':>8} "
          f"{'Bit Acc':>10} {'±SEM':>8} {'PPL':>8} {'±SEM':>8}")
    print("-" * 70)
    for n in sorted(agg.keys()):
        d  = agg[n]
        mr = sum(d["match"]) / len(d["match"]) if d["match"] else 0.0
        ba = sum(d["bit_acc"]) / len(d["bit_acc"]) if d["bit_acc"] else 0.0
        pp = sum(d["ppl"]) / len(d["ppl"]) if d["ppl"] else float("inf")
        print(f"{n:>18} {mr:>8.3f} {_sem(d['match']):>8.3f} "
              f"{ba:>10.3f} {_sem(d['bit_acc']):>8.3f} "
              f"{pp:>8.3f} {_sem(d['ppl']):>8.3f}")

    # ── Plots ─────────────────────────────────────────────────────────────
    title_suffix = f" — {model_id}, k={k_bits} (MPAC)"
    ns = sorted(agg.keys())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, field, ylabel in [
        (axes[0], "match",   "Message match rate"),
        (axes[1], "bit_acc", "Bit accuracy"),
    ]:
        ys   = [sum(agg[n][field]) / max(1, len(agg[n][field])) for n in ns]
        errs = [_sem(agg[n][field]) for n in ns]
        ax.plot(ns, ys, marker="D", color="#2ca02c", linewidth=2, label="MPAC")
        ax.fill_between(ns,
                        [y - e for y, e in zip(ys, errs)],
                        [y + e for y, e in zip(ys, errs)],
                        color="#2ca02c", alpha=0.15)
        ax.set_xlabel("Number of tokens", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel}{title_suffix}", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(ns)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "accuracy_none.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5))
    ys   = [sum(agg[n]["ppl"]) / max(1, len(agg[n]["ppl"])) for n in ns
            if agg[n]["ppl"]]
    errs = [_sem(agg[n]["ppl"]) for n in ns if agg[n]["ppl"]]
    xs   = [n for n in ns if agg[n]["ppl"]]
    if xs:
        ax.errorbar(xs, ys, yerr=errs, marker="D", color="#2ca02c",
                    linewidth=2, capsize=3, label="MPAC")
    ax.set_xlabel("Number of tokens", fontsize=12)
    ax.set_ylabel("Perplexity", fontsize=12)
    ax.set_title(f"Perplexity{title_suffix}", fontsize=11)
    ax.set_xticks(ns)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "perplexity_none.png", dpi=150)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--bits", type=int, default=32,
                        help="Message length in bits (also code_length).")
    parser.add_argument("--num-trials", type=int, default=1000)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--seeding-scheme", default="lefthash",
                        choices=["lefthash", "selfhash", "simple_1",
                                 "algorithm-3", "skipgram"])
    parser.add_argument("--base", type=int, default=2,
                        help="Radix for the message representation. "
                             "Must satisfy floor(1/gamma) >= base.")
    parser.add_argument("--checkpoints", default=None,
                        help="Dash- or comma-separated token checkpoints.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Smoke test: gpt2, 16 bits, 5 trials. "
                             "(k<16 hits an off-by-one in MPAC's "
                             "_predict_message; use k>=16.)")
    args = parser.parse_args()

    if args.quick:
        args.model      = "gpt2"
        args.bits       = 16
        args.num_trials = 5

    # Sanity: floor(1/gamma) >= base (asserted in MPAC's WatermarkBase)
    if math.floor(1 / args.gamma) < args.base:
        parser.error(f"floor(1/gamma) = {math.floor(1/args.gamma)} < base "
                     f"= {args.base}; pick a smaller base or larger gamma.")

    global TOKEN_CHECKPOINTS, MAX_TOKENS
    if args.checkpoints:
        sep = "-" if "-" in args.checkpoints else ","
        TOKEN_CHECKPOINTS = sorted(int(c) for c in args.checkpoints.split(sep))
        MAX_TOKENS        = max(TOKEN_CHECKPOINTS) + 50

    output_dir = (Path(args.output_dir) if args.output_dir
                  else _REPO / "experiments" / "results" / "mpac"
                       / f"{model_short_name(args.model)}_b{args.bits}")
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)

    print(f"Loading {args.model} ...")
    model, tokenizer = load_model_and_tokenizer(args.model)
    device     = next(model.parameters()).device
    vocab_size = _get_vocab_size(model, tokenizer)
    print(f"Model on {device} (vocab={vocab_size})")

    print(f"Loading {args.num_trials} C4 prompts ...")
    prompts = get_c4_prompts(tokenizer, args.num_trials)
    print(f"Loaded {len(prompts)} prompts")

    print(f"\nModel:           {args.model}")
    print(f"Bits:            {args.bits}")
    print(f"Trials:          {args.num_trials}")
    print(f"Gamma:           {args.gamma}")
    print(f"Delta:           {args.delta}")
    print(f"Seeding scheme:  {args.seeding_scheme}")
    print(f"Base (radix):    {args.base}")
    print(f"Checkpoints:     {TOKEN_CHECKPOINTS}")
    print(f"Output dir:      {output_dir}")
    print("=" * 60)

    results = run_evaluation(
        model=model, tokenizer=tokenizer, prompts=prompts,
        k_bits=args.bits,
        gamma=args.gamma, delta=args.delta,
        seeding_scheme=args.seeding_scheme,
        base=args.base,
    )

    try:
        save_and_plot(results, output_dir,
                      model_id=model_short_name(args.model),
                      k_bits=args.bits)
    except Exception as e:
        print(f"[WARN] save_and_plot partially failed: "
              f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
