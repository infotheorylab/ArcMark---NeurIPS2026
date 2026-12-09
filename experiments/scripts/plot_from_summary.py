#!/usr/bin/env python3
"""Render accuracy + perplexity plots from an existing eval_summary_*.csv.

Lets you re-plot results on a login node without re-running the GPU job,
e.g. when the original run's plotting step crashed on a font/layout issue
after the CSV was already written.

Usage:
    python experiments/scripts/plot_from_summary.py <output_dir> [--title "<label>"]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from collections import defaultdict

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
from plot_safe import safe_savefig  # configures font fallback as a side effect

import matplotlib.pyplot as plt

COLORS  = {"arcmark": "#1f77b4", "bimark": "#ff7f0e", "none": "#7f7f7f"}
MARKERS = {"arcmark": "o",       "bimark": "s",       "none": "^"}


def load_summary(path: Path):
    """Return {(method, attack, ratio): {n_tokens: row}}."""
    by_key: dict[tuple, dict[int, dict]] = defaultdict(dict)
    with open(path) as f:
        for row in csv.DictReader(f):
            method = row["method"]
            attack = row["attack"]
            ratio  = float(row["attack_ratio"])
            n      = int(row["n_tokens"])
            by_key[(method, attack, ratio)][n] = row
    return by_key


# CSV column naming is inconsistent: match_rate/match_sem (drops "_rate"),
# bit_acc/bit_acc_sem, ppl/ppl_sem. Map value field → sem field explicitly.
_SEM_COLUMN = {
    "match_rate": "match_sem",
    "bit_acc":    "bit_acc_sem",
    "ppl":        "ppl_sem",
}


def _series(by_key, key, field):
    """Return (xs, ys, errs) for a given (method, attack, ratio) key + field."""
    if key not in by_key:
        return [], [], []
    rows = by_key[key]
    sem_col = _SEM_COLUMN[field]
    ns_out, ys, errs = [], [], []
    for n in sorted(rows.keys()):
        v_str = rows[n].get(field, "")
        e_str = rows[n].get(sem_col, "")
        if v_str == "" or e_str == "":
            continue
        ns_out.append(n)
        ys.append(float(v_str))
        errs.append(float(e_str))
    return ns_out, ys, errs


def plot_accuracy(by_key: dict, output_dir: Path, title_suffix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    methods_present = sorted({k[0] for k in by_key if k[1] == "none" and k[0] != "none"})
    for method in methods_present:
        key = (method, "none", 0.0)
        c, mk = COLORS.get(method, "gray"), MARKERS.get(method, "o")
        for ax, field, ylabel in [
            (axes[0], "match_rate", "Message match rate"),
            (axes[1], "bit_acc",    "Bit accuracy"),
        ]:
            ns, ys, errs = _series(by_key, key, field)
            if not ns:
                continue
            ax.plot(ns, ys, marker=mk, color=c, linewidth=2,
                    label=method.upper())
            lo = [y - e for y, e in zip(ys, errs)]
            hi = [y + e for y, e in zip(ys, errs)]
            ax.fill_between(ns, lo, hi, color=c, alpha=0.15)
    for ax, ylabel in [(axes[0], "Message match rate"),
                       (axes[1], "Bit accuracy")]:
        ax.set_xlabel("Number of tokens", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{ylabel}{title_suffix}", fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "accuracy_none.png", dpi=150)


def plot_perplexity(by_key: dict, output_dir: Path, title_suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    methods_present = sorted({k[0] for k in by_key if k[1] == "none"})
    for method in methods_present:
        key = (method, "none", 0.0)
        c, mk = COLORS.get(method, "gray"), MARKERS.get(method, "o")
        ns, ys, errs = _series(by_key, key, "ppl")
        if not ns:
            continue
        label = "No watermark" if method == "none" else method.upper()
        ax.errorbar(ns, ys, yerr=errs, marker=mk, color=c, linewidth=2,
                    capsize=3, label=label)
    ax.set_xlabel("Number of tokens", fontsize=12)
    ax.set_ylabel("Perplexity", fontsize=12)
    ax.set_title(f"Perplexity{title_suffix}", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    try:
        fig.tight_layout()
    except Exception as e:
        print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
    safe_savefig(fig, output_dir / "perplexity_none.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_dir", type=Path,
                        help="Directory containing eval_summary_*.csv")
    parser.add_argument("--title", default="",
                        help="Suffix to append to plot titles (e.g. ' — Llama 3.1-8B, k=32')")
    args = parser.parse_args()

    summaries = sorted(args.output_dir.glob("eval_summary_*.csv"))
    if not summaries:
        parser.error(f"No eval_summary_*.csv in {args.output_dir}")
    summary_path = summaries[0]
    print(f"Reading: {summary_path}")

    by_key = load_summary(summary_path)
    suffix = f" — {args.title}" if args.title else ""
    plot_accuracy(by_key, args.output_dir, suffix)
    plot_perplexity(by_key, args.output_dir, suffix)


if __name__ == "__main__":
    main()
