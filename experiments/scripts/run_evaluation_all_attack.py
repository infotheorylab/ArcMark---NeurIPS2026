#!/usr/bin/env python3
"""Watermark evaluation for ArcMark and/or BiMark.

Evaluates message match rate, bit accuracy, and perplexity across token
checkpoints without applying any attacks.  A no-watermark baseline is
also supported for perplexity comparison.

Methods:
  none      — unwatermarked generation (perplexity baseline only)
  arcmark   — ArcMark watermarked generation (accuracy + perplexity)
  bimark    — BiMark watermarked generation (accuracy + perplexity)

Usage:
    python run_evaluation.py --quick
    python run_evaluation.py --model meta-llama/Llama-3.1-8B --bits 8 --num-trials 100
    python run_evaluation.py --methods none arcmark bimark --bits 8
    python run_evaluation.py --methods arcmark --side-info-mode normalized --num-keys 512
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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
sys.path.insert(0, str(_HERE.parent.parent / "src"))
sys.path.insert(0, str(_HERE))

# Configures matplotlib font fallback + provides safe_savefig.
# Importing this BEFORE any plotting sets rcParams that allow matplotlib
# to fall back when DejaVu Sans is unavailable on a cluster node.
from plot_safe import safe_savefig  # noqa: E402

from arcmark.coding import RandomLinearCode
from arcmark.config import ArcMarkConfig
from arcmark.message_decoder import score_all_messages
from arcmark.processor import ArcMarkLogitsProcessor
from arcmark.symbol_decoder import decode_symbol_angles
from arcmark.side_info import SideInfoMode
from arcmark.hash_column_code import HashColumnCode, HashColumnDecoder
from arcmark.hash_column_processor import HashColumnLogitsProcessor

from utils import (
    load_model_and_tokenizer,
    model_short_name,
    set_seed,
)

import hashlib
import random
import struct
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    LogitsProcessor,
)


# ═══════════════════════════════════════════════════════════════════════════
# Back-translation attack
# ═══════════════════════════════════════════════════════════════════════════

# Pivot language → (en→pivot model, pivot→en model, ISO code)
_BT_MODELS = {
    "french":  ("Helsinki-NLP/opus-mt-en-fr",  "Helsinki-NLP/opus-mt-fr-en",  "fr"),
    "german":  ("Helsinki-NLP/opus-mt-en-de",  "Helsinki-NLP/opus-mt-de-en",  "de"),
    "chinese": ("Helsinki-NLP/opus-mt-en-zh",  "Helsinki-NLP/opus-mt-zh-en",  "zh"),
}

# Cache loaded translation pipelines
_bt_pipeline_cache: dict[str, object] = {}

def _get_bt_pipelines(pivot_language: str, device):
    """Load (or return cached) forward/backward translation (tokenizer, model) pairs.

    transformers 5.0 removed the ``translation`` task from ``pipeline()``,
    so we use the seq2seq model directly.
    """
    if pivot_language not in _BT_MODELS:
        raise ValueError(
            f"Unknown pivot language '{pivot_language}'. "
            f"Choose from: {list(_BT_MODELS.keys())}"
        )
    if pivot_language not in _bt_pipeline_cache:
        fwd_name, bwd_name, _code = _BT_MODELS[pivot_language]
        target_device = (device if hasattr(device, "type")
                         else torch.device(str(device)))
        print(f"  Loading back-translation models for '{pivot_language}'...")
        fwd_tok = AutoTokenizer.from_pretrained(fwd_name)
        fwd_mdl = AutoModelForSeq2SeqLM.from_pretrained(fwd_name).to(target_device).eval()
        bwd_tok = AutoTokenizer.from_pretrained(bwd_name)
        bwd_mdl = AutoModelForSeq2SeqLM.from_pretrained(bwd_name).to(target_device).eval()
        _bt_pipeline_cache[pivot_language] = ((fwd_tok, fwd_mdl), (bwd_tok, bwd_mdl))
        print(f"  Back-translation models loaded.")
    return _bt_pipeline_cache[pivot_language]


def _translate_text(text: str, pipe, max_length: int = 512) -> str:
    """Translate text with a (tokenizer, model) pair. Returns original on failure.

    max_length is capped at 512 to fit the positional-embedding limit of the
    Helsinki-NLP/opus-mt-* models. Going past it triggers an async CUDA
    indexSelect assert that the try/except cannot catch.
    """
    if not text.strip():
        return text
    try:
        tok, mdl = pipe
        dev = next(mdl.parameters()).device
        inputs = tok(text, return_tensors="pt", truncation=True,
                     max_length=max_length).to(dev)
        with torch.no_grad():
            out = mdl.generate(**inputs, max_length=max_length,
                               num_beams=1, do_sample=False)
        return tok.decode(out[0], skip_special_tokens=True)
    except Exception:
        return text


def _translate_batch(sentences: list[str], pipe, max_length: int = 512) -> list[str]:
    """Batch-translate a list of sentences with a (tokenizer, model) pair.

    Returns a list of the same length. Empty/whitespace-only sentences pass
    through untranslated. On any error the original sentence is returned.
    """
    if not sentences:
        return []
    tok, mdl = pipe
    dev = next(mdl.parameters()).device
    nonempty_idx = [i for i, s in enumerate(sentences) if s and s.strip()]
    if not nonempty_idx:
        return list(sentences)
    nonempty = [sentences[i] for i in nonempty_idx]
    try:
        inputs = tok(nonempty, return_tensors="pt", padding=True,
                     truncation=True, max_length=max_length).to(dev)
        with torch.no_grad():
            out = mdl.generate(**inputs, max_length=max_length,
                               num_beams=1, do_sample=False)
        decoded = tok.batch_decode(out, skip_special_tokens=True)
    except Exception:
        return list(sentences)
    result = list(sentences)
    for i, idx in enumerate(nonempty_idx):
        result[idx] = decoded[i]
    return result


def back_translate_all_ratios(
    text: str,
    pivot_language: str,
    device,
    ratios: list[float],
    seed: int = 0,
) -> dict[float, str]:
    """Back-translate the full text once and return one mixed string per ratio.

    Translates every sentence ONCE per language (in batches of two generate
    calls: en→pivot, pivot→en), then for each ratio mixes translated vs.
    original sentences using a deterministic RNG. ~10× faster than calling
    ``back_translate`` per ratio because the heavy translation work is shared.
    """
    import re
    fwd_pipe, bwd_pipe = _get_bt_pipelines(pivot_language, device)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pivot_sents = _translate_batch(sentences, fwd_pipe)
    back_sents  = _translate_batch(pivot_sents, bwd_pipe)
    out: dict[float, str] = {}
    for ratio in ratios:
        rng = random.Random(seed)
        mixed = [b if rng.random() < ratio else s
                 for s, b in zip(sentences, back_sents)]
        out[ratio] = " ".join(mixed)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# BiMark components
# ═══════════════════════════════════════════════════════════════════════════

def _prf(context: tuple[int, ...], key: int) -> int:
    buf = struct.pack("<q", key)
    for tok in context:
        buf += struct.pack("<q", tok)
    return struct.unpack("<Q", hashlib.sha256(buf).digest()[:8])[0]

BIMARK_D_LAYERS      = 10
BIMARK_DELTA_TILDE   = 0.2
BIMARK_CONTEXT_WIDTH = 2
_partition_cache: dict[int, list[np.ndarray]] = {}

def get_partition_masks(vocab_size: int) -> list[np.ndarray]:
    if vocab_size not in _partition_cache:
        masks = []
        for seed in range(BIMARK_D_LAYERS):
            rng  = np.random.default_rng(seed)
            mask = np.zeros(vocab_size, dtype=bool)
            mask[rng.choice(vocab_size, vocab_size // 2, replace=False)] = True
            masks.append(mask)
        _partition_cache[vocab_size] = masks
    return _partition_cache[vocab_size]


class BiMarkLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size, bits, prompt_length, partition_masks,
                 secret_key, context_width=BIMARK_CONTEXT_WIDTH,
                 top_k=50, delta_tilde=BIMARK_DELTA_TILDE):
        self.vocab_size      = vocab_size
        self.bits            = bits
        self.k               = len(bits)
        self.prompt_length   = prompt_length
        self.partition_masks = partition_masks
        self.secret_key      = secret_key
        self.context_width   = context_width
        self.top_k           = top_k
        self.delta_tilde     = delta_tilde
        self._hist: set[tuple[int, ...]] = set()
        self._cnt: int = 0

    def _get_context(self, input_ids):
        return tuple(input_ids[0, -self.context_width:].tolist())

    @torch.no_grad()
    def __call__(self, input_ids, scores):
        if self._cnt < self.context_width:
            self._cnt += 1
            return scores
        self._cnt += 1
        ctx = self._get_context(input_ids)
        if ctx in self._hist:
            return scores
        self._hist.add(ctx)
        c_seed  = _prf(ctx, self.secret_key)
        bi_seed = _prf(ctx, self.secret_key + 1)
        rng_c   = np.random.default_rng(c_seed)
        c_list  = rng_c.integers(0, 2, size=BIMARK_D_LAYERS)
        rng_bi  = np.random.default_rng(bi_seed)
        bit_idx = int(rng_bi.integers(0, self.k))
        bit     = int(self.bits[bit_idx])
        top_vals, top_idx = torch.topk(scores[0], self.top_k)
        probs      = torch.softmax(top_vals, dim=-1).float().cpu().numpy()
        top_idx_np = top_idx.cpu().numpy()
        for layer in range(BIMARK_D_LAYERS):
            c      = int(c_list[layer])
            mask_l = self.partition_masks[layer][top_idx_np]
            p0 = float(probs[mask_l].sum())
            p1 = float(probs[~mask_l].sum())
            if p0 < 1e-30 or p1 < 1e-30:
                continue
            delta_val  = min(self.delta_tilde, (1.0 - p0) / p0)
            beta_val   = delta_val * p0 / p1
            boost_true = (c == 1 and bit == 0) or (c == 0 and bit == 1)
            if boost_true:
                probs[mask_l]  *= (1.0 + delta_val)
                probs[~mask_l] *= (1.0 - beta_val)
            else:
                probs[mask_l]  *= (1.0 - delta_val)
                probs[~mask_l] *= (1.0 + beta_val)
        probs = np.maximum(probs, 0.0)
        s     = probs.sum()
        probs = probs / s if s > 1e-30 else np.ones_like(probs) / len(probs)
        new_scores = torch.full((1, self.vocab_size), float("-inf"),
                                dtype=scores.dtype, device=scores.device)
        new_scores[0, top_idx] = torch.tensor(
            np.log(probs + 1e-40), dtype=scores.dtype, device=scores.device)
        return new_scores


def decode_bimark(tokens, n, k, vocab_size, partition_masks, secret_key):
    bit_counts = [[0, 0] for _ in range(k)]
    hist: set[tuple[int, ...]] = set()
    for t in range(BIMARK_CONTEXT_WIDTH, n):
        ctx = tuple(tokens[t - BIMARK_CONTEXT_WIDTH: t])
        if ctx in hist:
            continue
        hist.add(ctx)
        c_seed  = _prf(ctx, secret_key)
        bi_seed = _prf(ctx, secret_key + 1)
        rng_c   = np.random.default_rng(c_seed)
        c_list  = rng_c.integers(0, 2, size=BIMARK_D_LAYERS)
        rng_bi  = np.random.default_rng(bi_seed)
        bit_idx = int(rng_bi.integers(0, k))
        token_id = tokens[t]
        if token_id >= vocab_size:
            continue
        for layer in range(BIMARK_D_LAYERS):
            c       = int(c_list[layer])
            in_mask = bool(partition_masks[layer][token_id])
            if (c == 1 and in_mask) or (c == 0 and not in_mask):
                bit_counts[bit_idx][0] += 1
            else:
                bit_counts[bit_idx][1] += 1
    decoded = ""
    for counts in bit_counts:
        decoded += "0" if counts[0] >= counts[1] else "1"
    return decoded


# ═══════════════════════════════════════════════════════════════════════════
# Configs
# ═══════════════════════════════════════════════════════════════════════════

BITS_CONFIGS = {
    3:  {"num_messages": 8,     "alphabet_size": 8,   "num_keys": 32},
    4:  {"num_messages": 16,    "alphabet_size": 16,  "num_keys": 64},
    8:  {"num_messages": 256,   "alphabet_size": 256, "num_keys": 256},
    16: {"num_messages": 65536, "alphabet_size": 256, "num_keys": 256},  # d=2 with p=256
    24: {"num_messages": 2**24, "alphabet_size": 256, "num_keys": 256},  # d=3
    32: {"num_messages": 2**32, "alphabet_size": 256, "num_keys": 256},  # d=4
    36: {"num_messages": 2**36, "alphabet_size": 256, "num_keys": 256},  # d=5, H100
    40: {"num_messages": 2**40, "alphabet_size": 256, "num_keys": 256},  # d=5, H100
}

MAX_TOKENS        = 300
PROMPT_TOKENS     = 32
TOKEN_CHECKPOINTS = [50, 100, 150, 200, 250, 300]


# ═══════════════════════════════════════════════════════════════════════════
# Perplexity
# ═══════════════════════════════════════════════════════════════════════════

def compute_perplexity(model, full_ids: torch.Tensor, prompt_length: int) -> float:
    """Compute perplexity of the generated tokens under the model.

    Uses a single forward pass over prompt + generated tokens.
    Only the generated (non-prompt) tokens contribute to the loss.

    Args:
        model:         CausalLM.
        full_ids:      1-D LongTensor of (prompt + generated) token IDs.
        prompt_length: Number of prompt tokens to exclude from the loss.

    Returns:
        Perplexity as a Python float. Returns inf on failure.
    """
    try:
        device = next(model.parameters()).device
        ids    = full_ids.unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(ids).logits               # (1, seq_len, vocab)
        shift_logits = logits[0, :-1, :]             # (seq_len-1, vocab)
        shift_labels = ids[0, 1:]                    # (seq_len-1,)
        gen_start    = prompt_length - 1
        if gen_start >= shift_labels.shape[0]:
            return float("inf")
        log_probs  = F.log_softmax(shift_logits[gen_start:], dim=-1)
        token_nll  = -log_probs[
            torch.arange(log_probs.shape[0]),
            shift_labels[gen_start:]
        ]
        return float(torch.exp(token_nll.mean()).item())
    except Exception:
        return float("inf")


# ═══════════════════════════════════════════════════════════════════════════
# ArcMark decoder
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# ArcMark decoder — unified efficient decoder for all codebook types
# ═══════════════════════════════════════════════════════════════════════════

def decode_watermark(tokens, n, eff_code, config, vocab_size,
                     num_keys, secret_key,
                     side_info_mode=SideInfoMode.HASH_CONTEXT, tokenizer=None):
    """Efficient decoder for random_linear and gf codebooks.

    Args:
        eff_code: Pre-built EfficientRandomLinearCode instance.
    """
    toks   = torch.tensor(tokens[:n], dtype=torch.long)
    angles = decode_symbol_angles(
        toks, vocab_size=vocab_size, num_keys=num_keys,
        seed=secret_key, config=config,
        side_info_mode=side_info_mode, tokenizer=tokenizer,
    )
    message_idx = eff_code.decode(angles)
    return "".join(str(b) for b in eff_code.int_to_bits(message_idx).tolist())


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════

def get_c4_prompts(tokenizer, n_examples):
    ds = load_dataset("allenai/c4", "realnewslike", split="validation", streaming=True)
    prompts = []
    for item in ds:
        ids = tokenizer.encode(item["text"], add_special_tokens=False)
        if len(ids) < PROMPT_TOKENS + MAX_TOKENS:
            continue
        prompts.append(torch.tensor([ids[:PROMPT_TOKENS]], dtype=torch.long))
        if len(prompts) >= n_examples:
            break
    return prompts


# ═══════════════════════════════════════════════════════════════════════════
# Result container
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class EvalResult:
    example:      int
    method:       str
    n_tokens:     int
    match:        Optional[bool]  = None
    bit_acc:      Optional[float] = None
    ppl:          float           = float("inf")
    attack:       str             = "none"
    attack_ratio: float           = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Main evaluation loop
# ═══════════════════════════════════════════════════════════════════════════

def _get_vocab_size(model, tokenizer) -> int:
    """Get vocab size safely across different model architectures.

    Some models (e.g. Gemma3) store vocab_size in a nested config
    rather than directly on model.config.
    """
    # Try direct attribute first
    if hasattr(model.config, "vocab_size") and model.config.vocab_size:
        return model.config.vocab_size
    # Gemma3 stores it in text_config
    if hasattr(model.config, "text_config") and hasattr(
        model.config.text_config, "vocab_size"
    ):
        return model.config.text_config.vocab_size
    # Fallback: use tokenizer vocab size
    return len(tokenizer)


def run_evaluation(model, tokenizer, prompts, k_bits, methods,
                   context_width, hash_keys, num_keys_override,
                   bimark_delta_tilde, side_info_mode,
                   attacks: list[str] | None = None,
                   attack_ratios: list[float] | None = None,
                   codebook: str = "random_linear"):
    """Run evaluation with optional list of attacks and attack ratios."""
    if attacks is None or len(attacks) == 0:
        attacks = ["none"]
    if attack_ratios is None or len(attack_ratios) == 0:
        attack_ratios = [0.3]

    vocab_size    = _get_vocab_size(model, tokenizer)
    bc            = BITS_CONFIGS.get(k_bits, {
        "num_messages": 2 ** k_bits,
        "alphabet_size": 2 ** k_bits,
        "num_keys": 256,
    })
    alphabet_size = bc["alphabet_size"]
    num_keys      = num_keys_override if num_keys_override else bc["num_keys"]

    arcmark_config = ArcMarkConfig(top_k=50, context_width=context_width,
                                   hash_keys=hash_keys)
    need_code      = "arcmark" in methods or "bimark" in methods
    use_hash_col   = (codebook == "hash_column")

    if need_code:
        if use_hash_col:
            # hash_column always uses p=256 regardless of k so that
            # d = ceil(k/8) — using p=2^k gives d=1 which breaks the
            # nested decoder for k=16 (Gv would have only 1 row)
            alphabet_size = 256
            hc_p = 256
            d_hc = max(1, int(math.ceil(k_bits * math.log(2) / math.log(256))))
            print(f"HashColumnCode: k={k_bits}, p={hc_p}, d={d_hc}, "
                  f"context_width={context_width}, "
                  f"decoder=efficient-GPU")
            fixed_code = None
        else:
            # random_linear — use EfficientRandomLinearCode for all k
            # Never materializes the full codebook regardless of k size
            from arcmark.efficient_random_linear_code import EfficientRandomLinearCode
            fixed_code = EfficientRandomLinearCode.build(
                k_bits=k_bits,
                codeword_length=MAX_TOKENS,
                alphabet_size=alphabet_size,
                seed=42,
            )
            print(f"EfficientRandomLinearCode: k={k_bits}, p={alphabet_size}, "
                  f"d={fixed_code.dimension}, n={MAX_TOKENS}")
    else:
        fixed_code = None

    partition_masks = get_partition_masks(vocab_size) if "bimark" in methods else None
    input_device    = next(model.parameters()).device

    bt_languages = [a for a in attacks if a != "none"]
    for lang in bt_languages:
        _get_bt_pipelines(lang, input_device)

    results = []

    for ex_idx, prompt_ids in enumerate(tqdm(prompts, desc="Evaluating")):
        msg_rng      = np.random.default_rng(ex_idx)
        message_idx  = int(msg_rng.integers(0, 2 ** k_bits)) if need_code else 0
        ex_secret_key = int(np.random.default_rng(ex_idx + 99991).integers(0, 2**31))
        gen_seed      = ex_idx * 1000
        prompt_on_device = prompt_ids.to(input_device)
        prompt_len       = prompt_ids.shape[1]

        # Build efficient decoder once per example for random_linear / gf
        if not use_hash_col and need_code:
            from arcmark.efficient_random_linear_code import EfficientRandomLinearCode
            p = alphabet_size
            k = k_bits
            if isinstance(fixed_code, EfficientRandomLinearCode):
                # random_linear: already EfficientRandomLinearCode — use directly
                eff_code = fixed_code
            else:
                # GFCode: reconstruct G from codebook
                d_eff = max(1, int(math.ceil(k * math.log(2) / math.log(p))))
                cb    = fixed_code.codebook.numpy().astype(np.int32)
                G_np  = np.zeros((d_eff, MAX_TOKENS), dtype=np.int32)
                for j in range(d_eff):
                    basis_idx = p ** j
                    if basis_idx < cb.shape[0]:
                        G_np[j] = cb[basis_idx]
                eff_code = EfficientRandomLinearCode(G=G_np, p=p, k=k)
            message_bits = "".join(
                str(b) for b in fixed_code.int_to_bits(message_idx).tolist()
            )
            hc_code, hc_decoder = None, None
        elif use_hash_col and need_code:
            eff_code   = None
            hc_code    = HashColumnCode(k_bits, alphabet_size,
                                        ex_secret_key, context_width)
            hc_decoder = HashColumnDecoder(hc_code, vocab_size, num_keys)
            message_bits = "".join(
                str(b) for b in hc_code.int_to_bits(message_idx).tolist()
            )
        else:
            eff_code, hc_code, hc_decoder = None, None, None
            message_bits = ""

        # ── No-watermark baseline ─────────────────────────────────────────
        if "none" in methods:
            torch.manual_seed(gen_seed)
            with torch.no_grad():
                out_base = model.generate(
                    prompt_on_device, max_new_tokens=MAX_TOKENS,
                    min_new_tokens=MAX_TOKENS, do_sample=True,
                    temperature=1.0, top_k=50, top_p=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                )
            base_ids = out_base[0]
            for n in TOKEN_CHECKPOINTS:
                trunc_ids = torch.cat([
                    base_ids[:prompt_len],
                    base_ids[prompt_len: prompt_len + n]
                ])
                ppl = compute_perplexity(model, trunc_ids, prompt_len)
                results.append(EvalResult(ex_idx, "none", n, ppl=ppl))

        # ── ArcMark — generate once, decode for every attack ──────────────
        if "arcmark" in methods:
            if use_hash_col:
                processor = HashColumnLogitsProcessor(
                    vocab_size=vocab_size,
                    k_bits=k_bits,
                    p=alphabet_size,
                    num_keys=num_keys,
                    seed=ex_secret_key,
                    temperature=1.0,
                    config=arcmark_config,
                    side_info_mode=side_info_mode,
                    tokenizer=tokenizer,
                )
                processor.set_trial(
                    message_idx=message_idx,
                    prompt_length=prompt_len,
                )
            else:
                codeword  = fixed_code.encode(message_idx)
                processor = ArcMarkLogitsProcessor(
                    vocab_size=vocab_size, alphabet_size=alphabet_size,
                    num_keys=num_keys, seed=ex_secret_key, temperature=1.0,
                    config=arcmark_config, side_info_mode=side_info_mode,
                    tokenizer=tokenizer,
                )
                processor.set_trial(codeword=codeword, prompt_length=prompt_len)

            torch.manual_seed(gen_seed)
            with torch.no_grad():
                out = model.generate(
                    prompt_on_device, max_new_tokens=MAX_TOKENS,
                    min_new_tokens=MAX_TOKENS, do_sample=True,
                    temperature=1.0, top_k=0, top_p=1.0,
                    logits_processor=[processor],
                    pad_token_id=tokenizer.eos_token_id,
                )
            arc_ids         = out[0]
            arc_tokens_orig = arc_ids[prompt_len:].tolist()[:MAX_TOKENS]
            orig_text_arc   = tokenizer.decode(arc_tokens_orig,
                                               skip_special_tokens=True)

            bt_cache: dict[tuple[str, float], list[int]] = {}
            for lang in bt_languages:
                bt_by_ratio = back_translate_all_ratios(
                    orig_text_arc, lang, input_device,
                    ratios=attack_ratios,
                    seed=ex_idx * 100 + hash(lang) % 10000,
                )
                for ratio, bt_text in bt_by_ratio.items():
                    bt_cache[(lang, ratio)] = tokenizer.encode(
                        bt_text, add_special_tokens=False)[:MAX_TOKENS]

            for atk in attacks:
                ratio_list = [0.0] if atk == "none" else attack_ratios
                for ratio in ratio_list:
                    arc_tokens = (arc_tokens_orig if atk == "none"
                                  else bt_cache[(atk, ratio)])
                    for n in TOKEN_CHECKPOINTS:
                        if len(arc_tokens) < n:
                            continue
                        try:
                            if use_hash_col:
                                dec = hc_decoder.decode(
                                    arc_tokens, n, arcmark_config,
                                    ex_secret_key, side_info_mode, tokenizer,
                                )
                            else:
                                dec = decode_watermark(
                                    arc_tokens, n, eff_code, arcmark_config,
                                    vocab_size, num_keys,
                                    ex_secret_key, side_info_mode, tokenizer,
                                )
                            match   = dec == message_bits
                            bit_acc = sum(a == b for a, b in zip(dec, message_bits)) / k_bits
                        except Exception as e:
                            print(f"[DECODE ERROR] ex={ex_idx} n={n} atk={atk} r={ratio}: {e}")
                            match, bit_acc = False, 0.0
                        if atk == "none":
                            ppl_ids = torch.cat([
                                arc_ids[:prompt_len],
                                torch.tensor(arc_tokens[:n], dtype=torch.long,
                                             device=arc_ids.device)
                            ])
                            ppl = compute_perplexity(model, ppl_ids, prompt_len)
                        else:
                            ppl = float("nan")
                        results.append(EvalResult(ex_idx, "arcmark", n, match, bit_acc,
                                                  ppl, attack=atk, attack_ratio=ratio))

        # ── BiMark — unchanged ────────────────────────────────────────────
        if "bimark" in methods:
            bi_proc = BiMarkLogitsProcessor(
                vocab_size=vocab_size, bits=message_bits,
                prompt_length=prompt_len, partition_masks=partition_masks,
                secret_key=ex_secret_key, context_width=BIMARK_CONTEXT_WIDTH,
                top_k=50, delta_tilde=bimark_delta_tilde,
            )
            torch.manual_seed(gen_seed)
            with torch.no_grad():
                out_bi = model.generate(
                    prompt_on_device, max_new_tokens=MAX_TOKENS,
                    min_new_tokens=MAX_TOKENS, do_sample=True,
                    temperature=1.0, top_k=0, top_p=1.0,
                    logits_processor=[bi_proc],
                    pad_token_id=tokenizer.eos_token_id,
                )
            bi_ids         = out_bi[0]
            bi_tokens_orig = bi_ids[prompt_len:].tolist()[:MAX_TOKENS]
            orig_text_bi   = tokenizer.decode(bi_tokens_orig, skip_special_tokens=True)

            bt_cache_bi: dict[tuple[str, float], list[int]] = {}
            for lang in bt_languages:
                bt_by_ratio = back_translate_all_ratios(
                    orig_text_bi, lang, input_device,
                    ratios=attack_ratios,
                    seed=ex_idx * 100 + hash(lang) % 10000,
                )
                for ratio, bt_text in bt_by_ratio.items():
                    bt_cache_bi[(lang, ratio)] = tokenizer.encode(
                        bt_text, add_special_tokens=False)[:MAX_TOKENS]

            for atk in attacks:
                ratio_list = [0.0] if atk == "none" else attack_ratios
                for ratio in ratio_list:
                    bi_tokens = (bi_tokens_orig if atk == "none"
                                 else bt_cache_bi[(atk, ratio)])
                    for n in TOKEN_CHECKPOINTS:
                        if len(bi_tokens) < n:
                            continue
                        try:
                            dec     = decode_bimark(bi_tokens, n, k_bits, vocab_size,
                                                    partition_masks, ex_secret_key)
                            match   = dec == message_bits
                            bit_acc = sum(a == b for a, b in zip(dec, message_bits)
                                          if a != "x") / k_bits
                        except Exception:
                            match, bit_acc = False, 0.0
                        if atk == "none":
                            ppl_ids = torch.cat([
                                bi_ids[:prompt_len],
                                torch.tensor(bi_tokens[:n], dtype=torch.long,
                                             device=bi_ids.device)
                            ])
                            ppl = compute_perplexity(model, ppl_ids, prompt_len)
                        else:
                            ppl = float("nan")
                        results.append(EvalResult(ex_idx, "bimark", n, match, bit_acc,
                                                  ppl, attack=atk, attack_ratio=ratio))

    return results


# ═══════════════════════════════════════════════════════════════════════════
# Reporting
# ═══════════════════════════════════════════════════════════════════════════

def _sem(values):
    n = len(values)
    if n <= 1: return 0.0
    mean = sum(values) / n
    return (sum((x - mean)**2 for x in values) / (n - 1) / n) ** 0.5


def save_and_plot(results, output_dir, model_id, k_bits, methods,
                  attacks=None):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build a short suffix from the attack list, e.g. "_none_french_german"
    atk_list   = attacks if attacks else ["none"]
    atk_suffix = "_" + "_".join(atk_list)

    # ── CSV — one file for the whole run ──────────────────────────────────
    csv_path = output_dir / f"eval_results{atk_suffix}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "example", "method", "n_tokens", "match", "bit_acc", "ppl",
            "attack", "attack_ratio"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "example":  r.example, "method": r.method,
                "n_tokens": r.n_tokens, "match":  r.match,
                "bit_acc":  r.bit_acc,  "ppl":    r.ppl,
                "attack":       r.attack,
                "attack_ratio": r.attack_ratio,
            })
    print(f"CSV saved: {csv_path}")

    # ── Aggregate — keyed by (method, attack) ────────────────────────────
    agg: dict[tuple, dict] = {}
    for r in results:
        key = (r.method, r.attack, r.attack_ratio)
        if key not in agg:
            agg[key] = defaultdict(lambda: {"match": [], "bit_acc": [], "ppl": []})
        finite_ppl = r.ppl if np.isfinite(r.ppl) else None
        if finite_ppl is not None:
            agg[key][r.n_tokens]["ppl"].append(finite_ppl)
        if r.match is not None:
            agg[key][r.n_tokens]["match"].append(float(r.match))
            agg[key][r.n_tokens]["bit_acc"].append(r.bit_acc)

    COLORS  = {"none": "#7f7f7f", "arcmark": "#1f77b4", "bimark": "#ff7f0e"}
    MARKERS = {"none": "^",       "arcmark": "o",       "bimark": "s"}
    RATIO_STYLES = ["-", "--", "-.", ":", (0,(3,1,1,1))]

    all_attacks = ["none"] + [a for a in ["french", "german", "chinese"]
                               if any(k[1] == a for k in agg)]
    all_ratios  = sorted({k[2] for k in agg if k[1] != "none"})

    # ── Aggregated summary CSV (mean ± SEM for match / bit_acc / ppl) ─────
    summary_path = output_dir / f"eval_summary{atk_suffix}.csv"
    with open(summary_path, "w", newline="") as f:
        sw = csv.DictWriter(f, fieldnames=[
            "method", "attack", "attack_ratio", "n_tokens", "n_samples",
            "match_rate", "match_sem",
            "bit_acc", "bit_acc_sem",
            "ppl", "ppl_sem",
        ])
        sw.writeheader()
        for (method, atk, ratio), per_n in sorted(agg.items()):
            for n in sorted(per_n.keys()):
                d = per_n[n]
                matches = d["match"]
                bits    = d["bit_acc"]
                ppls    = d["ppl"]
                n_samples = max(len(matches), len(ppls))
                sw.writerow({
                    "method":       method,
                    "attack":       atk,
                    "attack_ratio": ratio,
                    "n_tokens":     n,
                    "n_samples":    n_samples,
                    "match_rate": (sum(matches)/len(matches)) if matches else "",
                    "match_sem":  _sem(matches) if matches else "",
                    "bit_acc":    (sum(bits)/len(bits))       if bits    else "",
                    "bit_acc_sem":_sem(bits)                  if bits    else "",
                    "ppl":        (sum(ppls)/len(ppls))       if ppls    else "",
                    "ppl_sem":    _sem(ppls)                  if ppls    else "",
                })
    print(f"Summary CSV saved: {summary_path}")

    # ── Print summary tables ──────────────────────────────────────────────
    for atk in all_attacks:
        ratio_list = [0.0] if atk == "none" else all_ratios
        for ratio in ratio_list:
            atk_label = ("" if atk == "none"
                         else f" [BT-{atk.upper()} r={ratio}]")
            for method in methods:
                key = (method, atk, ratio)
                if key not in agg:
                    continue
                ns = sorted(agg[key].keys())
                if method == "none":
                    print(f"\n[NO-WATERMARK{atk_label}] {'n_tokens':>10} {'PPL':>10} {'±SEM':>8}")
                    print("-" * 40)
                    for n in ns:
                        ppls = agg[key][n]["ppl"]
                        if ppls:
                            print(f"{n:>22} {sum(ppls)/len(ppls):>10.3f} {_sem(ppls):>8.3f}")
                else:
                    print(f"\n[{method.upper()}{atk_label}] {'n_tokens':>10} {'Match Rate':>12} "
                          f"{'±SEM':>8} {'Bit Acc':>10} {'±SEM':>8} {'PPL':>8} {'±SEM':>8}")
                    print("-" * 82)
                    for n in ns:
                        d    = agg[key][n]
                        mr   = sum(d["match"]) / len(d["match"]) if d["match"] else 0.0
                        ba   = sum(d["bit_acc"]) / len(d["bit_acc"]) if d["bit_acc"] else 0.0
                        ppls = d["ppl"]
                        ppl  = sum(ppls) / len(ppls) if ppls else float("inf")
                        print(f"{n:>18} {mr:>12.3f} {_sem(d['match']):>8.3f} "
                              f"{ba:>10.3f} {_sem(d['bit_acc']):>8.3f} "
                              f"{ppl:>8.3f} {_sem(ppls):>8.3f}")

    # ── Accuracy plot — one figure per attack language ────────────────────
    wm_methods = [m for m in methods if m != "none"]
    if wm_methods:
        for atk in all_attacks:
            ratio_list = [0.0] if atk == "none" else all_ratios
            label = f" (BT-{atk})" if atk != "none" else " (clean)"
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            any_plotted = False
            for method in wm_methods:
                c, mk = COLORS[method], MARKERS[method]
                for ri, ratio in enumerate(ratio_list):
                    key = (method, atk, ratio)
                    if key not in agg:
                        continue
                    any_plotted = True
                    ns     = sorted(agg[key].keys())
                    rates  = [sum(agg[key][n]["match"]) / max(1, len(agg[key][n]["match"])) for n in ns]
                    rate_e = [_sem(agg[key][n]["match"]) for n in ns]
                    accs   = [sum(agg[key][n]["bit_acc"]) / max(1, len(agg[key][n]["bit_acc"])) for n in ns]
                    acc_e  = [_sem(agg[key][n]["bit_acc"]) for n in ns]
                    ls  = RATIO_STYLES[ri % len(RATIO_STYLES)]
                    lbl = (f"{method.upper()}" if atk == "none"
                           else f"{method.upper()} r={ratio}")
                    for ax, vals, errs, ylabel in [
                        (axes[0], rates, rate_e, "Message match rate"),
                        (axes[1], accs,  acc_e,  "Bit accuracy"),
                    ]:
                        ax.plot(ns, vals, marker=mk, color=c, linewidth=2,
                                linestyle=ls, label=lbl)
                        ax.fill_between(ns, [v-e for v,e in zip(vals,errs)],
                                            [v+e for v,e in zip(vals,errs)],
                                            color=c, alpha=0.10)
            if not any_plotted:
                plt.close(fig)
                continue
            for ax, ylabel in [(axes[0], "Message match rate"), (axes[1], "Bit accuracy")]:
                ax.set_xlabel("Number of tokens", fontsize=12)
                ax.set_ylabel(ylabel, fontsize=12)
                ax.set_title(f"{ylabel}{label}\n(k={k_bits} bits, {model_id})", fontsize=11)
                ax.set_ylim(-0.05, 1.05)
                ax.legend(fontsize=9)
                ax.grid(True, alpha=0.3)
            try:
                fig.tight_layout()
            except Exception as e:
                print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
            safe_savefig(fig, output_dir / f"accuracy_{atk}.png", dpi=150)

    # ── Perplexity plot — one figure per attack language ──────────────────
    for atk in all_attacks:
        ratio_list = [0.0] if atk == "none" else all_ratios
        label = f" (BT-{atk})" if atk != "none" else " (clean)"
        fig, ax = plt.subplots(figsize=(8, 5))
        any_plotted = False
        for method in methods:
            c = COLORS.get(method, "gray")
            for ri, ratio in enumerate(ratio_list):
                key = (method, atk, ratio)
                if key not in agg:
                    continue
                any_plotted = True
                ns   = sorted(agg[key].keys())
                ppls = [sum(agg[key][n]["ppl"]) / max(1, len(agg[key][n]["ppl"])) for n in ns]
                errs = [_sem(agg[key][n]["ppl"]) for n in ns]
                ls   = RATIO_STYLES[ri % len(RATIO_STYLES)]
                lbl  = ("No watermark" if method == "none"
                        else (f"{method.upper()}" if atk == "none"
                              else f"{method.upper()} r={ratio}"))
                ax.errorbar(ns, ppls, yerr=errs, marker=MARKERS.get(method, "o"),
                            color=c, linewidth=2, capsize=3,
                            linestyle=ls, label=lbl)
        if not any_plotted:
            plt.close(fig)
            continue
        ax.set_xlabel("Number of tokens", fontsize=12)
        ax.set_ylabel("Perplexity", fontsize=12)
        ax.set_title(f"Perplexity{label} — {model_id}", fontsize=11)
        all_ns = sorted({n for k in agg if k[1]==atk for n in agg[k]})
        if all_ns:
            ax.set_xticks(all_ns)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        try:
            fig.tight_layout()
        except Exception as e:
            print(f"[WARN] tight_layout failed: {type(e).__name__}: {e}")
        safe_savefig(fig, output_dir / f"perplexity_{atk}.png", dpi=150)


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Watermark evaluation — accuracy + perplexity, no attacks"
    )
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--bits", type=int, default=8,
                        help="Number of watermark bits. Default: 8.")
    parser.add_argument("--num-trials", type=int, default=1000)
    parser.add_argument(
        "--methods", nargs="+", default=["arcmark", "bimark"],
        choices=["none", "arcmark", "bimark"],
        help="Methods to evaluate. 'none' = no-watermark baseline. Default: arcmark.",
    )
    parser.add_argument(
        "--side-info-mode", default="normalized",
        choices=["hash_context", "normalized", "char_ngram"],
        help="Side-information key generation strategy. Default: normalized.",
    )
    parser.add_argument(
        "--num-keys", type=int, default=256,
        help="Side-information cardinality r. Default: 256.",
    )
    parser.add_argument(
        "--context-width", type=int, default=3,
        help="Context width for hash-based key generation. Default: 3.",
    )
    parser.add_argument(
        "--no-hash-keys", action="store_true",
        help="Use fixed (positional) keys instead of hash-based keys.",
    )
    parser.add_argument(
        "--bimark-delta-tilde", type=float, default=1.0,
        help="BiMark delta_tilde parameter. Default: 1.0.",
    )
    parser.add_argument(
        "--checkpoints", type=str, default=None,
        help="Token checkpoints, dash-separated. E.g. 50-100-200.",
    )
    parser.add_argument(
        "--attacks", nargs="+", default=["none", "french", "german", "chinese"],
        choices=["none", "french", "german", "chinese"],
        help="List of attacks to evaluate. Default: none french german chinese.",
    )
    parser.add_argument(
        "--attack-ratios", nargs="+", type=float, default=[0.1, 0.2, 0.3],
        help="List of per-sentence BT probabilities to sweep. Default: 0.1 0.2 0.3.",
    )
    parser.add_argument(
        "--codebook", default="hash_column",
        choices=["random_linear", "hash_column"],
        help="Codebook type. Default: hash_column.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--quick", action="store_true",
        help="Smoke test: gpt2, 3 bits, 5 trials, arcmark + none.",
    )
    args = parser.parse_args()

    if args.quick:
        args.model      = "gpt2"
        args.bits       = 3
        args.num_trials = 5
        args.methods    = ["none", "arcmark"]

    if args.context_width == 0:
        args.no_hash_keys = True
    hash_keys = not args.no_hash_keys

    if hash_keys and args.context_width < 1:
        parser.error("--context-width must be >= 1 unless --no-hash-keys is set")

    output_dir = Path(args.output_dir) if args.output_dir else (
        _HERE.parent / "results" / "evaluation"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)

    global TOKEN_CHECKPOINTS, MAX_TOKENS
    if args.checkpoints:
        sep = "-" if "-" in args.checkpoints else ","
        TOKEN_CHECKPOINTS = sorted([int(c) for c in args.checkpoints.split(sep)])
        MAX_TOKENS = max(TOKEN_CHECKPOINTS) + 50

    print(f"Loading {args.model} ...")
    model, tokenizer = load_model_and_tokenizer(args.model)
    device = next(model.parameters()).device
    vocab_size = _get_vocab_size(model, tokenizer)
    print(f"Model on {device} (vocab={vocab_size})")

    print(f"Loading {args.num_trials} C4 prompts ...")
    prompts = get_c4_prompts(tokenizer, args.num_trials)
    print(f"Loaded {len(prompts)} prompts")

    bc       = BITS_CONFIGS.get(args.bits, {"num_keys": 256})
    num_keys = args.num_keys if args.num_keys else bc["num_keys"]

    print(f"\nModel:          {args.model}")
    print(f"Methods:        {args.methods}")
    print(f"Bits:           {args.bits}")
    print(f"Codebook:       {args.codebook}")
    print(f"Num trials:     {args.num_trials}")
    print(f"Num keys (r):   {num_keys}")
    print(f"Context width:  {args.context_width}")
    print(f"Hash keys:      {hash_keys}")
    print(f"Side info mode: {args.side_info_mode}")
    print(f"BiMark delta:   {args.bimark_delta_tilde}")
    print(f"Attacks:        {args.attacks}")
    print(f"Attack ratio:   {args.attack_ratios}")
    print(f"Checkpoints:    {TOKEN_CHECKPOINTS}")
    print(f"Output dir:     {output_dir}")
    print("=" * 60)

    side_info_mode = SideInfoMode(args.side_info_mode)

    results = run_evaluation(
        model=model, tokenizer=tokenizer, prompts=prompts,
        k_bits=args.bits, methods=args.methods,
        context_width=args.context_width, hash_keys=hash_keys,
        num_keys_override=args.num_keys,
        bimark_delta_tilde=args.bimark_delta_tilde,
        side_info_mode=side_info_mode,
        attacks=args.attacks,
        attack_ratios=args.attack_ratios,
        codebook=args.codebook,
    )

    save_and_plot(
        results=results, output_dir=output_dir,
        model_id=model_short_name(args.model),
        k_bits=args.bits, methods=args.methods,
        attacks=args.attacks,
    )


if __name__ == "__main__":
    main()