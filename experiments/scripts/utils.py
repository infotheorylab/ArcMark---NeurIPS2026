"""Shared utilities for ArcMark experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ExperimentConfig:
    """Configuration for an experiment run.

    Seed Roles
    ----------
    code_seed : int (default=42)
        Seed for RandomLinearCode.build(). Both encoder and decoder must use
        the same code_seed to produce identical codebooks. This seed is
        FIXED across all trials in an experiment.

    watermark_seed : int (default=2026)
        Seed for ArcMarkLogitsProcessor and decode_with_code(). Controls:
        - Hash-based key generation (SHA-256 input includes this seed)
        - Fixed-mode key generation (torch.Generator seeded with this)
        - Message sampling RNG (trial_idx is added for per-trial variation)

        This seed is FIXED across all trials, but per-trial variation is
        achieved via: rng = random.Random(watermark_seed + trial_idx)

    Reproducibility
    ---------------
    Use set_seed(seed, deterministic=True) before running experiments.
    This sets Python random, NumPy, and PyTorch seeds, and enables
    PyTorch's deterministic CUDA algorithms for full reproducibility.
    """

    # Model
    model_id: str

    # Watermark parameters
    bits: int
    num_messages: int
    alphabet_size: int
    num_keys: int

    # Generation
    generation_length: int
    prompt_length: int = 100
    temperature: float = 1.0

    # OT solver
    top_k: int = 50
    sinkhorn_reg: float = 0.05
    max_iter: int = 1000
    stop_thr: float = 1e-6
    min_tokens: int = 2

    # Key generation
    hash_keys: bool = True
    context_width: int = 3

    # Scoring
    phi: float = 0.0
    scoring: str = "linear"

    # Seeds
    code_seed: int = 42
    watermark_seed: int = 2026

    # Trials
    num_trials: int = 100

    # Dataset
    dataset: str = "allenai/c4"
    dataset_subset: str = "realnewslike"

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> ExperimentConfig:
        """Load config from YAML file with optional overrides."""
        with open(path) as f:
            data = yaml.safe_load(f)

        # Handle base config inheritance
        if "base_config" in data:
            base_path = Path(path).parent / data["base_config"]
            with open(base_path) as f:
                base_data = yaml.safe_load(f)
            # Merge: base < file < overrides
            merged = {**base_data, **data, **overrides}
        else:
            merged = {**data, **overrides}

        # Extract only fields that ExperimentConfig accepts
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in merged.items() if k in valid_fields}

        return cls(**filtered)


def load_model_and_tokenizer(
    model_id: str,
    device: str | None = None,
    torch_dtype: torch.dtype | None = None,
) -> tuple:
    """Load model and tokenizer from HuggingFace.

    Args:
        model_id: HuggingFace model ID (e.g., "gpt2", "meta-llama/Llama-2-7b-chat-hf")
        device: Device to load model on. Auto-detected if None.
        torch_dtype: Data type for model weights. Auto-detected if None.

    Returns:
        Tuple of (model, tokenizer)
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    if torch_dtype is None:
        if device == "cuda":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=device if device != "cpu" else None,
    )
    if device == "cpu":
        model = model.to(device)

    model.eval()
    return model, tokenizer


def load_c4_prompts(
    num_prompts: int,
    prompt_length: int = 100,
    tokenizer=None,
    subset: str = "realnewslike",
    seed: int = 42,
) -> list[str]:
    """Load prompts from C4-RealNewsLike dataset.

    Args:
        num_prompts: Number of prompts to load
        prompt_length: Target length in tokens
        tokenizer: Tokenizer for length estimation
        subset: C4 subset ("realnewslike", "en", etc.)
        seed: Random seed for shuffling

    Returns:
        List of prompt strings
    """
    dataset = load_dataset("allenai/c4", subset, split="train", streaming=True)

    prompts = []
    rng = random.Random(seed)

    # Collect candidate texts
    candidates = []
    for i, example in enumerate(dataset):
        if i >= num_prompts * 10:  # Collect 10x candidates
            break
        text = example["text"]
        if len(text) > prompt_length * 4:  # Rough char-to-token estimate
            candidates.append(text)

    rng.shuffle(candidates)

    for text in candidates:
        if len(prompts) >= num_prompts:
            break

        if tokenizer is not None:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) >= prompt_length:
                # Truncate to prompt_length tokens
                truncated = tokenizer.decode(tokens[:prompt_length])
                prompts.append(truncated)
        else:
            # Rough truncation by characters
            prompts.append(text[: prompt_length * 4])

    return prompts


def iterate_prompts(
    tokenizer,
    prompt_length: int = 100,
    subset: str = "realnewslike",
    seed: int = 42,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Iterate over prompts from C4 dataset.

    Yields:
        Tuple of (prompt_text, input_ids tensor)
    """
    dataset = load_dataset("allenai/c4", subset, split="train", streaming=True)

    for example in dataset:
        text = example["text"]
        tokens = tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) >= prompt_length:
            truncated_tokens = tokens[:prompt_length]
            prompt_text = tokenizer.decode(truncated_tokens)
            input_ids = torch.tensor([truncated_tokens])
            yield prompt_text, input_ids


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds for reproducibility across all RNG sources.

    Sets seeds for: Python random, NumPy, PyTorch CPU/CUDA.
    Optionally enables PyTorch deterministic mode for full reproducibility.

    Args:
        seed: Random seed to use for all RNG sources.
        deterministic: If True, enable PyTorch deterministic algorithms.
            May have slight performance impact but ensures reproducibility.

    Note: This does NOT affect code_seed (RandomLinearCode) or
    watermark_seed (ArcMarkLogitsProcessor) which are passed explicitly.
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # PyTorch deterministic mode (for full reproducibility)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Note: torch.use_deterministic_algorithms(True) can cause errors
        # with some operations, so we use the cudnn settings instead


def get_device() -> str:
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_short_name(model_id: str) -> str:
    """Convert model ID to short name for filenames.

    Examples:
        "gpt2" -> "gpt2"
        "meta-llama/Llama-2-7b-chat-hf" -> "llama2"
        "meta-llama/Meta-Llama-3-8B-Instruct" -> "llama3"
    """
    model_id_lower = model_id.lower()

    if "llama-2" in model_id_lower or "llama2" in model_id_lower:
        return "llama2"
    elif "llama-3" in model_id_lower or "llama3" in model_id_lower:
        return "llama3"
    elif "qwen" in model_id_lower:
        return "qwen"
    elif "mistral" in model_id_lower:
        return "mistral"
    elif "gpt2" in model_id_lower:
        return "gpt2"
    else:
        # Return last part of model ID
        return model_id.split("/")[-1].lower().replace("-", "_")
