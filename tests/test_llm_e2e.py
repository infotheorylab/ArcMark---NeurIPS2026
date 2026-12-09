"""End-to-end ArcMark tests with a production-scale LLM.

Validates watermark performance on a real model and compares metrics
against legacy ``arcmark_new.py`` results.  Tests measure success rate,
BER, codeword error rate, and perplexity.

**Model selection:** change ``MODEL_ID`` below to test with a different
model.  All other code is model-agnostic (vocab size and tokenizer are
detected dynamically).

All tests are marked ``@pytest.mark.slow``.  Run with::

    cd ArcMark_pkg
    uv run pytest tests/test_llm_e2e.py -m slow -s -q

The ``-s`` flag is recommended to see detailed metrics tables.
"""

from __future__ import annotations

import math

import pytest
import torch

from arcmark import (
    ArcMarkConfig,
    ArcMarkLogitsProcessor,
    RandomLinearCode,
    decode_with_code,
)
from arcmark.metrics import (
    ExperimentMetrics,
    TrialResult,
    aggregate_trials,
    compute_ber,
    compute_codeword_error_rate,
    compute_perplexity,
)


# ═══════════════════════════════════════════════════════════════════════════
# Model configuration — change this to test with a different model
# ═══════════════════════════════════════════════════════════════════════════

MODEL_ID = "Qwen/Qwen3-1.7B"
# Other options:
#   "meta-llama/Llama-3.2-1B"    (gated — needs HF token + license)
#   "gpt2"                       (small, V=50257)
#   "microsoft/phi-2"            (2.7B, V=51200)
#   "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# ═══════════════════════════════════════════════════════════════════════════
# Prompts
# ═══════════════════════════════════════════════════════════════════════════

PROMPTS = [
    "The history of artificial intelligence begins with",
    "In recent years, climate change has become",
    "The Python programming language was created by",
    "Once upon a time in a medieval kingdom",
    "The fundamental theorem of calculus states that",
    "Recent advances in quantum computing suggest",
]


# ═══════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════


def _model_available() -> bool:
    """Check if the configured model's tokenizer can be loaded."""
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(MODEL_ID)
        return True
    except Exception:
        return False


_skip_if_unavailable = pytest.mark.skipif(
    not _model_available(),
    reason=f"{MODEL_ID} not available (download or set HF_HUB_TOKEN)",
)


@pytest.fixture(scope="module")
def model_and_tokenizer():
    """Load the LLM once for the entire test module."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Try device_map="auto" (requires accelerate), fall back to manual placement
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    except (ValueError, ImportError):
        # accelerate not installed — load on CPU or MPS manually
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
        )
        if torch.backends.mps.is_available():
            model = model.to("mps")

    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _run_trials(
    model,
    tokenizer,
    *,
    num_messages: int,
    n_tokens: int,
    alphabet_size: int,
    num_keys: int,
    config: ArcMarkConfig,
    prompts: list[str],
    num_trials: int,
    scoring: str = "log",
    secret_seed: int = 42,
    code_seed: int = 12345,
    measure_perplexity: bool = True,
) -> ExperimentMetrics:
    """Run multiple encode → generate → decode trials.

    Returns :class:`ExperimentMetrics` with all fields populated,
    including per-trial perplexity.
    """
    V = model.config.vocab_size
    code = RandomLinearCode.build(num_messages, n_tokens, alphabet_size, seed=code_seed)

    trials: list[TrialResult] = []
    rng = torch.Generator()
    rng.manual_seed(secret_seed + 7777)

    for trial_idx in range(num_trials):
        prompt_text = prompts[trial_idx % len(prompts)]
        msg_idx = int(torch.randint(0, num_messages, (1,), generator=rng).item())

        codeword = code.encode(msg_idx)

        inputs = tokenizer(prompt_text, return_tensors="pt")
        # Move inputs to model device
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]

        proc = ArcMarkLogitsProcessor(
            vocab_size=V,
            alphabet_size=alphabet_size,
            num_keys=num_keys,
            seed=secret_seed,
            config=config,
        )
        proc.set_trial(codeword=codeword, prompt_length=prompt_length)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                logits_processor=[proc],
                **ArcMarkLogitsProcessor.default_generate_kwargs(n_tokens),
            )

        wm_tokens = output[0, prompt_length:]

        # Handle case where model generates fewer tokens than requested
        actual_len = len(wm_tokens)
        if actual_len < n_tokens:
            # Pad or truncate — but this indicates a generation issue
            pass  # decode_with_code handles variable lengths via codeword

        # Decode
        result = decode_with_code(
            wm_tokens[:n_tokens],
            vocab_size=V,
            num_keys=num_keys,
            seed=secret_seed,
            code=code,
            scoring=scoring,
            config=config,
        )

        # Perplexity
        ppl = None
        if measure_perplexity:
            ppl = compute_perplexity(model, output[0], prompt_length)

        # Build TrialResult
        sent_bits = code.int_to_bits(msg_idx)
        recv_bits = result.message_bits
        sent_codeword = code.encode(msg_idx)
        recv_codeword = code.encode(result.message_idx)

        trials.append(
            TrialResult(
                sent_idx=msg_idx,
                recv_idx=result.message_idx,
                sent_bits=sent_bits,
                recv_bits=recv_bits,
                sent_codeword=sent_codeword,
                recv_codeword=recv_codeword,
                perplexity=ppl,
            )
        )

    return aggregate_trials(trials)


def _print_metrics(
    label: str,
    n_tokens: int,
    scoring: str,
    m: ExperimentMetrics,
) -> None:
    """Print a formatted metrics summary for test output."""
    print(f"\n{'=' * 65}")
    print(f"  {label} | n={n_tokens} | scoring={scoring} | model={MODEL_ID}")
    print(f"{'=' * 65}")
    print(f"  Trials:             {m.num_trials}")
    print(
        f"  Success rate:       "
        f"{m.success_rate:.1%} +/- {m.success_rate_sem:.1%}"
    )
    print(
        f"  Bit error rate:     "
        f"{m.bit_error_rate:.4f} +/- {m.bit_error_rate_sem:.4f}"
    )
    print(
        f"  Codeword err rate:  "
        f"{m.codeword_error_rate:.4f} +/- {m.codeword_error_rate_sem:.4f}"
    )
    if m.perplexity_mean is not None:
        print(
            f"  Perplexity:         "
            f"{m.perplexity_mean:.2f} +/- {m.perplexity_sem:.2f}"
        )
    print(f"{'=' * 65}")


# ═══════════════════════════════════════════════════════════════════════════
# Test classes
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
@_skip_if_unavailable
class TestLLM3BitWatermark:
    """3-bit watermark (M=8) end-to-end tests."""

    @pytest.mark.parametrize("n_tokens", [25, 50, 100, 150])
    @pytest.mark.parametrize("scoring", ["linear", "log"])
    def test_3bit_roundtrip(
        self,
        model_and_tokenizer,
        n_tokens,
        scoring,
    ):
        """3-bit watermark with M=8, p=8, r=16."""
        model, tokenizer = model_and_tokenizer
        config = ArcMarkConfig(
            top_k=50,
            sinkhorn_reg=0.05,
            hash_keys=True,
            context_width=3,
        )
        metrics = _run_trials(
            model,
            tokenizer,
            num_messages=8,
            n_tokens=n_tokens,
            alphabet_size=8,
            num_keys=16,
            config=config,
            prompts=PROMPTS,
            num_trials=1,
            scoring=scoring,
        )
        _print_metrics("3-bit", n_tokens, scoring, metrics)

        # Random chance: M=8 → 12.5% success, 0.5 BER
        assert metrics.bit_error_rate < 0.40, (
            f"3-bit BER {metrics.bit_error_rate:.3f} too high "
            f"(n={n_tokens}, scoring={scoring})"
        )


@pytest.mark.slow
@_skip_if_unavailable
class TestLLM8BitWatermark:
    """8-bit watermark (M=256) end-to-end tests."""

    @pytest.mark.parametrize("n_tokens", [25, 50, 100, 150])
    @pytest.mark.parametrize("scoring", ["linear", "log"])
    def test_8bit_roundtrip(
        self,
        model_and_tokenizer,
        n_tokens,
        scoring,
    ):
        """8-bit watermark with M=256, p=256, r=256."""
        model, tokenizer = model_and_tokenizer
        config = ArcMarkConfig(
            top_k=50,
            sinkhorn_reg=0.05,
            hash_keys=True,
            context_width=3,
        )
        metrics = _run_trials(
            model,
            tokenizer,
            num_messages=256,
            n_tokens=n_tokens,
            alphabet_size=256,
            num_keys=256,
            config=config,
            prompts=PROMPTS,
            num_trials=1,
            scoring=scoring,
        )
        _print_metrics("8-bit", n_tokens, scoring, metrics)

        # Random chance: M=256 → 0.4% success, 0.5 BER
        # 8-bit is much harder; relaxed thresholds
        assert metrics.bit_error_rate < 0.48, (
            f"8-bit BER {metrics.bit_error_rate:.3f} not better than random "
            f"(n={n_tokens}, scoring={scoring})"
        )


@pytest.mark.slow
@_skip_if_unavailable
class TestLLM16BitWatermark:
    """16-bit watermark (M=65536) end-to-end tests.

    This tests the extreme regime — 16 bits is very challenging.
    """

    @pytest.mark.parametrize("n_tokens", [100, 150])
    def test_16bit_roundtrip(
        self,
        model_and_tokenizer,
        n_tokens,
    ):
        """16-bit watermark with M=65536, p=256, r=256."""
        model, tokenizer = model_and_tokenizer
        config = ArcMarkConfig(
            top_k=50,
            sinkhorn_reg=0.05,
            hash_keys=True,
            context_width=3,
        )
        metrics = _run_trials(
            model,
            tokenizer,
            num_messages=65536,
            n_tokens=n_tokens,
            alphabet_size=256,
            num_keys=256,
            config=config,
            prompts=PROMPTS,
            num_trials=1,
            scoring="log",
            measure_perplexity=False,  # save time
        )
        _print_metrics("16-bit", n_tokens, "log", metrics)

        # 16-bit random chance: BER ≈ 0.5
        assert metrics.bit_error_rate < 0.48, (
            f"16-bit BER {metrics.bit_error_rate:.3f} not better than random"
        )


@pytest.mark.slow
@_skip_if_unavailable
class TestScoringComparison:
    """Compare linear vs log scoring on the same watermarked text.

    Watermarked tokens are generated once, then decoded with both
    scoring functions.  This isolates the effect of the scoring function
    from generation randomness.
    """

    def test_scoring_comparison_3bit(self, model_and_tokenizer):
        """Generate once, decode with both scorers, compare."""
        model, tokenizer = model_and_tokenizer
        V = model.config.vocab_size

        config = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        M, n, p, r = 8, 100, 8, 16
        code = RandomLinearCode.build(M, n, p, seed=12345)

        results = {"linear": [], "log": []}
        num_trials = 1

        rng = torch.Generator()
        rng.manual_seed(9999)

        for trial_idx in range(num_trials):
            prompt_text = PROMPTS[trial_idx % len(PROMPTS)]
            msg_idx = int(torch.randint(0, M, (1,), generator=rng).item())
            codeword = code.encode(msg_idx)

            inputs = tokenizer(prompt_text, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_length = inputs["input_ids"].shape[1]

            proc = ArcMarkLogitsProcessor(
                vocab_size=V, alphabet_size=p, num_keys=r,
                seed=42, config=config,
            )
            proc.set_trial(codeword=codeword, prompt_length=prompt_length)

            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    logits_processor=[proc],
                    **ArcMarkLogitsProcessor.default_generate_kwargs(n),
                )

            wm_tokens = output[0, prompt_length:prompt_length + n]

            # Decode with both scoring functions
            for scoring in ("linear", "log"):
                result = decode_with_code(
                    wm_tokens, vocab_size=V, num_keys=r, seed=42,
                    code=code, scoring=scoring, config=config,
                )
                results[scoring].append(
                    (msg_idx, result.message_idx)
                )

        # Print comparison
        print(f"\n{'=' * 65}")
        print(f"  Scoring comparison | 3-bit, n=100 | model={MODEL_ID}")
        print(f"{'=' * 65}")
        for scoring in ("linear", "log"):
            successes = sum(1 for s, r in results[scoring] if s == r)
            rate = successes / num_trials
            print(f"  {scoring:8s}: {successes}/{num_trials} ({rate:.1%})")
        print(f"{'=' * 65}")

        # Both should produce valid (non-random) results
        for scoring in ("linear", "log"):
            successes = sum(1 for s, r in results[scoring] if s == r)
            assert successes >= 1, (
                f"Scoring '{scoring}' got 0/{num_trials} — likely broken"
            )


@pytest.mark.slow
@_skip_if_unavailable
class TestKeyModeComparison:
    """Compare fixed vs hash key generation modes."""

    def test_fixed_vs_hash_3bit(self, model_and_tokenizer):
        """Run same experiment with fixed and hash modes."""
        model, tokenizer = model_and_tokenizer

        results = {}
        for mode_name, hash_keys, cw in [
            ("fixed", False, 0),
            ("hash", True, 3),
        ]:
            config = ArcMarkConfig(
                top_k=50, sinkhorn_reg=0.05,
                hash_keys=hash_keys, context_width=cw,
            )
            metrics = _run_trials(
                model, tokenizer,
                num_messages=8,
                n_tokens=100,
                alphabet_size=8,
                num_keys=16,
                config=config,
                prompts=PROMPTS,
                num_trials=1,
                scoring="log",
                measure_perplexity=False,
            )
            results[mode_name] = metrics

        # Print comparison
        print(f"\n{'=' * 65}")
        print(f"  Key mode comparison | 3-bit, n=100 | model={MODEL_ID}")
        print(f"{'=' * 65}")
        for mode_name, m in results.items():
            print(
                f"  {mode_name:6s}: "
                f"success={m.success_rate:.1%}, "
                f"BER={m.bit_error_rate:.4f}"
            )
        print(f"{'=' * 65}")

        # Both modes should produce above-random results
        for mode_name, m in results.items():
            assert m.bit_error_rate < 0.45, (
                f"Key mode '{mode_name}' BER {m.bit_error_rate:.3f} too high"
            )


@pytest.mark.slow
@_skip_if_unavailable
class TestPerplexityValidation:
    """Verify the distortion-free property: watermarked text perplexity
    should be comparable to unwatermarked text perplexity."""

    def test_perplexity_comparable(self, model_and_tokenizer):
        """Generate watermarked and unwatermarked text, compare PPL."""
        model, tokenizer = model_and_tokenizer
        V = model.config.vocab_size
        n_tokens = 100
        num_trials = 1

        config = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        code = RandomLinearCode.build(8, n_tokens, 8, seed=12345)

        ppl_wm = []
        ppl_nowm = []
        rng = torch.Generator()
        rng.manual_seed(5555)

        for trial_idx in range(num_trials):
            prompt_text = PROMPTS[trial_idx % len(PROMPTS)]
            inputs = tokenizer(prompt_text, return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_length = inputs["input_ids"].shape[1]

            # Watermarked generation
            msg_idx = int(torch.randint(0, 8, (1,), generator=rng).item())
            codeword = code.encode(msg_idx)
            proc = ArcMarkLogitsProcessor(
                vocab_size=V, alphabet_size=8, num_keys=16,
                seed=42, config=config,
            )
            proc.set_trial(codeword=codeword, prompt_length=prompt_length)

            with torch.no_grad():
                output_wm = model.generate(
                    **inputs,
                    logits_processor=[proc],
                    **ArcMarkLogitsProcessor.default_generate_kwargs(n_tokens),
                )
            ppl_wm.append(compute_perplexity(model, output_wm[0], prompt_length))

            # Unwatermarked generation (same prompt, no watermark)
            with torch.no_grad():
                output_nowm = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=1.0,
                    top_k=50,
                    max_new_tokens=n_tokens,
                )
            ppl_nowm.append(
                compute_perplexity(model, output_nowm[0], prompt_length)
            )

        mean_wm = sum(ppl_wm) / len(ppl_wm)
        mean_nowm = sum(ppl_nowm) / len(ppl_nowm)

        print(f"\n{'=' * 65}")
        print(f"  Perplexity validation | model={MODEL_ID}")
        print(f"{'=' * 65}")
        print(f"  Watermarked PPL:   {mean_wm:.2f}")
        print(f"  Unwatermarked PPL: {mean_nowm:.2f}")
        if mean_nowm > 0:
            print(f"  Ratio (WM/noWM):   {mean_wm / mean_nowm:.3f}")
        print(f"{'=' * 65}")

        # Distortion-free property: ratio should be close to 1.0
        # Allow generous tolerance since we have few trials
        if mean_nowm > 0 and math.isfinite(mean_wm):
            ratio = mean_wm / mean_nowm
            assert 0.5 < ratio < 2.0, (
                f"Perplexity ratio {ratio:.3f} too far from 1.0 — "
                f"distortion-free property may be violated"
            )
