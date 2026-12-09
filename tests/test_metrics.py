"""Tests for arcmark.metrics — experimental metric computation.

Run fast tests only::

    pytest tests/test_metrics.py -m "not slow" -q

Run all tests including GPT-2 perplexity::

    pytest tests/test_metrics.py -q -m slow
"""

from __future__ import annotations

import math

import pytest
import torch

from arcmark.coding import RandomLinearCode
from arcmark.metrics import (
    ExperimentMetrics,
    TrialResult,
    aggregate_trials,
    compute_ber,
    compute_ber_xor,
    compute_codeword_error_rate,
    compute_perplexity,
    compute_sem,
    compute_success_rate,
)


# ═══════════════════════════════════════════════════════════════════════════
# TestComputeSem
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSem:
    """Tests for compute_sem."""

    def test_known_value(self):
        """SEM of [2, 4, 4, 4, 5, 5, 7, 9] is known."""
        values = [2, 4, 4, 4, 5, 5, 7, 9]
        sem = compute_sem(values)
        # std(ddof=1) = 2.138..., n=8, sem = 2.138/sqrt(8) = 0.7559...
        assert abs(sem - 0.7559) < 0.001

    def test_single_element(self):
        """Single element returns 0.0."""
        assert compute_sem([42.0]) == 0.0

    def test_empty(self):
        """Empty list returns 0.0."""
        assert compute_sem([]) == 0.0

    def test_identical_values(self):
        """All identical values return 0.0."""
        assert compute_sem([3.0, 3.0, 3.0, 3.0]) == 0.0


# ═══════════════════════════════════════════════════════════════════════════
# TestComputeSuccessRate
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeSuccessRate:
    """Tests for compute_success_rate."""

    def test_all_correct(self):
        """All messages recovered correctly."""
        rate, sem = compute_success_rate([0, 1, 2, 3], [0, 1, 2, 3])
        assert rate == 1.0
        assert sem == 0.0

    def test_all_wrong(self):
        """No messages recovered correctly."""
        rate, sem = compute_success_rate([0, 1, 2, 3], [3, 2, 1, 0])
        assert rate == 0.0
        assert sem == 0.0

    def test_mixed(self):
        """Some correct, some wrong."""
        rate, sem = compute_success_rate([0, 1, 2, 3], [0, 1, 9, 9])
        assert rate == 0.5
        assert sem > 0

    def test_length_mismatch(self):
        """Different lengths raise ValueError."""
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_success_rate([0, 1], [0])

    def test_empty(self):
        """Empty sequences raise ValueError."""
        with pytest.raises(ValueError, match="Empty"):
            compute_success_rate([], [])


# ═══════════════════════════════════════════════════════════════════════════
# TestComputeBer
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeBer:
    """Tests for compute_ber (element-wise comparison)."""

    def test_zero_ber(self):
        """Identical bits give 0.0 BER."""
        bits = torch.tensor([1, 0, 1, 1], dtype=torch.uint8)
        assert compute_ber(bits, bits.clone()) == 0.0

    def test_full_ber(self):
        """All bits flipped give 1.0 BER."""
        sent = torch.tensor([1, 1, 1, 1], dtype=torch.uint8)
        recv = torch.tensor([0, 0, 0, 0], dtype=torch.uint8)
        assert compute_ber(sent, recv) == 1.0

    def test_partial_ber(self):
        """Some bits flipped give fractional BER."""
        sent = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
        recv = torch.tensor([1, 0, 0, 1], dtype=torch.uint8)
        assert compute_ber(sent, recv) == 0.5

    def test_shape_mismatch(self):
        """Different shapes raise ValueError."""
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_ber(torch.zeros(3), torch.zeros(4))

    def test_empty(self):
        """Empty tensors raise ValueError."""
        with pytest.raises(ValueError, match="Empty"):
            compute_ber(torch.zeros(0), torch.zeros(0))


# ═══════════════════════════════════════════════════════════════════════════
# TestComputeBerXor
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeBerXor:
    """Tests for compute_ber_xor (XOR-based, legacy method)."""

    def test_zero_ber(self):
        """Same index gives 0.0 BER."""
        assert compute_ber_xor(5, 5, 8) == 0.0

    def test_full_ber(self):
        """All bits differ for complementary indices."""
        # For k_bits=3: 0b000 vs 0b111 = 7 → 3 bits differ
        assert compute_ber_xor(0, 7, 3) == 1.0

    def test_partial_ber(self):
        """Some bits differ."""
        # 5 = 101, 3 = 011 → XOR = 110 → 2 bits differ out of 3
        assert abs(compute_ber_xor(5, 3, 3) - 2.0 / 3) < 1e-10

    def test_invalid_k_bits(self):
        """k_bits < 1 raises ValueError."""
        with pytest.raises(ValueError, match="k_bits"):
            compute_ber_xor(0, 0, 0)


# ═══════════════════════════════════════════════════════════════════════════
# TestBerEquivalence
# ═══════════════════════════════════════════════════════════════════════════


class TestBerEquivalence:
    """Verify that compute_ber and compute_ber_xor agree."""

    def test_equivalence_for_all_messages(self):
        """Both BER methods agree for every message pair in a code."""
        M, n, p = 16, 10, 4
        code = RandomLinearCode.build(M, n, p, seed=42)
        k_bits = code.k_bits

        for sent_idx in range(M):
            for recv_idx in range(M):
                sent_bits = code.int_to_bits(sent_idx)
                recv_bits = code.int_to_bits(recv_idx)
                ber_elem = compute_ber(sent_bits, recv_bits)
                ber_xor = compute_ber_xor(sent_idx, recv_idx, k_bits)
                assert abs(ber_elem - ber_xor) < 1e-12, (
                    f"Mismatch at ({sent_idx}, {recv_idx}): "
                    f"elem={ber_elem}, xor={ber_xor}"
                )

    def test_equivalence_large_code(self):
        """Both BER methods agree for a larger code (M=256, 8-bit)."""
        M, n, p = 256, 20, 256
        code = RandomLinearCode.build(M, n, p, seed=99)
        k_bits = code.k_bits

        # Test a sample of pairs (not all 256^2 = 65536)
        rng = torch.Generator()
        rng.manual_seed(12345)
        for _ in range(200):
            sent_idx = torch.randint(0, M, (1,), generator=rng).item()
            recv_idx = torch.randint(0, M, (1,), generator=rng).item()
            sent_bits = code.int_to_bits(sent_idx)
            recv_bits = code.int_to_bits(recv_idx)
            ber_elem = compute_ber(sent_bits, recv_bits)
            ber_xor = compute_ber_xor(sent_idx, recv_idx, k_bits)
            assert abs(ber_elem - ber_xor) < 1e-12


# ═══════════════════════════════════════════════════════════════════════════
# TestComputeCodewordErrorRate
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeCodewordErrorRate:
    """Tests for compute_codeword_error_rate."""

    def test_zero_error(self):
        """Identical codewords give 0.0."""
        cw = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        assert compute_codeword_error_rate(cw, cw.clone()) == 0.0

    def test_full_error(self):
        """All positions differ gives 1.0."""
        sent = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        recv = torch.tensor([3, 2, 1, 0], dtype=torch.long)
        assert compute_codeword_error_rate(sent, recv) == 1.0

    def test_partial_error(self):
        """Some positions differ gives fractional rate."""
        sent = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        recv = torch.tensor([0, 1, 9, 9], dtype=torch.long)
        assert compute_codeword_error_rate(sent, recv) == 0.5

    def test_shape_mismatch(self):
        """Different shapes raise ValueError."""
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_codeword_error_rate(torch.zeros(3), torch.zeros(4))

    def test_empty(self):
        """Empty tensors raise ValueError."""
        with pytest.raises(ValueError, match="Empty"):
            compute_codeword_error_rate(
                torch.zeros(0, dtype=torch.long),
                torch.zeros(0, dtype=torch.long),
            )


# ═══════════════════════════════════════════════════════════════════════════
# TestTrialResult
# ═══════════════════════════════════════════════════════════════════════════


class TestTrialResult:
    """Tests for the TrialResult dataclass."""

    def test_construction(self):
        """Can construct a TrialResult and access fields."""
        tr = TrialResult(
            sent_idx=3,
            recv_idx=5,
            sent_bits=torch.tensor([0, 1, 1], dtype=torch.uint8),
            recv_bits=torch.tensor([1, 0, 1], dtype=torch.uint8),
            sent_codeword=torch.tensor([0, 1, 2]),
            recv_codeword=torch.tensor([0, 3, 2]),
            perplexity=12.5,
        )
        assert tr.sent_idx == 3
        assert tr.recv_idx == 5
        assert tr.perplexity == 12.5

    def test_perplexity_optional(self):
        """Perplexity defaults to None."""
        tr = TrialResult(
            sent_idx=0,
            recv_idx=0,
            sent_bits=torch.zeros(3, dtype=torch.uint8),
            recv_bits=torch.zeros(3, dtype=torch.uint8),
            sent_codeword=torch.zeros(5),
            recv_codeword=torch.zeros(5),
        )
        assert tr.perplexity is None


# ═══════════════════════════════════════════════════════════════════════════
# TestAggregateTrials
# ═══════════════════════════════════════════════════════════════════════════


class TestAggregateTrials:
    """Tests for aggregate_trials."""

    def _make_trial(self, sent, recv, k_bits=3, n=5, perplexity=None):
        """Helper: create a TrialResult from message indices."""
        code = RandomLinearCode.build(2**k_bits, n, 2**k_bits, seed=42)
        return TrialResult(
            sent_idx=sent,
            recv_idx=recv,
            sent_bits=code.int_to_bits(sent),
            recv_bits=code.int_to_bits(recv),
            sent_codeword=code.encode(sent),
            recv_codeword=code.encode(recv),
            perplexity=perplexity,
        )

    def test_all_success(self):
        """All trials succeed."""
        trials = [self._make_trial(i, i) for i in range(4)]
        m = aggregate_trials(trials)
        assert m.num_trials == 4
        assert m.success_rate == 1.0
        assert m.bit_error_rate == 0.0
        assert m.codeword_error_rate == 0.0

    def test_all_fail(self):
        """All trials fail (different messages)."""
        trials = [self._make_trial(0, 1), self._make_trial(1, 0)]
        m = aggregate_trials(trials)
        assert m.success_rate == 0.0
        assert m.bit_error_rate > 0.0

    def test_with_perplexity(self):
        """Perplexity is aggregated when present."""
        trials = [
            self._make_trial(0, 0, perplexity=10.0),
            self._make_trial(1, 1, perplexity=20.0),
        ]
        m = aggregate_trials(trials)
        assert m.perplexity_mean == 15.0
        assert m.perplexity_sem is not None

    def test_without_perplexity(self):
        """Perplexity is None when not computed."""
        trials = [self._make_trial(0, 0)]
        m = aggregate_trials(trials)
        assert m.perplexity_mean is None
        assert m.perplexity_sem is None

    def test_empty_raises(self):
        """Empty trials list raises ValueError."""
        with pytest.raises(ValueError, match="No trials"):
            aggregate_trials([])

    def test_per_trial_stored(self):
        """per_trial field contains the original TrialResult objects."""
        trials = [self._make_trial(0, 0), self._make_trial(1, 1)]
        m = aggregate_trials(trials)
        assert len(m.per_trial) == 2
        assert m.per_trial[0].sent_idx == 0


# ═══════════════════════════════════════════════════════════════════════════
# TestComputePerplexity (slow — requires GPT-2)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
class TestComputePerplexity:
    """Tests for compute_perplexity with GPT-2."""

    @pytest.fixture(scope="class")
    def gpt2_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        model.eval()
        return model, tokenizer

    def test_reasonable_range(self, gpt2_model):
        """Perplexity of GPT-2 on coherent text is in a reasonable range."""
        model, tokenizer = gpt2_model
        text = "The quick brown fox jumps over the lazy dog and runs through the forest."
        inputs = tokenizer(text, return_tensors="pt")
        prompt_len = 5  # First 5 tokens as prompt

        ppl = compute_perplexity(model, inputs.input_ids, prompt_len)
        # GPT-2 perplexity on coherent text should be roughly 10-500
        assert 1.0 < ppl < 1000, f"Perplexity {ppl} out of expected range"

    def test_no_generated_tokens(self, gpt2_model):
        """Returns inf when prompt_length >= sequence length."""
        model, tokenizer = gpt2_model
        text = "Hello"
        inputs = tokenizer(text, return_tensors="pt")
        seq_len = inputs.input_ids.shape[1]

        ppl = compute_perplexity(model, inputs.input_ids, seq_len)
        assert ppl == float("inf")
