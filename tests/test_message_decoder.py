"""Tests for arcmark.message_decoder — message-level decoding pipeline.

Organised into:
  - score_all_messages unit tests (known inputs, scoring functions)
  - decode_message pipeline tests (synthetic logits)
  - decode_with_code convenience tests
  - End-to-end GPT-2 integration tests (slow, measures BER/success rate)

Run fast tests only::

    pytest tests/test_message_decoder.py -m "not slow" -q

Run all tests including GPT-2 integration::

    pytest tests/test_message_decoder.py -q --run-slow
"""

from __future__ import annotations

import math

import pytest
import torch

from arcmark import geometry
from arcmark.coding import RandomLinearCode
from arcmark.config import ArcMarkConfig
from arcmark.message_decoder import (
    ArcMarkDecodeResult,
    decode_message,
    decode_with_code,
    score_all_messages,
)
from arcmark.processor import ArcMarkLogitsProcessor

TWO_PI = geometry.TWO_PI


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestScoreAllMessages — scoring function unit tests
# ═══════════════════════════════════════════════════════════════════════════


class TestScoreAllMessages:
    """Verify score_all_messages with known inputs and both scoring modes."""

    def test_output_shape(self):
        """Returns tensor of shape (M,)."""
        M, n, p = 4, 10, 4
        angles = torch.rand(n, dtype=torch.float64) * TWO_PI
        codewords = torch.randint(0, p, (M, n))
        scores = score_all_messages(
            angles, codewords, alphabet_size=p,
        )
        assert scores.shape == (M,)

    def test_perfect_signal_linear(self):
        """When angle estimates exactly match one codeword, that codeword
        has the lowest linear score (zero)."""
        M, n, p = 4, 20, 8
        code = RandomLinearCode.build(M, n, p, seed=42)
        target_msg = 2

        # Set angle estimates to perfectly match codeword 2
        cw = code.codebook[target_msg]
        perfect_angles = (
            TWO_PI * cw.to(torch.float64) / float(p)
        ) % TWO_PI

        scores = score_all_messages(
            perfect_angles, code.codebook,
            alphabet_size=p, scoring="linear",
        )
        # The target message should have score = 0 (perfect match)
        assert float(scores[target_msg]) < 1e-10
        # It should be the minimum
        assert int(scores.argmin().item()) == target_msg

    def test_perfect_signal_log(self):
        """When angle estimates exactly match one codeword, that codeword
        has the lowest log score (zero)."""
        M, n, p = 4, 20, 8
        code = RandomLinearCode.build(M, n, p, seed=42)
        target_msg = 1

        cw = code.codebook[target_msg]
        perfect_angles = (
            TWO_PI * cw.to(torch.float64) / float(p)
        ) % TWO_PI

        scores = score_all_messages(
            perfect_angles, code.codebook,
            alphabet_size=p, scoring="log",
        )
        # Score should be near zero (-log(1 - 0/pi) = -log(1) = 0)
        assert float(scores[target_msg]) < 1e-10
        assert int(scores.argmin().item()) == target_msg

    def test_hand_computed_linear_score(self):
        """Hand-compute linear scores for a tiny example."""
        # 2 messages, 2 positions, alphabet size 4
        # Codeword 0: [0, 1]  → angles [0.0, pi/2]
        # Codeword 1: [2, 3]  → angles [pi, 3*pi/2]
        codewords = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)

        # Angle estimates: [0.1, pi/2 + 0.1]  (close to codeword 0)
        angles = torch.tensor(
            [0.1, math.pi / 2 + 0.1], dtype=torch.float64,
        )

        scores = score_all_messages(
            angles, codewords, alphabet_size=4, scoring="linear",
        )

        # Score for codeword 0: d(0.1, 0) + d(pi/2+0.1, pi/2) = 0.1 + 0.1 = 0.2
        assert abs(float(scores[0]) - 0.2) < 1e-10

        # Score for codeword 1 should be larger
        assert float(scores[1]) > float(scores[0])

    def test_log_scoring_custom_d_max(self):
        """Custom d_max changes log scores."""
        M, n, p = 2, 5, 4
        angles = torch.rand(n, dtype=torch.float64) * TWO_PI
        codewords = torch.randint(0, p, (M, n))

        scores_default = score_all_messages(
            angles, codewords, alphabet_size=p, scoring="log",
        )
        scores_custom = score_all_messages(
            angles, codewords, alphabet_size=p, scoring="log",
            d_max=math.pi / 2,
        )
        # With smaller d_max, scores should generally be different
        assert not torch.allclose(scores_default, scores_custom)

    def test_scores_dtype_float64(self):
        """Output tensor is float64."""
        M, n, p = 4, 10, 4
        angles = torch.rand(n, dtype=torch.float64) * TWO_PI
        codewords = torch.randint(0, p, (M, n))
        scores = score_all_messages(
            angles, codewords, alphabet_size=p,
        )
        assert scores.dtype == torch.float64

    def test_phi_offset(self):
        """phi shifts the codeword angles correctly."""
        M, n, p = 2, 10, 4
        code = RandomLinearCode.build(M, n, p, seed=42)
        angles = torch.rand(n, dtype=torch.float64) * TWO_PI

        scores_no_phi = score_all_messages(
            angles, code.codebook, alphabet_size=p, phi=0.0,
        )
        scores_with_phi = score_all_messages(
            angles, code.codebook, alphabet_size=p, phi=0.5,
        )
        # Scores should differ when phi changes
        assert not torch.allclose(scores_no_phi, scores_with_phi)

    def test_empty_sequence(self):
        """n=0: all scores are zero."""
        M, p = 4, 8
        angles = torch.empty(0, dtype=torch.float64)
        codewords = torch.empty((M, 0), dtype=torch.long)
        scores = score_all_messages(
            angles, codewords, alphabet_size=p,
        )
        assert scores.shape == (M,)
        assert (scores == 0).all()

    def test_single_position(self):
        """n=1: scoring works with a single token position."""
        M, p = 4, 4
        code = RandomLinearCode.build(M, 1, p, seed=42)
        # Perfect angle for message 0
        cw_angle = (
            TWO_PI * code.codebook[0, 0].to(torch.float64) / float(p)
        ) % TWO_PI
        angles = cw_angle.unsqueeze(0)

        scores = score_all_messages(
            angles, code.codebook, alphabet_size=p, scoring="linear",
        )
        assert scores.shape == (M,)
        assert float(scores[0]) < 1e-10

    def test_invalid_scoring_raises(self):
        """Unknown scoring function raises ValueError."""
        angles = torch.rand(5, dtype=torch.float64)
        codewords = torch.randint(0, 4, (2, 5))
        with pytest.raises(ValueError, match="Unknown scoring"):
            score_all_messages(
                angles, codewords, alphabet_size=4, scoring="bad",
            )


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestDecodeMessage — full pipeline with synthetic logits
# ═══════════════════════════════════════════════════════════════════════════


class TestDecodeMessage:
    """Tests for the decode_message pipeline function."""

    @staticmethod
    def _fixed_config(**kwargs):
        defaults = dict(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def test_returns_correct_result_type(self):
        """decode_message returns an ArcMarkDecodeResult."""
        V, p, r = 50, 4, 8
        seed = 42
        config = self._fixed_config()
        code = RandomLinearCode.build(4, 5, p, seed=100)

        # Generate tokens with processor
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, config=config,
        )
        codeword = code.encode(0)
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(123)
        for t in range(code.codeword_length):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[token]], dtype=torch.long)], dim=1,
            )

        result = decode_message(
            torch.tensor(tokens, dtype=torch.long),
            vocab_size=V, alphabet_size=p, num_keys=r, seed=seed,
            codewords=code.codebook, config=config,
        )
        assert isinstance(result, ArcMarkDecodeResult)
        assert isinstance(result.message_idx, int)
        assert result.scores.shape == (code.num_messages,)
        assert result.message_bits is None

    def test_best_score_matches_scores(self):
        """result.best_score equals result.scores[result.message_idx]."""
        V, p, r = 50, 4, 8
        config = self._fixed_config()
        code = RandomLinearCode.build(4, 8, p, seed=100)

        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=42, config=config,
        )
        codeword = code.encode(1)
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(456)
        for t in range(code.codeword_length):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[token]], dtype=torch.long)], dim=1,
            )

        result = decode_message(
            torch.tensor(tokens, dtype=torch.long),
            vocab_size=V, alphabet_size=p, num_keys=r, seed=42,
            codewords=code.codebook, config=config,
        )
        assert abs(
            result.best_score - float(result.scores[result.message_idx])
        ) < 1e-12

    def test_fixed_mode_synthetic_roundtrip(self):
        """Encode → generate (synthetic logits) → decode roundtrip in
        fixed key mode.  The correct message should be recovered more
        often than random chance over multiple trials."""
        V, p, r = 50, 4, 8
        M = 8
        n = 30  # 30 token codeword
        seed = 42
        config = self._fixed_config()
        code = RandomLinearCode.build(M, n, p, seed=100)

        successes = 0
        num_trials = 10
        for trial in range(num_trials):
            msg_idx = trial % M
            codeword = code.encode(msg_idx)

            proc = ArcMarkLogitsProcessor(
                vocab_size=V, alphabet_size=p, num_keys=r,
                seed=seed, config=config,
            )
            proc.set_trial(codeword=codeword, prompt_length=5)
            input_ids = torch.zeros(1, 5, dtype=torch.long)
            tokens = []
            torch.manual_seed(1000 + trial)

            for t in range(n):
                logits = torch.randn(1, V)
                out = proc(input_ids, logits)
                probs = torch.softmax(out[0], dim=-1)
                token = int(torch.multinomial(probs, 1).item())
                tokens.append(token)
                input_ids = torch.cat(
                    [input_ids, torch.tensor([[token]], dtype=torch.long)],
                    dim=1,
                )

            result = decode_message(
                torch.tensor(tokens, dtype=torch.long),
                vocab_size=V, alphabet_size=p, num_keys=r, seed=seed,
                codewords=code.codebook, config=config,
            )
            if result.message_idx == msg_idx:
                successes += 1

        # With M=8, random chance is 1/8 = 12.5%.
        # With 30 watermarked tokens and top_k=20, we expect good recovery.
        success_rate = successes / num_trials
        assert success_rate > 0.3, (
            f"Success rate {success_rate:.1%} too low "
            f"(random chance = {1/M:.1%})"
        )

    def test_hash_mode_synthetic_roundtrip(self):
        """Same as fixed mode roundtrip but using hash-based keys."""
        V, p, r = 50, 4, 8
        M = 4
        n = 30
        seed = 42
        config = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        code = RandomLinearCode.build(M, n, p, seed=100)

        successes = 0
        num_trials = 8
        for trial in range(num_trials):
            msg_idx = trial % M
            codeword = code.encode(msg_idx)

            proc = ArcMarkLogitsProcessor(
                vocab_size=V, alphabet_size=p, num_keys=r,
                seed=seed, config=config,
            )
            proc.set_trial(codeword=codeword, prompt_length=5)
            input_ids = torch.zeros(1, 5, dtype=torch.long)
            tokens = []
            torch.manual_seed(2000 + trial)

            for t in range(n):
                logits = torch.randn(1, V)
                out = proc(input_ids, logits)
                probs = torch.softmax(out[0], dim=-1)
                token = int(torch.multinomial(probs, 1).item())
                tokens.append(token)
                input_ids = torch.cat(
                    [input_ids, torch.tensor([[token]], dtype=torch.long)],
                    dim=1,
                )

            result = decode_message(
                torch.tensor(tokens, dtype=torch.long),
                vocab_size=V, alphabet_size=p, num_keys=r, seed=seed,
                codewords=code.codebook, config=config,
            )
            if result.message_idx == msg_idx:
                successes += 1

        success_rate = successes / num_trials
        assert success_rate > 0.25, (
            f"Success rate {success_rate:.1%} too low "
            f"(random chance = {1/M:.1%})"
        )

    def test_config_propagated_to_symbol_decoder(self):
        """Verify that config is passed through to symbol_decoder."""
        V, p, r = 50, 4, 8
        code = RandomLinearCode.build(4, 5, p, seed=100)

        config_hash = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        config_fixed = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )

        # Generate with fixed mode
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=42, config=config_fixed,
        )
        codeword = code.encode(0)
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(777)
        for t in range(code.codeword_length):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[token]], dtype=torch.long)], dim=1,
            )

        tokens_t = torch.tensor(tokens, dtype=torch.long)

        # Decode with same config (fixed) — should give meaningful scores
        result_fixed = decode_message(
            tokens_t, vocab_size=V, alphabet_size=p, num_keys=r, seed=42,
            codewords=code.codebook, config=config_fixed,
        )
        # Decode with different config (hash) — different key derivation
        result_hash = decode_message(
            tokens_t, vocab_size=V, alphabet_size=p, num_keys=r, seed=42,
            codewords=code.codebook, config=config_hash,
        )
        # Scores should differ because different key generation modes
        # produce different angle estimates
        assert not torch.allclose(result_fixed.scores, result_hash.scores)


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestDecodeWithCode — convenience wrapper
# ═══════════════════════════════════════════════════════════════════════════


class TestDecodeWithCode:
    """Tests for the decode_with_code convenience function."""

    @staticmethod
    def _fixed_config(**kwargs):
        defaults = dict(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def _generate_tokens(self, V, p, r, seed, code, msg_idx, config, rng_seed):
        """Helper: generate watermarked tokens for a given message."""
        codeword = code.encode(msg_idx)
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, config=config,
        )
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(rng_seed)
        for t in range(code.codeword_length):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[token]], dtype=torch.long)], dim=1,
            )
        return torch.tensor(tokens, dtype=torch.long)

    def test_fills_message_bits(self):
        """decode_with_code fills message_bits in the result."""
        V, p, r = 50, 4, 8
        config = self._fixed_config()
        code = RandomLinearCode.build(8, 10, p, seed=100)

        tokens = self._generate_tokens(V, p, r, 42, code, 3, config, 111)
        result = decode_with_code(
            tokens, vocab_size=V, num_keys=r, seed=42,
            code=code, config=config,
        )
        assert result.message_bits is not None
        assert result.message_bits.dtype == torch.uint8

    def test_message_bits_matches_int_to_bits(self):
        """message_bits matches code.int_to_bits(message_idx)."""
        V, p, r = 50, 4, 8
        config = self._fixed_config()
        code = RandomLinearCode.build(8, 10, p, seed=100)

        tokens = self._generate_tokens(V, p, r, 42, code, 0, config, 222)
        result = decode_with_code(
            tokens, vocab_size=V, num_keys=r, seed=42,
            code=code, config=config,
        )
        expected_bits = code.int_to_bits(result.message_idx)
        torch.testing.assert_close(result.message_bits, expected_bits)

    def test_uses_code_alphabet_size(self):
        """decode_with_code extracts alphabet_size from the code."""
        V, r = 50, 8
        config = self._fixed_config()

        # Build two codes with different alphabet sizes
        code_p4 = RandomLinearCode.build(4, 10, 4, seed=100)
        code_p8 = RandomLinearCode.build(4, 10, 8, seed=100)

        tokens = self._generate_tokens(V, 4, r, 42, code_p4, 0, config, 333)

        result_p4 = decode_with_code(
            tokens, vocab_size=V, num_keys=r, seed=42,
            code=code_p4, config=config,
        )
        result_p8 = decode_with_code(
            tokens, vocab_size=V, num_keys=r, seed=42,
            code=code_p8, config=config,
        )
        # Scores should differ because the codeword angle interpretation
        # depends on alphabet_size
        assert not torch.allclose(result_p4.scores, result_p8.scores)

    def test_roundtrip_with_random_linear_code(self):
        """Full encode → generate → decode_with_code roundtrip."""
        V, p, r = 50, 4, 8
        M, n = 4, 30
        config = self._fixed_config()
        code = RandomLinearCode.build(M, n, p, seed=100)

        successes = 0
        for trial in range(8):
            msg_idx = trial % M
            tokens = self._generate_tokens(
                V, p, r, 42, code, msg_idx, config, 3000 + trial,
            )
            result = decode_with_code(
                tokens, vocab_size=V, num_keys=r, seed=42,
                code=code, config=config,
            )
            if result.message_idx == msg_idx:
                successes += 1

        assert successes > 2, (
            f"Only {successes}/8 successes (expected > 2)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestGPT2EndToEnd — full pipeline with GPT-2 (slow tests)
# ═══════════════════════════════════════════════════════════════════════════


def _load_gpt2():
    """Load GPT-2 model and tokenizer (cached across tests)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")
    model.eval()
    return model, tokenizer


@pytest.mark.slow
class TestGPT2EndToEnd:
    """End-to-end encode → generate → decode with GPT-2.

    Measures bit error rate (BER) and exact message recovery rate
    (success rate) across multiple trials and prompts.

    These tests are marked as slow because they require loading GPT-2
    and generating 100+ tokens per trial.
    """

    @pytest.fixture(scope="class")
    def model_and_tokenizer(self):
        return _load_gpt2()

    # Three diverse prompts for testing
    PROMPTS = [
        "The history of mathematics shows that",
        "Once upon a time in a distant galaxy",
        "The Python programming language is known for",
    ]

    @pytest.mark.parametrize("k_bits,num_messages,n_tokens,p,r", [
        (3, 8, 120, 8, 16),
        (8, 256, 150, 256, 256),
    ])
    def test_roundtrip_fixed_mode(
        self,
        model_and_tokenizer,
        k_bits,
        num_messages,
        n_tokens,
        p,
        r,
    ):
        """Full encode → generate → decode roundtrip with GPT-2.

        Generates watermarked text for multiple prompts and trials,
        then decodes and measures success rate and BER.
        """
        model, tokenizer = model_and_tokenizer
        V = tokenizer.vocab_size

        # Use fixed keys for reproducibility in tests
        config = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )

        # Build the channel code (shared between encoder and decoder)
        code_seed = 12345
        secret_seed = 42
        code = RandomLinearCode.build(num_messages, n_tokens, p, seed=code_seed)

        num_trials_per_prompt = 5
        total_successes = 0
        total_bit_errors = 0
        total_bits = 0
        total_trials = 0

        for prompt_text in self.PROMPTS:
            inputs = tokenizer(prompt_text, return_tensors="pt")
            prompt_length = inputs.input_ids.shape[1]

            for trial in range(num_trials_per_prompt):
                # Pick a random message for this trial
                torch.manual_seed(trial * 1000 + hash(prompt_text) % 10000)
                msg_idx = int(torch.randint(0, num_messages, (1,)).item())

                # Encode: message → codeword
                codeword = code.encode(msg_idx)

                # Create processor and generate
                proc = ArcMarkLogitsProcessor(
                    vocab_size=V, alphabet_size=p, num_keys=r,
                    seed=secret_seed, config=config,
                )
                proc.set_trial(codeword=codeword, prompt_length=prompt_length)

                with torch.no_grad():
                    output = model.generate(
                        **inputs,
                        logits_processor=[proc],
                        **ArcMarkLogitsProcessor.default_generate_kwargs(
                            n_tokens,
                        ),
                    )

                # Extract watermarked tokens (exclude prompt)
                wm_tokens = output[0, prompt_length:]
                assert len(wm_tokens) == n_tokens

                # Decode: tokens → message
                result = decode_with_code(
                    wm_tokens,
                    vocab_size=V, num_keys=r, seed=secret_seed,
                    code=code, config=config,
                )

                # Track exact message recovery
                if result.message_idx == msg_idx:
                    total_successes += 1

                # Track bit error rate
                sent_bits = code.int_to_bits(msg_idx)
                recv_bits = result.message_bits
                bit_errors = int((sent_bits != recv_bits).sum().item())
                total_bit_errors += bit_errors
                total_bits += k_bits
                total_trials += 1

        success_rate = total_successes / total_trials
        ber = total_bit_errors / total_bits

        # Print metrics for visibility in test output
        print(
            f"\n  [{k_bits}-bit, n={n_tokens}] "
            f"Success rate: {total_successes}/{total_trials} "
            f"({success_rate:.1%}), "
            f"BER: {total_bit_errors}/{total_bits} ({ber:.3f})"
        )

        # Statistical assertions:
        # For 3-bit (M=8): random chance = 12.5%, expect >> that
        # For 8-bit (M=256): random chance = 0.4%, expect >> that
        if k_bits == 3:
            assert success_rate > 0.40, (
                f"3-bit success rate {success_rate:.1%} too low "
                f"(random chance = 12.5%)"
            )
        elif k_bits == 8:
            assert success_rate > 0.10, (
                f"8-bit success rate {success_rate:.1%} too low "
                f"(random chance = 0.4%)"
            )

        # BER should be well below 0.5 (random)
        assert ber < 0.4, (
            f"BER {ber:.3f} too high (random = 0.5)"
        )

    @pytest.mark.parametrize("scoring", ["linear", "log"])
    def test_scoring_comparison(self, model_and_tokenizer, scoring):
        """Both scoring functions produce valid results with GPT-2."""
        model, tokenizer = model_and_tokenizer
        V = tokenizer.vocab_size
        M, n, p, r = 8, 100, 8, 16

        config = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        code = RandomLinearCode.build(M, n, p, seed=12345)

        inputs = tokenizer(self.PROMPTS[0], return_tensors="pt")
        prompt_length = inputs.input_ids.shape[1]

        msg_idx = 3
        codeword = code.encode(msg_idx)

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

        wm_tokens = output[0, prompt_length:]

        result = decode_with_code(
            wm_tokens,
            vocab_size=V, num_keys=r, seed=42,
            code=code, scoring=scoring, config=config,
        )

        # Should be a valid result regardless of scoring function
        assert isinstance(result, ArcMarkDecodeResult)
        assert 0 <= result.message_idx < M
        assert result.scores.shape == (M,)
        assert result.message_bits is not None

    def test_hash_mode_roundtrip(self, model_and_tokenizer):
        """End-to-end roundtrip with hash-based keys (production mode)."""
        model, tokenizer = model_and_tokenizer
        V = tokenizer.vocab_size
        M, n, p, r = 8, 120, 8, 16

        config = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        code = RandomLinearCode.build(M, n, p, seed=12345)

        successes = 0
        num_trials = 6

        for trial in range(num_trials):
            msg_idx = trial % M
            codeword = code.encode(msg_idx)

            inputs = tokenizer(self.PROMPTS[trial % len(self.PROMPTS)],
                               return_tensors="pt")
            prompt_length = inputs.input_ids.shape[1]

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

            wm_tokens = output[0, prompt_length:]

            result = decode_with_code(
                wm_tokens,
                vocab_size=V, num_keys=r, seed=42,
                code=code, config=config,
            )
            if result.message_idx == msg_idx:
                successes += 1

        success_rate = successes / num_trials
        print(
            f"\n  [hash mode, 3-bit, n={n}] "
            f"Success: {successes}/{num_trials} ({success_rate:.1%})"
        )
        # Hash mode should also work; expect at least some successes
        assert successes >= 2, (
            f"Hash mode: only {successes}/{num_trials} successes"
        )
