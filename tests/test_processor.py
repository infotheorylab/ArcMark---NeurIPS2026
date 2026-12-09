"""Tests for arcmark.processor — ArcMarkLogitsProcessor.

Organised into:
  - Fast tests (synthetic distributions, no model needed)
  - Slow tests (require GPT-2 download, marked with @pytest.mark.slow)

Run fast tests only::

    pytest tests/test_processor.py -m "not slow" -q

Run all tests::

    pytest tests/test_processor.py -q
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from arcmark import geometry
from arcmark.config import ArcMarkConfig
from arcmark.keygen import (
    compute_keys_from_tokens,
    generate_fixed_key_sequence,
)
from arcmark.processor import ArcMarkLogitsProcessor
from arcmark.sinkhorn import extract_conditional, restrict_vocab, solve_arcmark_ot


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestArcMarkLogitsProcessorInit
# ═══════════════════════════════════════════════════════════════════════════


class TestArcMarkLogitsProcessorInit:
    """Tests for processor construction and validation."""

    def test_default_config(self):
        """Uses ArcMarkConfig defaults when config=None."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=100, alphabet_size=4, num_keys=8,
        )
        assert proc.config.top_k == 50
        assert proc.config.sinkhorn_reg == 0.05

    def test_custom_config(self):
        """Custom config is stored correctly."""
        cfg = ArcMarkConfig(top_k=20, sinkhorn_reg=0.1)
        proc = ArcMarkLogitsProcessor(
            vocab_size=100, alphabet_size=4, num_keys=8, config=cfg,
        )
        assert proc.config.top_k == 20
        assert proc.config.sinkhorn_reg == 0.1

    def test_invalid_temperature_zero(self):
        """temperature=0 raises ValueError."""
        with pytest.raises(ValueError, match="temperature"):
            ArcMarkLogitsProcessor(
                vocab_size=100, alphabet_size=4, num_keys=8, temperature=0.0,
            )

    def test_invalid_temperature_negative(self):
        """Negative temperature raises ValueError."""
        with pytest.raises(ValueError, match="temperature"):
            ArcMarkLogitsProcessor(
                vocab_size=100, alphabet_size=4, num_keys=8, temperature=-0.5,
            )

    def test_no_trial_set_raises(self):
        """Calling __call__ before set_trial raises RuntimeError."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=100, alphabet_size=4, num_keys=8,
        )
        with pytest.raises(RuntimeError, match="set_trial"):
            proc(
                torch.zeros(1, 10, dtype=torch.long),
                torch.randn(1, 100),
            )


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestPassThrough
# ═══════════════════════════════════════════════════════════════════════════


class TestPassThrough:
    """Tests that the processor is a no-op when outside the codeword range."""

    @staticmethod
    def _fixed_config(**kwargs):
        defaults = dict(top_k=20, sinkhorn_reg=0.1, hash_keys=False, context_width=0)
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def test_position_past_codeword(self):
        """When t >= len(codeword), scores are returned unchanged."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1, 2], prompt_length=10)
        # prompt=10, seq_len=13 → t = 3, codeword has length 3 → pass-through
        input_ids = torch.zeros(1, 13, dtype=torch.long)
        scores = torch.randn(1, 50)
        out = proc(input_ids, scores)
        assert torch.equal(out, scores)

    def test_negative_position(self):
        """When t < 0 (still inside prompt), scores are unchanged."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1, 2], prompt_length=10)
        # prompt=10, seq_len=8 → t = -2 → pass-through
        input_ids = torch.zeros(1, 8, dtype=torch.long)
        scores = torch.randn(1, 50)
        out = proc(input_ids, scores)
        assert torch.equal(out, scores)

    def test_empty_codeword_always_passthrough(self):
        """Empty codeword means every position is pass-through."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[], prompt_length=5)
        for extra in range(5):
            input_ids = torch.zeros(1, 5 + extra, dtype=torch.long)
            scores = torch.randn(1, 50)
            out = proc(input_ids, scores)
            assert torch.equal(out, scores)


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestSyntheticDistributions
# ═══════════════════════════════════════════════════════════════════════════


class TestSyntheticDistributions:
    """Test watermarked outputs on synthetic logit distributions (no model).

    All tests use fixed mode (hash_keys=False) to avoid dependency on
    input_ids content in synthetic tests.
    """

    @staticmethod
    def _make_proc(V=50, p=4, r=8, seed=42, temperature=1.0):
        return ArcMarkLogitsProcessor(
            vocab_size=V,
            alphabet_size=p,
            num_keys=r,
            seed=seed,
            temperature=temperature,
            config=ArcMarkConfig(
                top_k=20, sinkhorn_reg=0.1,
                hash_keys=False, context_width=0,
            ),
        )

    def test_output_is_valid_log_distribution(self):
        """Exponentiating the output gives a valid probability distribution."""
        proc = self._make_proc()
        proc.set_trial(codeword=[0, 1, 2, 3, 0], prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        logits = torch.randn(1, 50)
        out = proc(input_ids, logits)

        probs = torch.softmax(out[0], dim=-1)
        assert abs(float(probs.sum()) - 1.0) < 1e-5
        assert (probs >= 0).all()

    def test_non_selected_tokens_are_neg_inf(self):
        """Tokens outside the OT support get -inf."""
        proc = self._make_proc(V=50, p=4, r=8)
        proc.set_trial(codeword=[0], prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        logits = torch.randn(1, 50)
        out = proc(input_ids, logits)
        # With top_k=20, at most 20 tokens should have finite logits
        finite_count = (out[0] > float("-inf")).sum().item()
        assert finite_count <= 20
        assert finite_count >= 2  # min_tokens=2

    def test_distortion_free_property(self):
        """E_s[P*(X|s)] should equal the original restricted distribution.

        This is the core correctness property of the watermark: averaging
        the watermarked distribution over the shared secret recovers the
        original LLM distribution.
        """
        V, p, r = 50, 4, 16
        rng = np.random.default_rng(7)
        logits = torch.tensor(rng.standard_normal(V), dtype=torch.float32)
        probs_orig = torch.softmax(logits, dim=-1)

        config = ArcMarkConfig(
            top_k=30, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=42, config=config,
        )

        # Get the fixed perm_seed that will be used at t=0
        key_pairs = generate_fixed_key_sequence(seed=42, length=1, num_keys=r)
        _, fixed_perm_seed = key_pairs[0]

        codeword_symbol = 2
        avg_probs = torch.zeros(V)
        for s in range(r):
            # Set up trial, then override _key_pairs to test each s value
            # with the same permutation seed
            proc.set_trial(codeword=[codeword_symbol], prompt_length=5)
            proc._key_pairs = [(s, fixed_perm_seed)]

            input_ids = torch.zeros(1, 5, dtype=torch.long)
            out = proc(input_ids, logits.unsqueeze(0))
            q = torch.softmax(out[0], dim=-1)
            avg_probs += q

        avg_probs /= r

        # Expected: top-k restricted and renormalized original probs
        indices, restricted_probs = restrict_vocab(
            probs_orig, top_k=30, min_tokens=2,
        )
        expected = torch.zeros(V)
        expected[indices] = restricted_probs

        torch.testing.assert_close(avg_probs, expected, atol=1e-3, rtol=1e-3)

    def test_different_symbols_different_output(self):
        """Different codeword symbols produce different distributions."""
        V = 50
        logits = torch.randn(1, V)
        proc = self._make_proc(V=V, p=8, r=8)

        outputs = []
        for sym in [0, 3, 7]:
            proc.set_trial(codeword=[sym], prompt_length=5)
            input_ids = torch.zeros(1, 5, dtype=torch.long)
            out = proc(input_ids, logits.clone())
            outputs.append(out.clone())

        # At least some pairs should differ
        assert not torch.allclose(outputs[0], outputs[1], atol=1e-4)

    def test_deterministic_output(self):
        """Same inputs after set_trial reset produce identical output."""
        proc = self._make_proc()
        cw = [0, 1, 2]

        proc.set_trial(codeword=cw, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        logits = torch.randn(1, 50)
        out1 = proc(input_ids, logits.clone())

        proc.set_trial(codeword=cw, prompt_length=5)  # reset
        out2 = proc(input_ids, logits.clone())
        torch.testing.assert_close(out1, out2)

    def test_temperature_effect(self):
        """Different temperatures produce different distributions."""
        V = 50
        logits = torch.randn(1, V)

        proc_t1 = self._make_proc(V=V, temperature=1.0)
        proc_t2 = self._make_proc(V=V, temperature=2.0)

        proc_t1.set_trial(codeword=[0], prompt_length=5)
        proc_t2.set_trial(codeword=[0], prompt_length=5)

        input_ids = torch.zeros(1, 5, dtype=torch.long)
        out1 = proc_t1(input_ids, logits.clone())
        out2 = proc_t2(input_ids, logits.clone())

        # Different temperature → different output
        assert not torch.allclose(out1, out2, atol=1e-4)

    def test_temperature_matches_manual_scaling(self):
        """Processor with T=0.5 should match manual logits/0.5 with T=1."""
        V = 50
        logits = torch.randn(1, V)

        # Path A: processor with temperature=0.5
        proc_a = self._make_proc(V=V, temperature=0.5)
        proc_a.set_trial(codeword=[0], prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        out_a = proc_a(input_ids, logits.clone())

        # Path B: manually scale logits, processor with temperature=1.0
        proc_b = self._make_proc(V=V, temperature=1.0)
        proc_b.set_trial(codeword=[0], prompt_length=5)
        out_b = proc_b(input_ids, (logits / 0.5).clone())

        # After softmax, they should give the same distribution
        q_a = torch.softmax(out_a[0], dim=-1)
        q_b = torch.softmax(out_b[0], dim=-1)
        torch.testing.assert_close(q_a, q_b, atol=1e-5, rtol=1e-5)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestLogitProbRoundTrip
# ═══════════════════════════════════════════════════════════════════════════


class TestLogitProbRoundTrip:
    """Compare LogitsProcessor path vs direct probability manipulation.

    The processor outputs log(q).  After softmax, this should equal the
    distribution obtained by directly calling solve_arcmark_ot +
    extract_conditional with the same parameters.

    Uses fixed mode to ensure exact correspondence between the direct
    API and processor paths.
    """

    def test_processor_matches_direct_api(self):
        V, p, r = 100, 4, 16
        rng = np.random.default_rng(42)
        logits = torch.tensor(rng.standard_normal(V), dtype=torch.float32)
        probs = torch.softmax(logits, dim=-1)

        config = ArcMarkConfig(
            top_k=30, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        seed = 99
        codeword_symbol = 2

        # --- Direct API path ---
        key_pairs = generate_fixed_key_sequence(seed, length=1, num_keys=r)
        s_index, perm_seed = key_pairs[0]
        perm = geometry.random_permutation(V, seed=perm_seed)

        ot_result = solve_arcmark_ot(
            probs,
            codeword_symbol=codeword_symbol,
            alphabet_size=p,
            num_keys=r,
            vocab_size=V,
            perm=perm,
            config=config,
        )
        cond_direct = extract_conditional(
            ot_result.coupling,
            s_index,
            num_keys=r,
            full_vocab_size=V,
            token_indices=ot_result.token_indices,
        )

        # --- Processor path ---
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, config=config,
        )
        proc.set_trial(codeword=[codeword_symbol], prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        out = proc(input_ids, logits.unsqueeze(0))
        cond_processor = torch.softmax(out[0], dim=-1)

        # They must be identical
        torch.testing.assert_close(
            cond_processor, cond_direct, atol=1e-5, rtol=1e-5,
        )

    def test_processor_matches_direct_with_temperature(self):
        """Same comparison but with non-unity temperature."""
        V, p, r = 80, 4, 8
        T = 0.7
        rng = np.random.default_rng(99)
        logits = torch.tensor(rng.standard_normal(V), dtype=torch.float32)
        probs = torch.softmax(logits / T, dim=-1)

        config = ArcMarkConfig(
            top_k=25, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        seed = 7
        codeword_symbol = 1

        # --- Direct API path ---
        key_pairs = generate_fixed_key_sequence(seed, length=1, num_keys=r)
        s_index, perm_seed = key_pairs[0]
        perm = geometry.random_permutation(V, seed=perm_seed)

        ot_result = solve_arcmark_ot(
            probs,
            codeword_symbol=codeword_symbol,
            alphabet_size=p,
            num_keys=r,
            vocab_size=V,
            perm=perm,
            config=config,
        )
        cond_direct = extract_conditional(
            ot_result.coupling,
            s_index,
            num_keys=r,
            full_vocab_size=V,
            token_indices=ot_result.token_indices,
        )

        # --- Processor path ---
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, temperature=T, config=config,
        )
        proc.set_trial(codeword=[codeword_symbol], prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        out = proc(input_ids, logits.unsqueeze(0))
        cond_processor = torch.softmax(out[0], dim=-1)

        torch.testing.assert_close(
            cond_processor, cond_direct, atol=1e-5, rtol=1e-5,
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5. TestMultiStep
# ═══════════════════════════════════════════════════════════════════════════


class TestMultiStep:
    """Test processor behaviour across multiple sequential steps."""

    @staticmethod
    def _fixed_config(**kwargs):
        defaults = dict(top_k=20, sinkhorn_reg=0.1, hash_keys=False, context_width=0)
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def test_step_counter_advances(self):
        """step_count increments on each watermarked call."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=42,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)
        assert proc.step_count == 0

        for step in range(3):
            input_ids = torch.zeros(1, 5 + step, dtype=torch.long)
            logits = torch.randn(1, 50)
            proc(input_ids, logits)
            assert proc.step_count == step + 1

    def test_s_sequence_recorded(self):
        """Recorded s_sequence matches the pre-generated fixed key sequence."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=42,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)

        for step in range(3):
            input_ids = torch.zeros(1, 5 + step, dtype=torch.long)
            logits = torch.randn(1, 50)
            proc(input_ids, logits)

        assert len(proc.s_sequence) == 3
        expected_pairs = generate_fixed_key_sequence(seed=42, length=3, num_keys=8)
        expected_s = [pair[0] for pair in expected_pairs]
        assert proc.s_sequence == expected_s

    def test_perm_seeds_recorded(self):
        """Recorded perm_seeds matches the pre-generated fixed key sequence."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=42,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)

        for step in range(3):
            input_ids = torch.zeros(1, 5 + step, dtype=torch.long)
            logits = torch.randn(1, 50)
            proc(input_ids, logits)

        assert len(proc.perm_seeds) == 3
        expected_pairs = generate_fixed_key_sequence(seed=42, length=3, num_keys=8)
        expected_perm = [pair[1] for pair in expected_pairs]
        assert proc.perm_seeds == expected_perm

    def test_set_trial_resets_state(self):
        """Calling set_trial again resets step counter and recorded values."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=42,
            config=self._fixed_config(),
        )
        proc.set_trial(codeword=[0, 1], prompt_length=5)

        # Generate 2 steps
        for step in range(2):
            input_ids = torch.zeros(1, 5 + step, dtype=torch.long)
            proc(input_ids, torch.randn(1, 50))
        assert proc.step_count == 2
        assert len(proc.s_sequence) == 2
        assert len(proc.perm_seeds) == 2

        # Reset
        proc.set_trial(codeword=[0], prompt_length=3)
        assert proc.step_count == 0
        assert len(proc.s_sequence) == 0
        assert len(proc.perm_seeds) == 0


# ═══════════════════════════════════════════════════════════════════════════
# 6. TestBatchRestriction
# ═══════════════════════════════════════════════════════════════════════════


class TestBatchRestriction:
    def test_batch_size_gt1_raises(self):
        """batch_size > 1 raises RuntimeError."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8,
            config=ArcMarkConfig(hash_keys=False, context_width=0),
        )
        proc.set_trial(codeword=[0], prompt_length=5)
        with pytest.raises(RuntimeError, match="batch_size=1"):
            proc(
                torch.zeros(2, 5, dtype=torch.long),
                torch.randn(2, 50),
            )


# ═══════════════════════════════════════════════════════════════════════════
# 7. TestDefaultGenerateKwargs
# ═══════════════════════════════════════════════════════════════════════════


class TestDefaultGenerateKwargs:
    def test_returns_correct_keys(self):
        kwargs = ArcMarkLogitsProcessor.default_generate_kwargs(20)
        assert kwargs["max_new_tokens"] == 20
        assert kwargs["do_sample"] is True
        assert kwargs["temperature"] == 1.0
        assert kwargs["top_k"] == 0
        assert kwargs["top_p"] == 1.0


# ═══════════════════════════════════════════════════════════════════════════
# 8. TestHashModeIntegration (fast, no model)
# ═══════════════════════════════════════════════════════════════════════════


class TestHashModeIntegration:
    """Test hash-based key generation mode with synthetic distributions."""

    @staticmethod
    def _make_proc(V=50, p=4, r=8, seed=42):
        return ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r, seed=seed,
            config=ArcMarkConfig(
                top_k=20, sinkhorn_reg=0.1,
                hash_keys=True, context_width=2,
            ),
        )

    def test_deterministic(self):
        """Same input_ids produce same output in hash mode."""
        proc = self._make_proc()

        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)
        input_ids = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
        logits = torch.randn(1, 50)
        out1 = proc(input_ids, logits.clone())

        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)
        out2 = proc(input_ids, logits.clone())

        torch.testing.assert_close(out1, out2)

    def test_different_seeds_different_keys(self):
        """Different secret seeds produce different outputs."""
        input_ids = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
        logits = torch.randn(1, 50)

        proc1 = self._make_proc(seed=42)
        proc1.set_trial(codeword=[0], prompt_length=5)
        out1 = proc1(input_ids, logits.clone())

        proc2 = self._make_proc(seed=99)
        proc2.set_trial(codeword=[0], prompt_length=5)
        out2 = proc2(input_ids, logits.clone())

        # Different seeds should produce different outputs
        assert not torch.allclose(out1, out2, atol=1e-4)

    def test_context_affects_keys(self):
        """Different preceding tokens produce different keys."""
        proc = self._make_proc()
        logits = torch.randn(1, 50)

        # Sequence A: prompt=[10,20,30,40,50], wm_token_0=100
        proc.set_trial(codeword=[0, 1], prompt_length=5)
        input_ids_a = torch.tensor([[10, 20, 30, 40, 50, 100]], dtype=torch.long)
        out_a = proc(input_ids_a, logits.clone())
        s_a = proc.s_sequence[-1]

        # Sequence B: prompt=[10,20,30,40,50], wm_token_0=999
        proc.set_trial(codeword=[0, 1], prompt_length=5)
        input_ids_b = torch.tensor([[10, 20, 30, 40, 50, 999]], dtype=torch.long)
        out_b = proc(input_ids_b, logits.clone())
        s_b = proc.s_sequence[-1]

        # At t=1, context includes the different first generated token,
        # so keys (and therefore outputs) should differ
        assert not torch.allclose(out_a, out_b, atol=1e-4) or s_a != s_b

    def test_s_and_perm_seeds_recorded(self):
        """Both s_sequence and perm_seeds are recorded in hash mode."""
        proc = self._make_proc()
        proc.set_trial(codeword=[0, 1, 2], prompt_length=5)

        for step in range(3):
            input_ids = torch.zeros(1, 5 + step, dtype=torch.long)
            logits = torch.randn(1, 50)
            proc(input_ids, logits)

        assert len(proc.s_sequence) == 3
        assert len(proc.perm_seeds) == 3
        # All s_index values should be in valid range
        for s in proc.s_sequence:
            assert 0 <= s < 8
        # All perm_seeds should be ints
        for p in proc.perm_seeds:
            assert isinstance(p, int)

    def test_hash_mode_vs_fixed_mode_different(self):
        """Same seed but hash vs fixed mode produce different keys."""
        seed = 42
        logits = torch.randn(1, 50)
        input_ids = torch.zeros(1, 5, dtype=torch.long)

        # Hash mode
        proc_h = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=seed,
            config=ArcMarkConfig(
                top_k=20, sinkhorn_reg=0.1,
                hash_keys=True, context_width=2,
            ),
        )
        proc_h.set_trial(codeword=[0], prompt_length=5)
        proc_h(input_ids, logits.clone())
        s_hash = proc_h.s_sequence[0]
        p_hash = proc_h.perm_seeds[0]

        # Fixed mode
        proc_f = ArcMarkLogitsProcessor(
            vocab_size=50, alphabet_size=4, num_keys=8, seed=seed,
            config=ArcMarkConfig(
                top_k=20, sinkhorn_reg=0.1,
                hash_keys=False, context_width=0,
            ),
        )
        proc_f.set_trial(codeword=[0], prompt_length=5)
        proc_f(input_ids, logits.clone())
        s_fixed = proc_f.s_sequence[0]
        p_fixed = proc_f.perm_seeds[0]

        # The two modes should produce different keys
        assert (s_hash, p_hash) != (s_fixed, p_fixed)


# ═══════════════════════════════════════════════════════════════════════════
# 9. TestWithSmallModel (slow — requires GPT-2 download)
# ═══════════════════════════════════════════════════════════════════════════


def _gpt2_available() -> bool:
    """Check if GPT-2 is available (downloaded or downloadable)."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        AutoTokenizer.from_pretrained("gpt2")
        AutoModelForCausalLM.from_pretrained("gpt2")
        return True
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.skipif(not _gpt2_available(), reason="GPT-2 not available")
class TestWithSmallModel:
    """Integration tests using GPT-2 (~124M params, V=50257).

    These verify that the processor works end-to-end with HF generate().
    """

    @pytest.fixture(autouse=True)
    def setup_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.model = AutoModelForCausalLM.from_pretrained(
            "gpt2", torch_dtype=torch.float32,
        )
        self.model.eval()
        self.vocab_size = self.model.config.vocab_size  # 50257
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def test_generate_completes(self):
        """Basic smoke test: generate() completes with correct output length."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4,
            num_keys=8,
            seed=42,
            config=ArcMarkConfig(top_k=50, sinkhorn_reg=0.05),
        )
        codeword = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        prompt = "The quick brown fox"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]

        proc.set_trial(codeword=codeword, prompt_length=prompt_len)
        output = self.model.generate(
            **inputs,
            **ArcMarkLogitsProcessor.default_generate_kwargs(len(codeword)),
            logits_processor=[proc],
        )
        assert output.shape[1] == prompt_len + len(codeword)
        assert proc.step_count == len(codeword)

    def test_fixed_mode_s_matches_pregenerated(self):
        """In fixed mode, s values match generate_fixed_key_sequence."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4,
            num_keys=16,
            seed=99,
            config=ArcMarkConfig(
                top_k=50, sinkhorn_reg=0.05,
                hash_keys=False, context_width=0,
            ),
        )
        n_tokens = 8
        codeword = list(range(4)) * 2  # [0,1,2,3,0,1,2,3]
        prompt = "Hello world"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]

        proc.set_trial(codeword=codeword, prompt_length=prompt_len)
        self.model.generate(
            **inputs,
            **ArcMarkLogitsProcessor.default_generate_kwargs(n_tokens),
            logits_processor=[proc],
        )

        expected_pairs = generate_fixed_key_sequence(
            seed=99, length=n_tokens, num_keys=16,
        )
        expected_s = [p[0] for p in expected_pairs]
        expected_perm = [p[1] for p in expected_pairs]
        assert proc.s_sequence == expected_s
        assert proc.perm_seeds == expected_perm

    def test_no_watermark_passthrough(self):
        """Empty codeword matches unwatermarked generation (same RNG seed)."""
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size, alphabet_size=4, num_keys=8, seed=42,
        )
        prompt = "Hello"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]
        proc.set_trial(codeword=[], prompt_length=prompt_len)

        gen_kwargs = {
            "max_new_tokens": 15,
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
        }

        # With processor (empty codeword → all pass-through)
        torch.manual_seed(123)
        out_wm = self.model.generate(
            **inputs, **gen_kwargs, logits_processor=[proc],
        )
        # Without processor
        torch.manual_seed(123)
        out_no = self.model.generate(**inputs, **gen_kwargs)

        assert torch.equal(out_wm, out_no)

    def test_different_seeds_different_output(self):
        """Different seeds produce different watermarked text."""
        prompt = "Once upon a time"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]
        codeword = [0, 1, 2, 3] * 3  # 12 tokens

        outputs = []
        for seed in [42, 99]:
            proc = ArcMarkLogitsProcessor(
                vocab_size=self.vocab_size,
                alphabet_size=4,
                num_keys=8,
                seed=seed,
                config=ArcMarkConfig(top_k=50, sinkhorn_reg=0.05),
            )
            proc.set_trial(codeword=codeword, prompt_length=prompt_len)
            torch.manual_seed(0)
            out = self.model.generate(
                **inputs,
                **ArcMarkLogitsProcessor.default_generate_kwargs(len(codeword)),
                logits_processor=[proc],
            )
            outputs.append(out)

        # Different seeds should (almost certainly) produce different tokens
        assert not torch.equal(outputs[0], outputs[1])

    def test_performance_reasonable(self):
        """Watermarked generation overhead is at most ~10x vs unwatermarked."""
        import time

        prompt = "Once upon a time"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]
        n_tokens = 15
        codeword = list(range(4)) * 4  # 16 symbols, use first 15

        gen_kwargs = {
            "max_new_tokens": n_tokens,
            "do_sample": True,
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
        }

        # Warmup
        self.model.generate(**inputs, **gen_kwargs)

        # Without watermark
        torch.manual_seed(0)
        t0 = time.monotonic()
        self.model.generate(**inputs, **gen_kwargs)
        dt_no_wm = time.monotonic() - t0

        # With watermark
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4,
            num_keys=8,
            seed=42,
            config=ArcMarkConfig(top_k=50, sinkhorn_reg=0.05),
        )
        proc.set_trial(codeword=codeword[:n_tokens], prompt_length=prompt_len)
        torch.manual_seed(0)
        t0 = time.monotonic()
        self.model.generate(**inputs, **gen_kwargs, logits_processor=[proc])
        dt_wm = time.monotonic() - t0

        # Watermarked should be within 10x of unwatermarked
        assert dt_wm < dt_no_wm * 10, (
            f"Watermarked {dt_wm:.2f}s vs unwatermarked {dt_no_wm:.2f}s "
            f"(ratio {dt_wm / dt_no_wm:.1f}x)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 10. TestHashModeWithGPT2 (slow — encoder-decoder key consistency)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.slow
@pytest.mark.skipif(not _gpt2_available(), reason="GPT-2 not available")
class TestHashModeWithGPT2:
    """Integration: generate with hash mode, reconstruct keys from tokens.

    These are the critical encoder-decoder consistency tests.
    """

    @pytest.fixture(autouse=True)
    def setup_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.model = AutoModelForCausalLM.from_pretrained(
            "gpt2", torch_dtype=torch.float32,
        )
        self.model.eval()
        self.vocab_size = self.model.config.vocab_size
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def test_encoder_decoder_key_consistency(self):
        """Keys from generation match keys recomputed from output tokens.

        This is THE critical test: generate tokens in hash mode, then
        recompute keys from the output token sequence using the decoder's
        compute_keys_from_tokens function, and verify exact match.
        """
        context_width = 3
        cfg = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=True, context_width=context_width,
        )
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4, num_keys=16, seed=42,
            config=cfg,
        )
        codeword = [0, 1, 2, 3, 0, 1, 2, 3]
        prompt = "The quick brown fox"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]

        proc.set_trial(codeword=codeword, prompt_length=prompt_len)
        output = self.model.generate(
            **inputs,
            **ArcMarkLogitsProcessor.default_generate_kwargs(len(codeword)),
            logits_processor=[proc],
        )

        # Extract watermarked tokens (exclude prompt)
        watermarked_tokens = output[0, prompt_len:]

        # Decoder reconstructs keys from watermarked tokens only
        decoder_keys = compute_keys_from_tokens(
            secret_key=42,
            tokens=watermarked_tokens,
            context_width=context_width,
            num_keys=16,
        )

        encoder_s = proc.s_sequence
        encoder_perm = proc.perm_seeds

        assert len(decoder_keys) == len(codeword)
        for t in range(len(codeword)):
            s_idx, p_seed = decoder_keys[t]
            assert s_idx == encoder_s[t], (
                f"s_index mismatch at t={t}: decoder={s_idx}, encoder={encoder_s[t]}"
            )
            assert p_seed == encoder_perm[t], (
                f"perm_seed mismatch at t={t}: decoder={p_seed}, encoder={encoder_perm[t]}"
            )

    def test_encoder_decoder_key_consistency_cw1(self):
        """Same consistency test with context_width=1."""
        context_width = 1
        cfg = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=True, context_width=context_width,
        )
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4, num_keys=8, seed=77,
            config=cfg,
        )
        codeword = [0, 1, 2, 3, 0, 1]
        prompt = "Hello world"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]

        proc.set_trial(codeword=codeword, prompt_length=prompt_len)
        output = self.model.generate(
            **inputs,
            **ArcMarkLogitsProcessor.default_generate_kwargs(len(codeword)),
            logits_processor=[proc],
        )

        watermarked_tokens = output[0, prompt_len:]
        decoder_keys = compute_keys_from_tokens(
            secret_key=77,
            tokens=watermarked_tokens,
            context_width=context_width,
            num_keys=8,
        )

        for t in range(len(codeword)):
            s_idx, p_seed = decoder_keys[t]
            assert s_idx == proc.s_sequence[t]
            assert p_seed == proc.perm_seeds[t]

    def test_fixed_mode_key_consistency(self):
        """In fixed mode, keys match generate_fixed_key_sequence exactly."""
        cfg = ArcMarkConfig(
            top_k=50, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        proc = ArcMarkLogitsProcessor(
            vocab_size=self.vocab_size,
            alphabet_size=4, num_keys=8, seed=55,
            config=cfg,
        )
        n_tokens = 6
        codeword = [0, 1, 2, 3, 0, 1]
        prompt = "Testing fixed mode"
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_len = inputs.input_ids.shape[1]

        proc.set_trial(codeword=codeword, prompt_length=prompt_len)
        self.model.generate(
            **inputs,
            **ArcMarkLogitsProcessor.default_generate_kwargs(n_tokens),
            logits_processor=[proc],
        )

        expected = generate_fixed_key_sequence(seed=55, length=n_tokens, num_keys=8)
        for t in range(n_tokens):
            assert proc.s_sequence[t] == expected[t][0]
            assert proc.perm_seeds[t] == expected[t][1]
