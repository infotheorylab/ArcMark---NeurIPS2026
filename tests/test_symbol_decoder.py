"""Tests for arcmark.symbol_decoder — per-token angle estimation.

Organised into:
  - Deterministic tests (known inputs, hand-computed expected values)
  - Batch function tests
  - Encoder-decoder consistency tests (fixed mode and hash mode)
  - Token deletion robustness tests
  - Edge cases

Run fast tests only::

    pytest tests/test_symbol_decoder.py -m "not slow" -q

Run all tests::

    pytest tests/test_symbol_decoder.py -q
"""

from __future__ import annotations

import math

import pytest
import torch

from arcmark import geometry
from arcmark.config import ArcMarkConfig
from arcmark.keygen import (
    compute_keys_from_tokens,
    generate_fixed_key_sequence,
)
from arcmark.processor import ArcMarkLogitsProcessor
from arcmark.sinkhorn import extract_conditional, solve_arcmark_ot
from arcmark.symbol_decoder import decode_symbol_angle, decode_symbol_angles

TWO_PI = geometry.TWO_PI


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestDecodeSymbolAngle — single-position deterministic tests
# ═══════════════════════════════════════════════════════════════════════════


class TestDecodeSymbolAngle:
    """Verify the per-token angle formula against hand-computed values."""

    def test_formula_matches_manual_computation(self):
        """Result matches theta - s_angle mod 2pi computed manually."""
        V, r = 10, 4
        perm_seed = 42
        token_id = 3
        s_index = 1

        perm = geometry.random_permutation(V, seed=perm_seed)
        permuted_id = int(perm[token_id].item())
        theta = TWO_PI * permuted_id / V
        s_angle = TWO_PI * s_index / r
        expected = (theta - s_angle) % TWO_PI

        result = decode_symbol_angle(
            token_id=token_id, s_index=s_index, perm_seed=perm_seed,
            vocab_size=V, num_keys=r,
        )
        assert abs(result - expected) < 1e-12

    def test_s_index_subtraction(self):
        """Verify s_index correctly subtracts from the angle for all keys."""
        V, r = 8, 4
        perm_seed = 99
        token_id = 3

        perm = geometry.random_permutation(V, seed=perm_seed)
        permuted_id = int(perm[token_id].item())
        theta = TWO_PI * permuted_id / V

        for s_index in range(r):
            s_angle = TWO_PI * s_index / r
            expected = (theta - s_angle) % TWO_PI
            result = decode_symbol_angle(
                token_id=token_id, s_index=s_index, perm_seed=perm_seed,
                vocab_size=V, num_keys=r,
            )
            assert abs(result - expected) < 1e-12, (
                f"Mismatch at s_index={s_index}"
            )

    def test_angle_always_in_range(self):
        """Output is always in [0, 2*pi)."""
        for token_id in [0, 5, 99]:
            for s_index in [0, 3, 7]:
                angle = decode_symbol_angle(
                    token_id=token_id, s_index=s_index, perm_seed=42,
                    vocab_size=100, num_keys=8,
                )
                assert 0.0 <= angle < TWO_PI, (
                    f"Out of range: {angle} for token={token_id}, s={s_index}"
                )

    def test_different_perm_seeds_differ(self):
        """Different perm_seeds produce different angles."""
        a1 = decode_symbol_angle(
            token_id=5, s_index=0, perm_seed=42,
            vocab_size=100, num_keys=8,
        )
        a2 = decode_symbol_angle(
            token_id=5, s_index=0, perm_seed=99,
            vocab_size=100, num_keys=8,
        )
        assert a1 != a2

    def test_vocab_boundary_tokens(self):
        """Token IDs at the boundaries (0 and V-1) work correctly."""
        V = 50
        for token_id in [0, V - 1]:
            angle = decode_symbol_angle(
                token_id=token_id, s_index=0, perm_seed=42,
                vocab_size=V, num_keys=8,
            )
            assert 0.0 <= angle < TWO_PI


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestDecodeSymbolAngles — batch function
# ═══════════════════════════════════════════════════════════════════════════


class TestDecodeSymbolAngles:
    """Tests for the batch decode_symbol_angles function."""

    def test_matches_per_position_calls(self):
        """Batch output matches individual decode_symbol_angle calls."""
        tokens = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        V, r, seed = 100, 8, 42
        config = ArcMarkConfig(hash_keys=False, context_width=0)
        keys = generate_fixed_key_sequence(seed=seed, length=5, num_keys=r)

        batch_angles = decode_symbol_angles(
            tokens, vocab_size=V, num_keys=r, seed=seed, config=config,
        )

        for t in range(5):
            s_idx, ps = keys[t]
            expected = decode_symbol_angle(
                token_id=int(tokens[t].item()), s_index=s_idx,
                perm_seed=ps, vocab_size=V, num_keys=r,
            )
            assert abs(float(batch_angles[t]) - expected) < 1e-12

    def test_output_shape_and_dtype(self):
        """Output is float64 tensor of correct shape."""
        tokens = torch.tensor([1, 2, 3], dtype=torch.long)
        config = ArcMarkConfig(hash_keys=False, context_width=0)
        angles = decode_symbol_angles(
            tokens, vocab_size=50, num_keys=8, seed=42, config=config,
        )
        assert angles.shape == (3,)
        assert angles.dtype == torch.float64

    def test_explicit_key_sequence_override(self):
        """key_sequence parameter overrides config-based key generation."""
        tokens = torch.tensor([5, 10], dtype=torch.long)
        custom_keys = [(0, 100), (3, 200)]

        angles = decode_symbol_angles(
            tokens, vocab_size=50, num_keys=8, seed=42,
            key_sequence=custom_keys,
        )

        for t in range(2):
            expected = decode_symbol_angle(
                token_id=int(tokens[t].item()),
                s_index=custom_keys[t][0],
                perm_seed=custom_keys[t][1],
                vocab_size=50, num_keys=8,
            )
            assert abs(float(angles[t]) - expected) < 1e-12

    def test_key_sequence_length_mismatch_raises(self):
        """key_sequence with wrong length raises ValueError."""
        tokens = torch.tensor([1, 2, 3], dtype=torch.long)
        with pytest.raises(ValueError, match="length"):
            decode_symbol_angles(
                tokens, vocab_size=50, num_keys=8, seed=42,
                key_sequence=[(0, 1), (1, 2)],  # length 2 != 3
            )

    def test_single_token(self):
        """Single-element sequence works."""
        tokens = torch.tensor([7], dtype=torch.long)
        config = ArcMarkConfig(hash_keys=False, context_width=0)
        angles = decode_symbol_angles(
            tokens, vocab_size=50, num_keys=8, seed=42, config=config,
        )
        assert angles.shape == (1,)
        assert 0.0 <= float(angles[0]) < TWO_PI


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestEncoderDecoderConsistencyFixed — fixed key mode
# ═══════════════════════════════════════════════════════════════════════════


class TestEncoderDecoderConsistencyFixed:
    """Verify decoded angles are close to true codeword angles (fixed mode).

    The OT solver biases token sampling toward angles close to the
    channel input.  After symbol decoding, the estimated angle should
    be statistically close to the true codeword symbol angle.
    """

    @staticmethod
    def _fixed_config(**kwargs):
        defaults = dict(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def test_deterministic_two_token_distribution(self):
        """With a 2-token distribution, verify the decoded angle matches.

        When only 2 tokens have nonzero probability, the OT solver
        deterministically biases toward the token angularly closer to
        the channel input.  We verify the decoded angle is close to the
        true codeword symbol angle.
        """
        V, p, r = 20, 4, 4
        phi = 0.0
        seed = 42
        codeword_symbol = 1  # true angle = 2*pi*1/4 = pi/2

        config = self._fixed_config(top_k=V, min_tokens=2)
        key_pairs = generate_fixed_key_sequence(seed=seed, length=1, num_keys=r)
        s_index, perm_seed = key_pairs[0]

        # Build a distribution with mass on exactly 2 tokens
        probs = torch.zeros(V)
        probs[0] = 0.5
        probs[1] = 0.5

        perm = geometry.random_permutation(V, seed=perm_seed)

        ot_result = solve_arcmark_ot(
            probs,
            codeword_symbol=codeword_symbol,
            alphabet_size=p,
            num_keys=r,
            vocab_size=V,
            perm=perm,
            phi=phi,
            config=config,
        )
        cond = extract_conditional(
            ot_result.coupling, s_index, num_keys=r,
            full_vocab_size=V, token_indices=ot_result.token_indices,
        )

        # The OT conditional puts more mass on the token closer to z_t
        # Sample deterministically by taking the argmax
        sampled_token = int(cond.argmax().item())

        # Decode the symbol angle
        decoded = decode_symbol_angle(
            token_id=sampled_token, s_index=s_index, perm_seed=perm_seed,
            vocab_size=V, num_keys=r,
        )

        # True codeword symbol angle
        true_angle = (TWO_PI * codeword_symbol / p + phi) % TWO_PI

        dist = geometry.circular_dist(
            torch.tensor(decoded), torch.tensor(true_angle),
        )
        # The decoded angle should be closer to the true angle than
        # a random angle would be (expected random distance ~ pi/2)
        assert float(dist) < math.pi / 2

    def test_signal_detection_synthetic_logits(self):
        """Generate tokens with processor, decode angles, verify signal.

        Average circular distance to the true codeword symbol angles
        should be below pi/2 (significantly better than random chance).
        """
        V, p, r = 50, 4, 8
        phi = 0.0
        seed = 42
        codeword = [0, 1, 2, 3, 0, 1, 2, 3]
        n = len(codeword)

        config = self._fixed_config()
        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, phi=phi, config=config,
        )

        # Simulate generation with synthetic logits
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(123)

        for t in range(n):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[token]], dtype=torch.long),
            ], dim=1)

        tokens_tensor = torch.tensor(tokens, dtype=torch.long)

        # Decode symbol angles
        angles = decode_symbol_angles(
            tokens_tensor, vocab_size=V, num_keys=r, seed=seed,
            config=config,
        )

        # True codeword symbol angles
        true_angles = torch.tensor(
            [(TWO_PI * sym / p + phi) % TWO_PI for sym in codeword],
            dtype=torch.float64,
        )

        dists = geometry.circular_dist(angles, true_angles)
        avg_dist = float(dists.mean())
        assert avg_dist < math.pi / 2, (
            f"Average distance {avg_dist:.4f} >= pi/2; "
            f"watermark signal not detected"
        )

    def test_key_consistency_fixed_mode(self):
        """Keys from fixed mode match between config-path and explicit-path."""
        V, r, seed = 50, 8, 42
        n = 5
        config = self._fixed_config()
        tokens = torch.tensor([10, 20, 30, 40, 49], dtype=torch.long)
        encoder_keys = generate_fixed_key_sequence(seed=seed, length=n, num_keys=r)

        angles_config = decode_symbol_angles(
            tokens, vocab_size=V, num_keys=r, seed=seed, config=config,
        )
        angles_explicit = decode_symbol_angles(
            tokens, vocab_size=V, num_keys=r, seed=seed,
            key_sequence=encoder_keys,
        )
        torch.testing.assert_close(angles_config, angles_explicit)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestEncoderDecoderConsistencyHash — hash key mode
# ═══════════════════════════════════════════════════════════════════════════


class TestEncoderDecoderConsistencyHash:
    """Verify key reconstruction in hash mode matches encoder's keys."""

    @staticmethod
    def _hash_config(**kwargs):
        defaults = dict(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        defaults.update(kwargs)
        return ArcMarkConfig(**defaults)

    def test_hash_angles_match_explicit_encoder_keys(self):
        """Hash-mode decoding produces same angles as explicit encoder keys.

        Generate tokens, record encoder keys, then verify that
        decode_symbol_angles in hash mode reproduces the same angles
        as passing the encoder's keys explicitly.
        """
        V, p, r = 50, 4, 8
        seed = 42
        codeword = [0, 1, 2, 3, 0]
        n = len(codeword)
        config = self._hash_config()

        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, config=config,
        )

        # Generate tokens
        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(456)

        for t in range(n):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[token]], dtype=torch.long),
            ], dim=1)

        tokens_tensor = torch.tensor(tokens, dtype=torch.long)

        # Decode via hash mode
        angles_hash = decode_symbol_angles(
            tokens_tensor, vocab_size=V, num_keys=r, seed=seed,
            config=config,
        )

        # Decode via explicit encoder keys
        encoder_keys = list(zip(proc.s_sequence, proc.perm_seeds))
        angles_explicit = decode_symbol_angles(
            tokens_tensor, vocab_size=V, num_keys=r, seed=seed,
            key_sequence=encoder_keys,
        )

        torch.testing.assert_close(angles_hash, angles_explicit)

    def test_reconstructed_keys_match_encoder(self):
        """Verify compute_keys_from_tokens matches encoder's recorded keys."""
        V, p, r = 50, 4, 8
        seed = 77
        context_width = 2
        codeword = [0, 1, 2, 3]
        n = len(codeword)
        config = self._hash_config(context_width=context_width)

        proc = ArcMarkLogitsProcessor(
            vocab_size=V, alphabet_size=p, num_keys=r,
            seed=seed, config=config,
        )

        proc.set_trial(codeword=codeword, prompt_length=5)
        input_ids = torch.zeros(1, 5, dtype=torch.long)
        tokens = []
        torch.manual_seed(789)

        for t in range(n):
            logits = torch.randn(1, V)
            out = proc(input_ids, logits)
            probs = torch.softmax(out[0], dim=-1)
            token = int(torch.multinomial(probs, 1).item())
            tokens.append(token)
            input_ids = torch.cat([
                input_ids,
                torch.tensor([[token]], dtype=torch.long),
            ], dim=1)

        tokens_tensor = torch.tensor(tokens, dtype=torch.long)

        # Reconstruct keys from tokens (decoder side)
        decoder_keys = compute_keys_from_tokens(
            secret_key=seed, tokens=tokens_tensor,
            context_width=context_width, num_keys=r,
        )

        # Compare against encoder's recorded keys
        for t in range(n):
            s_idx, p_seed = decoder_keys[t]
            assert s_idx == proc.s_sequence[t], (
                f"s_index mismatch at t={t}"
            )
            assert p_seed == proc.perm_seeds[t], (
                f"perm_seed mismatch at t={t}"
            )


# ═══════════════════════════════════════════════════════════════════════════
# 5. TestTokenDeletion — robustness under token deletion
# ═══════════════════════════════════════════════════════════════════════════


class TestTokenDeletion:
    """Test decoder behaviour when tokens are deleted from the sequence."""

    def test_hash_mode_pre_deletion_positions_survive(self):
        """In hash mode, deleting a token corrupts subsequent positions
        but leaves earlier positions intact.

        With context_width=2, positions whose context window doesn't
        include the deletion point should decode identically.
        """
        V, r, seed = 50, 8, 42
        config = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=True, context_width=2,
        )

        tokens_full = torch.tensor([10, 20, 30, 40, 49], dtype=torch.long)
        angles_full = decode_symbol_angles(
            tokens_full, vocab_size=V, num_keys=r, seed=seed, config=config,
        )

        # Delete token at position 2 (value 30)
        tokens_deleted = torch.tensor([10, 20, 40, 49], dtype=torch.long)
        angles_deleted = decode_symbol_angles(
            tokens_deleted, vocab_size=V, num_keys=r, seed=seed, config=config,
        )

        # Position 0: context = (0, 0) in both → same
        torch.testing.assert_close(angles_deleted[0], angles_full[0])
        # Position 1: context = (0, 10) in both → same
        torch.testing.assert_close(angles_deleted[1], angles_full[1])

        # Position 2 in deleted (token=40) vs position 3 in full (token=40):
        # Contexts differ: deleted has (10, 20), full has (20, 30)
        # So the angles should differ (different keys)
        assert not torch.allclose(
            angles_deleted[2].unsqueeze(0),
            angles_full[3].unsqueeze(0),
            atol=1e-6,
        )

    def test_fixed_mode_explicit_keys_survive_deletion(self):
        """In fixed mode with explicit original keys, surviving positions
        decode identically to the original undamaged sequence.
        """
        V, r, seed = 50, 8, 42
        config = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=False, context_width=0,
        )

        tokens_full = torch.tensor([10, 20, 30, 40, 49], dtype=torch.long)
        keys_full = generate_fixed_key_sequence(seed=seed, length=5, num_keys=r)

        angles_full = decode_symbol_angles(
            tokens_full, vocab_size=V, num_keys=r, seed=seed, config=config,
        )

        # Delete token at position 2, keep original keys for survivors
        tokens_deleted = torch.tensor([10, 20, 40, 49], dtype=torch.long)
        keys_kept = [keys_full[0], keys_full[1], keys_full[3], keys_full[4]]

        angles_explicit = decode_symbol_angles(
            tokens_deleted, vocab_size=V, num_keys=r, seed=seed,
            key_sequence=keys_kept,
        )

        # Each surviving position should match the original
        torch.testing.assert_close(angles_explicit[0], angles_full[0])
        torch.testing.assert_close(angles_explicit[1], angles_full[1])
        torch.testing.assert_close(angles_explicit[2], angles_full[3])
        torch.testing.assert_close(angles_explicit[3], angles_full[4])


# ═══════════════════════════════════════════════════════════════════════════
# 6. TestEdgeCases
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """Edge cases for the symbol decoder."""

    def test_single_token_hash_mode(self):
        """Single token works in hash mode (context is all-zero-padded)."""
        tokens = torch.tensor([42], dtype=torch.long)
        config = ArcMarkConfig(
            top_k=20, sinkhorn_reg=0.05,
            hash_keys=True, context_width=3,
        )
        angles = decode_symbol_angles(
            tokens, vocab_size=100, num_keys=8, seed=42, config=config,
        )
        assert angles.shape == (1,)
        assert 0.0 <= float(angles[0]) < TWO_PI

    def test_empty_tokens_returns_empty(self):
        """Empty token sequence returns empty angle tensor."""
        tokens = torch.tensor([], dtype=torch.long)
        config = ArcMarkConfig(hash_keys=False, context_width=0)
        angles = decode_symbol_angles(
            tokens, vocab_size=100, num_keys=8, seed=42, config=config,
        )
        assert angles.shape == (0,)
        assert angles.dtype == torch.float64

    def test_large_vocab_no_overflow(self):
        """GPT-2-scale vocabulary (50257) doesn't cause overflow."""
        V = 50257
        tokens = torch.tensor([0, 1, 50256], dtype=torch.long)
        config = ArcMarkConfig(hash_keys=False, context_width=0)
        angles = decode_symbol_angles(
            tokens, vocab_size=V, num_keys=256, seed=42, config=config,
        )
        assert (angles >= 0).all()
        assert (angles < TWO_PI).all()

    def test_num_keys_one(self):
        """With r=1, s_angle = 0 so c_hat = theta (no subtraction)."""
        V = 50
        token_id = 5
        perm_seed = 42

        angle = decode_symbol_angle(
            token_id=token_id, s_index=0, perm_seed=perm_seed,
            vocab_size=V, num_keys=1,
        )

        perm = geometry.random_permutation(V, seed=perm_seed)
        expected = (TWO_PI * float(perm[token_id].item()) / V) % TWO_PI
        assert abs(angle - expected) < 1e-12
