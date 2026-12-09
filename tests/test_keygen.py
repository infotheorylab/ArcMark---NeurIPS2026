"""Tests for arcmark.keygen — hash-based and fixed key generation."""

from __future__ import annotations

import torch
import pytest

from arcmark.keygen import (
    _hash_context,
    compute_key,
    compute_keys_from_tokens,
    generate_fixed_key_sequence,
)


# ═══════════════════════════════════════════════════════════════════════════
# _hash_context
# ═══════════════════════════════════════════════════════════════════════════


class TestHashContext:
    """Tests for the internal SHA-256 hash function."""

    def test_determinism(self):
        d1 = _hash_context(42, (100, 200, 300))
        d2 = _hash_context(42, (100, 200, 300))
        assert d1 == d2

    def test_different_secret_key(self):
        d1 = _hash_context(42, (100, 200, 300))
        d2 = _hash_context(99, (100, 200, 300))
        assert d1 != d2

    def test_different_context(self):
        d1 = _hash_context(42, (100, 200, 300))
        d2 = _hash_context(42, (100, 200, 301))
        assert d1 != d2

    def test_different_token_order(self):
        d1 = _hash_context(42, (1, 2, 3))
        d2 = _hash_context(42, (3, 2, 1))
        assert d1 != d2

    def test_empty_context(self):
        d = _hash_context(42, ())
        assert isinstance(d, bytes)
        assert len(d) == 32

    def test_digest_length(self):
        d = _hash_context(0, (1, 2, 3, 4, 5))
        assert len(d) == 32

    def test_known_value_regression(self):
        """Hardcoded SHA-256 output to catch cross-platform drift."""
        d = _hash_context(secret_key=42, context_tokens=(100, 200, 300))
        assert d.hex() == (
            "e9cd836c99cb987ce220e6fe2b17eeb274b2e8671b14b32889710c37d8ec4d19"
        )


# ═══════════════════════════════════════════════════════════════════════════
# compute_key
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeKey:
    """Tests for single-position key derivation."""

    @pytest.mark.parametrize("num_keys", [1, 2, 8, 16, 256])
    def test_s_index_range(self, num_keys):
        for secret in range(50):
            s, _ = compute_key(secret, (1, 2, 3), num_keys)
            assert 0 <= s < num_keys

    def test_determinism(self):
        k1 = compute_key(42, (10, 20, 30), 16)
        k2 = compute_key(42, (10, 20, 30), 16)
        assert k1 == k2

    def test_different_context_different_keys(self):
        k1 = compute_key(42, (10, 20, 30), 16)
        k2 = compute_key(42, (10, 20, 31), 16)
        assert k1 != k2

    def test_different_secret_different_keys(self):
        k1 = compute_key(42, (10, 20, 30), 16)
        k2 = compute_key(43, (10, 20, 30), 16)
        assert k1 != k2

    def test_approximately_uniform(self):
        """Over many random contexts, s_index should be ~uniform."""
        num_keys = 8
        counts = [0] * num_keys
        n_samples = 4000
        for i in range(n_samples):
            ctx = (i * 7 + 3, i * 13 + 7, i * 19 + 11)
            s, _ = compute_key(42, ctx, num_keys)
            counts[s] += 1

        expected = n_samples / num_keys
        for c in counts:
            assert abs(c - expected) < 0.15 * n_samples, (
                f"s_index distribution too skewed: {counts}"
            )

    def test_perm_seed_is_int(self):
        _, perm_seed = compute_key(42, (1, 2, 3), 16)
        assert isinstance(perm_seed, int)

    def test_s_index_is_int(self):
        s_index, _ = compute_key(42, (1, 2, 3), 16)
        assert isinstance(s_index, int)


# ═══════════════════════════════════════════════════════════════════════════
# compute_keys_from_tokens
# ═══════════════════════════════════════════════════════════════════════════


class TestComputeKeysFromTokens:
    """Tests for the batch decoder-side key reconstruction."""

    def test_matches_per_position_calls(self):
        """Batch function matches individual compute_key calls."""
        tokens = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        cw = 3
        num_keys = 16
        secret = 42

        batch = compute_keys_from_tokens(secret, tokens, cw, num_keys)
        tlist = tokens.tolist()

        for t in range(len(tlist)):
            raw = tlist[max(0, t - cw) : t]
            padded = tuple([0] * (cw - len(raw)) + raw)
            expected = compute_key(secret, padded, num_keys)
            assert batch[t] == expected, f"Mismatch at t={t}"

    def test_zero_padding_early_positions(self):
        """Verify zero-padding convention for t < context_width."""
        tokens = torch.tensor([10, 20, 30, 40], dtype=torch.long)
        cw = 3
        secret = 42
        num_keys = 16

        keys = compute_keys_from_tokens(secret, tokens, cw, num_keys)

        # t=0: context = (0, 0, 0)
        assert keys[0] == compute_key(secret, (0, 0, 0), num_keys)
        # t=1: context = (0, 0, 10)
        assert keys[1] == compute_key(secret, (0, 0, 10), num_keys)
        # t=2: context = (0, 10, 20)
        assert keys[2] == compute_key(secret, (0, 10, 20), num_keys)
        # t=3: context = (10, 20, 30)
        assert keys[3] == compute_key(secret, (10, 20, 30), num_keys)

    @pytest.mark.parametrize("cw", [1, 2, 5])
    def test_various_context_widths(self, cw):
        tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        keys = compute_keys_from_tokens(42, tokens, cw, 16)

        tlist = tokens.tolist()
        for t in range(len(tlist)):
            raw = tlist[max(0, t - cw) : t]
            padded = tuple([0] * (cw - len(raw)) + raw)
            assert keys[t] == compute_key(42, padded, 16)

    def test_length_matches_tokens(self):
        tokens = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        keys = compute_keys_from_tokens(42, tokens, 3, 16)
        assert len(keys) == len(tokens)

    def test_empty_tokens(self):
        tokens = torch.tensor([], dtype=torch.long)
        keys = compute_keys_from_tokens(42, tokens, 3, 16)
        assert keys == []

    def test_different_context_width_different_keys(self):
        """Changing context_width changes at least some keys."""
        tokens = torch.tensor([10, 20, 30, 40, 50], dtype=torch.long)
        keys_cw1 = compute_keys_from_tokens(42, tokens, 1, 16)
        keys_cw3 = compute_keys_from_tokens(42, tokens, 3, 16)
        # At t=0, both are zero-padded but to different widths, so
        # they should differ. Also later positions differ.
        assert keys_cw1 != keys_cw3


# ═══════════════════════════════════════════════════════════════════════════
# generate_fixed_key_sequence
# ═══════════════════════════════════════════════════════════════════════════


class TestGenerateFixedKeySequence:
    """Tests for the context-independent (debug) key generator."""

    def test_determinism(self):
        k1 = generate_fixed_key_sequence(seed=42, length=10, num_keys=16)
        k2 = generate_fixed_key_sequence(seed=42, length=10, num_keys=16)
        assert k1 == k2

    def test_different_seed(self):
        k1 = generate_fixed_key_sequence(seed=42, length=10, num_keys=16)
        k2 = generate_fixed_key_sequence(seed=99, length=10, num_keys=16)
        assert k1 != k2

    def test_s_index_range(self):
        num_keys = 8
        pairs = generate_fixed_key_sequence(seed=0, length=200, num_keys=num_keys)
        for s, _ in pairs:
            assert 0 <= s < num_keys

    def test_length(self):
        pairs = generate_fixed_key_sequence(seed=42, length=7, num_keys=16)
        assert len(pairs) == 7

    def test_approximately_uniform(self):
        num_keys = 8
        n = 4000
        pairs = generate_fixed_key_sequence(seed=123, length=n, num_keys=num_keys)
        counts = [0] * num_keys
        for s, _ in pairs:
            counts[s] += 1

        expected = n / num_keys
        for c in counts:
            assert abs(c - expected) < 0.15 * n, (
                f"s_index distribution too skewed: {counts}"
            )

    def test_returns_list_of_tuples(self):
        pairs = generate_fixed_key_sequence(seed=42, length=5, num_keys=8)
        assert isinstance(pairs, list)
        for pair in pairs:
            assert isinstance(pair, tuple)
            assert len(pair) == 2
            s, p = pair
            assert isinstance(s, int)
            assert isinstance(p, int)
