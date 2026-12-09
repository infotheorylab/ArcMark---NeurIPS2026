"""Tests for arcmark.coding — channel code interface and random linear code.

Organised into:
  - Abstract interface tests (ChannelCode ABC + utility methods)
  - RandomLinearCode build tests
  - Edge cases and error handling
  - Code properties

Run::

    pytest tests/test_coding.py -q
"""

from __future__ import annotations

import math

import pytest
import torch

from arcmark.coding import ChannelCode, RandomLinearCode


# ═══════════════════════════════════════════════════════════════════════════
# 1. TestChannelCodeInterface — abstract base class and utilities
# ═══════════════════════════════════════════════════════════════════════════


class TestChannelCodeInterface:
    """Verify the ChannelCode ABC and its concrete utility methods."""

    def test_abc_cannot_instantiate(self):
        """ChannelCode is abstract and cannot be instantiated directly."""
        with pytest.raises(TypeError):
            ChannelCode()  # type: ignore[abstract]

    def test_int_to_bits_known_values(self):
        """int_to_bits produces correct MSB-first binary representation."""
        # Build a minimal code to access the utility
        code = RandomLinearCode.build(
            num_messages=16, codeword_length=10, alphabet_size=4, seed=0,
        )
        # k_bits for M=16 is 4
        assert code.k_bits == 4

        # 0 → [0, 0, 0, 0]
        bits_0 = code.int_to_bits(0)
        assert bits_0.tolist() == [0, 0, 0, 0]

        # 5 → [0, 1, 0, 1]  (binary 0101)
        bits_5 = code.int_to_bits(5)
        assert bits_5.tolist() == [0, 1, 0, 1]

        # 15 → [1, 1, 1, 1]
        bits_15 = code.int_to_bits(15)
        assert bits_15.tolist() == [1, 1, 1, 1]

    def test_bits_to_int_roundtrip(self):
        """bits_to_int inverts int_to_bits for all message indices."""
        code = RandomLinearCode.build(
            num_messages=32, codeword_length=10, alphabet_size=4, seed=0,
        )
        for m in range(32):
            bits = code.int_to_bits(m)
            assert ChannelCode.bits_to_int(bits) == m

    def test_k_bits_various_M(self):
        """k_bits = ceil(log2(max(2, M))) for various message counts."""
        cases = [
            (1, 1),    # max(2, 1) = 2, log2(2) = 1
            (2, 1),    # log2(2) = 1
            (3, 2),    # log2(3) ≈ 1.58 → ceil = 2
            (4, 2),    # log2(4) = 2
            (8, 3),    # log2(8) = 3
            (256, 8),  # log2(256) = 8
        ]
        for M, expected_k in cases:
            code = RandomLinearCode.build(
                num_messages=M, codeword_length=5, alphabet_size=max(2, M),
                seed=0,
            )
            assert code.k_bits == expected_k, (
                f"M={M}: expected k_bits={expected_k}, got {code.k_bits}"
            )

    def test_encode_bits_delegates_to_encode(self):
        """encode_bits(bits) matches encode(bits_to_int(bits))."""
        code = RandomLinearCode.build(
            num_messages=8, codeword_length=20, alphabet_size=4, seed=42,
        )
        for m in range(8):
            bits = code.int_to_bits(m)
            cw_from_bits = code.encode_bits(bits)
            cw_from_idx = code.encode(m)
            torch.testing.assert_close(cw_from_bits, cw_from_idx)


# ═══════════════════════════════════════════════════════════════════════════
# 2. TestRandomLinearCodeBuild — construction and determinism
# ═══════════════════════════════════════════════════════════════════════════


class TestRandomLinearCodeBuild:
    """Tests for RandomLinearCode.build and basic properties."""

    def test_build_deterministic(self):
        """Same arguments produce identical codebooks."""
        code1 = RandomLinearCode.build(8, 20, 4, seed=42)
        code2 = RandomLinearCode.build(8, 20, 4, seed=42)
        torch.testing.assert_close(code1.codebook, code2.codebook)
        torch.testing.assert_close(
            code1.generator_matrix, code2.generator_matrix,
        )

    def test_build_different_seed(self):
        """Different seeds produce different codebooks."""
        code1 = RandomLinearCode.build(8, 20, 4, seed=42)
        code2 = RandomLinearCode.build(8, 20, 4, seed=99)
        assert not torch.equal(code1.codebook, code2.codebook)

    def test_codebook_shape(self):
        """Codebook has shape (M, n)."""
        M, n, p = 16, 50, 8
        code = RandomLinearCode.build(M, n, p, seed=0)
        assert code.codebook.shape == (M, n)

    def test_codebook_range(self):
        """All codebook entries are in {0, ..., p-1}."""
        M, n, p = 32, 100, 8
        code = RandomLinearCode.build(M, n, p, seed=42)
        assert (code.codebook >= 0).all()
        assert (code.codebook < p).all()

    def test_encode_matches_codebook(self):
        """encode(i) returns the i-th row of the codebook."""
        code = RandomLinearCode.build(8, 20, 4, seed=42)
        for i in range(8):
            torch.testing.assert_close(code.encode(i), code.codebook[i])

    def test_unique_codewords(self):
        """All M codewords are distinct rows."""
        code = RandomLinearCode.build(16, 50, 8, seed=42)
        # Convert each row to a tuple and check uniqueness
        rows = {tuple(code.codebook[i].tolist()) for i in range(16)}
        assert len(rows) == 16

    def test_dimension_computation(self):
        """Dimension d = max(1, ceil(log_p(M))) is computed correctly."""
        cases = [
            # (M, p, expected_d)
            (1, 4, 1),      # max(1, ceil(log_4(1))) = max(1, 0) = 1
            (4, 4, 1),      # ceil(log_4(4)) = 1
            (5, 4, 2),      # ceil(log_4(5)) = ceil(1.16) = 2
            (16, 4, 2),     # ceil(log_4(16)) = 2
            (256, 256, 1),  # ceil(log_256(256)) = 1
            (8, 2, 3),      # ceil(log_2(8)) = 3
        ]
        for M, p, expected_d in cases:
            code = RandomLinearCode.build(M, 10, p, seed=0)
            assert code.dimension == expected_d, (
                f"M={M}, p={p}: expected d={expected_d}, "
                f"got {code.dimension}"
            )

    @pytest.mark.parametrize("M,n,p", [
        (8, 20, 4),
        (256, 100, 256),
        (16, 50, 8),
        (3, 10, 3),
    ])
    def test_build_various_params(self, M, n, p):
        """Build succeeds and produces valid code for diverse parameters."""
        code = RandomLinearCode.build(M, n, p, seed=42)
        assert code.num_messages == M
        assert code.codeword_length == n
        assert code.alphabet_size == p
        assert code.codebook.shape == (M, n)
        assert code.codebook.dtype == torch.long
        assert (code.codebook >= 0).all()
        assert (code.codebook < p).all()


# ═══════════════════════════════════════════════════════════════════════════
# 3. TestRandomLinearCodeEdgeCases
# ═══════════════════════════════════════════════════════════════════════════


class TestRandomLinearCodeEdgeCases:
    """Edge cases and error handling for RandomLinearCode."""

    def test_single_message(self):
        """M=1 produces a valid single-row codebook."""
        code = RandomLinearCode.build(1, 10, 4, seed=0)
        assert code.codebook.shape == (1, 10)
        assert code.num_messages == 1
        cw = code.encode(0)
        assert cw.shape == (10,)

    def test_alphabet_size_two(self):
        """Binary alphabet (p=2) works correctly."""
        code = RandomLinearCode.build(4, 20, 2, seed=42)
        assert (code.codebook >= 0).all()
        assert (code.codebook < 2).all()

    def test_large_alphabet(self):
        """Large alphabet (p=256, typical for ArcMark) works."""
        code = RandomLinearCode.build(256, 100, 256, seed=42)
        assert code.codebook.shape == (256, 100)
        assert (code.codebook < 256).all()

    def test_codeword_length_one(self):
        """n=1 edge case produces valid codebook."""
        code = RandomLinearCode.build(4, 1, 4, seed=0)
        assert code.codebook.shape == (4, 1)

    def test_invalid_num_messages(self):
        """M=0 raises ValueError."""
        with pytest.raises(ValueError, match="num_messages"):
            RandomLinearCode.build(0, 10, 4, seed=0)

    def test_invalid_codeword_length(self):
        """n=0 raises ValueError."""
        with pytest.raises(ValueError, match="codeword_length"):
            RandomLinearCode.build(8, 0, 4, seed=0)

    def test_invalid_alphabet_size(self):
        """p<2 raises ValueError."""
        with pytest.raises(ValueError, match="alphabet_size"):
            RandomLinearCode.build(8, 10, 1, seed=0)


# ═══════════════════════════════════════════════════════════════════════════
# 4. TestRandomLinearCodeProperties
# ═══════════════════════════════════════════════════════════════════════════


class TestRandomLinearCodeProperties:
    """Test property accessors and error paths."""

    def test_generator_matrix_shape(self):
        """.generator_matrix has shape (d, n)."""
        code = RandomLinearCode.build(16, 50, 4, seed=0)
        d = code.dimension
        assert code.generator_matrix.shape == (d, 50)
        assert code.generator_matrix.dtype == torch.long

    def test_message_vectors_shape(self):
        """.message_vectors has shape (M, d)."""
        code = RandomLinearCode.build(16, 50, 4, seed=0)
        d = code.dimension
        assert code.message_vectors.shape == (16, d)
        assert code.message_vectors.dtype == torch.long

    def test_encode_out_of_range_raises(self):
        """encode with invalid index raises IndexError."""
        code = RandomLinearCode.build(8, 20, 4, seed=0)
        with pytest.raises(IndexError, match="out of range"):
            code.encode(-1)
        with pytest.raises(IndexError, match="out of range"):
            code.encode(8)

    def test_int_to_bits_out_of_range_raises(self):
        """int_to_bits with invalid index raises IndexError."""
        code = RandomLinearCode.build(8, 20, 4, seed=0)
        with pytest.raises(IndexError, match="out of range"):
            code.int_to_bits(-1)
        with pytest.raises(IndexError, match="out of range"):
            code.int_to_bits(8)

    def test_seed_property(self):
        """.seed returns the seed used to build the code."""
        code = RandomLinearCode.build(8, 20, 4, seed=12345)
        assert code.seed == 12345
