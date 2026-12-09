"""Unit tests for arcmark.sinkhorn.

Covers all public functions: solve_ot, extract_conditional, restrict_vocab,
solve_arcmark_ot, plus CVXPY gold-standard comparisons and permutation
integration tests.
"""

import math

import numpy as np
import pytest
import torch
from torch import Tensor

from arcmark import geometry
from arcmark.sinkhorn import (
    ArcMarkOTResult,
    extract_conditional,
    restrict_vocab,
    solve_arcmark_ot,
    solve_ot,
)

PI = math.pi
TWO_PI = 2.0 * math.pi


# ── helpers ────────────────────────────────────────────────────────────────


def _close(a: Tensor, b: Tensor, *, atol: float = 1e-5) -> None:
    torch.testing.assert_close(a, b, atol=atol, rtol=1e-5)


def _random_distribution(n: int, rng: np.random.Generator) -> Tensor:
    """Sample a random probability distribution of length n."""
    raw = rng.dirichlet(np.ones(n))
    return torch.tensor(raw, dtype=torch.float64)


def _random_cost(m: int, n: int, rng: np.random.Generator) -> Tensor:
    """Random non-negative cost matrix."""
    return torch.tensor(rng.random((m, n)), dtype=torch.float64)


# ── CVXPY gold standard ───────────────────────────────────────────────────


def _solve_ot_cvxpy(
    a: np.ndarray, b: np.ndarray, C: np.ndarray, reg: float,
) -> np.ndarray:
    """Solve entropic OT with CVXPY as a gold standard.

    Minimises  <C, gamma>  -  reg * sum(entr(gamma))
    where  entr(x) = -x*log(x),  so the full objective is
           <C, gamma>  +  reg * sum(gamma * log(gamma)).

    This matches POT's ``ot.sinkhorn`` formulation.
    """
    import cvxpy as cp

    m, n = C.shape
    gamma = cp.Variable((m, n), nonneg=True)
    objective = cp.Minimize(
        cp.sum(cp.multiply(C, gamma)) - reg * cp.sum(cp.entr(gamma))
    )
    constraints = [
        cp.sum(gamma, axis=1) == a,
        cp.sum(gamma, axis=0) == b,
    ]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.SCS, eps=1e-9, max_iters=50000)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        pytest.skip(f"CVXPY solver status: {prob.status}")
    return gamma.value


# ═══════════════════════════════════════════════════════════════════════════
# TestSolveOt — Core solver
# ═══════════════════════════════════════════════════════════════════════════


class TestSolveOt:

    def test_shape(self):
        m, n = 6, 10
        a = torch.ones(m, dtype=torch.float64) / m
        b = torch.ones(n, dtype=torch.float64) / n
        C = torch.rand(m, n, dtype=torch.float64)
        gamma = solve_ot(a, b, C, reg=0.1)
        assert gamma.shape == (m, n)

    def test_non_negative(self):
        rng = np.random.default_rng(0)
        a = _random_distribution(8, rng)
        b = _random_distribution(12, rng)
        C = _random_cost(8, 12, rng)
        gamma = solve_ot(a, b, C, reg=0.05)
        assert (gamma >= -1e-10).all()

    def test_marginal_constraints(self):
        rng = np.random.default_rng(1)
        a = _random_distribution(8, rng)
        b = _random_distribution(12, rng)
        C = _random_cost(8, 12, rng)
        gamma = solve_ot(a, b, C, reg=0.05)
        _close(gamma.sum(dim=1), a, atol=1e-4)
        _close(gamma.sum(dim=0), b, atol=1e-4)

    def test_non_uniform_source(self):
        """Works when source marginal is non-uniform."""
        rng = np.random.default_rng(2)
        a = _random_distribution(5, rng)
        b = _random_distribution(7, rng)
        C = _random_cost(5, 7, rng)
        gamma = solve_ot(a, b, C, reg=0.1)
        _close(gamma.sum(dim=1), a, atol=1e-4)
        _close(gamma.sum(dim=0), b, atol=1e-4)

    def test_reg_effect(self):
        """Larger reg -> higher entropy (more spread) coupling."""
        rng = np.random.default_rng(3)
        a = _random_distribution(6, rng)
        b = _random_distribution(8, rng)
        C = _random_cost(6, 8, rng)

        gamma_small = solve_ot(a, b, C, reg=0.01)
        gamma_large = solve_ot(a, b, C, reg=1.0)

        def entropy(g: Tensor) -> float:
            g_pos = g[g > 1e-30]
            return -float((g_pos * g_pos.log()).sum())

        assert entropy(gamma_large) > entropy(gamma_small)

    def test_dtype_preserved(self):
        a = torch.ones(4, dtype=torch.float32) / 4
        b = torch.ones(6, dtype=torch.float32) / 6
        C = torch.rand(4, 6, dtype=torch.float32)
        gamma = solve_ot(a, b, C, reg=0.1)
        assert gamma.dtype == torch.float32

    def test_invalid_reg_raises(self):
        a = torch.ones(3) / 3
        b = torch.ones(4) / 4
        C = torch.rand(3, 4)
        with pytest.raises(ValueError, match="reg must be > 0"):
            solve_ot(a, b, C, reg=0.0)
        with pytest.raises(ValueError, match="reg must be > 0"):
            solve_ot(a, b, C, reg=-0.1)

    def test_invalid_shapes_raises(self):
        a = torch.ones(3) / 3
        b = torch.ones(4) / 4
        C = torch.rand(5, 4)  # mismatch with a
        with pytest.raises(ValueError, match="p_source length"):
            solve_ot(a, b, C, reg=0.1)

    def test_invalid_marginal_sum_raises(self):
        a = torch.ones(3)  # sums to 3, not 1
        b = torch.ones(4) / 4
        C = torch.rand(3, 4)
        with pytest.raises(ValueError, match="p_source sums to"):
            solve_ot(a, b, C, reg=0.1)


# ═══════════════════════════════════════════════════════════════════════════
# TestExtractConditional
# ═══════════════════════════════════════════════════════════════════════════


class TestExtractConditional:

    def _make_coupling(self):
        """Uniform coupling: gamma[i,j] = 1/(r*n)."""
        r, n = 4, 8
        gamma = torch.ones(r, n, dtype=torch.float64) / (r * n)
        return gamma

    def test_sums_to_one(self):
        gamma = self._make_coupling()
        for s in range(gamma.shape[0]):
            cond = extract_conditional(gamma, s)
            assert abs(float(cond.sum()) - 1.0) < 1e-6

    def test_shape_restricted(self):
        gamma = self._make_coupling()
        cond = extract_conditional(gamma, 0)
        assert cond.shape == (gamma.shape[1],)

    def test_shape_full_vocab(self):
        r, n_sel = 4, 8
        V = 100
        gamma = torch.ones(r, n_sel, dtype=torch.float64) / (r * n_sel)
        indices = torch.arange(0, n_sel * 2, 2, dtype=torch.long)  # even positions
        cond = extract_conditional(
            gamma, 0, full_vocab_size=V, token_indices=indices,
        )
        assert cond.shape == (V,)

    def test_scatter_positions(self):
        r, n_sel = 4, 5
        V = 20
        gamma = torch.ones(r, n_sel, dtype=torch.float64) / (r * n_sel)
        indices = torch.tensor([2, 5, 8, 11, 14], dtype=torch.long)
        cond = extract_conditional(
            gamma, 0, full_vocab_size=V, token_indices=indices,
        )
        # non-zero only at specified positions
        for i in range(V):
            if i in [2, 5, 8, 11, 14]:
                assert cond[i] > 0
            else:
                assert cond[i] == 0.0

    def test_uniform_coupling(self):
        """Uniform coupling -> uniform conditional."""
        r, n = 6, 10
        gamma = torch.ones(r, n, dtype=torch.float64) / (r * n)
        cond = extract_conditional(gamma, 0)
        expected = torch.ones(n, dtype=torch.float64) / n
        _close(cond, expected)

    def test_known_coupling(self):
        """Hand-crafted coupling with known conditional."""
        # r=2, n=3; row 0 has all mass on column 1
        gamma = torch.tensor(
            [[0.0, 0.5, 0.0],
             [1.0 / 6, 0.0, 1.0 / 3]],
            dtype=torch.float64,
        )
        # P*(x|s=0) = 2 * gamma[0,:] = [0, 1, 0]
        cond = extract_conditional(gamma, 0, num_keys=2)
        assert float(cond[1]) == pytest.approx(1.0, abs=1e-6)
        assert float(cond[0]) == pytest.approx(0.0, abs=1e-6)
        assert float(cond[2]) == pytest.approx(0.0, abs=1e-6)

    def test_out_of_range_raises(self):
        gamma = torch.ones(4, 8, dtype=torch.float64) / 32
        with pytest.raises(IndexError, match="s_index=4 out of range"):
            extract_conditional(gamma, 4)
        with pytest.raises(IndexError, match="s_index=-1 out of range"):
            extract_conditional(gamma, -1)

    def test_missing_token_indices_raises(self):
        gamma = torch.ones(4, 8, dtype=torch.float64) / 32
        with pytest.raises(ValueError, match="token_indices is required"):
            extract_conditional(gamma, 0, full_vocab_size=100)


# ═══════════════════════════════════════════════════════════════════════════
# TestRestrictVocab
# ═══════════════════════════════════════════════════════════════════════════


class TestRestrictVocab:

    def _make_probs(self, V: int = 50) -> Tensor:
        rng = np.random.default_rng(42)
        raw = rng.dirichlet(np.ones(V))
        return torch.tensor(raw, dtype=torch.float64)

    def test_top_k_count(self):
        probs = self._make_probs(50)
        indices, rp = restrict_vocab(probs, top_k=10)
        assert len(indices) == 10
        assert len(rp) == 10

    def test_top_k_sorted(self):
        """Returned indices are sorted by descending probability."""
        probs = self._make_probs(50)
        indices, rp = restrict_vocab(probs, top_k=15)
        # rp should be non-increasing
        diffs = rp[1:] - rp[:-1]
        assert (diffs <= 1e-10).all()

    def test_renormalization(self):
        probs = self._make_probs(50)
        _, rp = restrict_vocab(probs, top_k=10)
        assert abs(float(rp.sum()) - 1.0) < 1e-6

    def test_top_p_cumulative(self):
        """Nucleus set has cumulative mass >= top_p."""
        probs = self._make_probs(50)
        indices, rp = restrict_vocab(probs, top_p=0.9)
        # the *original* probs at these indices should sum to >= 0.9
        original_mass = probs[indices].sum()
        assert float(original_mass) >= 0.9 - 1e-6

    def test_top_p_minimal(self):
        """The set is the smallest achieving the threshold."""
        probs = self._make_probs(50)
        indices, _ = restrict_vocab(probs, top_p=0.9)
        # removing the last element should drop below threshold
        if len(indices) > 2:  # can only test if more than min_tokens
            smaller_mass = probs[indices[:-1]].sum()
            assert float(smaller_mass) < 0.9 + 1e-6

    def test_both_top_k_and_top_p(self):
        """top_k applied first, then top_p within."""
        probs = self._make_probs(50)
        indices_kp, _ = restrict_vocab(probs, top_k=20, top_p=0.5)
        # must be <= 20
        assert len(indices_kp) <= 20
        # must have cumulative mass >= 0.5 (from the top-20 probs)
        # (unless all 20 tokens have less than 0.5 mass, in which
        # case all 20 are kept)

    def test_no_restriction(self):
        probs = self._make_probs(30)
        indices, rp = restrict_vocab(probs)
        assert len(indices) == 30

    def test_min_tokens(self):
        """Always at least min_tokens returned."""
        # create a distribution where one token has almost all mass
        probs = torch.zeros(50, dtype=torch.float64)
        probs[0] = 0.999
        probs[1:] = 0.001 / 49
        indices, _ = restrict_vocab(probs, top_p=0.99, min_tokens=5)
        assert len(indices) >= 5

    def test_top_k_respects_min_tokens(self):
        probs = self._make_probs(50)
        indices, _ = restrict_vocab(probs, top_k=1, min_tokens=3)
        assert len(indices) >= 3

    def test_full_vocab_when_top_k_exceeds(self):
        probs = self._make_probs(10)
        indices, _ = restrict_vocab(probs, top_k=100)
        assert len(indices) == 10

    def test_all_zeros_raises(self):
        probs = torch.zeros(10, dtype=torch.float64)
        with pytest.raises(ValueError, match="All probabilities are zero"):
            restrict_vocab(probs, top_k=5)

    def test_not_1d_raises(self):
        probs = torch.rand(3, 4, dtype=torch.float64)
        with pytest.raises(ValueError, match="Expected 1-D"):
            restrict_vocab(probs, top_k=2)


# ═══════════════════════════════════════════════════════════════════════════
# TestSolveArcmarkOt
# ═══════════════════════════════════════════════════════════════════════════


class TestSolveArcmarkOt:

    def _make_probs(self, V: int = 100) -> Tensor:
        rng = np.random.default_rng(7)
        return torch.tensor(rng.dirichlet(np.ones(V)), dtype=torch.float64)

    def test_result_type(self):
        probs = self._make_probs(100)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=100,
            top_k=20,
            reg=0.1,
        )
        assert isinstance(result, ArcMarkOTResult)

    def test_coupling_shape(self):
        probs = self._make_probs(100)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=1,
            alphabet_size=4,
            num_keys=8,
            vocab_size=100,
            top_k=20,
            reg=0.1,
        )
        assert result.coupling.shape == (8, 20)
        assert result.token_indices.shape == (20,)
        assert result.token_probs.shape == (20,)
        assert result.cost_matrix.shape == (8, 20)

    def test_marginal_constraints(self):
        probs = self._make_probs(100)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=2,
            alphabet_size=4,
            num_keys=8,
            vocab_size=100,
            top_k=30,
            reg=0.05,
        )
        gamma = result.coupling
        p_s = torch.full((8,), 1.0 / 8, dtype=torch.float64)
        _close(gamma.sum(dim=1), p_s, atol=1e-4)
        _close(gamma.sum(dim=0), result.token_probs, atol=1e-4)

    def test_with_permutation(self):
        """Permutation changes the coupling."""
        probs = self._make_probs(50)
        perm = geometry.random_permutation(50, seed=42)

        result_perm = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm,
            top_k=15,
            reg=0.05,
        )
        result_noperm = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=None,
            top_k=15,
            reg=0.05,
        )
        # couplings should differ (with very high probability)
        assert not torch.allclose(
            result_perm.coupling, result_noperm.coupling, atol=1e-6,
        )

    def test_without_permutation(self):
        """Works when perm is None (identity assumed)."""
        probs = self._make_probs(50)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=None,
            top_k=10,
            reg=0.1,
        )
        assert result.coupling.shape == (8, 10)

    def test_top_k_restricts(self):
        probs = self._make_probs(100)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=100,
            top_k=25,
            reg=0.1,
        )
        assert result.coupling.shape[1] == 25

    def test_different_symbols(self):
        """Different codeword symbols produce different couplings."""
        probs = self._make_probs(50)
        r0 = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=8,
            num_keys=8,
            vocab_size=50,
            top_k=15,
            reg=0.05,
        )
        r1 = solve_arcmark_ot(
            probs,
            codeword_symbol=3,
            alphabet_size=8,
            num_keys=8,
            vocab_size=50,
            top_k=15,
            reg=0.05,
        )
        assert not torch.allclose(r0.coupling, r1.coupling, atol=1e-6)

    def test_distortion_free(self):
        """E_S[P*(X|S)] ≈ P_X — the distortion-free marginal property."""
        probs = self._make_probs(50)
        num_keys = 16
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=num_keys,
            vocab_size=50,
            top_k=20,
            reg=0.05,
        )
        # average conditional over all s values
        avg_cond = torch.zeros(result.coupling.shape[1], dtype=torch.float64)
        for s in range(num_keys):
            avg_cond += extract_conditional(result.coupling, s)
        avg_cond /= num_keys
        # should equal the target marginal (restricted probs)
        _close(avg_cond, result.token_probs, atol=1e-4)

    def test_invalid_symbol_raises(self):
        probs = self._make_probs(50)
        with pytest.raises(ValueError, match="codeword_symbol=4 out of range"):
            solve_arcmark_ot(
                probs,
                codeword_symbol=4,
                alphabet_size=4,
                num_keys=8,
                vocab_size=50,
                reg=0.1,
            )


# ═══════════════════════════════════════════════════════════════════════════
# TestPermutationIntegration
# ═══════════════════════════════════════════════════════════════════════════


class TestPermutationIntegration:

    def test_same_seed_determinism(self):
        """Same seed -> identical OT result."""
        probs = _random_distribution(50, np.random.default_rng(10))
        perm1 = geometry.random_permutation(50, seed=99)
        perm2 = geometry.random_permutation(50, seed=99)

        r1 = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm1,
            top_k=15,
            reg=0.05,
        )
        r2 = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm2,
            top_k=15,
            reg=0.05,
        )
        _close(r1.coupling, r2.coupling)

    def test_inverse_roundtrip(self):
        """perm[inv_perm] = identity."""
        N = 200
        perm = geometry.random_permutation(N, seed=42)
        inv_perm = torch.argsort(perm)
        roundtrip = perm[inv_perm]
        assert torch.equal(roundtrip, torch.arange(N))

    def test_inverse_roundtrip_other_direction(self):
        """inv_perm[perm] = identity."""
        N = 200
        perm = geometry.random_permutation(N, seed=42)
        inv_perm = torch.argsort(perm)
        roundtrip = inv_perm[perm]
        assert torch.equal(roundtrip, torch.arange(N))

    def test_perm_preserves_marginals(self):
        """Marginal constraints hold with permutation."""
        probs = _random_distribution(50, np.random.default_rng(20))
        perm = geometry.random_permutation(50, seed=77)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=1,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm,
            top_k=20,
            reg=0.05,
        )
        gamma = result.coupling
        p_s = torch.full((8,), 1.0 / 8, dtype=torch.float64)
        _close(gamma.sum(dim=1), p_s, atol=1e-4)
        _close(gamma.sum(dim=0), result.token_probs, atol=1e-4)

    def test_different_perm_different_coupling(self):
        """Different permutation seeds -> different couplings."""
        probs = _random_distribution(50, np.random.default_rng(30))
        perm_a = geometry.random_permutation(50, seed=1)
        perm_b = geometry.random_permutation(50, seed=2)

        r_a = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm_a,
            top_k=15,
            reg=0.05,
        )
        r_b = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            perm=perm_b,
            top_k=15,
            reg=0.05,
        )
        assert not torch.allclose(r_a.coupling, r_b.coupling, atol=1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# TestCVXPYGoldStandard — Parametrised comparison
# ═══════════════════════════════════════════════════════════════════════════


class TestCVXPYGoldStandard:

    @pytest.mark.parametrize("reg", [0.01, 0.05, 0.1, 0.5])
    def test_small_problem(self, reg: float):
        """5 tokens, 4 keys — compare solve_ot against CVXPY."""
        rng = np.random.default_rng(100)
        m, n = 4, 5
        a = rng.dirichlet(np.ones(m))
        b = rng.dirichlet(np.ones(n))
        C = rng.random((m, n))

        gamma_ours = solve_ot(
            torch.tensor(a, dtype=torch.float64),
            torch.tensor(b, dtype=torch.float64),
            torch.tensor(C, dtype=torch.float64),
            reg=reg,
        ).numpy()

        gamma_cvxpy = _solve_ot_cvxpy(a, b, C, reg)

        atol = 1e-4 if reg >= 0.05 else 2e-3
        np.testing.assert_allclose(gamma_ours, gamma_cvxpy, atol=atol, rtol=1e-3)

    @pytest.mark.parametrize("reg", [0.01, 0.05, 0.1, 0.5])
    def test_medium_problem(self, reg: float):
        """50 tokens, 16 keys — compare solve_ot against CVXPY."""
        rng = np.random.default_rng(200)
        m, n = 16, 50
        a = rng.dirichlet(np.ones(m))
        b = rng.dirichlet(np.ones(n))
        C = rng.random((m, n))

        gamma_ours = solve_ot(
            torch.tensor(a, dtype=torch.float64),
            torch.tensor(b, dtype=torch.float64),
            torch.tensor(C, dtype=torch.float64),
            reg=reg,
        ).numpy()

        gamma_cvxpy = _solve_ot_cvxpy(a, b, C, reg)

        atol = 1e-4 if reg >= 0.05 else 2e-3
        np.testing.assert_allclose(gamma_ours, gamma_cvxpy, atol=atol, rtol=1e-3)

    @pytest.mark.parametrize("reg", [0.01, 0.05, 0.1, 0.5])
    def test_arcmark_geometry(self, reg: float):
        """Full ArcMark circular cost matrix — compare against CVXPY."""
        rng = np.random.default_rng(300)
        vocab_size = 50
        num_keys = 16
        codeword_symbol = 2
        alphabet_size = 8

        # random token probs
        b = rng.dirichlet(np.ones(vocab_size))
        a = np.full(num_keys, 1.0 / num_keys)

        # build cost matrix using geometry
        tok_angs = geometry.token_angles(
            torch.arange(vocab_size), vocab_size,
        )
        w_angs = geometry.side_info_angles(
            codeword_symbol, alphabet_size, num_keys,
        )
        C_torch = geometry.build_cost_matrix(tok_angs, w_angs)
        C_np = C_torch.numpy()

        gamma_ours = solve_ot(
            torch.tensor(a, dtype=torch.float64),
            torch.tensor(b, dtype=torch.float64),
            C_torch.to(torch.float64),
            reg=reg,
        ).numpy()

        gamma_cvxpy = _solve_ot_cvxpy(a, b, C_np, reg)

        atol = 1e-4 if reg >= 0.05 else 2e-3
        np.testing.assert_allclose(gamma_ours, gamma_cvxpy, atol=atol, rtol=1e-3)

    @pytest.mark.parametrize("reg", [0.05, 0.1, 0.5])
    def test_objective_values_match(self, reg: float):
        """The transport cost <C, gamma> should match between implementations."""
        rng = np.random.default_rng(400)
        m, n = 8, 12
        a = rng.dirichlet(np.ones(m))
        b = rng.dirichlet(np.ones(n))
        C = rng.random((m, n))

        gamma_ours = solve_ot(
            torch.tensor(a, dtype=torch.float64),
            torch.tensor(b, dtype=torch.float64),
            torch.tensor(C, dtype=torch.float64),
            reg=reg,
        ).numpy()

        gamma_cvxpy = _solve_ot_cvxpy(a, b, C, reg)

        cost_ours = float(np.sum(C * gamma_ours))
        cost_cvxpy = float(np.sum(C * gamma_cvxpy))
        assert abs(cost_ours - cost_cvxpy) < 1e-3


# ═══════════════════════════════════════════════════════════════════════════
# Device compatibility — CUDA
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available",
)
class TestCUDACompatibility:

    device = torch.device("cuda")

    def test_solve_ot(self):
        m, n = 4, 6
        a = torch.ones(m, dtype=torch.float64, device=self.device) / m
        b = torch.ones(n, dtype=torch.float64, device=self.device) / n
        C = torch.rand(m, n, dtype=torch.float64, device=self.device)
        gamma = solve_ot(a, b, C, reg=0.1)
        assert gamma.device.type == "cuda"
        _close(gamma.sum(dim=1), a, atol=1e-4)

    def test_extract_conditional(self):
        gamma = torch.ones(4, 8, dtype=torch.float64, device=self.device) / 32
        cond = extract_conditional(gamma, 0)
        assert cond.device.type == "cuda"

    def test_restrict_vocab(self):
        probs = torch.rand(50, dtype=torch.float64, device=self.device)
        probs = probs / probs.sum()
        indices, rp = restrict_vocab(probs, top_k=10)
        assert indices.device.type == "cuda"
        assert rp.device.type == "cuda"


# ═══════════════════════════════════════════════════════════════════════════
# Device compatibility — MPS
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
class TestMPSCompatibility:

    device = torch.device("mps")

    def test_solve_ot(self):
        m, n = 4, 6
        a = torch.ones(m, dtype=torch.float32, device=self.device) / m
        b = torch.ones(n, dtype=torch.float32, device=self.device) / n
        C = torch.rand(m, n, dtype=torch.float32, device=self.device)
        gamma = solve_ot(a, b, C, reg=0.1)
        assert gamma.device.type == "mps"

    def test_restrict_vocab(self):
        probs = torch.rand(50, dtype=torch.float32, device=self.device)
        probs = probs / probs.sum()
        indices, rp = restrict_vocab(probs, top_k=10)
        assert indices.device.type == "mps"


# ═══════════════════════════════════════════════════════════════════════════
# TestConfigIntegration — ArcMarkConfig with solve_arcmark_ot
# ═══════════════════════════════════════════════════════════════════════════


class TestConfigIntegration:

    def test_config_overrides_params(self):
        from arcmark.config import ArcMarkConfig

        probs = _random_distribution(50, np.random.default_rng(7))
        cfg = ArcMarkConfig(top_k=20, sinkhorn_reg=0.1)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            config=cfg,
        )
        assert result.coupling.shape == (8, 20)

    def test_config_marginal_constraints(self):
        from arcmark.config import ArcMarkConfig

        probs = _random_distribution(50, np.random.default_rng(7))
        cfg = ArcMarkConfig(top_k=20, sinkhorn_reg=0.1)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            config=cfg,
        )
        gamma = result.coupling
        p_s = torch.full((8,), 1.0 / 8, dtype=torch.float64)
        _close(gamma.sum(dim=1), p_s, atol=1e-4)
        _close(gamma.sum(dim=0), result.token_probs, atol=1e-4)

    def test_config_overrides_explicit_kwargs(self):
        """Config values take precedence over keyword arguments."""
        from arcmark.config import ArcMarkConfig

        probs = _random_distribution(50, np.random.default_rng(7))
        cfg = ArcMarkConfig(top_k=15, sinkhorn_reg=0.1)
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            top_k=30,       # should be overridden by config's 15
            reg=0.05,       # should be overridden by config's 0.1
            config=cfg,
        )
        # config.top_k=15 wins over top_k=30
        assert result.coupling.shape == (8, 15)

    def test_none_config_uses_kwargs(self):
        """When config is None, keyword arguments are used."""
        probs = _random_distribution(50, np.random.default_rng(7))
        result = solve_arcmark_ot(
            probs,
            codeword_symbol=0,
            alphabet_size=4,
            num_keys=8,
            vocab_size=50,
            top_k=25,
            reg=0.1,
            config=None,
        )
        assert result.coupling.shape == (8, 25)
