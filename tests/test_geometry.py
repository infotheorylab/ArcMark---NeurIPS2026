"""Unit tests for arcmark.geometry.

Covers all five public functions and the module constant, including
broadcasting behaviour, edge cases, and GPU compatibility (CUDA / MPS).
"""

import math

import pytest
import torch
from torch import Tensor

from arcmark.geometry import (
    TWO_PI,
    build_cost_matrix,
    circular_dist,
    random_permutation,
    side_info_angles,
    token_angles,
)

PI = math.pi


# ── helpers ────────────────────────────────────────────────────────────────

def _close(a: Tensor, b: Tensor, *, atol: float = 1e-6) -> None:
    """Shorthand for torch.testing.assert_close with a default tolerance."""
    torch.testing.assert_close(a, b, atol=atol, rtol=1e-6)


# ═══════════════════════════════════════════════════════════════════════════
# circular_dist
# ═══════════════════════════════════════════════════════════════════════════

class TestCircularDist:
    """d(θ₁, θ₂) = min{|θ₁ − θ₂|, 2π − |θ₁ − θ₂|}."""

    def test_zero_distance(self):
        """Same angle → distance 0."""
        for val in [0.0, 1.0, PI, TWO_PI - 0.01]:
            x = torch.tensor(val)
            _close(circular_dist(x, x), torch.tensor(0.0))

    def test_max_distance(self):
        """Antipodal points → distance π."""
        _close(
            circular_dist(torch.tensor(0.0), torch.tensor(PI)),
            torch.tensor(PI),
        )

    def test_symmetry(self):
        """d(a, b) == d(b, a)."""
        a = torch.tensor([0.3, 1.5, 4.0])
        b = torch.tensor([5.8, 0.1, 2.0])
        _close(circular_dist(a, b), circular_dist(b, a))

    def test_wrap_around(self):
        """Points near 0 and 2π are close to each other."""
        # 0.1 and (2π − 0.1) should be 0.2 apart, going the short way round
        a = torch.tensor(0.1)
        b = torch.tensor(TWO_PI - 0.1)
        _close(circular_dist(a, b), torch.tensor(0.2))

    def test_known_value(self):
        """Hand-computed: |0.5 − 5.5| = 5.0, 2π − 5.0 ≈ 1.283 → min is 1.283."""
        expected = TWO_PI - 5.0  # ≈ 1.2832
        _close(
            circular_dist(torch.tensor(0.5), torch.tensor(5.5)),
            torch.tensor(expected),
        )

    def test_broadcasting(self):
        """(3,1) vs (1,5) → (3,5) output."""
        a = torch.rand(3, 1) * TWO_PI
        b = torch.rand(1, 5) * TWO_PI
        result = circular_dist(a, b)
        assert result.shape == (3, 5)

    def test_range(self):
        """Output is always in [0, π] for random inputs."""
        a = torch.rand(1000) * 10.0  # deliberately wider than [0, 2π)
        b = torch.rand(1000) * 10.0
        d = circular_dist(a, b)
        assert (d >= 0.0).all()
        assert (d <= PI + 1e-6).all()

    def test_unnormalized_inputs(self):
        """Negative and >2π inputs still give correct arc distance."""
        # -1.0 ≡ (2π − 1.0) on the circle;  distance to 0.0 should be 1.0
        _close(
            circular_dist(torch.tensor(-1.0), torch.tensor(0.0)),
            torch.tensor(1.0),
        )
        # 7.0 ≡ 7.0 − 2π ≈ 0.717;  distance to 0.0 ≈ 0.717
        _close(
            circular_dist(torch.tensor(7.0), torch.tensor(0.0)),
            torch.tensor(7.0 % TWO_PI),
        )


# ═══════════════════════════════════════════════════════════════════════════
# token_angles
# ═══════════════════════════════════════════════════════════════════════════

class TestTokenAngles:
    """2π · token_id / N."""

    def test_boundary_values(self):
        N = 100
        ids = torch.tensor([0, N - 1], dtype=torch.long)
        angles = token_angles(ids, N)
        _close(angles[0], torch.tensor(0.0))
        _close(angles[1], torch.tensor(TWO_PI * (N - 1) / N))

    def test_monotonicity(self):
        N = 50
        ids = torch.arange(N)
        angles = token_angles(ids, N)
        diffs = angles[1:] - angles[:-1]
        assert (diffs > 0).all()

    def test_uniform_spacing(self):
        N = 64
        angles = token_angles(torch.arange(N), N)
        diffs = angles[1:] - angles[:-1]
        expected_gap = torch.tensor(TWO_PI / N)
        _close(diffs, expected_gap.expand_as(diffs))

    def test_dtype(self):
        angles = token_angles(torch.tensor([0, 1, 2], dtype=torch.long), 10)
        assert angles.dtype == torch.float32

    def test_empty(self):
        angles = token_angles(torch.tensor([], dtype=torch.long), 10)
        assert angles.numel() == 0


# ═══════════════════════════════════════════════════════════════════════════
# side_info_angles
# ═══════════════════════════════════════════════════════════════════════════

class TestSideInfoAngles:
    """z_t = (2π·C_m(t)/p + 2π·V_t/r + φ) mod 2π, for V_t = 0…r−1."""

    def test_known_values(self):
        """z=0, p=4, r=4, φ=0 → angles at 0, π/2, π, 3π/2."""
        result = side_info_angles(codeword_symbol=0, alphabet_size=4,
                                  num_keys=4, phi=0.0)
        expected = torch.tensor([0.0, PI / 2, PI, 3 * PI / 2])
        _close(result, expected)

    def test_phi_offset(self):
        """Non-zero φ shifts every angle by exactly φ."""
        phi = 0.3
        without = side_info_angles(0, 4, 4, phi=0.0)
        with_phi = side_info_angles(0, 4, 4, phi=phi)
        # Shifted angles, taken mod 2π
        expected = (without + phi) % TWO_PI
        _close(with_phi, expected.float())

    def test_range(self):
        """All outputs in [0, 2π)."""
        for z in range(8):
            angles = side_info_angles(z, alphabet_size=8, num_keys=16)
            assert (angles >= 0.0).all()
            assert (angles < TWO_PI + 1e-6).all()

    def test_shape(self):
        r = 12
        assert side_info_angles(0, 4, r).shape == (r,)

    def test_different_symbols(self):
        """Different codeword symbols produce different angle sets."""
        a0 = side_info_angles(0, 8, 8)
        a1 = side_info_angles(1, 8, 8)
        assert not torch.allclose(a0, a1)


# ═══════════════════════════════════════════════════════════════════════════
# random_permutation
# ═══════════════════════════════════════════════════════════════════════════

class TestRandomPermutation:
    """Πₜ — deterministic permutation of [0, N)."""

    def test_determinism(self):
        """Same seed → identical permutation."""
        p1 = random_permutation(100, seed=42)
        p2 = random_permutation(100, seed=42)
        assert torch.equal(p1, p2)

    def test_different_seeds(self):
        """Different seeds → (almost certainly) different permutations."""
        p1 = random_permutation(100, seed=1)
        p2 = random_permutation(100, seed=2)
        assert not torch.equal(p1, p2)

    def test_valid_permutation(self):
        """Output contains every integer in [0, N) exactly once."""
        N = 200
        perm = random_permutation(N, seed=99)
        assert perm.shape == (N,)
        assert torch.equal(perm.sort().values, torch.arange(N))

    def test_dtype(self):
        perm = random_permutation(10, seed=0)
        assert perm.dtype == torch.long


# ═══════════════════════════════════════════════════════════════════════════
# build_cost_matrix
# ═══════════════════════════════════════════════════════════════════════════

class TestBuildCostMatrix:
    """C[i,j] = d(w_angles[i], token_angs[j])."""

    def test_shape(self):
        t_angs = torch.rand(10) * TWO_PI
        w_angs = torch.rand(5) * TWO_PI
        C = build_cost_matrix(t_angs, w_angs)
        assert C.shape == (5, 10)  # (k, n)

    def test_range(self):
        C = build_cost_matrix(torch.rand(8) * TWO_PI, torch.rand(6) * TWO_PI)
        assert (C >= 0.0).all()
        assert (C <= PI + 1e-6).all()

    def test_self_diagonal(self):
        """When the same angles appear on both axes, diagonal entries are 0."""
        angs = torch.tensor([0.0, 1.0, 2.0, 3.0])
        C = build_cost_matrix(angs, angs)
        _close(torch.diag(C), torch.zeros(4))

    def test_matches_circular_dist(self):
        """Each entry matches a direct circular_dist call."""
        t_angs = torch.tensor([0.5, 1.5, 3.0])
        w_angs = torch.tensor([0.0, 2.0])
        C = build_cost_matrix(t_angs, w_angs)
        for i in range(len(w_angs)):
            for j in range(len(t_angs)):
                expected = circular_dist(w_angs[i], t_angs[j])
                _close(C[i, j], expected)


# ═══════════════════════════════════════════════════════════════════════════
# Device compatibility — CUDA
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestCUDACompatibility:

    device = torch.device("cuda")

    def test_circular_dist(self):
        a = torch.rand(50, device=self.device) * TWO_PI
        b = torch.rand(50, device=self.device) * TWO_PI
        d_gpu = circular_dist(a, b)
        d_cpu = circular_dist(a.cpu(), b.cpu())
        assert d_gpu.device.type == "cuda"
        _close(d_gpu.cpu(), d_cpu)

    def test_token_angles(self):
        ids = torch.arange(32, device=self.device)
        angs = token_angles(ids, 1000)
        assert angs.device.type == "cuda"
        _close(angs.cpu(), token_angles(ids.cpu(), 1000))

    def test_build_cost_matrix(self):
        t_angs = torch.rand(10, device=self.device) * TWO_PI
        w_angs = torch.rand(5, device=self.device) * TWO_PI
        C_gpu = build_cost_matrix(t_angs, w_angs)
        C_cpu = build_cost_matrix(t_angs.cpu(), w_angs.cpu())
        assert C_gpu.device.type == "cuda"
        _close(C_gpu.cpu(), C_cpu)


# ═══════════════════════════════════════════════════════════════════════════
# Device compatibility — MPS (macOS Apple Silicon)
# ═══════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
class TestMPSCompatibility:

    device = torch.device("mps")

    def test_circular_dist(self):
        a = torch.rand(50, device=self.device) * TWO_PI
        b = torch.rand(50, device=self.device) * TWO_PI
        d_gpu = circular_dist(a, b)
        d_cpu = circular_dist(a.cpu(), b.cpu())
        assert d_gpu.device.type == "mps"
        _close(d_gpu.cpu(), d_cpu, atol=1e-5)

    def test_token_angles(self):
        ids = torch.arange(32, device=self.device)
        angs = token_angles(ids, 1000)
        assert angs.device.type == "mps"
        _close(angs.cpu(), token_angles(ids.cpu(), 1000), atol=1e-5)

    def test_build_cost_matrix(self):
        t_angs = torch.rand(10, device=self.device) * TWO_PI
        w_angs = torch.rand(5, device=self.device) * TWO_PI
        C_gpu = build_cost_matrix(t_angs, w_angs)
        C_cpu = build_cost_matrix(t_angs.cpu(), w_angs.cpu())
        assert C_gpu.device.type == "mps"
        _close(C_gpu.cpu(), C_cpu, atol=1e-5)
