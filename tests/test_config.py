"""Unit tests for arcmark.config.ArcMarkConfig."""

import pytest

from arcmark.config import ArcMarkConfig


# ═══════════════════════════════════════════════════════════════════════════
# Defaults
# ═══════════════════════════════════════════════════════════════════════════


class TestDefaults:

    def test_default_values(self):
        cfg = ArcMarkConfig()
        assert cfg.top_k == 50
        assert cfg.top_p is None
        assert cfg.sinkhorn_reg == 0.05
        # UPDATED: New balanced defaults (was max_iter=1000, stop_thr=1e-6)
        # These relaxed parameters are still accurate but significantly faster.
        assert cfg.max_iter == 500
        assert cfg.stop_thr == 1e-5
        assert cfg.min_tokens == 2
        assert cfg.method == "sinkhorn_log"
        assert cfg.context_width == 3
        assert cfg.hash_keys is True

    def test_from_defaults_classmethod(self):
        cfg = ArcMarkConfig.from_defaults()
        assert cfg.sinkhorn_reg == 0.05
        assert cfg.top_k == 50

    def test_from_defaults_matches_constructor(self):
        cfg_defaults = ArcMarkConfig.from_defaults()
        cfg_ctor = ArcMarkConfig()
        assert cfg_defaults == cfg_ctor


# ═══════════════════════════════════════════════════════════════════════════
# Configuration Presets
# ═══════════════════════════════════════════════════════════════════════════


class TestConfigPresets:
    """Tests for ArcMarkConfig preset factory methods (fast/balanced/precise)."""

    def test_fast_preset(self):
        """Fast preset should have aggressive Sinkhorn parameters."""
        cfg = ArcMarkConfig.fast()
        # Fast: 200 iterations, 1e-4 tolerance
        assert cfg.max_iter == 200
        assert cfg.stop_thr == 1e-4
        assert cfg.method == "sinkhorn_log"
        # Other params should be defaults
        assert cfg.top_k == 50
        assert cfg.sinkhorn_reg == 0.05

    def test_balanced_preset(self):
        """Balanced preset should match default constructor."""
        cfg = ArcMarkConfig.balanced()
        cfg_default = ArcMarkConfig()
        assert cfg == cfg_default

    def test_precise_preset(self):
        """Precise preset should have conservative Sinkhorn parameters."""
        cfg = ArcMarkConfig.precise()
        # Precise: 2000 iterations, 1e-8 tolerance
        assert cfg.max_iter == 2000
        assert cfg.stop_thr == 1e-8
        assert cfg.method == "sinkhorn_log"
        # Other params should be defaults
        assert cfg.top_k == 50
        assert cfg.sinkhorn_reg == 0.05

    def test_presets_ordering(self):
        """Fast < balanced < precise in terms of iterations/tolerance."""
        fast = ArcMarkConfig.fast()
        balanced = ArcMarkConfig.balanced()
        precise = ArcMarkConfig.precise()
        # Iterations: fast < balanced < precise
        assert fast.max_iter < balanced.max_iter < precise.max_iter
        # Tolerance: fast > balanced > precise (looser is larger)
        assert fast.stop_thr > balanced.stop_thr > precise.stop_thr


# ═══════════════════════════════════════════════════════════════════════════
# Validation
# ═══════════════════════════════════════════════════════════════════════════


class TestValidation:

    def test_invalid_reg_zero(self):
        with pytest.raises(ValueError, match="sinkhorn_reg must be > 0"):
            ArcMarkConfig(sinkhorn_reg=0.0)

    def test_invalid_reg_negative(self):
        with pytest.raises(ValueError, match="sinkhorn_reg must be > 0"):
            ArcMarkConfig(sinkhorn_reg=-1.0)

    def test_invalid_top_k(self):
        with pytest.raises(ValueError, match="top_k must be >= 1"):
            ArcMarkConfig(top_k=0)

    def test_invalid_top_p_zero(self):
        with pytest.raises(ValueError, match="top_p must be in"):
            ArcMarkConfig(top_p=0.0)

    def test_invalid_top_p_over_one(self):
        with pytest.raises(ValueError, match="top_p must be in"):
            ArcMarkConfig(top_p=1.5)

    def test_invalid_method(self):
        with pytest.raises(ValueError, match="Unknown method"):
            ArcMarkConfig(method="bogus")

    def test_invalid_min_tokens(self):
        with pytest.raises(ValueError, match="min_tokens must be >= 1"):
            ArcMarkConfig(min_tokens=0)

    def test_invalid_max_iter(self):
        with pytest.raises(ValueError, match="max_iter must be >= 1"):
            ArcMarkConfig(max_iter=0)

    def test_valid_top_p_one(self):
        cfg = ArcMarkConfig(top_p=1.0)
        assert cfg.top_p == 1.0

    def test_none_top_k(self):
        cfg = ArcMarkConfig(top_k=None)
        assert cfg.top_k is None

    def test_none_top_p(self):
        cfg = ArcMarkConfig(top_p=None)
        assert cfg.top_p is None

    def test_all_valid_methods(self):
        for m in ("sinkhorn", "sinkhorn_log", "sinkhorn_stabilized"):
            cfg = ArcMarkConfig(method=m)
            assert cfg.method == m

    def test_invalid_context_width_negative(self):
        with pytest.raises(ValueError, match="context_width must be >= 0"):
            ArcMarkConfig(context_width=-1, hash_keys=False)

    def test_context_width_zero_with_hash_keys(self):
        with pytest.raises(
            ValueError, match="context_width must be >= 1 when hash_keys=True"
        ):
            ArcMarkConfig(hash_keys=True, context_width=0)

    def test_context_width_zero_without_hash_keys(self):
        cfg = ArcMarkConfig(hash_keys=False, context_width=0)
        assert cfg.context_width == 0
        assert cfg.hash_keys is False

    def test_context_width_positive_with_hash_keys(self):
        cfg = ArcMarkConfig(hash_keys=True, context_width=5)
        assert cfg.context_width == 5


# ═══════════════════════════════════════════════════════════════════════════
# YAML round-trip
# ═══════════════════════════════════════════════════════════════════════════


class TestYAMLRoundTrip:

    def test_roundtrip(self, tmp_path):
        cfg = ArcMarkConfig(sinkhorn_reg=0.1, top_k=100)
        path = tmp_path / "test_cfg.yaml"
        cfg.to_yaml(path)
        loaded = ArcMarkConfig.from_yaml(path)
        assert loaded == cfg

    def test_roundtrip_with_none(self, tmp_path):
        cfg = ArcMarkConfig(top_k=None, top_p=None)
        path = tmp_path / "none.yaml"
        cfg.to_yaml(path)
        loaded = ArcMarkConfig.from_yaml(path)
        assert loaded.top_k is None
        assert loaded.top_p is None

    def test_empty_yaml_uses_defaults(self, tmp_path):
        path = tmp_path / "empty.yaml"
        path.write_text("")
        cfg = ArcMarkConfig.from_yaml(path)
        default = ArcMarkConfig()
        assert cfg == default

    def test_partial_yaml(self, tmp_path):
        path = tmp_path / "partial.yaml"
        path.write_text("sinkhorn_reg: 0.2\n")
        cfg = ArcMarkConfig.from_yaml(path)
        assert cfg.sinkhorn_reg == 0.2
        assert cfg.top_k == 50  # default preserved

    def test_extra_key_raises(self, tmp_path):
        path = tmp_path / "extra.yaml"
        path.write_text("sinkhorn_reg: 0.1\nbogus_key: 42\n")
        with pytest.raises(TypeError):
            ArcMarkConfig.from_yaml(path)


# ═══════════════════════════════════════════════════════════════════════════
# replace()
# ═══════════════════════════════════════════════════════════════════════════


class TestReplace:

    def test_replace_creates_new(self):
        cfg = ArcMarkConfig()
        new_cfg = cfg.replace(sinkhorn_reg=0.2)
        assert new_cfg.sinkhorn_reg == 0.2
        assert cfg.sinkhorn_reg == 0.05  # original unchanged

    def test_replace_validates(self):
        cfg = ArcMarkConfig()
        with pytest.raises(ValueError):
            cfg.replace(sinkhorn_reg=-1.0)

    def test_replace_multiple_fields(self):
        cfg = ArcMarkConfig()
        new_cfg = cfg.replace(top_k=100, method="sinkhorn_log")
        assert new_cfg.top_k == 100
        assert new_cfg.method == "sinkhorn_log"
        assert new_cfg.sinkhorn_reg == 0.05  # unchanged


# ═══════════════════════════════════════════════════════════════════════════
# to_dict()
# ═══════════════════════════════════════════════════════════════════════════


class TestToDict:

    def test_to_dict(self):
        cfg = ArcMarkConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert d["sinkhorn_reg"] == 0.05
        assert d["top_k"] == 50
        assert d["method"] == "sinkhorn_log"

    def test_to_dict_keys(self):
        cfg = ArcMarkConfig()
        d = cfg.to_dict()
        expected_keys = {
            "top_k", "top_p", "sinkhorn_reg", "max_iter",
            "stop_thr", "min_tokens", "method",
            "context_width", "hash_keys",
        }
        assert set(d.keys()) == expected_keys
