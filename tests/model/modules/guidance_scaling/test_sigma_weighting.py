"""Unit tests for sigma-dependent guidance weighting strategies.

Tests for:
- All 5 strategy implementations (H1-H5)
- Factory function
- SigmaGuidance class
- Utility functions

Reference: docs/plans/fk_steering_potential_scaling/16-1_H5_CSKIP_GUIDANCE_IMPLEMENTATION.md
"""

import pytest
import torch

from boltz.model.modules.guidance_scaling.sigma_weighting import (
    # Strategies
    SigmaWeightStrategy,
    LinearDecayStrategy,
    QuadraticDecayStrategy,
    ThresholdStrategy,
    SNRBasedStrategy,
    CSkipStrategy,
    # Factory
    create_sigma_weight_strategy,
    # Guidance
    SigmaGuidance,
    SigmaGuidanceResult,
    # Utilities
    compute_cskip,
    get_strategy_comparison_table,
)


# =============================================================================
# Test Constants (Boltz-2 parameters)
# =============================================================================

SIGMA_DATA = 16.0
SIGMA_VALUES = [0.16, 1.6, 16.0, 160.0, 2560.0]
LAMBDA_DEFAULT = 0.5


# =============================================================================
# H1 LinearDecayStrategy Tests
# =============================================================================

class TestLinearDecayStrategy:
    """Tests for H1: α = λ · σ_ref / (σ + ε)"""

    def test_instantiation(self):
        strategy = LinearDecayStrategy()
        assert strategy.lambda_guidance == 0.5
        assert strategy.sigma_ref == 1.0
        assert strategy.epsilon == 0.01

    def test_custom_params(self):
        strategy = LinearDecayStrategy(lambda_guidance=0.8, sigma_ref=2.0, epsilon=0.001)
        assert strategy.lambda_guidance == 0.8
        assert strategy.sigma_ref == 2.0
        assert strategy.epsilon == 0.001

    def test_alpha_decreases_with_sigma(self):
        """Alpha should decrease as sigma increases."""
        strategy = LinearDecayStrategy()
        alphas = [strategy.compute_alpha(s).item() for s in SIGMA_VALUES]
        for i in range(len(alphas) - 1):
            assert alphas[i] > alphas[i + 1], f"Alpha should decrease: {alphas}"

    def test_is_not_bounded(self):
        strategy = LinearDecayStrategy()
        assert not strategy.is_bounded

    def test_name_property(self):
        strategy = LinearDecayStrategy(lambda_guidance=0.5, sigma_ref=1.0)
        assert "H1" in strategy.name
        assert "LinearDecay" in strategy.name

    def test_no_nan(self):
        """Should not produce NaN for any valid sigma."""
        strategy = LinearDecayStrategy()
        for sigma in [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]:
            alpha = strategy.compute_alpha(sigma)
            assert not torch.isnan(alpha), f"NaN at sigma={sigma}"


# =============================================================================
# H2 QuadraticDecayStrategy Tests
# =============================================================================

class TestQuadraticDecayStrategy:
    """Tests for H2: α = λ · (σ_ref / (σ + ε))²"""

    def test_instantiation(self):
        strategy = QuadraticDecayStrategy()
        assert strategy.lambda_guidance == 0.5

    def test_alpha_decreases_with_sigma(self):
        """Alpha should decrease as sigma increases (faster than H1)."""
        strategy = QuadraticDecayStrategy()
        alphas = [strategy.compute_alpha(s).item() for s in SIGMA_VALUES]
        for i in range(len(alphas) - 1):
            assert alphas[i] > alphas[i + 1]

    def test_faster_decay_than_h1(self):
        """H2 should decay faster than H1 at high sigma."""
        h1 = LinearDecayStrategy()
        h2 = QuadraticDecayStrategy()

        # At high sigma, H2 should be much smaller
        sigma_high = 100.0
        alpha_h1 = h1.compute_alpha(sigma_high).item()
        alpha_h2 = h2.compute_alpha(sigma_high).item()

        assert alpha_h2 < alpha_h1, "H2 should decay faster than H1"

    def test_is_not_bounded(self):
        strategy = QuadraticDecayStrategy()
        assert not strategy.is_bounded


# =============================================================================
# H3 ThresholdStrategy Tests
# =============================================================================

class TestThresholdStrategy:
    """Tests for H3: α = λ if σ < σ_th else 0"""

    def test_instantiation(self):
        strategy = ThresholdStrategy()
        assert strategy.lambda_guidance == 0.5
        assert strategy.sigma_threshold == 10.0

    def test_below_threshold(self):
        """Alpha should be lambda when sigma < threshold."""
        strategy = ThresholdStrategy(lambda_guidance=0.5, sigma_threshold=10.0)

        for sigma in [0.1, 1.0, 5.0, 9.9]:
            alpha = strategy.compute_alpha(sigma)
            assert alpha.item() == pytest.approx(0.5)

    def test_at_and_above_threshold(self):
        """Alpha should be 0 when sigma >= threshold."""
        strategy = ThresholdStrategy(lambda_guidance=0.5, sigma_threshold=10.0)

        for sigma in [10.0, 10.1, 100.0, 1000.0]:
            alpha = strategy.compute_alpha(sigma)
            assert alpha.item() == pytest.approx(0.0)

    def test_is_bounded(self):
        strategy = ThresholdStrategy()
        assert strategy.is_bounded

    def test_name_property(self):
        strategy = ThresholdStrategy(sigma_threshold=15.0)
        assert "H3" in strategy.name
        assert "Threshold" in strategy.name


# =============================================================================
# H4 SNRBasedStrategy Tests
# =============================================================================

class TestSNRBasedStrategy:
    """Tests for H4: α = λ · σ_data / (σ + ε)"""

    def test_instantiation(self):
        strategy = SNRBasedStrategy()
        assert strategy.sigma_data == 16.0

    def test_alpha_decreases_with_sigma(self):
        """Alpha should decrease as sigma increases."""
        strategy = SNRBasedStrategy()
        alphas = [strategy.compute_alpha(s).item() for s in SIGMA_VALUES]
        for i in range(len(alphas) - 1):
            assert alphas[i] > alphas[i + 1]

    def test_alpha_at_sigma_data(self):
        """At sigma = sigma_data, alpha should be approximately lambda."""
        strategy = SNRBasedStrategy(lambda_guidance=1.0, sigma_data=16.0, epsilon=0.01)
        alpha = strategy.compute_alpha(16.0)
        # alpha = 1.0 * 16.0 / (16.0 + 0.01) ≈ 0.9994
        assert alpha.item() == pytest.approx(1.0, rel=0.01)


# =============================================================================
# H5 CSkipStrategy Tests (PRIMARY - Most Important)
# =============================================================================

class TestCSkipStrategy:
    """Tests for H5: α = λ · c_skip(σ) = λ · σ_data² / (σ² + σ_data²)

    This is the RECOMMENDED strategy.
    """

    def test_instantiation(self):
        strategy = CSkipStrategy()
        assert strategy.lambda_guidance == 0.5
        assert strategy.sigma_data == 16.0

    def test_is_bounded(self):
        """H5 should be bounded in [0, lambda]."""
        strategy = CSkipStrategy()
        assert strategy.is_bounded

    def test_bounded_at_high_sigma(self):
        """Alpha should approach 0 as sigma -> infinity."""
        strategy = CSkipStrategy(lambda_guidance=1.0, sigma_data=16.0)

        # At sigma = 2560 (init_sigma for Boltz-2)
        alpha = strategy.compute_alpha(2560.0)
        assert alpha.item() < 0.001, f"Alpha too large at sigma=2560: {alpha.item()}"

    def test_bounded_at_low_sigma(self):
        """Alpha should approach lambda as sigma -> 0."""
        strategy = CSkipStrategy(lambda_guidance=0.5, sigma_data=16.0)

        # At sigma = 0.16
        alpha = strategy.compute_alpha(0.16)
        assert 0.49 < alpha.item() < 0.51, f"Alpha should be ~0.5 at low sigma: {alpha.item()}"

    def test_half_point_at_sigma_data(self):
        """Alpha = lambda/2 when sigma = sigma_data."""
        strategy = CSkipStrategy(lambda_guidance=1.0, sigma_data=16.0)

        alpha = strategy.compute_alpha(16.0)
        assert alpha.item() == pytest.approx(0.5, rel=0.001)

    def test_alpha_decreases_with_sigma(self):
        """Alpha should decrease monotonically as sigma increases."""
        strategy = CSkipStrategy()
        alphas = [strategy.compute_alpha(s).item() for s in SIGMA_VALUES]
        for i in range(len(alphas) - 1):
            assert alphas[i] > alphas[i + 1], f"Alpha should decrease: {alphas}"

    def test_no_nan_any_sigma(self):
        """Should never produce NaN for any positive sigma."""
        strategy = CSkipStrategy()

        test_sigmas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]
        for sigma in test_sigmas:
            alpha = strategy.compute_alpha(sigma)
            assert not torch.isnan(alpha), f"NaN at sigma={sigma}"
            assert alpha.item() >= 0, f"Negative alpha at sigma={sigma}"
            assert alpha.item() <= 0.5, f"Alpha exceeds lambda at sigma={sigma}"

    def test_expected_values(self):
        """Test against pre-computed expected values."""
        strategy = CSkipStrategy(lambda_guidance=0.5, sigma_data=16.0)

        expected = {
            0.16: 0.4999,    # ~0.5 * 0.9999
            1.6: 0.4950,     # ~0.5 * 0.9901
            16.0: 0.25,      # 0.5 * 0.5
            160.0: 0.00495,  # ~0.5 * 0.0099
            2560.0: 0.00002, # ~0.5 * 0.00004
        }

        for sigma, exp_alpha in expected.items():
            alpha = strategy.compute_alpha(sigma).item()
            assert alpha == pytest.approx(exp_alpha, rel=0.01), \
                f"At sigma={sigma}: expected {exp_alpha}, got {alpha}"

    def test_tensor_input(self):
        """Should handle tensor input."""
        strategy = CSkipStrategy()

        sigma_tensor = torch.tensor([1.0, 10.0, 100.0])
        alphas = strategy.compute_alpha(sigma_tensor)

        assert alphas.shape == sigma_tensor.shape
        assert (alphas[0] > alphas[1] > alphas[2]).item()

    def test_name_property(self):
        strategy = CSkipStrategy(lambda_guidance=0.5, sigma_data=16.0)
        assert "H5" in strategy.name
        assert "CSkip" in strategy.name


# =============================================================================
# Factory Function Tests
# =============================================================================

class TestCreateSigmaWeightStrategy:
    """Tests for create_sigma_weight_strategy factory function."""

    @pytest.mark.parametrize("strategy_type,expected_class", [
        ("H1", LinearDecayStrategy),
        ("H2", QuadraticDecayStrategy),
        ("H3", ThresholdStrategy),
        ("H4", SNRBasedStrategy),
        ("H5", CSkipStrategy),
        ("linear", LinearDecayStrategy),
        ("quadratic", QuadraticDecayStrategy),
        ("threshold", ThresholdStrategy),
        ("snr", SNRBasedStrategy),
        ("cskip", CSkipStrategy),
    ])
    def test_strategy_types(self, strategy_type, expected_class):
        """Test all valid strategy type strings."""
        strategy = create_sigma_weight_strategy(strategy_type)
        assert isinstance(strategy, expected_class)

    def test_default_is_h5(self):
        """Default strategy should be H5."""
        strategy = create_sigma_weight_strategy()
        assert isinstance(strategy, CSkipStrategy)

    def test_invalid_strategy_raises(self):
        """Invalid strategy type should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown strategy type"):
            create_sigma_weight_strategy("H99")

    def test_params_passed_correctly(self):
        """Parameters should be passed to strategy."""
        strategy = create_sigma_weight_strategy(
            "H5",
            lambda_guidance=0.8,
            sigma_data=20.0,
        )
        assert strategy.lambda_guidance == 0.8
        assert strategy.sigma_data == 20.0


# =============================================================================
# SigmaGuidance Class Tests
# =============================================================================

class TestSigmaGuidance:
    """Tests for SigmaGuidance class."""

    @pytest.fixture
    def guidance(self):
        strategy = CSkipStrategy(lambda_guidance=0.5, sigma_data=16.0)
        return SigmaGuidance(strategy=strategy, kT=0.593, max_step=0.1)

    def test_instantiation(self, guidance):
        assert guidance.kT == 0.593
        assert guidance.max_step == 0.1

    def test_apply_output_shape(self, guidance):
        """Output should have same shape as input."""
        x_denoised = torch.randn(2, 100, 3)  # (batch, atoms, 3)
        gradient_E = torch.randn(2, 100, 3)

        x_guided, result = guidance.apply(x_denoised, gradient_E, sigma=16.0)

        assert x_guided.shape == x_denoised.shape
        assert isinstance(result, SigmaGuidanceResult)

    def test_result_contains_alpha(self, guidance):
        """Result should contain alpha value."""
        x_denoised = torch.randn(10, 3)
        gradient_E = torch.randn(10, 3)

        _, result = guidance.apply(x_denoised, gradient_E, sigma=16.0)

        assert hasattr(result, "alpha")
        assert result.alpha == pytest.approx(0.25, rel=0.01)  # c_skip(16) * 0.5

    def test_max_step_clamping(self, guidance):
        """Large gradients should be clamped to max_step."""
        x_denoised = torch.zeros(10, 3)
        gradient_E = torch.ones(10, 3) * 1000  # Very large gradient

        _, result = guidance.apply(x_denoised, gradient_E, sigma=1.0)  # Low sigma -> high alpha

        assert result.max_disp_clamped <= guidance.max_step + 1e-6
        assert result.n_atoms_clamped > 0

    def test_guidance_direction(self, guidance):
        """Guidance should move in negative gradient direction (minimizing energy)."""
        x_denoised = torch.zeros(10, 3)
        gradient_E = torch.ones(10, 3)  # Positive gradient

        x_guided, _ = guidance.apply(x_denoised, gradient_E, sigma=16.0)

        # x_guided = x_denoised - alpha/kT * gradient_E
        # With positive gradient, x_guided should be negative (moved in -gradient direction)
        assert (x_guided < 0).all()

    def test_no_nan_output(self, guidance):
        """Should not produce NaN in output."""
        x_denoised = torch.randn(100, 3)
        gradient_E = torch.randn(100, 3) * 100

        for sigma in [0.1, 1.0, 10.0, 100.0, 1000.0]:
            x_guided, result = guidance.apply(x_denoised, gradient_E, sigma=sigma)
            assert not torch.isnan(x_guided).any(), f"NaN at sigma={sigma}"

    def test_log_string(self, guidance):
        """Log string should contain key information."""
        x_denoised = torch.randn(10, 3)
        gradient_E = torch.randn(10, 3)

        _, result = guidance.apply(x_denoised, gradient_E, sigma=16.0)
        log_str = guidance.get_log_string(16.0, result)

        assert "σ=" in log_str or "sigma" in log_str.lower()
        assert "α=" in log_str or "alpha" in log_str.lower()


# =============================================================================
# Utility Function Tests
# =============================================================================

class TestComputeCskip:
    """Tests for compute_cskip utility function."""

    def test_at_sigma_data(self):
        """c_skip = 0.5 at sigma = sigma_data."""
        cskip = compute_cskip(16.0, sigma_data=16.0)
        assert cskip.item() == pytest.approx(0.5)

    def test_high_sigma(self):
        """c_skip -> 0 as sigma -> infinity."""
        cskip = compute_cskip(10000.0, sigma_data=16.0)
        assert cskip.item() < 0.001

    def test_low_sigma(self):
        """c_skip -> 1 as sigma -> 0."""
        cskip = compute_cskip(0.01, sigma_data=16.0)
        assert cskip.item() > 0.999


class TestStrategyComparisonTable:
    """Tests for get_strategy_comparison_table utility function."""

    def test_returns_dict(self):
        table = get_strategy_comparison_table()
        assert isinstance(table, dict)
        assert all(k in table for k in ["H1", "H2", "H3", "H4", "H5"])

    def test_h5_bounded(self):
        """H5 values should be bounded."""
        table = get_strategy_comparison_table(lambda_guidance=1.0)

        for sigma, alpha in table["H5"].items():
            assert 0 <= alpha <= 1.0


# =============================================================================
# Edge Case Tests
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_zero_sigma(self):
        """Strategies should handle sigma very close to 0."""
        strategies = [
            LinearDecayStrategy(epsilon=0.01),
            QuadraticDecayStrategy(epsilon=0.01),
            ThresholdStrategy(),
            SNRBasedStrategy(epsilon=0.01),
            CSkipStrategy(),
        ]

        for strategy in strategies:
            alpha = strategy.compute_alpha(0.001)
            assert not torch.isnan(alpha), f"{strategy.name} produces NaN at sigma=0.001"
            assert torch.isfinite(alpha), f"{strategy.name} produces inf at sigma=0.001"

    def test_very_large_sigma(self):
        """Strategies should handle very large sigma."""
        strategies = [
            LinearDecayStrategy(),
            QuadraticDecayStrategy(),
            ThresholdStrategy(),
            SNRBasedStrategy(),
            CSkipStrategy(),
        ]

        for strategy in strategies:
            alpha = strategy.compute_alpha(1e6)
            assert not torch.isnan(alpha), f"{strategy.name} produces NaN at large sigma"
            assert alpha.item() >= 0, f"{strategy.name} produces negative alpha"

    def test_batch_sigma(self):
        """Strategies should handle batched sigma input."""
        strategy = CSkipStrategy()
        sigma_batch = torch.tensor([1.0, 10.0, 100.0, 1000.0])

        alphas = strategy.compute_alpha(sigma_batch)

        assert alphas.shape == sigma_batch.shape
        # Should be monotonically decreasing
        for i in range(len(alphas) - 1):
            assert alphas[i] > alphas[i + 1]
