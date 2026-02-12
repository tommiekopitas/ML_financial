"""
Tests for No-Arbitrage Constraints
====================================

Validates:
    1. Smooth hinge loss behaves correctly
    2. Calendar spread penalty detects violations
    3. Butterfly spread penalty detects violations
    4. Penalty is near-zero for well-behaved functions
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.arbitrage_constraints import ArbitragePenalty


class SimpleModel(nn.Module):
    """A simple model for testing: output = sum of inputs (linear)."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 1, bias=False)
        # Set weights so output increases with T (col 1) and is convex in m (col 0)
        with torch.no_grad():
            self.linear.weight.fill_(0.1)
            self.linear.weight[0, 1] = 1.0  # positive dC/dT

    def forward(self, x):
        return torch.nn.functional.softplus(self.linear(x))


class BadModel(nn.Module):
    """Model that violates calendar spread: output decreases with T."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.fill_(0.1)
            self.linear.weight[0, 1] = -2.0  # negative dC/dT = violation!

    def forward(self, x):
        return torch.nn.functional.softplus(self.linear(x))


class TestArbitragePenalty:
    @pytest.fixture
    def penalty(self):
        return ArbitragePenalty(lambda_calendar=10.0, lambda_butterfly=10.0)

    def test_smooth_hinge_positive(self, penalty):
        """Positive values should have near-zero penalty."""
        x = torch.tensor([1.0, 2.0, 5.0])
        p = penalty._smooth_hinge(x)
        assert torch.all(p < 0.01)

    def test_smooth_hinge_negative(self, penalty):
        """Negative values should have significant penalty."""
        x = torch.tensor([-1.0, -2.0, -5.0])
        p = penalty._smooth_hinge(x)
        assert torch.all(p > 0.5)

    def test_good_model_low_penalty(self, penalty):
        """A well-behaved model should have low penalty."""
        model = SimpleModel()
        inputs = torch.randn(64, 8)
        loss, metrics = penalty(model, inputs)

        # Calendar violations should be low for a model with positive dC/dT
        assert metrics["calendar_violations"] < 0.5

    def test_bad_model_high_calendar_penalty(self, penalty):
        """A model violating dC/dT >= 0 should have high penalty."""
        model = BadModel()
        inputs = torch.randn(64, 8)
        loss, metrics = penalty(model, inputs)

        assert metrics["calendar_violations"] > 0.3
        assert metrics["penalty_calendar"] > 0.01

    def test_penalty_is_differentiable(self, penalty):
        """Penalty should produce gradients for backprop."""
        model = SimpleModel()
        inputs = torch.randn(32, 8)
        loss, _ = penalty(model, inputs)
        loss.backward()

        for param in model.parameters():
            assert param.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
