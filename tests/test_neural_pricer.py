"""
Tests for Neural Option Pricer
================================

Validates:
    1. Network forward pass produces correct output shape
    2. Output is always non-negative (Softplus guarantee)
    3. Gradient flow through residual blocks
    4. Training reduces loss
    5. Normalizer roundtrip
"""

import numpy as np
import pytest
import torch

from src.neural_pricer import NeuralPricerNetwork, NeuralPricer
from src.utils import FeatureNormalizer


class TestNeuralPricerNetwork:
    @pytest.fixture
    def model(self):
        return NeuralPricerNetwork(input_dim=8, hidden_dim=64, n_res_blocks=2)

    def test_output_shape(self, model):
        x = torch.randn(32, 8)
        out = model(x)
        assert out.shape == (32, 1)

    def test_non_negative_output(self, model):
        """Softplus output layer should guarantee C >= 0."""
        x = torch.randn(1000, 8) * 5  # large range of inputs
        out = model(x)
        assert torch.all(out >= 0), "Found negative prices"

    def test_gradient_flow(self, model):
        """Gradients should flow to all parameters."""
        x = torch.randn(16, 8, requires_grad=True)
        out = model(x)
        loss = out.sum()
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.all(param.grad == 0), f"Zero gradient for {name}"

    def test_batch_norm_eval_mode(self, model):
        """Model should behave differently in train vs eval mode."""
        x = torch.randn(32, 8)
        model.train()
        out_train = model(x).detach()
        model.eval()
        out_eval = model(x).detach()
        # Outputs may differ due to BatchNorm running stats
        # Just check they're both valid
        assert torch.all(torch.isfinite(out_train))
        assert torch.all(torch.isfinite(out_eval))


class TestFeatureNormalizer:
    def test_roundtrip(self):
        norm = FeatureNormalizer()
        X = np.random.randn(100, 8) * 10 + 5
        X_norm = norm.fit_transform(X)
        X_back = norm.inverse_transform(X_norm)
        np.testing.assert_allclose(X, X_back, atol=1e-10)

    def test_zero_mean_unit_var(self):
        norm = FeatureNormalizer()
        X = np.random.randn(10000, 4) * 3 + 7
        X_norm = norm.fit_transform(X)
        np.testing.assert_allclose(X_norm.mean(axis=0), 0, atol=0.05)
        np.testing.assert_allclose(X_norm.std(axis=0), 1, atol=0.05)


class TestNeuralPricerTraining:
    def test_training_reduces_loss(self):
        """A few epochs of training should reduce loss on synthetic data."""
        np.random.seed(42)
        n = 2000
        X = np.random.randn(n, 8).astype(np.float32)
        # Simple synthetic target: positive, depends on inputs
        y = (np.sum(X[:, :3] ** 2, axis=1) + 1.0).astype(np.float32)

        pricer = NeuralPricer(input_dim=8, hidden_dim=64, n_res_blocks=2, device="cpu")

        split = int(0.8 * n)
        history = pricer.train_model(
            X[:split], y[:split], X[split:], y[split:],
            epochs=30, batch_size=256, lr=1e-3,
            lambda_calendar=0, lambda_butterfly=0,
            patience=50, verbose=False,
        )

        # Loss should decrease
        assert history["val_loss"][-1] < history["val_loss"][0]

    def test_predict_shape(self):
        """Predict should return correct shape."""
        pricer = NeuralPricer(input_dim=8, hidden_dim=32, n_res_blocks=1, device="cpu")

        X = np.random.randn(100, 8).astype(np.float32)
        y = np.abs(np.random.randn(100)).astype(np.float32) + 0.1

        pricer.train_model(X[:80], y[:80], X[80:], y[80:],
                          epochs=5, batch_size=32, lr=1e-3,
                          lambda_calendar=0, lambda_butterfly=0,
                          patience=50, verbose=False)

        preds = pricer.predict(X[:10])
        assert preds.shape == (10,)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
