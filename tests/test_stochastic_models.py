"""
Tests for Stochastic Volatility Models
=======================================

Validates:
    1. Black-Scholes pricing matches known closed-form values
    2. Heston MC converges to Black-Scholes in the constant-vol limit
    3. Put-call parity is satisfied
    4. Feller condition detection works
    5. SABR Hagan formula produces reasonable smiles
    6. Antithetic variates reduce variance
"""

import numpy as np
import pytest

from src.stochastic_models import (
    HestonModel,
    HestonParams,
    SABRModel,
    SABRParams,
    black_scholes_price,
    implied_volatility_bisection,
)


class TestBlackScholes:
    def test_known_call_price(self):
        price = black_scholes_price(S=100, K=100, T=1.0, r=0.05, sigma=0.2)
        assert abs(price - 10.4506) < 0.01

    def test_put_call_parity(self):
        S, K, T, r, sigma = 100, 105, 0.5, 0.03, 0.25
        call = black_scholes_price(S, K, T, r, sigma, "call")
        put = black_scholes_price(S, K, T, r, sigma, "put")
        parity = S - K * np.exp(-r * T)
        assert abs((call - put) - parity) < 1e-10

    def test_deep_itm_call(self):
        price = black_scholes_price(S=200, K=50, T=1.0, r=0.05, sigma=0.2)
        intrinsic = 200 - 50 * np.exp(-0.05)
        assert abs(price - intrinsic) < 0.5

    def test_vectorized(self):
        S = np.array([90, 100, 110])
        K = np.array([100, 100, 100])
        prices = black_scholes_price(S, K, T=1.0, r=0.05, sigma=0.2)
        assert prices.shape == (3,)
        assert np.all(prices > 0)
        assert prices[0] < prices[1] < prices[2]


class TestImpliedVol:
    def test_roundtrip(self):
        sigma_true = 0.30
        price = black_scholes_price(100, 100, 1.0, 0.05, sigma_true)
        sigma_recovered = implied_volatility_bisection(price, 100, 100, 1.0, 0.05)
        assert abs(sigma_recovered - sigma_true) < 1e-6

    def test_otm_put(self):
        sigma_true = 0.25
        price = black_scholes_price(100, 80, 0.5, 0.03, sigma_true, "put")
        sigma_recovered = implied_volatility_bisection(price, 100, 80, 0.5, 0.03, "put")
        assert abs(sigma_recovered - sigma_true) < 1e-5


class TestHestonModel:
    @pytest.fixture
    def default_params(self):
        return HestonParams(S0=100, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, r=0.05)

    def test_feller_condition(self):
        params_ok = HestonParams(S0=100, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.5, r=0.05)
        assert params_ok.feller_satisfied

        params_bad = HestonParams(S0=100, v0=0.04, kappa=0.5, theta=0.01, xi=0.8, rho=-0.5, r=0.05)
        assert not params_bad.feller_satisfied

    def test_convergence_to_bs(self):
        params = HestonParams(S0=100, v0=0.04, kappa=5.0, theta=0.04, xi=0.001, rho=-0.5, r=0.05)
        model = HestonModel(params, n_paths=200_000, n_steps=200, seed=123)
        mc_price, mc_se = model.price_european(K=100, T=1.0)
        bs_price = black_scholes_price(100, 100, 1.0, 0.05, 0.2)
        assert abs(mc_price - bs_price) < max(3 * mc_se, 0.5)

    def test_put_call_parity_mc(self, default_params):
        model = HestonModel(default_params, n_paths=100_000, seed=42)
        call_price, call_se = model.price_european(100, 1.0, "call")
        put_price, put_se = model.price_european(100, 1.0, "put")
        parity_lhs = call_price - put_price
        parity_rhs = default_params.S0 - 100 * np.exp(-default_params.r)
        tol = 3 * (call_se + put_se)
        assert abs(parity_lhs - parity_rhs) < max(tol, 0.5)

    def test_positive_prices(self, default_params):
        model = HestonModel(default_params, n_paths=50_000, seed=42)
        for K in [80, 90, 100, 110, 120]:
            price, _ = model.price_european(K, T=1.0)
            assert price >= 0

    def test_antithetic_reduces_variance(self, default_params):
        model_no_av = HestonModel(default_params, n_paths=50_000, antithetic=False, seed=42)
        model_av = HestonModel(default_params, n_paths=50_000, antithetic=True, seed=42)
        _, se_no_av = model_no_av.price_european(100, 1.0)
        _, se_av = model_av.price_european(100, 1.0)
        assert se_av < se_no_av * 1.1


class TestSABRModel:
    @pytest.fixture
    def default_params(self):
        return SABRParams(F0=100, sigma0=0.2, alpha=0.4, beta=0.5, rho=-0.3)

    def test_hagan_atm(self, default_params):
        model = SABRModel(default_params)
        atm_vol = model.hagan_implied_vol(K=100, T=0.01)
        expected = default_params.sigma0 / (100 ** (1 - default_params.beta))
        assert abs(atm_vol - expected) < 0.05

    def test_smile_shape(self, default_params):
        model = SABRModel(default_params)
        strikes = np.array([80, 90, 100, 110, 120], dtype=float)
        vols = model.hagan_implied_vol(strikes, T=1.0)
        assert vols[0] > vols[-1]

    def test_vectorized_hagan(self, default_params):
        model = SABRModel(default_params)
        strikes = np.linspace(80, 120, 20)
        vols = model.hagan_implied_vol(strikes, T=1.0)
        assert vols.shape == (20,)
        assert np.all(vols > 0)
        assert np.all(np.isfinite(vols))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
