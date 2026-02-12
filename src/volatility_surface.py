"""
Volatility Surface Construction & Calibration
==============================================

Provides tools for:
    1. Constructing implied volatility surfaces from option prices
    2. Calibrating Heston model parameters to observed market implied vols
    3. Interpolation and extrapolation of the vol surface

Calibration
-----------
We calibrate the Heston model parameters (v0, kappa, theta, xi, rho) to
market-observed implied volatilities using Levenberg-Marquardt optimization.

The objective is:

    min_{v0,kappa,theta,xi,rho}  sum_i  w_i * (sigma_model(K_i, T_i) - sigma_mkt(K_i, T_i))^2

where sigma_model is the Heston implied vol (computed via MC or neural pricer)
and sigma_mkt is the market-observed implied vol.

References
----------
[1] Gatheral, J. (2006). The Volatility Surface: A Practitioner's Guide. Wiley.
[2] Cont, R. & da Fonseca, J. (2002). Dynamics of Implied Volatility Surfaces.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from .stochastic_models import (
    HestonModel,
    HestonParams,
    implied_volatility_bisection,
)

logger = logging.getLogger(__name__)


class VolatilitySurface:
    """Implied volatility surface container and interpolator.

    Stores a grid of implied volatilities indexed by (strike, maturity)
    and provides interpolation for arbitrary (K, T) queries.

    Parameters
    ----------
    strikes : ndarray of shape (n_K,)
        Strike prices defining the grid columns.
    maturities : ndarray of shape (n_T,)
        Maturities defining the grid rows.
    impl_vols : ndarray of shape (n_T, n_K)
        Implied volatility values on the grid.
    """

    def __init__(
        self,
        strikes: np.ndarray,
        maturities: np.ndarray,
        impl_vols: np.ndarray,
    ) -> None:
        assert impl_vols.shape == (len(maturities), len(strikes)), (
            f"Shape mismatch: impl_vols {impl_vols.shape} vs "
            f"({len(maturities)}, {len(strikes)})"
        )
        self.strikes = np.asarray(strikes, dtype=float)
        self.maturities = np.asarray(maturities, dtype=float)
        self.impl_vols = np.asarray(impl_vols, dtype=float)

    def interpolate(self, K: float, T: float) -> float:
        """Bilinear interpolation of implied vol at arbitrary (K, T).

        Parameters
        ----------
        K : float
            Strike price.
        T : float
            Maturity.

        Returns
        -------
        float
            Interpolated implied volatility.
        """
        from scipy.interpolate import RegularGridInterpolator

        interp = RegularGridInterpolator(
            (self.maturities, self.strikes),
            self.impl_vols,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        return float(interp(np.array([[T, K]]))[0])

    def smile(self, T_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract the volatility smile at a given maturity index."""
        return self.strikes, self.impl_vols[T_idx, :]

    def term_structure(self, K_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Extract the vol term structure at a given strike index."""
        return self.maturities, self.impl_vols[:, K_idx]

    @property
    def atm_term_structure(self) -> tuple[np.ndarray, np.ndarray]:
        """ATM term structure (strike closest to the mean)."""
        atm_idx = np.argmin(np.abs(self.strikes - self.strikes.mean()))
        return self.term_structure(atm_idx)

    def summary_stats(self) -> dict[str, float]:
        """Compute summary statistics of the surface."""
        mid_K = len(self.strikes) // 2
        return {
            "min_vol": float(np.nanmin(self.impl_vols)),
            "max_vol": float(np.nanmax(self.impl_vols)),
            "mean_vol": float(np.nanmean(self.impl_vols)),
            "atm_vol_short": float(self.impl_vols[0, mid_K]),
            "atm_vol_long": float(self.impl_vols[-1, mid_K]),
            "skew_short": float(self.impl_vols[0, 0] - self.impl_vols[0, -1]),
            "skew_long": float(self.impl_vols[-1, 0] - self.impl_vols[-1, -1]),
        }


def build_heston_vol_surface(
    params: HestonParams,
    strikes: np.ndarray | None = None,
    maturities: np.ndarray | None = None,
    n_mc_paths: int = 100_000,
    n_mc_steps: int = 200,
    option_type: Literal["call", "put"] = "call",
) -> VolatilitySurface:
    """Build an implied vol surface from a Heston model via Monte Carlo.

    Parameters
    ----------
    params : HestonParams
        Heston model parameters.
    strikes : ndarray, optional
        Strike grid. Default: 70 to 130 in steps of 5.
    maturities : ndarray, optional
        Maturity grid. Default: [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0].
    n_mc_paths : int
        MC paths per pricing.
    n_mc_steps : int
        MC time steps.
    option_type : {"call", "put"}
        Option type.

    Returns
    -------
    VolatilitySurface
    """
    if strikes is None:
        strikes = np.arange(70, 135, 5, dtype=float)
    if maturities is None:
        maturities = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

    impl_vols = np.full((len(maturities), len(strikes)), np.nan)

    for i, T in enumerate(maturities):
        model = HestonModel(
            params, n_paths=n_mc_paths, n_steps=n_mc_steps,
            antithetic=True, control_variate=True,
        )
        for j, K in enumerate(strikes):
            try:
                price, _ = model.price_european(K=K, T=T, option_type=option_type)
                iv = implied_volatility_bisection(
                    price, params.S0, K, T, params.r, option_type
                )
                impl_vols[i, j] = iv
            except Exception as e:
                logger.warning(f"Failed IV at K={K}, T={T}: {e}")

    logger.info(
        f"Vol surface built: {len(maturities)}x{len(strikes)}, "
        f"{np.isnan(impl_vols).sum()} NaN entries"
    )
    return VolatilitySurface(strikes, maturities, impl_vols)


def build_neural_vol_surface(
    pricer,
    S0: float = 100.0,
    r: float = 0.05,
    v0: float = 0.04,
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.3,
    rho: float = -0.7,
    strikes: np.ndarray | None = None,
    maturities: np.ndarray | None = None,
) -> VolatilitySurface:
    """Build an implied vol surface using the neural pricer (fast!).

    Parameters
    ----------
    pricer : NeuralPricer
        Trained neural pricing model.
    S0, r, v0, kappa, theta, xi, rho : float
        Heston parameters.
    strikes, maturities : ndarray, optional
        Grid axes.

    Returns
    -------
    VolatilitySurface
    """
    if strikes is None:
        strikes = np.arange(70, 135, 5, dtype=float)
    if maturities is None:
        maturities = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

    impl_vols = np.full((len(maturities), len(strikes)), np.nan)

    inputs = []
    grid_indices = []
    for i, T in enumerate(maturities):
        for j, K in enumerate(strikes):
            log_m = np.log(S0 / K)
            inputs.append([log_m, T, r, v0, kappa, theta, xi, rho])
            grid_indices.append((i, j))

    X = np.array(inputs)
    prices = pricer.predict(X)

    for idx, (i, j) in enumerate(grid_indices):
        K = strikes[j]
        T = maturities[i]
        price = prices[idx]
        if price > 0 and np.isfinite(price):
            iv = implied_volatility_bisection(price, S0, K, T, r, "call")
            impl_vols[i, j] = iv

    return VolatilitySurface(strikes, maturities, impl_vols)


class HestonCalibrator:
    """Calibrate Heston parameters to market implied volatilities.

    Uses Levenberg-Marquardt with multiple random restarts.

    Parameters
    ----------
    S0 : float
        Current asset price.
    r : float
        Risk-free rate.
    market_strikes : ndarray
        Market strike prices.
    market_maturities : ndarray
        Market maturities (same length as market_strikes).
    market_impl_vols : ndarray
        Market observed implied volatilities.
    weights : ndarray, optional
        Per-observation weights.
    n_mc_paths : int
        MC paths for each pricing during calibration.
    """

    LOWER_BOUNDS = np.array([0.001, 0.1, 0.001, 0.01, -0.99])
    UPPER_BOUNDS = np.array([0.5, 10.0, 0.5, 2.0, 0.0])

    def __init__(
        self,
        S0: float,
        r: float,
        market_strikes: np.ndarray,
        market_maturities: np.ndarray,
        market_impl_vols: np.ndarray,
        weights: np.ndarray | None = None,
        n_mc_paths: int = 50_000,
    ) -> None:
        self.S0 = S0
        self.r = r
        self.market_strikes = np.asarray(market_strikes)
        self.market_maturities = np.asarray(market_maturities)
        self.market_impl_vols = np.asarray(market_impl_vols)
        self.weights = (
            np.asarray(weights) if weights is not None
            else np.ones_like(market_impl_vols)
        )
        self.n_mc_paths = n_mc_paths

    def _residuals(self, x: np.ndarray) -> np.ndarray:
        """Compute weighted residuals between model and market implied vols."""
        v0, kappa, theta, xi, rho = x

        try:
            params = HestonParams(
                S0=self.S0, v0=v0, kappa=kappa, theta=theta,
                xi=xi, rho=rho, r=self.r,
            )
        except AssertionError:
            return np.full(len(self.market_strikes), 1e6)

        model = HestonModel(
            params, n_paths=self.n_mc_paths, n_steps=100,
            antithetic=True, control_variate=True,
        )

        residuals = np.zeros(len(self.market_strikes))

        for i in range(len(self.market_strikes)):
            K = self.market_strikes[i]
            T = self.market_maturities[i]
            try:
                price, _ = model.price_european(K=K, T=T, option_type="call")
                model_iv = implied_volatility_bisection(
                    price, self.S0, K, T, self.r, "call"
                )
                if np.isnan(model_iv):
                    residuals[i] = 1.0
                else:
                    residuals[i] = self.weights[i] * (model_iv - self.market_impl_vols[i])
            except Exception:
                residuals[i] = 1.0

        return residuals

    def calibrate(self, n_restarts: int = 5, seed: int = 42) -> dict:
        """Run calibration with multiple random restarts.

        Parameters
        ----------
        n_restarts : int
            Number of random starting points.
        seed : int
            Random seed.

        Returns
        -------
        dict with keys:
            "params": HestonParams, "v0", "kappa", "theta", "xi", "rho",
            "cost", "rmse_iv", "all_results"
        """
        rng = np.random.default_rng(seed)
        best_cost = np.inf
        best_result = None
        all_results = []

        for restart in range(n_restarts):
            x0 = rng.uniform(self.LOWER_BOUNDS, self.UPPER_BOUNDS)
            logger.info(f"Calibration restart {restart+1}/{n_restarts}")

            try:
                result = least_squares(
                    self._residuals, x0,
                    bounds=(self.LOWER_BOUNDS, self.UPPER_BOUNDS),
                    method="trf", max_nfev=100, verbose=0,
                )
                all_results.append(result)
                if result.cost < best_cost:
                    best_cost = result.cost
                    best_result = result
            except Exception as e:
                logger.warning(f"  Restart {restart+1} failed: {e}")

        if best_result is None:
            raise RuntimeError("All calibration restarts failed")

        v0, kappa, theta, xi, rho = best_result.x
        best_params = HestonParams(
            S0=self.S0, v0=v0, kappa=kappa, theta=theta,
            xi=xi, rho=rho, r=self.r,
        )

        final_residuals = best_result.fun / self.weights
        rmse_iv = float(np.sqrt(np.mean(final_residuals**2)))

        logger.info(
            f"Calibration complete: v0={v0:.4f}, kappa={kappa:.4f}, "
            f"theta={theta:.4f}, xi={xi:.4f}, rho={rho:.4f}, "
            f"RMSE(IV)={rmse_iv:.4f}"
        )

        return {
            "params": best_params,
            "v0": v0, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho,
            "cost": best_cost, "rmse_iv": rmse_iv, "all_results": all_results,
        }
