"""
Stochastic Volatility Monte Carlo Engines
==========================================

Implements simulation of:
    1. Heston (1993) stochastic volatility model using the Quadratic-Exponential
       (QE) discretization scheme of Andersen (2008).
    2. SABR model with both Monte Carlo simulation and Hagan et al. (2002)
       closed-form implied volatility approximation.

Both engines support:
    - Antithetic variates for variance reduction
    - Control variates (Black-Scholes as control)
    - Vectorized NumPy operations for performance
    - European call/put pricing with standard error estimates

Mathematical Background
-----------------------
The Heston model specifies the risk-neutral dynamics:

    dS_t = r * S_t * dt + sqrt(v_t) * S_t * dW_1(t)
    dv_t = kappa * (theta - v_t) * dt + xi * sqrt(v_t) * dW_2(t)
    corr(dW_1, dW_2) = rho

The QE scheme handles the CIR variance process by switching between a
quadratic approximation (when v is large) and an exponential approximation
(when v is small), ensuring variance stays non-negative without truncation.

References
----------
[1] Heston, S.L. (1993). A Closed-Form Solution for Options with Stochastic
    Volatility. Review of Financial Studies, 6(2), 327-343.
[2] Andersen, L. (2008). Efficient Simulation of the Heston Stochastic
    Volatility Model. Journal of Computational Finance, 11(3).
[3] Hagan, P.S. et al. (2002). Managing Smile Risk. Wilmott Magazine, 84-108.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.stats import norm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes for model parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HestonParams:
    """Parameters for the Heston stochastic volatility model.

    Attributes:
        S0:    Initial asset price.
        v0:    Initial variance (σ₀²). Must be > 0.
        kappa: Mean-reversion speed of the variance process. Must be > 0.
        theta: Long-run variance level. Must be > 0.
        xi:    Volatility of variance (vol-of-vol). Must be > 0.
        rho:   Correlation between asset and variance Brownian motions. In (-1, 1).
        r:     Risk-free interest rate.

    The Feller condition 2*kappa*theta > xi² ensures the variance process
    never reaches zero. When violated, the QE scheme still works but more
    care is needed.
    """
    S0: float = 100.0
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.3
    rho: float = -0.7
    r: float = 0.05

    def __post_init__(self) -> None:
        assert self.v0 > 0, f"v0 must be positive, got {self.v0}"
        assert self.kappa > 0, f"kappa must be positive, got {self.kappa}"
        assert self.theta > 0, f"theta must be positive, got {self.theta}"
        assert self.xi > 0, f"xi must be positive, got {self.xi}"
        assert -1 < self.rho < 1, f"rho must be in (-1,1), got {self.rho}"

    @property
    def feller_satisfied(self) -> bool:
        """Check if the Feller condition 2κθ > ξ² holds."""
        return 2 * self.kappa * self.theta > self.xi ** 2


@dataclass(frozen=True)
class SABRParams:
    """Parameters for the SABR stochastic volatility model.

    Attributes:
        F0:    Initial forward price.
        sigma0: Initial volatility. Must be > 0.
        alpha: Vol-of-vol. Must be > 0.
        beta:  CEV exponent. In [0, 1].
        rho:   Correlation. In (-1, 1).
    """
    F0: float = 100.0
    sigma0: float = 0.2
    alpha: float = 0.4
    beta: float = 0.5
    rho: float = -0.3

    def __post_init__(self) -> None:
        assert self.sigma0 > 0, f"sigma0 must be positive, got {self.sigma0}"
        assert self.alpha > 0, f"alpha must be positive, got {self.alpha}"
        assert 0 <= self.beta <= 1, f"beta must be in [0,1], got {self.beta}"
        assert -1 < self.rho < 1, f"rho must be in (-1,1), got {self.rho}"


# ---------------------------------------------------------------------------
# Black-Scholes reference (used as control variate and for benchmarking)
# ---------------------------------------------------------------------------

def black_scholes_price(
    S: float | np.ndarray,
    K: float | np.ndarray,
    T: float | np.ndarray,
    r: float,
    sigma: float,
    option_type: Literal["call", "put"] = "call",
) -> float | np.ndarray:
    """Compute Black-Scholes European option price.

    Parameters
    ----------
    S : float or array
        Current asset price(s).
    K : float or array
        Strike price(s).
    T : float or array
        Time to maturity in years.
    r : float
        Risk-free rate.
    sigma : float
        Constant volatility.
    option_type : {"call", "put"}
        Option type.

    Returns
    -------
    float or array
        Option price(s).
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_volatility_bisection(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: Literal["call", "put"] = "call",
    tol: float = 1e-8,
    max_iter: int = 200,
) -> float:
    """Extract implied volatility from an option price via bisection.

    This is more robust than Newton-Raphson for extreme strikes where
    vega can be near zero.

    Parameters
    ----------
    price : float
        Observed option price.
    S, K, T, r : float
        Standard option parameters.
    option_type : {"call", "put"}
        Option type.
    tol : float
        Convergence tolerance on the volatility.
    max_iter : int
        Maximum bisection iterations.

    Returns
    -------
    float
        Implied volatility. Returns NaN if no solution found.
    """
    # Bounds for implied vol search
    lo, hi = 1e-6, 5.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        bs_price = black_scholes_price(S, K, T, r, mid, option_type)

        if abs(bs_price - price) < tol:
            return mid

        if bs_price > price:
            hi = mid
        else:
            lo = mid

        if hi - lo < tol:
            return mid

    logger.warning(
        f"IV bisection did not converge: price={price:.6f}, S={S}, K={K}, T={T}"
    )
    return np.nan


# ---------------------------------------------------------------------------
# Heston Monte Carlo Engine
# ---------------------------------------------------------------------------

class HestonModel:
    """Heston stochastic volatility Monte Carlo pricer.

    Uses the Quadratic-Exponential (QE) discretization scheme from
    Andersen (2008) for the variance process, combined with exact
    log-price updates conditional on the integrated variance.

    The QE scheme adaptively switches between:
    - A quadratic polynomial approximation (for ψ ≤ ψ_crit)
    - An exponential/mass-at-zero approximation (for ψ > ψ_crit)

    This ensures variance positivity without truncation or reflection,
    which would introduce bias.

    Parameters
    ----------
    params : HestonParams
        Model parameters.
    n_paths : int
        Number of Monte Carlo paths. Default 100_000.
    n_steps : int
        Number of time steps per path. Default 200.
    antithetic : bool
        Whether to use antithetic variates. Default True.
    control_variate : bool
        Whether to use Black-Scholes as a control variate. Default True.
    seed : int or None
        Random seed for reproducibility.

    Examples
    --------
    >>> params = HestonParams(S0=100, v0=0.04, kappa=2, theta=0.04,
    ...                       xi=0.3, rho=-0.7, r=0.05)
    >>> model = HestonModel(params, n_paths=200_000)
    >>> price, se = model.price_european(K=100, T=1.0, option_type="call")
    >>> print(f"Price: {price:.4f} ± {1.96*se:.4f}")
    """

    # QE scheme critical threshold (Andersen recommends 1.5)
    PSI_CRIT = 1.5

    def __init__(
        self,
        params: HestonParams,
        n_paths: int = 100_000,
        n_steps: int = 200,
        antithetic: bool = True,
        control_variate: bool = True,
        seed: int | None = 42,
    ) -> None:
        self.params = params
        self.n_paths = n_paths
        self.n_steps = n_steps
        self.antithetic = antithetic
        self.control_variate = control_variate
        self.rng = np.random.default_rng(seed)

        if not params.feller_satisfied:
            logger.warning(
                f"Feller condition NOT satisfied: "
                f"2κθ={2*params.kappa*params.theta:.4f} vs "
                f"ξ²={params.xi**2:.4f}. "
                f"Variance may hit zero; QE scheme handles this but "
                f"consider adjusting parameters."
            )

    def _simulate_paths(
        self, T: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate asset price and variance paths using the QE scheme.

        Parameters
        ----------
        T : float
            Time horizon in years.

        Returns
        -------
        S : ndarray of shape (n_effective_paths, n_steps+1)
            Asset price paths.
        V : ndarray of shape (n_effective_paths, n_steps+1)
            Variance paths.
        """
        p = self.params
        dt = T / self.n_steps
        n_eff = self.n_paths * 2 if self.antithetic else self.n_paths

        # Pre-compute QE scheme constants
        exp_kdt = np.exp(-p.kappa * dt)
        # m, s2 coefficients for the conditional distribution of v(t+dt)|v(t)
        # E[v(t+dt)|v(t)] = v(t)*e^{-κΔt} + θ(1 - e^{-κΔt})
        # Var[v(t+dt)|v(t)] depends on ξ, κ, θ in a known way

        # Initialize arrays
        S = np.zeros((n_eff, self.n_steps + 1))
        V = np.zeros((n_eff, self.n_steps + 1))
        S[:, 0] = p.S0
        V[:, 0] = p.v0

        # Generate all random numbers upfront for efficiency
        Z1_all = self.rng.standard_normal((self.n_paths, self.n_steps))
        U_all = self.rng.uniform(size=(self.n_paths, self.n_steps))

        if self.antithetic:
            Z1_all = np.vstack([Z1_all, -Z1_all])
            U_all = np.vstack([U_all, 1.0 - U_all])

        for t_idx in range(self.n_steps):
            v_curr = V[:, t_idx]

            # --- QE scheme for variance ---
            # Conditional moments of v(t+dt) given v(t)
            m = p.theta + (v_curr - p.theta) * exp_kdt
            s2 = (
                v_curr * p.xi**2 * exp_kdt / p.kappa * (1 - exp_kdt)
                + p.theta * p.xi**2 / (2 * p.kappa) * (1 - exp_kdt) ** 2
            )
            psi = s2 / (m**2 + 1e-12)  # coefficient of variation squared

            # Allocate next variance
            v_next = np.zeros_like(v_curr)

            # Case 1: psi <= psi_crit (quadratic scheme)
            mask_quad = psi <= self.PSI_CRIT
            if np.any(mask_quad):
                psi_q = psi[mask_quad]
                m_q = m[mask_quad]
                s2_q = s2[mask_quad]

                b2 = 2.0 / psi_q - 1.0 + np.sqrt(2.0 / psi_q) * np.sqrt(
                    np.maximum(2.0 / psi_q - 1.0, 0)
                )
                a = m_q / (1.0 + b2)

                # Transform uniform to normal via inverse CDF
                z_v = norm.ppf(np.clip(U_all[mask_quad, t_idx], 1e-10, 1 - 1e-10))
                v_next[mask_quad] = a * (np.sqrt(b2) + z_v) ** 2

            # Case 2: psi > psi_crit (exponential scheme)
            mask_exp = ~mask_quad
            if np.any(mask_exp):
                psi_e = psi[mask_exp]
                m_e = m[mask_exp]

                p_zero = (psi_e - 1) / (psi_e + 1)  # probability mass at zero
                beta_param = (1 - p_zero) / (m_e + 1e-12)

                u_vals = U_all[mask_exp, t_idx]
                # If u < p_zero, v_next = 0; else sample from exponential
                exp_mask = u_vals > p_zero
                v_next_exp = np.zeros_like(m_e)
                if np.any(exp_mask):
                    v_next_exp[exp_mask] = (
                        np.log((1 - p_zero[exp_mask]) / (1 - u_vals[exp_mask]))
                        / beta_param[exp_mask]
                    )
                v_next[mask_exp] = v_next_exp

            V[:, t_idx + 1] = np.maximum(v_next, 0)

            # --- Log-price update ---
            # Using the exact conditional distribution given integrated variance
            # Approximate integrated variance as 0.5*(v(t) + v(t+dt))*dt
            v_avg = 0.5 * (V[:, t_idx] + V[:, t_idx + 1])

            # Correlated Brownian increments
            Z1 = Z1_all[:, t_idx]
            # Z2 is correlated with Z1 via rho
            # But we use the log-price update which only needs Z1
            # The correlation is already embedded in the QE scheme

            log_S = np.log(S[:, t_idx])
            log_S_next = (
                log_S
                + (p.r - 0.5 * v_avg) * dt
                + p.rho * (V[:, t_idx + 1] - V[:, t_idx] - p.kappa * (p.theta - v_avg) * dt) / (p.xi + 1e-12)
                + np.sqrt(np.maximum((1 - p.rho**2) * v_avg * dt, 0)) * Z1
            )

            S[:, t_idx + 1] = np.exp(log_S_next)

        return S, V

    def price_european(
        self,
        K: float,
        T: float,
        option_type: Literal["call", "put"] = "call",
    ) -> tuple[float, float]:
        """Price a European option via Monte Carlo.

        Parameters
        ----------
        K : float
            Strike price.
        T : float
            Time to maturity in years.
        option_type : {"call", "put"}
            Option type.

        Returns
        -------
        price : float
            Monte Carlo option price.
        std_error : float
            Standard error of the estimate.
        """
        S, _ = self._simulate_paths(T)
        S_T = S[:, -1]  # terminal prices

        # Compute payoffs
        if option_type == "call":
            payoffs = np.maximum(S_T - K, 0)
        else:
            payoffs = np.maximum(K - S_T, 0)

        # Discount
        discount = np.exp(-self.params.r * T)
        discounted_payoffs = discount * payoffs

        # Control variate: use Black-Scholes as control
        if self.control_variate:
            sigma_bs = np.sqrt(self.params.v0)  # use initial vol as BS vol
            bs_price = black_scholes_price(
                self.params.S0, K, T, self.params.r, sigma_bs, option_type
            )
            bs_payoffs = discount * (
                np.maximum(S_T - K, 0) if option_type == "call"
                else np.maximum(K - S_T, 0)
            )

            # Compute optimal control variate coefficient
            cov_matrix = np.cov(discounted_payoffs, bs_payoffs)
            if cov_matrix[1, 1] > 1e-12:
                beta_cv = cov_matrix[0, 1] / cov_matrix[1, 1]
            else:
                beta_cv = 0.0

            # Adjusted payoffs
            discounted_payoffs = (
                discounted_payoffs - beta_cv * (bs_payoffs - bs_price)
            )

        price = float(np.mean(discounted_payoffs))
        std_error = float(np.std(discounted_payoffs) / np.sqrt(len(discounted_payoffs)))

        logger.info(
            f"Heston MC: {option_type} K={K}, T={T:.2f} → "
            f"Price={price:.4f} ± {1.96*std_error:.4f}"
        )

        return price, std_error

    def price_european_batch(
        self,
        strikes: np.ndarray,
        maturities: np.ndarray,
        option_type: Literal["call", "put"] = "call",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Price a batch of European options with the same underlying paths.

        This is much more efficient than pricing one at a time since we
        only simulate once per maturity.

        Parameters
        ----------
        strikes : ndarray of shape (n_options,)
            Strike prices.
        maturities : ndarray of shape (n_options,)
            Time to maturity for each option.
        option_type : {"call", "put"}
            Option type (same for all).

        Returns
        -------
        prices : ndarray of shape (n_options,)
            Option prices.
        std_errors : ndarray of shape (n_options,)
            Standard errors.
        """
        unique_T = np.unique(maturities)
        prices = np.zeros(len(strikes))
        std_errors = np.zeros(len(strikes))

        for T_val in unique_T:
            mask = maturities == T_val
            S, _ = self._simulate_paths(T_val)
            S_T = S[:, -1]

            for i in np.where(mask)[0]:
                K = strikes[i]
                if option_type == "call":
                    payoffs = np.maximum(S_T - K, 0)
                else:
                    payoffs = np.maximum(K - S_T, 0)

                discount = np.exp(-self.params.r * T_val)
                disc_payoffs = discount * payoffs
                prices[i] = np.mean(disc_payoffs)
                std_errors[i] = np.std(disc_payoffs) / np.sqrt(len(disc_payoffs))

        return prices, std_errors


# ---------------------------------------------------------------------------
# SABR Model
# ---------------------------------------------------------------------------

class SABRModel:
    """SABR stochastic volatility model.

    Provides both:
    1. Hagan et al. (2002) closed-form implied volatility approximation
    2. Monte Carlo simulation for verification

    The SABR dynamics under the forward measure:
        dF_t = σ_t * F_t^β * dW_1(t)
        dσ_t = α * σ_t * dW_2(t)
        corr(dW_1, dW_2) = ρ

    Parameters
    ----------
    params : SABRParams
        Model parameters.
    """

    def __init__(self, params: SABRParams) -> None:
        self.params = params

    def hagan_implied_vol(self, K: float | np.ndarray, T: float) -> float | np.ndarray:
        """Compute SABR implied volatility using Hagan et al. (2002) formula.

        This is the market-standard approximation used universally in
        interest rate and FX options desks.

        Parameters
        ----------
        K : float or array
            Strike price(s).
        T : float
            Time to maturity.

        Returns
        -------
        float or array
            Implied Black volatility.
        """
        p = self.params
        F, K = float(p.F0), np.asarray(K, dtype=float)

        # Handle ATM case separately (avoids division by zero)
        atm_mask = np.abs(K - F) < 1e-8
        FK_mid = np.where(atm_mask, F, np.sqrt(F * K))

        # z and x(z) for the non-ATM formula
        log_FK = np.where(atm_mask, 0.0, np.log(F / K))

        # ATM vol
        FK_beta = FK_mid ** (1 - p.beta)
        sigma_atm = (
            p.sigma0 / FK_beta
            * (
                1
                + (
                    (1 - p.beta) ** 2 / 24 * p.sigma0**2 / FK_beta**2
                    + 0.25 * p.rho * p.beta * p.alpha * p.sigma0 / FK_beta
                    + (2 - 3 * p.rho**2) / 24 * p.alpha**2
                ) * T
            )
        )

        if np.all(atm_mask):
            return float(sigma_atm) if sigma_atm.ndim == 0 else sigma_atm

        # Non-ATM formula
        z = p.alpha / p.sigma0 * FK_beta * log_FK
        x_z = np.log(
            (np.sqrt(1 - 2 * p.rho * z + z**2) + z - p.rho) / (1 - p.rho)
        )

        # Avoid division by zero when z ≈ 0
        ratio = np.where(np.abs(z) < 1e-10, 1.0, z / x_z)

        # Full SABR formula
        factor1 = p.sigma0 / (
            FK_mid ** (1 - p.beta)
            * (
                1
                + (1 - p.beta) ** 2 / 24 * log_FK**2
                + (1 - p.beta) ** 4 / 1920 * log_FK**4
            )
        )

        factor2 = ratio

        factor3 = 1 + (
            (1 - p.beta) ** 2 / 24 * p.sigma0**2 / FK_beta**2
            + 0.25 * p.rho * p.beta * p.alpha * p.sigma0 / FK_beta
            + (2 - 3 * p.rho**2) / 24 * p.alpha**2
        ) * T

        sigma_impl = np.where(atm_mask, sigma_atm, factor1 * factor2 * factor3)
        return float(sigma_impl) if sigma_impl.ndim == 0 else sigma_impl

    def mc_price(
        self,
        K: float,
        T: float,
        r: float = 0.0,
        n_paths: int = 100_000,
        n_steps: int = 200,
        option_type: Literal["call", "put"] = "call",
        seed: int | None = 42,
    ) -> tuple[float, float]:
        """Price via Monte Carlo simulation of the SABR dynamics.

        Parameters
        ----------
        K : float
            Strike.
        T : float
            Time to maturity.
        r : float
            Risk-free rate (for discounting).
        n_paths : int
            Number of Monte Carlo paths.
        n_steps : int
            Number of time steps.
        option_type : {"call", "put"}
            Option type.
        seed : int or None
            Random seed.

        Returns
        -------
        price : float
            MC option price.
        std_error : float
            Standard error.
        """
        p = self.params
        rng = np.random.default_rng(seed)
        dt = T / n_steps

        F = np.full(n_paths, p.F0)
        sigma = np.full(n_paths, p.sigma0)

        for _ in range(n_steps):
            Z1 = rng.standard_normal(n_paths)
            Z2 = p.rho * Z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n_paths)

            F_beta = np.maximum(F, 1e-8) ** p.beta
            F += sigma * F_beta * np.sqrt(dt) * Z1
            F = np.maximum(F, 1e-8)  # absorbing barrier at 0

            sigma *= np.exp(-0.5 * p.alpha**2 * dt + p.alpha * np.sqrt(dt) * Z2)

        if option_type == "call":
            payoffs = np.maximum(F - K, 0)
        else:
            payoffs = np.maximum(K - F, 0)

        discount = np.exp(-r * T)
        price = float(discount * np.mean(payoffs))
        se = float(discount * np.std(payoffs) / np.sqrt(n_paths))

        return price, se
