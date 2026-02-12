"""
Synthetic Training Data Generator
==================================

Generates labeled (features, price) pairs for training the neural pricer
by running the Heston Monte Carlo engine across a wide range of parameters.

The key design choice is how to sample the parameter space:
    - We use quasi-random Sobol sequences instead of uniform random sampling.
      Sobol sequences provide much better coverage of the parameter space
      (lower discrepancy), which means the neural network sees a more
      representative training set with the same number of samples.
    - Parameter ranges are chosen to cover realistic market conditions while
      including some extreme scenarios for robustness.

Feature Engineering
-------------------
Raw inputs [S, K, T, r, v0, kappa, theta, xi, rho] are transformed to:
    [log(S/K), T, r, v0, kappa, theta, xi, rho]

Using log-moneyness log(S/K) instead of separate S, K is critical because:
    1. The pricing function depends on S/K (homogeneity of degree 1 in S, K)
    2. Reduces dimensionality by 1
    3. Dramatically improves generalization (the network learns the shape
       of the smile rather than memorizing specific S, K combinations)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from .stochastic_models import HestonModel, HestonParams

logger = logging.getLogger(__name__)


@dataclass
class ParameterRanges:
    """Defines the sampling ranges for each Heston parameter.

    These ranges cover the vast majority of equity and FX option markets.
    Extreme parameters (high xi, very short/long T) are included to make
    the neural network robust to edge cases.

    Attributes:
        log_moneyness: Range for log(S/K). [-0.5, 0.5] covers deep OTM to deep ITM.
        T:      Maturity range in years.
        r:      Risk-free rate range.
        v0:     Initial variance range.
        kappa:  Mean-reversion speed range.
        theta:  Long-run variance range.
        xi:     Vol-of-vol range.
        rho:    Correlation range.
    """
    log_moneyness: tuple[float, float] = (-0.5, 0.5)
    T: tuple[float, float] = (0.05, 2.0)
    r: tuple[float, float] = (0.0, 0.10)
    v0: tuple[float, float] = (0.01, 0.15)
    kappa: tuple[float, float] = (0.5, 5.0)
    theta: tuple[float, float] = (0.01, 0.15)
    xi: tuple[float, float] = (0.1, 0.8)
    rho: tuple[float, float] = (-0.95, -0.1)

    def to_bounds(self) -> tuple[list[float], list[float]]:
        """Return lower and upper bounds as separate lists.

        Returns
        -------
        lower : list of 8 floats
        upper : list of 8 floats
        """
        ranges = [
            self.log_moneyness, self.T, self.r, self.v0,
            self.kappa, self.theta, self.xi, self.rho,
        ]
        lower = [r[0] for r in ranges]
        upper = [r[1] for r in ranges]
        return lower, upper


def generate_sobol_samples(
    n_samples: int,
    param_ranges: ParameterRanges | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Generate quasi-random parameter samples using Sobol sequences.

    Sobol sequences are low-discrepancy sequences that fill the parameter
    space more uniformly than pseudo-random sampling. For n_samples, the
    effective coverage is roughly equivalent to n^2 pseudo-random samples.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    param_ranges : ParameterRanges, optional
        Parameter bounds. Uses defaults if not provided.
    seed : int
        Random seed for the Sobol scramble.

    Returns
    -------
    ndarray of shape (n_samples, 8)
        Columns: [log_moneyness, T, r, v0, kappa, theta, xi, rho]
    """
    if param_ranges is None:
        param_ranges = ParameterRanges()

    lower, upper = param_ranges.to_bounds()
    dim = len(lower)

    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)

    m = int(np.ceil(np.log2(n_samples)))
    n_sobol = 2**m
    unit_samples = sampler.random(n_sobol)[:n_samples]

    lower_arr = np.array(lower)
    upper_arr = np.array(upper)
    samples = unit_samples * (upper_arr - lower_arr) + lower_arr

    return samples


def generate_heston_dataset(
    n_samples: int = 50_000,
    param_ranges: ParameterRanges | None = None,
    S0: float = 100.0,
    n_mc_paths: int = 50_000,
    n_mc_steps: int = 100,
    option_type: Literal["call", "put"] = "call",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a labeled dataset of (features, prices) using Heston MC.

    This is the main data generation function. For each parameter combination
    sampled from the Sobol sequence, we run a Heston Monte Carlo simulation
    to compute the true option price.

    Parameters
    ----------
    n_samples : int
        Number of (feature, price) pairs to generate.
    param_ranges : ParameterRanges, optional
        Parameter sampling ranges.
    S0 : float
        Reference asset price (fixed; moneyness encodes S/K).
    n_mc_paths : int
        Number of MC paths per pricing. Higher = more accurate labels.
    n_mc_steps : int
        Number of MC time steps.
    option_type : {"call", "put"}
        Option type for all samples.
    seed : int
        Random seed.

    Returns
    -------
    dict with keys:
        "X" : ndarray of shape (n_valid, 8)
            Features: [log_moneyness, T, r, v0, kappa, theta, xi, rho]
        "y" : ndarray of shape (n_valid,)
            Option prices (MC estimates).
        "std_errors" : ndarray of shape (n_valid,)
            MC standard errors for each price.
        "n_generated" : int
            Total samples attempted.
        "n_valid" : int
            Samples with valid (positive, finite) prices.
    """
    if param_ranges is None:
        param_ranges = ParameterRanges()

    samples = generate_sobol_samples(n_samples, param_ranges, seed)
    logger.info(f"Generated {n_samples} Sobol parameter samples")

    features = []
    prices = []
    std_errors = []
    n_failed = 0

    for i in tqdm(range(n_samples), desc="Generating Heston MC prices"):
        log_m, T, r, v0, kappa, theta, xi, rho = samples[i]

        # Convert log-moneyness to strike: log(S/K) = log_m  =>  K = S * exp(-log_m)
        K = S0 * np.exp(-log_m)

        try:
            params = HestonParams(
                S0=S0, v0=v0, kappa=kappa, theta=theta,
                xi=xi, rho=rho, r=r,
            )
            model = HestonModel(
                params,
                n_paths=n_mc_paths,
                n_steps=n_mc_steps,
                antithetic=True,
                control_variate=True,
                seed=seed + i,
            )
            price, se = model.price_european(K=K, T=T, option_type=option_type)

            # Filter out invalid prices (negative, NaN, huge std error)
            if np.isfinite(price) and price > 0 and se < price * 0.5:
                features.append(samples[i])
                prices.append(price)
                std_errors.append(se)
            else:
                n_failed += 1

        except Exception as e:
            logger.debug(f"Sample {i} failed: {e}")
            n_failed += 1

    X = np.array(features)
    y = np.array(prices)
    se_arr = np.array(std_errors)

    logger.info(
        f"Dataset generation complete: {len(y)} valid / {n_samples} total "
        f"({n_failed} failed/filtered)"
    )

    return {
        "X": X,
        "y": y,
        "std_errors": se_arr,
        "n_generated": n_samples,
        "n_valid": len(y),
    }


def generate_quick_dataset(
    n_samples: int = 5_000,
    S0: float = 100.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a smaller dataset quickly for testing and demos.

    Uses fewer MC paths (10,000) and steps (50) for speed.
    Good for verifying the pipeline works before committing to
    a full 50k-sample generation run.

    Parameters
    ----------
    n_samples : int
        Number of samples. Default 5000.
    S0 : float
        Reference asset price.
    seed : int
        Random seed.

    Returns
    -------
    dict
        Same structure as generate_heston_dataset output.
    """
    return generate_heston_dataset(
        n_samples=n_samples,
        S0=S0,
        n_mc_paths=10_000,
        n_mc_steps=50,
        seed=seed,
    )


def train_val_test_split(
    dataset: dict[str, np.ndarray],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Split dataset into train/validation/test sets.

    Parameters
    ----------
    dataset : dict
        Output of generate_heston_dataset.
    val_frac : float
        Fraction for validation.
    test_frac : float
        Fraction for test.
    seed : int
        Random seed for shuffling.

    Returns
    -------
    dict with keys:
        "X_train", "y_train", "X_val", "y_val", "X_test", "y_test"
    """
    rng = np.random.default_rng(seed)
    n = len(dataset["y"])
    indices = rng.permutation(n)

    n_test = int(n * test_frac)
    n_val = int(n * val_frac)

    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    return {
        "X_train": dataset["X"][train_idx],
        "y_train": dataset["y"][train_idx],
        "X_val": dataset["X"][val_idx],
        "y_val": dataset["y"][val_idx],
        "X_test": dataset["X"][test_idx],
        "y_test": dataset["y"][test_idx],
    }
