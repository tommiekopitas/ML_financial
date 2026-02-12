"""
Utility Functions
=================

Helpers for:
    - Option payoff calculations
    - Visualization (2D plots, 3D volatility surfaces)
    - Performance timing decorators
    - Data normalization for neural network training
"""

from __future__ import annotations

import time
import functools
import logging
from typing import Callable

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Timing decorator
# ---------------------------------------------------------------------------

def timer(func: Callable) -> Callable:
    """Decorator that logs execution time of a function."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} executed in {elapsed:.4f}s")
        return result

    return wrapper


# ---------------------------------------------------------------------------
# Data normalization
# ---------------------------------------------------------------------------

class FeatureNormalizer:
    """Z-score normalizer that stores mean/std for inference time.

    Attributes:
        mean : ndarray
            Per-feature mean computed from training data.
        std : ndarray
            Per-feature standard deviation.
    """

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FeatureNormalizer":
        """Compute mean and std from training data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training features.

        Returns
        -------
        self
        """
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0  # avoid division by zero
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply normalization."""
        assert self.mean is not None, "Call fit() first"
        return (X - self.mean) / self.std

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X_norm: np.ndarray) -> np.ndarray:
        """Reverse the normalization."""
        assert self.mean is not None, "Call fit() first"
        return X_norm * self.std + self.mean


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_mc_convergence(
    prices_by_n: dict[int, float],
    true_price: float | None = None,
    title: str = "Monte Carlo Convergence",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot MC price convergence as a function of number of paths.

    Parameters
    ----------
    prices_by_n : dict
        Mapping from n_paths to estimated price.
    true_price : float, optional
        True price for reference line.
    title : str
        Plot title.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    matplotlib.Figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    ns = sorted(prices_by_n.keys())
    prices = [prices_by_n[n] for n in ns]

    ax.semilogx(ns, prices, "o-", color="#2563eb", linewidth=2, markersize=6)

    if true_price is not None:
        ax.axhline(true_price, color="#dc2626", linestyle="--", linewidth=1.5,
                    label=f"Reference: {true_price:.4f}")
        ax.legend(fontsize=12)

    ax.set_xlabel("Number of MC Paths", fontsize=13)
    ax.set_ylabel("Option Price", fontsize=13)
    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved convergence plot to {save_path}")

    return fig


def plot_volatility_surface(
    strikes: np.ndarray,
    maturities: np.ndarray,
    impl_vols: np.ndarray,
    title: str = "Implied Volatility Surface",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot a 3D implied volatility surface.

    Parameters
    ----------
    strikes : ndarray of shape (n_K,)
        Strike prices.
    maturities : ndarray of shape (n_T,)
        Maturities.
    impl_vols : ndarray of shape (n_T, n_K)
        Implied volatility grid.
    title : str
        Plot title.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    matplotlib.Figure
    """
    K_grid, T_grid = np.meshgrid(strikes, maturities)

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        K_grid, T_grid, impl_vols,
        cmap=cm.coolwarm, alpha=0.85, edgecolor="k", linewidth=0.2
    )

    ax.set_xlabel("Strike (K)", fontsize=12, labelpad=10)
    ax.set_ylabel("Maturity (T)", fontsize=12, labelpad=10)
    ax.set_zlabel("Implied Vol (σ)", fontsize=12, labelpad=10)
    ax.set_title(title, fontsize=15, fontweight="bold", pad=20)
    ax.view_init(elev=25, azim=-45)

    fig.colorbar(surf, shrink=0.5, aspect=15, label="Implied Volatility")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved vol surface to {save_path}")

    return fig


def plot_training_history(
    train_losses: list[float],
    val_losses: list[float],
    arb_violations: list[float] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot neural network training curves.

    Parameters
    ----------
    train_losses : list
        Training loss per epoch.
    val_losses : list
        Validation loss per epoch.
    arb_violations : list, optional
        Arbitrage violation rate per epoch.
    save_path : str, optional
        Path to save.

    Returns
    -------
    matplotlib.Figure
    """
    n_plots = 2 if arb_violations else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))

    if n_plots == 1:
        axes = [axes]

    # Loss curves
    epochs = range(1, len(train_losses) + 1)
    axes[0].semilogy(epochs, train_losses, label="Train", color="#2563eb", linewidth=2)
    axes[0].semilogy(epochs, val_losses, label="Validation", color="#dc2626", linewidth=2)
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("MSE Loss (log scale)", fontsize=12)
    axes[0].set_title("Training Loss", fontsize=14, fontweight="bold")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Arbitrage violations
    if arb_violations:
        axes[1].plot(
            epochs[:len(arb_violations)], arb_violations,
            color="#059669", linewidth=2
        )
        axes[1].set_xlabel("Epoch", fontsize=12)
        axes[1].set_ylabel("Violation Rate (%)", fontsize=12)
        axes[1].set_title("Arbitrage Violations", fontsize=14, fontweight="bold")
        axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_greeks_comparison(
    strikes: np.ndarray,
    greeks_mc: dict[str, np.ndarray],
    greeks_nn: dict[str, np.ndarray],
    save_path: str | None = None,
) -> plt.Figure:
    """Plot comparison of Greeks from MC finite differences vs neural AD.

    Parameters
    ----------
    strikes : ndarray
        Strike prices.
    greeks_mc : dict
        MC finite-difference Greeks {"delta": ..., "gamma": ..., "vega": ...}.
    greeks_nn : dict
        Neural network AD Greeks.
    save_path : str, optional
        Path to save.

    Returns
    -------
    matplotlib.Figure
    """
    greek_names = [k for k in greeks_mc if k in greeks_nn]
    n_greeks = len(greek_names)

    fig, axes = plt.subplots(1, n_greeks, figsize=(6 * n_greeks, 5))
    if n_greeks == 1:
        axes = [axes]

    colors = {"mc": "#2563eb", "nn": "#dc2626"}

    for ax, name in zip(axes, greek_names):
        ax.plot(strikes, greeks_mc[name], "o-", color=colors["mc"],
                label="MC (finite diff)", markersize=4, linewidth=1.5)
        ax.plot(strikes, greeks_nn[name], "s--", color=colors["nn"],
                label="Neural (AD)", markersize=4, linewidth=1.5)
        ax.set_xlabel("Strike", fontsize=12)
        ax.set_ylabel(name.capitalize(), fontsize=12)
        ax.set_title(f"{name.capitalize()}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Greeks: MC vs Neural Network", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
