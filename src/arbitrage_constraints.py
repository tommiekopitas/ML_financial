"""
No-Arbitrage Constraints for Neural Option Pricing
====================================================

Implements differentiable penalty terms that enforce fundamental no-arbitrage
conditions on the neural network's output. Without these constraints, a
neural pricer may produce prices that allow riskless profit — a critical
flaw for any production system.

Three Fundamental No-Arbitrage Conditions
-----------------------------------------

1. **Non-negativity**: C(S, K, T) ≥ 0
   Option prices cannot be negative. Enforced architecturally via Softplus output.

2. **Calendar Spread Arbitrage** (monotonicity in T):
   ∂C/∂T ≥ 0
   A longer-dated option is worth at least as much as a shorter-dated one
   (for European options). Violation would allow selling the long-dated option
   and buying the short-dated one for guaranteed profit.

3. **Butterfly Spread Arbitrage** (convexity in K):
   ∂²C/∂K² ≥ 0
   This is equivalent to requiring a non-negative risk-neutral density.
   Violation would allow constructing a butterfly spread with negative cost
   but non-negative payoff.

Implementation
--------------
We compute these conditions via automatic differentiation through the neural
network and add soft penalty terms to the loss function:

    L_total = L_MSE + λ_cal * L_calendar + λ_but * L_butterfly

where L_calendar and L_butterfly penalize violations using a smooth hinge loss.

References
----------
[1] Ruf, J. & Wang, W. (2020). Neural Networks for Option Pricing and Hedging.
    Quantitative Finance, 20(9), 1489-1503.
[2] Ackerer, D. et al. (2020). Deep Learning for Arbitrage-Free Implied
    Volatility Surfaces. SSRN working paper.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ArbitragePenalty(nn.Module):
    """Computes differentiable no-arbitrage penalty terms.

    This module takes the neural network's pricing function and input batch,
    computes the relevant partial derivatives via autograd, and returns
    penalty terms for calendar spread and butterfly spread violations.

    Parameters
    ----------
    lambda_calendar : float
        Weight for calendar spread penalty. Default 10.0.
    lambda_butterfly : float
        Weight for butterfly spread penalty. Default 10.0.
    softness : float
        Softness parameter for the smooth hinge loss. Larger = smoother.
        Default 0.01.

    Examples
    --------
    >>> penalty = ArbitragePenalty(lambda_calendar=10.0, lambda_butterfly=10.0)
    >>> loss_arb, metrics = penalty(model, inputs)
    >>> total_loss = mse_loss + loss_arb
    """

    def __init__(
        self,
        lambda_calendar: float = 10.0,
        lambda_butterfly: float = 10.0,
        softness: float = 0.01,
    ) -> None:
        super().__init__()
        self.lambda_calendar = lambda_calendar
        self.lambda_butterfly = lambda_butterfly
        self.softness = softness

    def _smooth_hinge(self, x: torch.Tensor) -> torch.Tensor:
        """Smooth approximation to max(-x, 0) for penalizing negative values.

        Uses the softplus function: softplus(-x/ε) * ε ≈ max(-x, 0) as ε → 0.

        Parameters
        ----------
        x : Tensor
            Values that should be non-negative. Negative values are penalized.

        Returns
        -------
        Tensor
            Penalty values (≈ 0 when x > 0, ≈ |x| when x < 0).
        """
        return self.softness * torch.nn.functional.softplus(-x / self.softness)

    def forward(
        self,
        model: nn.Module,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute no-arbitrage penalty terms.

        The input tensor is expected to have columns:
            [log_moneyness, T, r, v0, kappa, theta, xi, rho]
        where column 0 = log(S/K) and column 1 = T (maturity).

        Parameters
        ----------
        model : nn.Module
            The neural pricing model. Must accept inputs and return prices.
        inputs : Tensor of shape (batch_size, 8)
            Input features with requires_grad=True for T and log_moneyness.

        Returns
        -------
        penalty : Tensor
            Scalar penalty term to add to the loss.
        metrics : dict
            Diagnostic metrics:
            - "calendar_violations": fraction of samples violating ∂C/∂T ≥ 0
            - "butterfly_violations": fraction violating ∂²C/∂K² ≥ 0
            - "penalty_calendar": raw calendar penalty value
            - "penalty_butterfly": raw butterfly penalty value
        """
        # Ensure inputs require gradients for differentiation
        inputs_grad = inputs.detach().clone().requires_grad_(True)

        # Forward pass
        prices = model(inputs_grad)

        # --- Calendar spread: ∂C/∂T ≥ 0 ---
        # T is column index 1
        dC_dT = torch.autograd.grad(
            outputs=prices,
            inputs=inputs_grad,
            grad_outputs=torch.ones_like(prices),
            create_graph=True,
            retain_graph=True,
        )[0][:, 1]  # gradient w.r.t. T (column 1)

        calendar_penalty = self._smooth_hinge(dC_dT).mean()
        calendar_violations = (dC_dT < 0).float().mean().item()

        # --- Butterfly spread: ∂²C/∂K² ≥ 0 ---
        # We work with log-moneyness m = log(S/K), column index 0
        # ∂C/∂K = -e^{-m} * ∂C/∂m * (1/K)   (chain rule)
        # For convexity, we need ∂²C/∂m² (sign is preserved under the transform)

        dC_dm = torch.autograd.grad(
            outputs=prices,
            inputs=inputs_grad,
            grad_outputs=torch.ones_like(prices),
            create_graph=True,
            retain_graph=True,
        )[0][:, 0]  # gradient w.r.t. log-moneyness (column 0)

        d2C_dm2 = torch.autograd.grad(
            outputs=dC_dm,
            inputs=inputs_grad,
            grad_outputs=torch.ones_like(dC_dm),
            create_graph=True,
            retain_graph=True,
        )[0][:, 0]  # second derivative

        # For butterfly arbitrage: ∂²C/∂K² ≥ 0
        # In log-moneyness space, this translates to checking a combination
        # of first and second derivatives. For simplicity and effectiveness,
        # we penalize d2C_dm2 < 0 directly (slightly conservative).
        butterfly_penalty = self._smooth_hinge(d2C_dm2).mean()
        butterfly_violations = (d2C_dm2 < 0).float().mean().item()

        # Total penalty
        total_penalty = (
            self.lambda_calendar * calendar_penalty
            + self.lambda_butterfly * butterfly_penalty
        )

        metrics = {
            "calendar_violations": calendar_violations,
            "butterfly_violations": butterfly_violations,
            "penalty_calendar": calendar_penalty.item(),
            "penalty_butterfly": butterfly_penalty.item(),
        }

        return total_penalty, metrics


def check_put_call_parity(
    call_price: torch.Tensor,
    put_price: torch.Tensor,
    S: torch.Tensor,
    K: torch.Tensor,
    T: torch.Tensor,
    r: float,
    tol: float = 0.01,
) -> dict[str, float]:
    """Check put-call parity: C - P = S - K*exp(-rT).

    Parameters
    ----------
    call_price, put_price : Tensor
        Neural network call and put prices.
    S, K, T : Tensor
        Option parameters.
    r : float
        Risk-free rate.
    tol : float
        Tolerance for parity violation.

    Returns
    -------
    dict
        - "max_violation": maximum absolute parity violation
        - "mean_violation": mean absolute violation
        - "pct_within_tol": percentage of samples within tolerance
    """
    parity_lhs = call_price - put_price
    parity_rhs = S - K * torch.exp(-r * T)
    violations = torch.abs(parity_lhs - parity_rhs)

    return {
        "max_violation": violations.max().item(),
        "mean_violation": violations.mean().item(),
        "pct_within_tol": (violations < tol).float().mean().item() * 100,
    }
