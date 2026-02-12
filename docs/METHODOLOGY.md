# Methodology: Neural Stochastic Volatility Pricing

## 1. Problem Statement

We seek to learn a mapping f_theta that approximates the Heston option pricing function:

    C(S, K, T, r, v0, kappa, theta, xi, rho) ≈ f_theta(log(S/K), T, r, v0, kappa, theta, xi, rho)

The trained neural network should:
1. Be accurate (< 0.5% relative error vs Monte Carlo)
2. Be fast (> 10,000x speedup over MC)
3. Satisfy no-arbitrage constraints (monotonicity in T, convexity in K)
4. Produce smooth, differentiable Greeks via automatic differentiation

## 2. Heston Model: QE Discretization

### Why Not Euler?

The naive Euler discretization of the CIR variance process:

    v(t+dt) = v(t) + kappa*(theta - v(t))*dt + xi*sqrt(v(t))*sqrt(dt)*Z

can produce negative variances when xi is large or v(t) is small. Common fixes
(truncation, reflection) introduce bias.

### Quadratic-Exponential (QE) Scheme

Andersen (2008) proposed the QE scheme which:

1. Computes the exact conditional moments m = E[v(t+dt)|v(t)] and s^2 = Var[v(t+dt)|v(t)]
2. Computes psi = s^2 / m^2 (coefficient of variation squared)
3. For psi <= 1.5: uses a quadratic approximation v(t+dt) = a*(b + Z_v)^2
4. For psi > 1.5: uses an exponential approximation with a point mass at zero

This preserves non-negativity of variance without any truncation or reflection.

### Variance Reduction

We employ two techniques simultaneously:

**Antithetic Variates**: For each path driven by Z, we also simulate the path
driven by -Z. The average has lower variance since Var(X_bar) = Var(X)*(1+rho)/2
where rho < 0 for most payoff functions.

**Control Variates**: We use the Black-Scholes price (with sigma = sqrt(v0)) as
a control variate. The optimal coefficient beta* is estimated from sample covariance:

    C_hat_CV = C_hat_MC - beta* * (C_hat_BS_MC - C_BS)

## 3. Feature Engineering

### Log-Moneyness Transform

The most critical feature engineering decision is using m = log(S/K) instead of
separate S and K. This exploits the homogeneity property:

    C(lambda*S, lambda*K, T, ...) = lambda * C(S, K, T, ...)

Benefits:
- Reduces input dimension from 9 to 8
- The network only needs to learn the shape of the smile, not scale
- Dramatically improves out-of-distribution generalization

### Input Features

| Feature         | Symbol   | Range         | Rationale                    |
|-----------------|----------|---------------|------------------------------|
| Log-moneyness   | log(S/K) | [-0.5, 0.5]  | Deep OTM to deep ITM         |
| Maturity        | T        | [0.05, 2.0]  | 2 weeks to 2 years           |
| Risk-free rate  | r        | [0.0, 0.10]  | Current macro range          |
| Initial variance| v0       | [0.01, 0.15]  | Low to high vol regimes      |
| Mean-reversion  | kappa    | [0.5, 5.0]   | Slow to fast reversion       |
| Long-run var    | theta    | [0.01, 0.15]  | Matches v0 range             |
| Vol-of-vol      | xi       | [0.1, 0.8]   | Low to extreme vol-of-vol    |
| Correlation     | rho      | [-0.95, -0.1] | Equity-typical negative corr |

### Sobol Sampling

We use quasi-random Sobol sequences instead of pseudo-random uniform sampling.
Sobol sequences are low-discrepancy sequences that fill the parameter space much
more uniformly. For the same number of samples, Sobol provides equivalent coverage
to roughly n^2 pseudo-random samples in terms of integration error.

## 4. Neural Network Architecture

### Residual Network Design

    Input(8) -> BatchNorm -> Linear(8, 256) -> SiLU
                                |
                        ResBlock(256) x 4
                                |
                Linear(256, 128) -> SiLU -> Dropout(0.1)
                                |
                        Linear(128, 1) -> Softplus
                                |
                           Output(1)

Each ResBlock:

    x -> BatchNorm -> SiLU -> Linear -> BatchNorm -> SiLU -> Dropout -> Linear -> (+x)

### Design Decisions

**SiLU Activation** (also called Swish: x * sigmoid(x)):
- Smoother than ReLU, especially near zero
- Non-monotonic shape helps model the non-linear pricing function
- Better gradient flow than ReLU for financial applications

**Softplus Output**: log(1 + exp(x)) ensures C >= 0 architecturally.
This is preferable to ReLU since Softplus is differentiable everywhere,
which matters for computing Greeks via automatic differentiation.

**Residual Connections**: Allow gradients to flow directly through skip
connections, enabling deeper networks (4 blocks = 8 effective layers)
without vanishing gradient issues.

**BatchNorm**: Stabilizes training by normalizing internal activations.
We use pre-activation BatchNorm (before the activation function) which
empirically works better for residual networks.

## 5. No-Arbitrage Constraints

### Calendar Spread Arbitrage

A longer-dated option must be worth at least as much as a shorter-dated one:

    dC/dT >= 0

Violation allows: sell long-dated, buy short-dated for guaranteed profit.

### Butterfly Spread Arbitrage

The option price must be convex in strike:

    d^2C/dK^2 >= 0

This is equivalent to requiring a non-negative risk-neutral density.
Violation allows: construct a butterfly spread with negative cost but
non-negative payoff.

### Implementation

We compute these derivatives via automatic differentiation through the
neural network and penalize violations with a smooth hinge loss:

    L_total = L_MSE + lambda_cal * E[softplus(-dC/dT)] + lambda_but * E[softplus(-d^2C/dm^2)]

The smooth hinge softplus(-x/eps)*eps approximates max(-x, 0) as eps -> 0,
providing differentiable gradients even at the boundary.

## 6. Greeks via Automatic Differentiation

Traditional Greeks computation uses finite differences, requiring multiple
MC simulations per Greek:

    Delta ≈ (C(S+h) - C(S-h)) / (2h)

With the neural network, we can compute exact derivatives via backpropagation:

    Delta = dC/dS = (dC/d(log(S/K))) * (1/S)
    Gamma = d^2C/dS^2
    Theta = -dC/dT
    Vega  = dC/d(sqrt(v0))
    Vanna = d^2C/(dS * d(sqrt(v0)))
    Volga = d^2C/d(sqrt(v0))^2

This is:
- Exact (no finite-difference approximation error)
- Fast (single backward pass for all first-order Greeks)
- Smooth (no noisy finite differences)

## 7. Training Procedure

### Optimizer: AdamW
- Learning rate: 1e-3 with cosine annealing to 1e-6
- Weight decay: 1e-5 (L2 regularization)
- Gradient clipping: max norm = 1.0

### Schedule
- Cosine annealing over the full training run
- Smooth decay from initial LR to near-zero

### Early Stopping
- Monitor validation loss
- Patience: 20 epochs without improvement
- Restore best model weights

### Hyperparameters
| Parameter         | Value  | Rationale                                |
|-------------------|--------|------------------------------------------|
| Hidden dim        | 256    | Sufficient capacity for 8-dim input      |
| Residual blocks   | 4      | Deep enough for complex pricing function |
| Batch size        | 2048   | Large batches stabilize BN statistics    |
| Dropout           | 0.05   | Mild regularization                      |
| lambda_calendar   | 10.0   | Strong enforcement of calendar constraint|
| lambda_butterfly  | 10.0   | Strong enforcement of convexity          |

## 8. Calibration

### Objective

Given market implied volatilities sigma_mkt(K_i, T_i), find Heston parameters
that minimize:

    min_{v0,kappa,theta,xi,rho} sum_i w_i * (sigma_model(K_i,T_i) - sigma_mkt(K_i,T_i))^2

### Algorithm: Levenberg-Marquardt with Random Restarts

The calibration landscape is non-convex with multiple local minima. We:
1. Generate N random starting points within parameter bounds
2. Run Trust Region Reflective (scipy least_squares) from each
3. Select the solution with lowest objective

Parameter bounds enforce financial constraints (e.g., rho < 0 for equities).

## 9. References

1. Heston, S. L. (1993). A Closed-Form Solution for Options with Stochastic
   Volatility. The Review of Financial Studies, 6(2), 327-343.

2. Andersen, L. (2008). Efficient Simulation of the Heston Stochastic
   Volatility Model. Journal of Computational Finance, 11(3).

3. Hagan, P. S. et al. (2002). Managing Smile Risk. Wilmott Magazine.

4. Buehler, H. et al. (2019). Deep Hedging. Quantitative Finance, 19(8).

5. Horvath, B. et al. (2021). Deep Learning Volatility: A Deep Neural Network
   Perspective on Pricing and Calibration in (Rough) Volatility Models.
   Quantitative Finance, 21(1).

6. Ruf, J. & Wang, W. (2020). Neural Networks for Option Pricing and Hedging:
   A Literature Review. Journal of Computational Finance.

7. Gatheral, J. (2006). The Volatility Surface: A Practitioner's Guide. Wiley.
