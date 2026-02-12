"""
Neural Stochastic Volatility & Options Pricing Engine
=====================================================

A production-grade framework combining Monte Carlo simulation of stochastic
volatility models with deep learning for fast, arbitrage-free options pricing.

Modules:
    stochastic_models   - Heston & SABR Monte Carlo simulation engines
    neural_pricer       - Deep learning surrogate model for fast pricing
    volatility_surface  - Implied vol surface construction & calibration
    arbitrage_constraints - No-arbitrage loss penalties
    data_generator      - Synthetic training data pipeline
    utils               - Greeks, payoffs, visualization helpers
"""

__version__ = "1.0.0"
__author__ = "Your Name"
