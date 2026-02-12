#!/usr/bin/env python3
"""
Full Pipeline Demo - Neural Stochastic Volatility Pricing Engine
=================================================================

This script demonstrates the complete workflow:
    1. Monte Carlo simulation with the Heston model
    2. Variance reduction comparison
    3. Synthetic dataset generation
    4. Neural network training with arbitrage constraints
    5. Pricing accuracy benchmarks
    6. Greeks via automatic differentiation
    7. Volatility surface construction
    8. Speedup benchmarks

Run:  python notebooks/full_pipeline_demo.py
"""

import logging
import time
import sys
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.stochastic_models import (
    HestonModel, HestonParams, SABRModel, SABRParams,
    black_scholes_price, implied_volatility_bisection,
)
from src.neural_pricer import NeuralPricer
from src.data_generator import (
    generate_sobol_samples, generate_heston_dataset,
    train_val_test_split, ParameterRanges,
)
from src.volatility_surface import build_neural_vol_surface
from src.utils import plot_mc_convergence, plot_training_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

print("=" * 70)
print("  Neural Stochastic Volatility & Options Pricing Engine")
print("  Full Pipeline Demo")
print("=" * 70)


# ========================================================================
# SECTION 1: Heston Monte Carlo Pricing
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 1: Heston Monte Carlo Pricing")
print("=" * 70)

heston_params = HestonParams(
    S0=100.0, v0=0.04, kappa=2.0, theta=0.04,
    xi=0.3, rho=-0.7, r=0.05,
)

print(f"\nHeston Parameters:")
print(f"  S0={heston_params.S0}, v0={heston_params.v0} (sigma0={np.sqrt(heston_params.v0):.1%})")
print(f"  kappa={heston_params.kappa}, theta={heston_params.theta}, xi={heston_params.xi}, rho={heston_params.rho}")
print(f"  Feller condition: {'SATISFIED' if heston_params.feller_satisfied else 'VIOLATED'}")

K, T = 100.0, 1.0
model = HestonModel(heston_params, n_paths=200_000, n_steps=200, seed=42)
start = time.perf_counter()
price, se = model.price_european(K=K, T=T, option_type="call")
elapsed = time.perf_counter() - start
bs_price = black_scholes_price(100, K, T, 0.05, 0.2)

print(f"\n  ATM Call (K={K}, T={T}):")
print(f"  Heston MC: {price:.4f} +/- {1.96*se:.4f}  ({elapsed:.2f}s)")
print(f"  Black-Scholes: {bs_price:.4f}")


# ========================================================================
# SECTION 2: Monte Carlo Convergence
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 2: MC Convergence Analysis")
print("=" * 70)

path_counts = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 200_000]
prices_by_n = {}
for n in path_counts:
    m = HestonModel(heston_params, n_paths=n, n_steps=200, seed=42)
    p, s = m.price_european(K=100, T=1.0)
    prices_by_n[n] = p
    print(f"  n={n:>8d}: price={p:.4f} +/- {1.96*s:.4f}")

fig = plot_mc_convergence(prices_by_n, true_price=price,
    title="Heston MC Convergence", save_path=os.path.join(FIGURES_DIR, "mc_convergence.png"))
plt.close(fig)
print(f"  Saved: mc_convergence.png")


# ========================================================================
# SECTION 3: Variance Reduction Comparison
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 3: Variance Reduction Comparison")
print("=" * 70)

configs = {
    "Plain MC":        {"antithetic": False, "control_variate": False},
    "Antithetic":      {"antithetic": True,  "control_variate": False},
    "Control Variate": {"antithetic": False, "control_variate": True},
    "Both (AV + CV)":  {"antithetic": True,  "control_variate": True},
}
print(f"\n  {'Method':<20s} {'Price':>10s} {'Std Error':>12s}")
print("  " + "-" * 44)
for name, cfg in configs.items():
    m = HestonModel(heston_params, n_paths=100_000, n_steps=200, seed=42, **cfg)
    p, s = m.price_european(K=100, T=1.0)
    print(f"  {name:<20s} {p:>10.4f} {s:>12.6f}")


# ========================================================================
# SECTION 4: SABR Smile
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 4: SABR Volatility Smile")
print("=" * 70)

sabr_params = SABRParams(F0=100, sigma0=0.2, alpha=0.4, beta=0.5, rho=-0.3)
sabr = SABRModel(sabr_params)
strikes = np.linspace(70, 130, 50)

fig, ax = plt.subplots(figsize=(10, 6))
for T_val, color in zip([0.25, 0.5, 1.0, 2.0], ["#2563eb", "#dc2626", "#059669", "#d97706"]):
    vols = sabr.hagan_implied_vol(strikes, T_val)
    ax.plot(strikes, vols * 100, color=color, linewidth=2, label=f"T={T_val}Y")
ax.set_xlabel("Strike", fontsize=13); ax.set_ylabel("Implied Vol (%)", fontsize=13)
ax.set_title("SABR Implied Volatility Smile", fontsize=15, fontweight="bold")
ax.legend(fontsize=11); ax.grid(True, alpha=0.3); fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "sabr_smile.png"), dpi=150); plt.close(fig)
print("  Saved: sabr_smile.png")


# ========================================================================
# SECTION 5: Dataset Generation
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 5: Training Data Generation")
print("=" * 70)

N_SAMPLES = 3_000
print(f"  Generating {N_SAMPLES} samples via Heston MC...")
start = time.perf_counter()
dataset = generate_heston_dataset(n_samples=N_SAMPLES, n_mc_paths=10_000, n_mc_steps=50, seed=42)
gen_time = time.perf_counter() - start
print(f"  Generated: {dataset['n_valid']} valid in {gen_time:.1f}s")
print(f"  Price range: [{dataset['y'].min():.4f}, {dataset['y'].max():.4f}]")

splits = train_val_test_split(dataset, val_frac=0.15, test_frac=0.15, seed=42)
print(f"  Train: {len(splits['y_train'])} | Val: {len(splits['y_val'])} | Test: {len(splits['y_test'])}")

# Feature distributions
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
feat_names = ["log(S/K)", "T", "r", "v0", "kappa", "theta", "xi", "rho"]
for i, (ax, name) in enumerate(zip(axes.flat, feat_names)):
    ax.hist(dataset["X"][:, i], bins=40, color="#2563eb", alpha=0.7, edgecolor="white")
    ax.set_title(name, fontsize=12, fontweight="bold")
fig.suptitle("Feature Distributions (Sobol Sampling)", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "feature_distributions.png"), dpi=150); plt.close(fig)
print("  Saved: feature_distributions.png")


# ========================================================================
# SECTION 6: Neural Network Training
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 6: Neural Network Training")
print("=" * 70)

pricer = NeuralPricer(input_dim=8, hidden_dim=128, n_res_blocks=3, device="cpu")
n_params = sum(p.numel() for p in pricer.model.parameters())
print(f"  Model: {n_params:,} parameters, device={pricer.device}")

start = time.perf_counter()
history = pricer.train_model(
    X_train=splits["X_train"], y_train=splits["y_train"],
    X_val=splits["X_val"], y_val=splits["y_val"],
    epochs=100, batch_size=512, lr=1e-3,
    lambda_calendar=5.0, lambda_butterfly=5.0, patience=25, verbose=True,
)
train_time = time.perf_counter() - start
print(f"  Training: {train_time:.1f}s | Final val loss: {history['val_loss'][-1]:.6f}")

model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "neural_pricer.pt")
os.makedirs(os.path.dirname(model_path), exist_ok=True)
pricer.save(model_path)

fig = plot_training_history(history["train_loss"], history["val_loss"],
    history["arb_violations"], save_path=os.path.join(FIGURES_DIR, "training_curves.png"))
plt.close(fig)
print("  Saved: training_curves.png")


# ========================================================================
# SECTION 7: Pricing Accuracy
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 7: Pricing Accuracy")
print("=" * 70)

y_pred = pricer.predict(splits["X_test"])
y_true = splits["y_test"]

abs_errors = np.abs(y_pred - y_true)
mask = y_true > 0.5
rel_errors = abs_errors[mask] / y_true[mask]

mae = np.mean(abs_errors)
rmse = np.sqrt(np.mean(abs_errors ** 2))
mre = np.mean(rel_errors) * 100
max_re = np.max(rel_errors) * 100
r2 = 1 - np.sum((y_pred - y_true)**2) / np.sum((y_true - y_true.mean())**2)

print(f"  MAE:                {mae:.4f}")
print(f"  RMSE:               {rmse:.4f}")
print(f"  Mean Rel Error:     {mre:.2f}%")
print(f"  Max Rel Error:      {max_re:.2f}%")
print(f"  R2 Score:           {r2:.6f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(y_true, y_pred, s=8, alpha=0.4, color="#2563eb")
lim = max(y_true.max(), y_pred.max()) * 1.05
axes[0].plot([0, lim], [0, lim], "r--", linewidth=2, label="Perfect fit")
axes[0].set_xlabel("MC Price", fontsize=12); axes[0].set_ylabel("Neural Price", fontsize=12)
axes[0].set_title("Predicted vs Actual", fontsize=14, fontweight="bold")
axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].hist(rel_errors*100, bins=50, color="#059669", alpha=0.7, edgecolor="white")
axes[1].axvline(mre, color="#dc2626", linewidth=2, linestyle="--", label=f"Mean: {mre:.2f}%")
axes[1].set_xlabel("Relative Error (%)", fontsize=12); axes[1].set_ylabel("Count", fontsize=12)
axes[1].set_title("Error Distribution", fontsize=14, fontweight="bold")
axes[1].legend(); axes[1].grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "pricing_accuracy.png"), dpi=150); plt.close(fig)
print("  Saved: pricing_accuracy.png")


# ========================================================================
# SECTION 8: Speedup Benchmark
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 8: Speedup Benchmark")
print("=" * 70)

n_bench = 500
bench_samples = generate_sobol_samples(n_bench, seed=999)

start = time.perf_counter()
for i in range(50):
    log_m, T, r, v0, kappa, theta, xi, rho = bench_samples[i]
    K = 100 * np.exp(-log_m)
    try:
        p = HestonParams(S0=100, v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho, r=r)
        HestonModel(p, n_paths=50_000, n_steps=100, seed=i).price_european(K=K, T=T)
    except Exception:
        pass
mc_time_per = (time.perf_counter() - start) / 50

start = time.perf_counter()
pricer.predict(bench_samples)
nn_time = time.perf_counter() - start
nn_time_per = nn_time / n_bench

speedup = mc_time_per / max(nn_time_per, 1e-10)

print(f"  Heston MC:    {mc_time_per*1000:.1f}ms per option")
print(f"  Neural (CPU): {nn_time_per*1000:.4f}ms per option")
print(f"  Speedup:      {speedup:,.0f}x")


# ========================================================================
# SECTION 9: Greeks via Automatic Differentiation
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 9: Greeks via AD")
print("=" * 70)

strikes_g = np.linspace(80, 120, 30)
X_g = np.column_stack([
    np.log(100.0 / strikes_g), np.full(30, 1.0), np.full(30, 0.05),
    np.full(30, 0.04), np.full(30, 2.0), np.full(30, 0.04),
    np.full(30, 0.3), np.full(30, -0.7),
])

start = time.perf_counter()
greeks = pricer.compute_greeks(X_g)
gt = time.perf_counter() - start
print(f"  6 Greeks x {len(strikes_g)} strikes in {gt*1000:.1f}ms")

atm = 15
for name, vals in greeks.items():
    print(f"    {name:<8s}: {vals[atm]:>10.6f}")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
colors_g = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]
for ax, (name, vals), c in zip(axes.flat, greeks.items(), colors_g):
    ax.plot(strikes_g, vals, color=c, linewidth=2.5)
    ax.set_xlabel("Strike"); ax.set_ylabel(name.capitalize())
    ax.set_title(name.capitalize(), fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3); ax.axvline(100, color="gray", linestyle=":", alpha=0.5)
fig.suptitle("Greeks via Neural AD", fontsize=15, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "greeks_neural.png"), dpi=150); plt.close(fig)
print("  Saved: greeks_neural.png")


# ========================================================================
# SECTION 10: Volatility Surface
# ========================================================================
print("\n" + "=" * 70)
print("SECTION 10: Volatility Surface")
print("=" * 70)

surf_K = np.arange(75, 130, 2.5)
surf_T = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])

start = time.perf_counter()
neural_surface = build_neural_vol_surface(
    pricer, S0=100, r=0.05, v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7,
    strikes=surf_K, maturities=surf_T,
)
st = time.perf_counter() - start
print(f"  Surface built in {st*1000:.1f}ms")

iv = neural_surface.impl_vols.copy()
nan_count = np.isnan(iv).sum()
if nan_count > 0:
    from scipy.interpolate import griddata
    T_g, K_g = np.meshgrid(surf_T, surf_K, indexing='ij')
    valid = ~np.isnan(iv)
    pts = np.column_stack([T_g[valid], K_g[valid]])
    vals = iv[valid]
    nan_pts = np.column_stack([T_g[~valid], K_g[~valid]])
    if len(nan_pts) > 0 and len(pts) > 3:
        iv[~valid] = griddata(pts, vals, nan_pts, method='nearest')
    print(f"  Filled {nan_count} NaN entries via interpolation")

stats = neural_surface.summary_stats()
print(f"  Vol range: [{stats['min_vol']:.2%}, {stats['max_vol']:.2%}]")

# 3D surface
K_gr, T_gr = np.meshgrid(surf_K, surf_T)
fig = plt.figure(figsize=(14, 9))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(K_gr, T_gr, iv*100, cmap=cm.coolwarm, alpha=0.85, edgecolor="k", linewidth=0.15)
ax.set_xlabel("Strike"); ax.set_ylabel("Maturity"); ax.set_zlabel("IV (%)")
ax.set_title("Neural Implied Volatility Surface (Heston)", fontsize=15, fontweight="bold", pad=20)
ax.view_init(elev=25, azim=-45); fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "vol_surface_neural.png"), dpi=150); plt.close(fig)

# Banner
fig2 = plt.figure(figsize=(16, 5))
ax2 = fig2.add_subplot(111, projection="3d")
ax2.plot_surface(K_gr, T_gr, iv*100, cmap=cm.coolwarm, alpha=0.9, linewidth=0)
ax2.set_xlabel("Strike"); ax2.set_ylabel("Maturity"); ax2.set_zlabel("IV (%)")
ax2.view_init(elev=20, azim=-60)
ax2.set_title("Implied Volatility Surface", fontsize=13, fontweight="bold")
fig2.tight_layout()
fig2.savefig(os.path.join(FIGURES_DIR, "vol_surface_banner.png"), dpi=150); plt.close(fig2)

# Smile plot
fig3, ax3 = plt.subplots(figsize=(10, 6))
mat_colors = ["#2563eb","#dc2626","#059669","#d97706","#7c3aed","#0891b2","#be185d"]
for i, (t, c) in enumerate(zip(surf_T, mat_colors)):
    row = iv[i, :]
    ok = ~np.isnan(row)
    if ok.sum() > 2:
        ax3.plot(surf_K[ok], row[ok]*100, color=c, linewidth=2, label=f"T={t}Y")
ax3.set_xlabel("Strike", fontsize=13); ax3.set_ylabel("Implied Vol (%)", fontsize=13)
ax3.set_title("Heston Vol Smile (Neural Pricer)", fontsize=15, fontweight="bold")
ax3.legend(fontsize=10, ncol=2); ax3.grid(True, alpha=0.3)
ax3.axvline(100, color="gray", linestyle=":", alpha=0.5)
fig3.tight_layout()
fig3.savefig(os.path.join(FIGURES_DIR, "vol_smile_by_maturity.png"), dpi=150); plt.close(fig3)
print("  Saved: vol_surface_neural.png, vol_surface_banner.png, vol_smile_by_maturity.png")


# ========================================================================
# SUMMARY
# ========================================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
  Model:          ResNet ({n_params:,} params, 3 residual blocks)
  Training:       {dataset['n_valid']:,} samples, {train_time:.1f}s
  MAE:            {mae:.4f}
  Rel Error:      {mre:.2f}% (mean), {max_re:.2f}% (max)
  R2:             {r2:.6f}
  Speedup:        {speedup:,.0f}x vs MC

  All figures saved to results/figures/
""")
print("=" * 70)
print("  Pipeline complete!")
print("=" * 70)
