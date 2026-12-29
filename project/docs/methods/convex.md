<!-- requires: -->
# Convex conformal prediction (CoCoNet)

Volume-minimizing convex prediction sets for multi-target `(N, D)` regression — pure NumPy/SciPy (zero PyTorch required) with exact linear constraints `A(x) y <= b(x)` ready for downstream LP/MILP robust optimization.

| | |
|---|---|
| **Use it when** | You predict correlated, skewed, or heteroscedastic multi-target outputs `(N, D)` and need tight **convex** prediction regions (rotated asymmetric boxes, cross-polytopes, or smooth ICNN sets) with exact finite-sample joint coverage $\ge 1 - \alpha$. |
| **Guarantee** | Exact finite-sample joint coverage $\ge 1 - \alpha$ via a strict disjoint score-training / calibration split. |
| **In the library** | `CoCoNetSpline` (alias `ConvexConformalRegressor`), `CoCoNetICNN` |
| **Source** | Moradi, Bruys, Van Hentenryck, and Zandehshahvar (2026), *CoCoNet: Convex Conformal Prediction Sets for Downstream Optimization*, arXiv:2610.24246 |
| **Example needs** | pyconformal |

!!! success "Exact convexity + linear LP/MILP constraints"
    - `CoCoNetSpline(norm="linf")` learns an orthogonal rotation $Q$, center offset $c$, and input-adaptive asymmetric coordinate slopes $a_{j,\pm}(x)$ directly minimizing empirical $(1/D)$-root volume. Calling `.linear_constraints(X, y_pred=...)` returns `(A, b)` such that $A y \le b(x) \iff s(x, y) \le \hat{q}$ **identically**.
    - `CoCoNetSpline(norm="l1")` produces rotated asymmetric cross-polytopes with exact closed-form volume $\frac{1}{D!}\prod_{j=1}^D (r_{j,+}+r_{j,-})$ and compact $O(D)$ `.epigraph_constraints()`.
    - `CoCoNetICNN` trains a strictly convex, coercive 2-layer Input Convex Neural Network in pure NumPy/SciPy with radial-bisection volume estimation.

## Minimal example

Copy, paste, run.

```python
import numpy as np
from pyconformal import CoCoNetSpline, CoCoNetICNN, CopulaConformalRegressor

rng = np.random.default_rng(2026)
n_cal, n_test, D = 800, 1500, 3
Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
X_cal, X_test = rng.normal(size=(n_cal, 3)), rng.normal(size=(n_test, 3))
W = rng.normal(size=(3, D))
P_cal, P_test = X_cal @ W, X_test @ W

def skewed_err(X):
    n = X.shape[0]
    raw = rng.exponential(1.0, size=(n, D)) - 1.0
    raw[:, 0] = rng.exponential(1.4, size=n) - 0.6
    raw[:, 1] = -(rng.exponential(1.2, size=n) - 0.5)
    raw *= np.linspace(0.5, 2.5, D) * np.exp(0.55 * X[:, 0] + 0.35 * np.abs(X[:, 1]))[:, None]
    return raw @ Q.T

Y_cal, Y_test = P_cal + skewed_err(X_cal), P_test + skewed_err(X_test)

# 1. CoCoNet-Spline (L-inf rotated asymmetric box with exact LP constraints A @ y <= b)
coco = CoCoNetSpline(norm="linf", alpha=0.1, adaptive=True, random_state=0)
coco.calibrate(X=X_cal, y=Y_cal, y_pred=P_cal)
ev = coco.evaluate(X=X_test, y=Y_test, y_pred=P_test)
A, b = coco.linear_constraints(X=X_test, y_pred=P_test)   # A: (2D, D), b: (n_test, 2D)
print(f"CoCoNetSpline(linf): cov={ev['coverage']:.3f}  vol={ev['mean_volume']:.1f}  A={A.shape}")

# 2. CoCoNet-Spline (L1 asymmetric cross-polytope)
coco_l1 = CoCoNetSpline(norm="l1", alpha=0.1, adaptive=True, random_state=0)
coco_l1.calibrate(X=X_cal, y=Y_cal, y_pred=P_cal)
ev_l1 = coco_l1.evaluate(X=X_test, y=Y_test, y_pred=P_test)
print(f"CoCoNetSpline(l1):   cov={ev_l1['coverage']:.3f}  vol={ev_l1['mean_volume']:.1f}")

# 3. Baseline CopulaConformalRegressor for comparison
cop = CopulaConformalRegressor(alpha=0.1, random_state=0).calibrate(y=Y_cal, y_pred=P_cal)
iv = cop.predict_interval(y_pred=P_test)
cop_vol = float(np.mean(np.prod(iv[:, :, 1] - iv[:, :, 0], axis=1)))
print(f"Copula baseline:     vol={cop_vol:.1f}")
```

## More

- Full argument list: [API reference](../api.md)
- All methods: [what's inside](../whats-inside.md)
