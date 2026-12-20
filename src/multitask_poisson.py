"""Multi-task Poisson quasi-likelihood model for count and fractional channels.

Each channel k has its own linear predictor eta_k = X @ beta_k and mean
mu_k = exp(eta_k). The objective is a weighted sum of scale-normalized Poisson
quasi-deviances D(y, mu) = 2 * (y * log(y/mu) - (y - mu)) (with y*log(y/mu) = 0
at y = 0, so the term reduces to 2*mu), each divided by the mean observed target
of its channel on training rows so the loss units are comparable. Missing
values disable only that channel's loss on that row (per-row masks).
"""
import numpy as np
from scipy.optimize import minimize


def quasi_deviance(y, mu):
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if (mu <= 0).any() or not np.isfinite(mu).all():
        raise ValueError("Means must be positive and finite")
    log_ratio = np.zeros_like(y)
    pos = y > 0
    log_ratio[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return 2.0 * (log_ratio - (y - mu))


def fit_multitask(X, channels_y, weights, l2=1.0, maxiter=500):
    """Fit shared-design multi-task linear predictors.

    X: (n, p) already imputed/scaled array.
    channels_y: list of 1-D arrays (one per channel), NaN where unavailable.
    weights: non-negative channel weights (weight 0 disables the channel).
    Returns dict with betas, channel means, and diagnostics.
    """
    n, p = X.shape
    k = len(channels_y)
    if len(weights) != k or any(w < 0 for w in weights):
        raise ValueError("Invalid channel weights")
    means_norm = []
    masks = []
    for y in channels_y:
        y = np.asarray(y, dtype=float)
        m = np.isfinite(y) & (y >= 0)
        if not m.any():
            raise ValueError("Channel has no available rows")
        mean_y = y[m].mean()
        if mean_y <= 0:
            raise ValueError("Channel mean must be positive")
        means_norm.append(mean_y)
        masks.append(m)
    Xa = np.column_stack([np.ones(n), X])

    def loss_and_grad(flat):
        total = 0.0
        grad = np.zeros_like(flat)
        offset = 0
        for i in range(k):
            b = flat[offset:offset + p + 1]
            offset += p + 1
            w = weights[i]
            if w == 0.0:
                continue
            m = masks[i]
            y = channels_y[i][m]
            Xs = Xa[m]
            eta = np.clip(Xs @ b, -10, 10)
            mu = np.exp(eta)
            dev = quasi_deviance(y, mu)
            # d/dev dm = 2*(1 - y/mu); dmu/deta = mu
            ddev_deta = 2.0 * (mu - y)
            scale = w / (m.sum() * means_norm[i])
            total += scale * dev.sum()
            grad[offset - p - 1:offset] += scale * (Xs.T @ ddev_deta)
        return total, grad

    # Regularization: l2 * sum(beta_slopes^2) / n (intercepts unpenalized).
    def objective(flat):
        total, grad = loss_and_grad(flat)
        flat_2d = flat.reshape(k, p + 1)
        pen = l2 * np.sum(flat_2d[:, 1:] ** 2) / n
        gp = grad.reshape(k, p + 1)
        gp[:, 1:] += 2 * l2 * flat_2d[:, 1:] / n
        return total + pen, gp.ravel()

    init = np.zeros(k * (p + 1))
    for i in range(k):
        init[i * (p + 1)] = np.log(means_norm[i])
    res = minimize(objective, init, jac=True, method="L-BFGS-B",
                   options={"maxiter": 3000, "ftol": 1e-10, "gtol": 1e-5})
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError("Multi-task optimization failed: " + str(res.message))
    params = res.x.reshape(k, p + 1)
    return {"params": params, "channel_weights": list(weights), "norm_means": means_norm,
            "success": bool(res.success), "nit": int(res.nit), "loss": float(res.fun),
            "_objective": objective, "_shape": (k, p + 1)}


def predict_multitask(model, X):
    Xa = np.column_stack([np.ones(len(X)), X])
    return [np.exp(np.clip(Xa @ b, -20, 20)) for b in model["params"]]
