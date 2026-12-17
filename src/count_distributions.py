"""Matched count mean models and conditional distribution diagnostics."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln, digamma, logsumexp, xlogy
from src.structural_poisson import StructuralPoisson


def poisson_logpmf(y, mu):
    mu = np.maximum(mu, 1e-12)
    return xlogy(y, mu) - mu - gammaln(y + 1)


def nb_logpmf(y, mu, alpha):
    mu = np.maximum(mu, 1e-12)
    alpha = np.maximum(alpha, 1e-8)
    r = 1 / alpha
    return (gammaln(y+r)-gammaln(r)-gammaln(y+1)
            - r*np.log1p(mu/r) + y*(np.log(mu)-np.log(r+mu)))


def estimate_alpha(y, mu):
    fit = minimize_scalar(lambda z: -nb_logpmf(y, mu, np.exp(z)).mean(),
                          bounds=(-9, 3), method="bounded")
    if not fit.success:
        raise RuntimeError("Dispersion fit failed")
    return float(np.exp(fit.x))


def fit_count_glm(x, y, *, alpha=0., ridge=.01):
    """Same log link and L2 penalty for Poisson and fixed-alpha NB2."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Invalid design or counts")
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(y.mean(), 1e-6))
    def objective(beta):
        eta = np.clip(x @ beta, -20, 20)
        mu = np.exp(eta)
        loss = mu-y*eta if alpha == 0 else -nb_logpmf(y, mu, alpha)
        grad = mu-y if alpha == 0 else (mu-y)/(1+alpha*mu)
        penalty = beta.copy()
        penalty[0] = 0
        return float(loss.mean()+ridge*np.dot(penalty, penalty)/2), x.T @ grad / len(y) + ridge*penalty
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B",
                   options={"maxiter": 400, "ftol": 1e-10})
    if not fit.success:
        raise RuntimeError(f"Count GLM: {fit.message}")
    return fit.x


class StructuralNB(StructuralPoisson):
    """NB2 with the same sparse team effects and penalty as structural Poisson."""
    def fit_from_poisson(self, matches, poisson, alpha):
        self.family_ = poisson.family_
        x = self._design(matches, fit=True)
        y = np.concatenate([matches[f"{s}_{self.family_}_90"].to_numpy(dtype=float) for s in ("home", "away")])
        valid = np.isfinite(y)
        x, y = x[valid], y[valid]
        penalty = np.full(x.shape[1], self.ridge)
        penalty[:2] = 0
        scales = np.sqrt((np.asarray(x.power(2).sum(axis=0)).ravel()*y.mean()+penalty)/len(y))
        def objective(theta):
            beta = theta/scales
            mu = np.exp(x @ beta)
            loss = (-nb_logpmf(y, mu, alpha).sum() + .5*np.dot(penalty*beta, beta))/len(y)
            grad = (x.T @ ((mu-y)/(1+alpha*mu)) + penalty*beta)/len(y)
            return float(loss), np.asarray(grad)/scales
        fit = minimize(objective, poisson.coef_*scales, jac=True, method="L-BFGS-B",
                       bounds=list(zip(-8*scales, 8*scales)),
                       options={"maxiter": self.max_iter, "ftol": 1e-12, "maxcor": 30})
        if not fit.success:
            raise RuntimeError(f"Structural NB: {fit.message}")
        self.coef_ = fit.x/scales
        self.diagnostics_ = {"iterations": int(fit.nit), "objective": float(fit.fun)}
        return self


def bivariate_logpmf(y, mu, rho):
    shared = rho*np.minimum(mu[:, 0], mu[:, 1])
    a, b = mu[:, 0]-shared, mu[:, 1]-shared
    k = np.arange(int(y.min(axis=1).max())+1)[:, None]
    valid = (k <= y[:, 0]) & (k <= y[:, 1])
    terms = (poisson_logpmf(np.maximum(y[:, 0]-k, 0), a)
             + poisson_logpmf(np.maximum(y[:, 1]-k, 0), b)
             + poisson_logpmf(k, shared))
    return logsumexp(np.where(valid, terms, -np.inf), axis=0)


def beta_binomial_logpmf(y, mu, concentration):
    from scipy.special import betaln
    n = y.sum(axis=1)
    p = np.clip(mu[:, 0]/mu.sum(axis=1), 1e-8, 1-1e-8)
    a, b = p*concentration, (1-p)*concentration
    return (gammaln(n+1)-gammaln(y[:, 0]+1)-gammaln(y[:, 1]+1)
            + betaln(y[:, 0]+a, y[:, 1]+b)-betaln(a, b))


def fit_joint_diagnostics(y, mu):
    rho = minimize_scalar(lambda r: -bivariate_logpmf(y, mu, r).mean(),
                          bounds=(1e-6, .95), method="bounded")
    concentration = minimize_scalar(lambda z: -beta_binomial_logpmf(y, mu, np.exp(z)).mean(),
                                    bounds=(-3, 10), method="bounded")
    alpha = estimate_alpha(y.sum(axis=1), mu.sum(axis=1))
    # Conditional log dispersion depends on the centered log intensity.
    center = float(np.log(mu.mean(axis=1)).mean())
    z = np.log(mu.mean(axis=1))-center
    def objective(beta):
        a = np.exp(np.clip(beta[0]+beta[1]*z, -9, 3))
        return float(-nb_logpmf(y.sum(axis=1), mu.sum(axis=1), a).mean()+.01*beta[1]**2)
    cov = minimize(objective, [np.log(alpha), 0.], method="L-BFGS-B", bounds=[(-9, 3), (-3, 3)])
    if not rho.success or not concentration.success or not cov.success:
        raise RuntimeError("Joint distribution fit failed")
    return {"rho": float(rho.x), "concentration": float(np.exp(concentration.x)),
            "total_alpha": alpha, "center": center, "dispersion_beta": cov.x.tolist()}


def joint_scores(y, mu, params):
    total = y.sum(axis=1)
    mt = mu.sum(axis=1)
    p = np.clip(mu[:, 0]/mt, 1e-8, 1-1e-8)
    allocation = (gammaln(total+1)-gammaln(y[:, 0]+1)-gammaln(y[:, 1]+1)
                  + xlogy(y[:, 0], p)+xlogy(y[:, 1], 1-p))
    beta = params["dispersion_beta"]
    alpha = np.exp(np.clip(beta[0]+beta[1]*(np.log(mu.mean(axis=1))-params["center"]), -9, 3))
    bb = beta_binomial_logpmf(y, mu, params["concentration"])
    scores = {"independent_poisson": poisson_logpmf(y, mu).sum(axis=1),
              "geometric": nb_logpmf(y, mu, 1.).sum(axis=1),
              "bivariate_poisson": bivariate_logpmf(y, mu, params["rho"]),
              "poisson_total_beta_binomial": poisson_logpmf(total, mt)+bb,
              "nb_total_binomial": nb_logpmf(total, mt, params["total_alpha"])+allocation,
              "conditional_nb_total_binomial": nb_logpmf(total, mt, alpha)+allocation}
    return {k: float(-v.mean()) for k, v in scores.items()}
