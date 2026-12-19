"""Regularized joint attack/defence Poisson means with frozen team effects."""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

from src.feature_state import TARGETS


class StructuralPoisson:
    """One count family, fitted jointly on both sides of training matches."""
    def __init__(self, *, ridge=20., max_iter=400, block_ridges=None):
        if not np.isfinite(ridge) or ridge <= 0 or max_iter <= 0:
            raise ValueError("Positive ridge and max_iter required")
        self.ridge = ridge
        self.max_iter = max_iter
        self.block_ridges = block_ridges

    @staticmethod
    def _keys(matches):
        teams = np.concatenate([matches.home_team_id.to_numpy(), matches.away_team_id.to_numpy()])
        opponents = np.concatenate([matches.away_team_id.to_numpy(), matches.home_team_id.to_numpy()])
        league = pd.Index(matches.league_id)
        league_season = pd.MultiIndex.from_frame(matches[["league_id", "season_id"]])
        return teams, opponents, league, league_season

    def _design(self, matches, *, fit=False):
        teams, opponents, league, season = self._keys(matches)
        if pd.isna(teams).any() or pd.isna(opponents).any():
            raise ValueError("Missing team IDs")
        if fit:
            self.teams_ = pd.Index(pd.unique(teams))
            self.leagues_ = pd.Index(pd.unique(league.dropna()))
            self.seasons_ = season[~season.to_frame(index=False).isna().any(axis=1).to_numpy()].unique()
        n = len(matches)
        rows = [np.arange(2*n), np.arange(n)]
        cols = [np.zeros(2*n, dtype=int), np.ones(n, dtype=int)]
        vals = [np.ones(2*n), np.ones(n)]
        offset = 2
        for keys, categories, sign in ((teams, self.teams_, 1.), (opponents, self.teams_, -1.),
                                       (list(league)*2, self.leagues_, 1.),
                                       (list(season)*2, self.seasons_, 1.)):
            if isinstance(categories, pd.MultiIndex):
                codes = categories.get_indexer(pd.MultiIndex.from_tuples(keys))
            else:
                codes = categories.get_indexer(keys)
            valid = codes >= 0
            rows.append(np.flatnonzero(valid))
            cols.append(offset + codes[valid])
            vals.append(np.full(valid.sum(), sign))
            offset += len(categories)
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(2*n, offset))

    def fit(self, matches, *, family, weights=None):
        if family not in ("goals", "corners"):
            raise ValueError("Unknown count family")
        self.family_ = family
        design = self._design(matches, fit=True)
        y = np.concatenate([matches[f"home_{family}_90"].to_numpy(dtype=float),
                            matches[f"away_{family}_90"].to_numpy(dtype=float)])
        w = np.ones(len(matches)) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != len(matches) or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Invalid training weights")
        w = np.tile(w, 2)
        valid = ~np.isnan(y)
        if not valid.any() or not np.isfinite(y[valid]).all() or (y[valid] < 0).any() or (y[valid] != np.floor(y[valid])).any():
            raise ValueError("Invalid observed counts")
        X, y, w = design[valid], y[valid], w[valid]
        total = w.sum()
        penalty = np.full(X.shape[1], self.ridge)
        penalty[:2] = 0.  # Unpenalized intercept and home advantage.
        if self.block_ridges is not None:
            if len(self.block_ridges) != 4 or any(not np.isfinite(v) or v <= 0 for v in self.block_ridges):
                raise ValueError('Four positive block penalties required')
            offset = 2
            for size, ridge in zip((len(self.teams_),len(self.teams_),len(self.leagues_),len(self.seasons_)), self.block_ridges):
                penalty[offset:offset+size] = ridge
                offset += size
        initial = np.zeros(X.shape[1])
        initial[0] = np.log(max(np.average(y, weights=w), 1e-6))

        # Scale coordinates by an approximate Hessian diagonal. This keeps
        # frequent intercept/league columns and rare team columns comparable.
        scales = np.sqrt((np.asarray(X.power(2).T @ w).ravel() * max(np.average(y, weights=w), 1e-6) + penalty) / total)

        def objective(theta):
            beta = theta / scales
            eta = X @ beta
            mu = np.exp(eta)
            loss = (np.dot(w, mu - y * eta) + .5 * np.dot(penalty * beta, beta)) / total
            grad = (X.T @ (w * (mu-y)) + penalty * beta) / total
            return float(loss), np.asarray(grad) / scales

        result = minimize(objective, initial * scales, jac=True, method="L-BFGS-B",
                          bounds=list(zip(-8. * scales, 8. * scales)),
                          options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-8, "maxcor": 30})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Structural Poisson failed: {result.message}")
        self.coef_ = result.x / scales
        self.diagnostics_ = {"iterations": int(result.nit), "objective": float(result.fun),
                             "max_abs_gradient": float(np.max(np.abs(result.jac))),
                             "n_observed": len(y), "parameters": len(result.x),
                             "bound_coefficients": int((np.abs(self.coef_) >= 7.999).sum())}
        return self

    def predict(self, matches):
        design = self._design(matches)
        values = np.exp(design @ self.coef_)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions")
        return pd.DataFrame({f"home_{self.family_}_90": values[:len(matches)],
                             f"away_{self.family_}_90": values[len(matches):]},
                            index=pd.Index(matches.match_id, name="match_id"))


def fit_structural_counts(matches, *, weights=None, ridge=20., max_iter=400):
    return [StructuralPoisson(ridge=ridge, max_iter=max_iter).fit(matches, family=family, weights=weights)
            for family in ("goals", "corners")]


def predict_structural_counts(models, matches):
    return pd.concat([model.predict(matches) for model in models], axis=1).loc[:, list(TARGETS)]
