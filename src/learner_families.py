"""Fixed-budget count learners for chronological family comparisons."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from src.count_distributions import fit_count_glm


def compact_columns(columns):
    return [c for c in columns if c.endswith("_history_matches")
            or ("_prior" in c and c.endswith("_prior"))
            or (c.startswith(("home_", "away_")) and "_venue_" not in c
                and any(f"_{kind}_{direction}_" in c for kind in ("goals", "corners")
                        for direction in ("for", "against")) and "_ewma_" not in c)]


def fit_family(name, x, y):
    """Fit one target. Inputs are already imputed using training data."""
    y = np.asarray(y, dtype=float)
    if name == "hist":
        model = HistGradientBoostingRegressor(loss="poisson", learning_rate=.08, max_iter=120,
            max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1., early_stopping=False, random_state=42)
    elif name == "lightgbm":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(objective="poisson", n_estimators=120, learning_rate=.08,
            num_leaves=15, min_child_samples=100, reg_lambda=1., n_jobs=4, verbosity=-1, random_state=42)
    elif name == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(loss_function="Poisson", iterations=120, learning_rate=.08,
            depth=5, l2_leaf_reg=3., thread_count=4, verbose=False, allow_writing_files=False, random_seed=42)
    elif name == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(objective="count:poisson", n_estimators=120, learning_rate=.08,
            max_depth=5, min_child_weight=100, reg_lambda=1., n_jobs=4, tree_method="hist", random_state=42)
    elif name == "poisson_glm":
        return ("glm", fit_count_glm(np.column_stack([np.ones(len(x)), x]), y))
    else:
        raise ValueError(f"Unknown family {name}")
    model.fit(x, y)
    return ("model", model)


def predict_family(bundle, x):
    kind, model = bundle
    if kind == "glm":
        p = np.exp(np.clip(np.column_stack([np.ones(len(x)), x]) @ model, -20, 20))
    elif model.__class__.__module__.startswith("catboost"):
        p = model.predict(x, prediction_type="Exponent")
    else:
        p = model.predict(x)
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid count predictions")
    return p


def mirror_columns(columns):
    """Map home and away feature names to the opposite perspective."""
    import re
    mapping = []
    signs = []
    for c in columns:
        swapped = re.sub(r"(?<![A-Za-z])(home|away)(?![A-Za-z])",
                         lambda m: "away" if m.group() == "home" else "home", c)
        sign = 1.
        if c == "elo_margin_difference":
            sign = -1.
        if c == "elo_margin_expected":
            sign = -1.
        mapping.append(swapped)
        signs.append(sign)
    if not set(mapping).issubset(columns):
        raise ValueError("Incomplete home/away feature pairs")
    return mapping, np.array(signs)


def mirror_matrix(x, columns):
    mapping, signs = mirror_columns(columns)
    result = x.loc[:, mapping].to_numpy(dtype=float) * signs
    if "elo_margin_expected" in columns:
        result[:, columns.index("elo_margin_expected")] += 1
    return result


class AdditiveBasis:
    """Linear terms plus univariate hinge functions at training quantiles."""
    def fit(self, x, selected):
        self.selected = list(selected)
        self.knots = np.quantile(x[:, self.selected], [.25, .5, .75], axis=0)
        return self

    def transform(self, x):
        hinges = [np.maximum(x[:, self.selected] - knot, 0) for knot in self.knots]
        return np.column_stack([x, *hinges])


def fit_tweedie(x, y, power=1.5, ridge=.01):
    from scipy.optimize import minimize
    x = np.column_stack([np.ones(len(x)), x])
    initial = np.zeros(x.shape[1])
    initial[0] = np.log(max(np.mean(y), 1e-6))
    def objective(beta):
        eta = np.clip(x @ beta, -20, 20)
        mu = np.exp(eta)
        loss = mu**(2-power)/(2-power) - y*mu**(1-power)/(1-power)
        penalty = beta.copy()
        penalty[0] = 0
        grad = x.T @ (mu**(2-power)-y*mu**(1-power))/len(y)
        return float(loss.mean()+ridge*np.dot(penalty,penalty)/2), grad+ridge*penalty
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter":400,"ftol":1e-10})
    if not fit.success:
        raise RuntimeError(f"Tweedie: {fit.message}")
    return fit.x
