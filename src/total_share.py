"""Corner total intensity and count-weighted conditional allocation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_total_share(x, corners, model_params):
    """Fit on complete pairs. Zero totals contribute only to the intensity."""
    if not x.index.equals(corners.index) or corners.shape[1] != 2:
        raise ValueError("Aligned features and two corner columns required")
    y = corners.to_numpy(dtype=float)
    if np.isinf(y).any() or np.any(np.isfinite(y) & ((y < 0) | (y != np.floor(y)))):
        raise ValueError("Invalid counts")
    ok = np.isfinite(y).all(axis=1)
    if not ok.any():
        raise ValueError("No complete corner pairs")
    x = x.loc[ok]
    y = y[ok]
    total = y.sum(axis=1)
    total_model = make_pipeline(SimpleImputer(strategy="median"),
                                HistGradientBoostingRegressor(loss="poisson", early_stopping=False, **model_params))
    total_model.fit(x, total)
    positive = total > 0
    if not positive.any() or y.sum(axis=0).min() <= 0:
        raise ValueError("Both sides need positive training counts")
    xp = x.loc[positive]
    yp = y[positive]
    # Two weighted rows give exactly the binomial negative log likelihood.
    xx = pd.concat([xp, xp], ignore_index=True)
    labels = np.r_[np.ones(len(xp)), np.zeros(len(xp))]
    weights = np.r_[yp[:, 0], yp[:, 1]]
    keep = weights > 0
    gbdt = make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, **model_params))
    gbdt.fit(xx.loc[keep], labels[keep], histgradientboostingclassifier__sample_weight=weights[keep])
    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=.1, max_iter=300, random_state=42))
    # Normalize weights to match one observation per match for regularization.
    logit.fit(xx.loc[keep], labels[keep], logisticregression__sample_weight=weights[keep] / total[positive].mean())
    return total_model, gbdt, logit, float(y[:, 0].sum() / total.sum())


def predict_total_share(models, x):
    total_model, gbdt, logit, constant = models
    total = total_model.predict(x)
    shares = {"total_share_gbdt": gbdt.predict_proba(x)[:, 1],
              "total_share_logit": logit.predict_proba(x)[:, 1],
              "total_share_constant": np.full(len(x), constant)}
    return {name: pd.DataFrame(np.column_stack([total * p, total * (1-p)]), index=x.index,
                               columns=["home_corners_90", "away_corners_90"])
            for name, p in shares.items()}


def share_calibration(truth, pred):
    y = truth[["home_corners_90", "away_corners_90"]].to_numpy(dtype=float)
    p = pred[["home_corners_90", "away_corners_90"]].to_numpy(dtype=float)
    ok = np.isfinite(y).all(axis=1) & (y.sum(axis=1) > 0)
    y, p = y[ok], p[ok]
    if not len(y):
        return {"n": 0, "observed": None, "predicted": None}
    total = y.sum(axis=1)
    share = p[:, 0] / p.sum(axis=1)
    return {"n": len(y), "observed": float(y[:, 0].sum() / total.sum()),
            "predicted": float(np.average(share, weights=total))}
