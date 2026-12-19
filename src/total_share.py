"""Corner total intensity and count-weighted conditional allocation."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_total_share(x, corners, model_params, *, share_x=None, gbdt_only=False):
    """Fit on complete pairs. Zero totals contribute only to the intensity."""
    if not x.index.equals(corners.index) or corners.shape[1] != 2:
        raise ValueError("Aligned features and two corner columns required")
    if share_x is None:
        share_x = x
    if not x.index.equals(share_x.index):
        raise ValueError("Unaligned share features")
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
    xp = share_x.loc[ok].loc[positive]
    yp = y[positive]
    # Two weighted rows give exactly the binomial negative log likelihood.
    xx = pd.concat([xp, xp], ignore_index=True)
    labels = np.r_[np.ones(len(xp)), np.zeros(len(xp))]
    weights = np.r_[yp[:, 0], yp[:, 1]]
    keep = weights > 0
    gbdt = make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(loss="log_loss", early_stopping=False, **model_params))
    gbdt.fit(xx.loc[keep], labels[keep], histgradientboostingclassifier__sample_weight=weights[keep])
    if gbdt_only:
        return total_model, gbdt
    logit = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=.1, max_iter=300, random_state=42))
    # Normalize weights to match one observation per match for regularization.
    logit.fit(xx.loc[keep], labels[keep], logisticregression__sample_weight=weights[keep] / total[positive].mean())
    return total_model, gbdt, logit, float(y[:, 0].sum() / total.sum())


def predict_total_share(models, x, *, target_columns=None):
    if target_columns is None:
        target_columns = ['home_corners_90', 'away_corners_90']
    if len(target_columns) != 2:
        raise ValueError('Two target columns required')
    total_model, gbdt = models[:2]
    total = total_model.predict(x)
    shares = {"total_share_gbdt": gbdt.predict_proba(x)[:, 1]}
    if len(models) == 4:
        _, _, logit, constant = models
        shares.update(total_share_logit=logit.predict_proba(x)[:, 1],
                      total_share_constant=np.full(len(x), constant))
    elif len(models) != 2:
        raise ValueError('Expected two or four fitted components')
    return {name: pd.DataFrame(np.column_stack([total * p, total * (1-p)]), index=x.index,
                               columns=target_columns)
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


def corner_inputs(x, style):
    """Add volume to the total and relative attacking strength to the share."""
    total = x.join(style.filter(like="feed1_bin"))
    share = x.join(style.filter(like="_share"))
    for stat in ("shots", "sot", "bigc", "poss", "xg", "corners"):
        def value(side, direction):
            if stat == "corners":
                return x[f"{side}_ewma_corners_{direction}_90d"]
            return x[f"stat_{stat}_{side}_{direction}"]
        home = (value("home", "for") + value("away", "against")) / 2
        away = (value("away", "for") + value("home", "against")) / 2
        total["volume_"+stat] = home + away
        share["advantage_"+stat] = home - away
    return total, share
