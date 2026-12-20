"""Empirical count mappings. Fit only on explicitly supplied historical matches."""
import numpy as np
from scipy import sparse


def discover(matrix, y, max_terms):
    sides = [matrix[:, i::3] for i in range(2)]
    candidates = []
    for reverse in (False, True):
        x = sparse.vstack(sides[::-1] if reverse else sides, format="csc")
        norms = np.asarray(x.power(2).sum(axis=0)).ravel()
        residual = y.T.ravel().astype(float)
        terms = []
        for _ in range(max_terms):
            gain = 2*(x.T @ residual)-norms
            gain[terms] = -np.inf
            code = int(gain.argmax())
            if gain[code] <= 0:
                break
            terms.append(code)
            residual -= x[:,code].toarray().ravel()
            candidates.append(dict(codes=terms.copy(), reversed=reverse,
                                   mse=float(np.mean(residual**2))))
    return sorted(candidates, key=lambda c:(c["mse"],len(c["codes"])))


def counts(matrix, rule):
    codes = np.array(rule["codes"])*3
    return np.column_stack([np.asarray(matrix[:,codes+i].sum(axis=1)).ravel()
                            for i in ((1,0) if rule["reversed"] else (0,1))])


def quality(y, pred):
    if not len(y):
        return {"n":0,"positive":0}
    equal = (y==pred)
    pair = equal.all(axis=1)
    pos = (y>0).any(axis=1)
    return dict(n=len(y),positive=int(pos.sum()),exact=float(pair.mean()),
                positive_exact=float(pair[pos].mean()) if pos.any() else 0.,
                side_exact=equal.mean(axis=0).tolist(),mae=float(np.abs(y-pred).mean()),
                swapped_exact=float((y==pred[:,::-1]).all(axis=1).mean()))


def passes(q, cfg):
    return (q["n"]>=cfg["min_pairs"] and q["positive"]>=cfg["min_positive"]
            and q["exact"]>=cfg["min_exact"] and q["positive_exact"]>=cfg["min_positive_exact"])
