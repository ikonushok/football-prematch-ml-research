import unittest
import numpy as np
import pandas as pd
from src.residual_ensemble import fit_weights,ensemble_predictions
from src.count_metrics import TARGETS


class EnsembleTest(unittest.TestCase):
    def test_simplex(self):
        y=np.array([2.,3.,5.,4.])
        p=np.column_stack([y,np.full(4,10.)])
        w=fit_weights(y,p,penalty=0)
        self.assertAlmostEqual(w.sum(),1)
        self.assertGreater(w[0],.99)

    def test_endpoints(self):
        y=pd.DataFrame({t:[2.,3.,4.] for t in TARGETS})
        components={"a":y.copy(),"b":y+1}
        out,w=ensemble_predictions(y,components,components,["a","b"])
        np.testing.assert_allclose(out["without_a"],components["b"])
        np.testing.assert_allclose(out["without_b"],components["a"])
        self.assertTrue(all(abs(sum(v["weighted"].values())-1)<1e-8 for v in w.values()))

    def test_residual_numeric_columns(self):
        from src.residual_ensemble import residual_features
        x=pd.DataFrame([[1.,2.],[3.,4.]])
        mu=pd.DataFrame({t:[2.,3.] for t in TARGETS})
        f=residual_features(x,mu)
        self.assertTrue(all(isinstance(c,str) for c in f.columns))
