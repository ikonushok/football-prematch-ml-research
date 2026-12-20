import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from src.shared_tempo import objective_gradient,SharedTempo

class SharedTempoTest(unittest.TestCase):
    def test_gradient_and_missing(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(80,4));y=rng.poisson(3,size=(80,2)).astype(float);y[0,1]=np.nan
        for fixed in (True,False):
            theta=np.r_[rng.normal(size=4)*.1,1.,1.4] if fixed else np.r_[rng.normal(size=4)*.1,1.,1.4,.7]
            f=lambda v:objective_gradient(v,x,y,shared_loading=fixed)[0]
            g=lambda v:objective_gradient(v,x,y,shared_loading=fixed)[1]
            self.assertLess(check_grad(f,g,theta),1e-5)
    def test_fit_and_positive(self):
        rng=np.random.default_rng(4);x=pd.DataFrame(rng.normal(size=(200,3)));z=x.to_numpy()@np.array([.3,-.1,.2]);y=np.c_[rng.poisson(np.exp(1.+z)),rng.poisson(np.exp(2.+.5*z))].astype(float);y[:20,1]=np.nan
        for fixed in (True,False):
            model=SharedTempo(shared_loading=fixed).fit(x,y);pred=model.predict(x)
            self.assertEqual(pred.shape,(200,2));self.assertTrue(np.isfinite(pred).all());self.assertTrue((pred>0).all())

if __name__=='__main__':unittest.main()
