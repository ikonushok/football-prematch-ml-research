import unittest
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.special import expit
from src.compound_poisson import objective_gradient,CompoundCount

class CompoundPoissonTest(unittest.TestCase):
    def test_gradient_and_distribution(self):
        rng=np.random.default_rng(42);x=np.column_stack([np.ones(70),rng.normal(size=(70,2))]);y=rng.poisson(4,70);theta=np.array([1.2,.1,-.2,-1.]);f=lambda z:objective_gradient(z,x,y,.001)[0];g=lambda z:objective_gradient(z,x,y,.001)[1]
        self.assertLess(check_grad(f,g,theta),1e-5)
        xx=np.ones((101,1));counts=np.arange(101);t=np.array([np.log(4.),-1.]);prob=[]
        for n in counts:
            loss,_=objective_gradient(t,xx[:1],np.array([n]),0.);prob.append(np.exp(-loss))
        self.assertAlmostEqual(sum(prob),1.,places=8)
    def test_compound_recovers_cluster_and_mean(self):
        rng=np.random.default_rng(42);n=5000;q=.3;mu=4.;lam=mu*(1-q);k=rng.poisson(lam,n);y=np.array([rng.geometric(1-q,size=v).sum() for v in k]);x=pd.DataFrame({'noise':rng.normal(size=n)})
        model=CompoundCount().fit(x,y);self.assertLess(abs(model.diagnostics['q']-q),.08);self.assertLess(abs(model.predict(x).mean()-mu),.2)

if __name__=='__main__':unittest.main()
