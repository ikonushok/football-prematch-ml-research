import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.v3_blend import joint,correction,errors
from src.count_metrics import count_metrics,TARGETS


class Blend(unittest.TestCase):
    def test_mask(self):
        y=np.array([[0,1,3,7],[1,2,np.nan,2],[2,1,7,3]],float)
        x=np.ones(y.shape)
        ref=count_metrics(pd.DataFrame(y,columns=TARGETS),pd.DataFrame(x,columns=TARGETS))
        np.testing.assert_allclose(sorted(errors(y,x)),sorted(v['value'] for v in ref.values()))

    def test_convex(self):
        x=np.random.default_rng(42).uniform(.5,3,(80,4,3))
        p,w=joint(np.ones((80,4)),x,x)
        np.testing.assert_allclose(np.sum(w,axis=1),1)
        self.assertTrue((p>=x.min(2)-1e-8).all())

    def test_joint_analytic_gradient(self):
        rng=np.random.default_rng(42)
        x=rng.uniform(.5,3,(40,4,3))
        y=rng.uniform(.2,4,(40,4))
        y[0,2]=np.nan
        def verify(fun, initial, **kwargs):
            w=initial+rng.uniform(-.02,.02,len(initial))
            analytic=kwargs['jac'](w)
            step=1e-6
            numeric=np.array([(fun(w+step*np.eye(len(w))[i])-fun(w-step*np.eye(len(w))[i]))/(2*step)
                              for i in range(len(w))])
            np.testing.assert_allclose(analytic,numeric,rtol=1e-5,atol=1e-7)
            class Result:
                success=True
                x=initial
            return Result()
        with patch('src.v3_blend.minimize',side_effect=verify):
            joint(y,x,x,analytic_jac=True)

    def test_fixed(self):
        x=np.arange(100).reshape(50,2)
        p=np.ones((50,4))
        a=correction(p*2,p,p,x,x)
        b=correction(p*2,p,p[:1],x,x[:1])
        np.testing.assert_allclose(a[:1],b)

    def test_order(self):
        from src.v3_blend import align_components
        data={s:pd.DataFrame(np.full((3,4),i)) for i,s in enumerate(['nf','base','pool','cat'])}
        a,b=align_components(data,dict(reversed(list(data.items()))),[0],[2])
        np.testing.assert_array_equal(a,b)
