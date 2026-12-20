import unittest
import numpy as np
import pandas as pd
from src.target_ensemble import TARGETS, stack, weights


class TargetStackTest(unittest.TestCase):
    def test_simplex(self):
        p = np.array([[1.,2.],[3.,4.],[5.,6.]])
        w = weights(np.array([1.,np.nan,5.]),p)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue((w>=0).all())
        self.assertGreater(w[0],.99)

    def test_duplicate_and_identity(self):
        y = pd.DataFrame(np.ones((30,4)),columns=TARGETS)
        a = y.copy()
        b = a*2
        c = b.copy()
        c[TARGETS[1]] = 3.
        train = dict(a=a,b=b,c=c)
        test = {n:p.set_axis(range(30,60)) for n,p in train.items()}
        out, audit = stack(y,train,test)
        self.assertEqual(audit[TARGETS[0]]["names"],["a","b"])
        self.assertEqual(audit[TARGETS[1]]["names"],["a","b","c"])
        np.testing.assert_array_equal(out["without_a"][TARGETS[0]],test["b"][TARGETS[0]])
        with self.assertRaises(ValueError):
            stack(y,train,train)
        with self.assertRaises(ValueError):
            stack(y,train,dict(test,b=test["b"].iloc[::-1]))
