import unittest
import numpy as np
from scipy import sparse
from src.event_mapping import discover, counts, quality


class TestMapping(unittest.TestCase):
    def test_reverse_and_ignore_missing_side(self):
        x=sparse.csr_matrix([[1,2,50],[3,0,60]])
        y=np.array([[2,1],[0,3]])
        rule=discover(x,y,4)[0]
        self.assertTrue(rule["reversed"])
        np.testing.assert_array_equal(counts(x,rule),y)

    def test_zero_inflation(self):
        y=np.zeros((100,2))
        y[0,0]=1
        q=quality(y,np.zeros_like(y))
        self.assertEqual(q["positive_exact"],0)
        self.assertEqual(q["exact"],.99)
