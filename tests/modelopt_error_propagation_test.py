"""Numerical interpretation regressions for the error-propagation report."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_error_propagation import sums,finish,add


class PropagationMetricTests(unittest.TestCase):
    def test_known_energy_error_is_not_mean_of_per_tensor_ratios(self):
        acc=[0.]*7
        add(acc,sums(np.array([1.,1.]),np.array([2.,2.])))
        add(acc,sums(np.array([10.]),np.array([10.])))
        r=finish(acc)
        self.assertAlmostEqual(r['rmse'],(2/3)**.5)
        self.assertAlmostEqual(r['normalized_rmse'],(2/102)**.5)
        self.assertEqual(r['elements'],3)

    def test_exact_match_does_not_emit_non_json_infinity(self):
        r=finish(sums(np.array([1.,2.]),np.array([1.,2.])))
        self.assertTrue(r['exact_zero_error']);self.assertIsNone(r['sqnr_db'])
        self.assertEqual(r['cosine'],1.)

    def test_local_zero_error_can_coexist_with_upstream_error(self):
        high=np.array([1.,2.]);before=np.array([2.,3.]);after=before.copy()
        self.assertEqual(finish(sums(before,after))['rmse'],0.)
        self.assertEqual(finish(sums(high,after))['rmse'],1.)


if __name__=='__main__':unittest.main(verbosity=2)
