import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from e06_sequential import *
from e06_validity_core import immediate_lookup_value

class SequentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = [generate('development',i) for i in range(3)]
        cls.params,cls.rates = fit(cls.dev)
        cls.p = prototype(cls.params)

    def test_partition_guard(self):
        with self.assertRaises(ValueError):
            generate('test',0)
        with self.assertRaises(ValueError):
            fit([generate('validation',0)])

    def test_reproducible_partition(self):
        a,b = generate('development',0),generate('development',0)
        np.testing.assert_array_equal(a.values,b.values)
        self.assertFalse(np.array_equal(a.values,generate('validation',0).values))

    def test_task_rates(self):
        self.assertAlmostEqual(self.rates.sum(),2.)

    def test_projected_matches_explicit_prediction(self):
        f = self.p.clone()
        f.predict(['quiet','alert'])
        f.authoritative_lookup(0,0,0)
        projected = f.projected(5)
        for k in range(5):
            f.predict()
            np.testing.assert_allclose(projected[k],vector(f),atol=1e-12)

    def test_no_future_immediate_equivalence(self):
        f = self.p.clone()
        f.predict(['alert','quiet'])
        items = np.array([0,1])
        weights = np.array([20.,10.])
        scores = value_scores(f,[0,1],items,weights,0,self.rates,12,0,0.)
        task = {(0,0):(20.,3.), (0,1):(10.,3.)}
        for i in items:
            self.assertAlmostEqual(scores[i],immediate_lookup_value(f,(0,int(i)),task))

    def test_deadline_truncation(self):
        f = self.p.clone()
        f.predict()
        a = value_scores(f,[0],np.array([0]),np.array([20.]),6,self.rates,1,23,0.)
        b = value_scores(f,[0],np.array([0]),np.array([20.]),0,self.rates,1,23,0.)
        self.assertEqual(a,b)

    def test_zero_budget(self):
        f = self.p.clone()
        self.assertEqual(value_scores(f,[0],np.array([0]),np.array([20.]),4,self.rates,0,4,1.),{})

    def test_decision_branch_isolation(self):
        f = self.p.clone(); f.predict()
        before = vector(f)
        value_scores(f,[0,1],np.array([0,1]),np.array([20.,10.]),4,self.rates,12,0,.5)
        np.testing.assert_array_equal(before,vector(f))

    def test_independent_same_one_step_marginals(self):
        a,b = self.p.clone(),prototype(independent(self.params))
        a.predict(['quiet','alert']); b.predict(['quiet','alert'])
        np.testing.assert_allclose(vector(a),vector(b))

    def test_simulation_budget_and_decomposition(self):
        s = generate('validation',0)
        for family,config in [('reuse',()),('ttl',(5,2)),('random_spread',()),
                              ('immediate',(0,0)),('sequential',(4,.5)),('always',())]:
            z = run(s,'signal',self.p,self.rates,family,config)
            self.assertLessEqual(z['checks'],48 if family=='always' else 12)
            self.assertEqual(z['correct']+z['wrong']+z['abstain'],48)
            self.assertGreaterEqual(z['loss'],z['checks']+3*z['abstain'])
        self.assertEqual(run(s,'signal',self.p,self.rates,'always',())['loss'],48)

    def test_common_history(self):
        z = common_history(generate('validation',0),'signal',self.p,prototype(independent(self.params)))
        self.assertEqual(len(z),48)
        self.assertTrue(all(0<=p<=1 for row in z for p in row[5:7]))

if __name__ == '__main__':
    unittest.main(verbosity=2)
