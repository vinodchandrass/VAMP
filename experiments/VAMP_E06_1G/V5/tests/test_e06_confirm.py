import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'V5/src'))
sys.path.insert(0,str(ROOT/'V5/scripts'))
from e06_sequential import stable_argmax,generate,fit,run
from E06_1G_confirm import bootstrap_delta,decode_fit,calibration_metrics,N_TEST
from e06_validity_core import HazardProfile

class ConfirmationTests(unittest.TestCase):
    def test_tie_rule(self):
        self.assertEqual(stable_argmax({2:3.,0:3.-1e-12}),0)
        self.assertEqual(stable_argmax({2:3.,0:3.-1e-8}),2)
        self.assertIsNone(stable_argmax({2:0.,0:-1.}))
        self.assertEqual(stable_argmax({2:2e-12,0:0.}),2)

    def test_stratified_interval_constant(self):
        regs=['stationary','abrupt','bursty']*6
        lo,hi=bootstrap_delta(np.ones(len(regs))*-2,regs,123)
        self.assertEqual((lo,hi),(-2.,-2.))

    def test_calibration_known_auc(self):
        rows=[dict(mode=m,t=16,joint=p,independent=p,invalid=y)
              for m in ('hidden','signal') for p,y in ((.1,0),(.2,0),(.8,1),(.9,1))]
        for row in calibration_metrics(rows):
            self.assertAlmostEqual(row['auc'],1.)
            self.assertAlmostEqual(row['brier'],.025)

    def test_fit_roundtrip_on_development(self):
        params,rates=fit([generate('development',i) for i in range(3)])
        data=dict(hypotheses=[[[dict(event=k,local=list(v.local),shared=v.shared)
                   for k,v in group.items()] for group in model] for model in params],
                   prior_weights=[.2]*5,expected_targets_by_item_cost=rates.tolist())
        p,ind,loaded=decode_fit(data)
        s=generate('development',7)
        a=run(s,'signal',p,loaded,'immediate',(0,1.5),rng_namespace=99999)
        self.assertLessEqual(a['checks'],12)
        self.assertEqual(a['correct']+a['wrong']+a['abstain'],48)

    def test_balanced_size(self):
        self.assertEqual(N_TEST,180)

if __name__=='__main__':
    unittest.main(verbosity=2)
