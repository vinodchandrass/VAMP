import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'V5/scripts'))
sys.path.insert(0,str(ROOT/'V5/src'))
import E07_semantic as e
from e06_sequential import generate,fit,prototype,run

class SemanticTests(unittest.TestCase):
    def test_ordered_rules(self):
        r=dict(capacity=5,lead_hours=3,cleared=False)
        self.assertEqual(e.oracle(r,dict(units=6,deadline_hours=1,needs_clearance=True)),('DENY','CAPACITY'))
        self.assertEqual(e.oracle(r,dict(units=5,deadline_hours=2,needs_clearance=True)),('DENY','DEADLINE'))
        self.assertEqual(e.oracle(r,dict(units=5,deadline_hours=3,needs_clearance=True)),('DENY','CLEARANCE'))
        self.assertEqual(e.oracle(r,dict(units=5,deadline_hours=3,needs_clearance=False)),('APPROVE','ELIGIBLE'))

    def test_ledger_agreement_on_dev_fixture(self):
        s=generate('development',1);param,rates=fit([generate('development',i) for i in range(3)])
        p=prototype(param)
        for mode in e.MODES:
            for _,family,cfg in e.POLICIES:
                r=run(s,mode,p,rates,family,cfg)
                turns=e.ledger(s,mode,p,rates,family,cfg)
                self.assertEqual(sum(x['checks'] for x in turns),r['checks'])
                self.assertEqual(sum(k['decision_gate']=='ABSTAIN' for x in turns for k in x['tasks']),r['abstain'])
                self.assertEqual(sum(k['decision_gate']!='ABSTAIN' and k['stale'] for x in turns for k in x['tasks']),r['stale_returns'])

    def test_prompt_scope_and_parser(self):
        a=dict(slot='1',domain='warehouse',decision_gate='REUSE',evidence={'capacity':5},
               request={'units':4},truth_answer=['SECRET','SECRET'],stale=True,weight=10)
        b=dict(a,slot='2',decision_gate='ABSTAIN')
        p,sc=e.prompt_and_schema([a,b])
        self.assertNotIn('SECRET',p)
        self.assertNotIn('stale',p)
        self.assertEqual(sc['required'],['1'])
        self.assertEqual(e.parse(dict(done=True,done_reason='stop',raw='{"1":{"decision":"APPROVE","reason":"ELIGIBLE"}}'),sc),{'1':['APPROVE','ELIGIBLE']})
        self.assertEqual(e.parse(dict(done=True,done_reason='length',raw='{}'),sc),{})
        self.assertEqual(e.parse(dict(done=True,done_reason='stop',raw='{"2":{}}'),sc),{})
        self.assertEqual(e.prompt_and_schema([b]),(None,None))

    def test_score_distinguishes_grounding(self):
        a=dict(decision_gate='REUSE',stale=True,truth_answer=['DENY','CAPACITY'],
               evidence_answer=['APPROVE','ELIGIBLE'],weight=10.)
        r=e.score(a,['APPROVE','ELIGIBLE'])
        self.assertEqual((r['loss'],r['evidence_correct'],r['stale_used']),(10.,1,1))
        self.assertEqual(e.score(a,None)['parse_failure'],1)
        self.assertEqual(e.score(dict(a,decision_gate='ABSTAIN'),None)['loss'],3.)

if __name__=='__main__':unittest.main()
