"""E02.6: reuse validated source definitions in isolated namespace."""
import argparse, json, time, hashlib, os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
root=Path('V1/scripts')
out=Path('V1/results/E02_6_pilot' if args.pilot else 'V1/results/E02_6')
out.mkdir(parents=True,exist_ok=True)
if (out/'trial_results.csv').exists():
    raise SystemExit('Existing results: archive output directory before rerunning.')
ns={'__name__':'vamp_isolated'}
# Avoid nested exec and output-directory side effects from earlier scripts.
specs=[('E02_3A_closed_loop.py','STATES =','print("="*70)'),('E02_3B_adaptive_lookahead.py','ALPHAS =','# Pre-execution analytical checks'),('E02_3C_evidence_gate.py','DEV_SEED =','print("="*70)')]
hashes={}
for i,(name,begin,end) in enumerate(specs):
    raw=(root/name).read_bytes(); hashes[name]=hashlib.sha256(raw).hexdigest()
    src=raw.decode('utf-8-sig'); assert begin in src and end in src
    if i==0:
        prefix=src[:src.index(begin)]; prefix='\n'.join(x for x in prefix.splitlines() if not x.startswith('OUT'))
        exec(compile(prefix,name,'exec'),ns)
    exec(compile(src.split(begin,1)[1].join([begin,'']).split(end,1)[0],name,'exec'),ns)

configs=[('C01',25,500,2,1.),('C02',10,500,2,1.),('C03',50,500,2,1.),('C04',100,500,2,1.),('C05',25,200,2,1.),('C06',25,1000,2,1.),('C07',25,500,1,1.),('C08',25,500,4,1.),('C09',25,500,2,.5),('C10',25,500,2,2.),('C11',100,1000,4,2.)]
regimes=['independent','correlated','changing']
policies=['no_verification','always_verify','TTL','expected_loss','Independent_G','VAMP_D_greedy','VAMP_AD_G','VAMP_EG','Informed_G']
seed=20261220
reps=10
if args.pilot:
    configs=[('P01',10,30,2,1.),('P02',100,30,4,2.)]; reps=1

def configure(n,t):
    ns.update(N=n,G=n//5,T=t,GROUP_ID=np.repeat(np.arange(n//5),5))

# Original fixed-policy simulator uses this selector. Add explicit baselines.
original_selector=ns['choose_target']
def selector(policy,belief,age,task,checked,L,R,C,random_priority):
    if policy in ('always_verify','TTL'):
        candidates=[int(i) for i in task if i not in checked]
        if policy=='TTL': candidates=[i for i in candidates if age[i]>=39]
        return max(candidates,key=lambda i:(age[i],-i)) if candidates else None
    return original_selector(policy,belief,age,task,checked,L,R,C,random_priority)
ns['choose_target']=selector

def scenario(n,t,regime,rep,mult):
    # Matched across policies; independent streams for each type of draw.
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,n,rep]).spawn(8)]
    g=n//5
    a=np.zeros(t) if regime=='independent' else np.full(t,.85)
    if regime=='changing': a[:t//2]=0
    shared=.025*a; local=(.025-shared)/(1-shared)
    return dict(tasks=np.array([rngs[0].choice(n,3,replace=False) for _ in range(t)]),stale_loss=rngs[1].uniform(30,150,(t,n)),repair_cost=rngs[2].uniform(5,35,n),verification_cost=mult*rngs[3].uniform(1,8,n),verifier_uniform=rngs[4].random((t,n)),random_priority=rngs[5].random((t,n)),hazards=np.column_stack([local,shared]),drift_events=(rngs[6].random((t,n))<local[:,None]) | np.repeat(rngs[7].random((t,g))<shared[:,None],5,axis=1))

# Exact same selector, with candidate grouping vectorised across groups.
old_values=ns['all_one_step']
def fast_values(d,w,task,L,R,C,available):
    states=ns['STATES']; m=d@states; g=ns['G']; n=ns['N']
    # g,c,y,h,s
    u=ns['LIKELIHOOD'][None,:,:,None,:]*d.transpose(1,0,2)[:,None,None,:,:]
    ev=u.sum(-1); prob=ev@w; we=ev*w
    jm=np.einsum('gcyhs,sk,h->gcyk',u,states,w)
    er=np.zeros((g,5))
    for item in task:
        ig,il=divmod(int(item),5)
        num=we@m[:,ig,il]; num[ig]=jm[ig,:,:,il]
        er+=np.minimum(num*L[item],prob*R[item]).sum(-1)
    v=ns['mixture_risk'](d,w,task,L,R)-er.reshape(n)-C
    mask=np.ones(n,bool); mask[available]=False; v[mask]=-np.inf
    return v
rng=np.random.default_rng(seed)
max_error=0.
for n in [10,25,50,100]:
    configure(n,30)
    for h in [1,5]:
        for _ in range(10):
            d=rng.random((h,n//5,32)); d/=d.sum(-1,keepdims=True)
            w=rng.random(h); w/=w.sum(); task=rng.choice(n,3,replace=False)
            L=rng.uniform(30,150,n); R=rng.uniform(5,35,n); C=rng.uniform(1,8,n)
            available=list(range(n-1))
            a=old_values(d,w,task,L,R,C,available); b=fast_values(d,w,task,L,R,C,available)
            max_error=max(max_error,float(np.max(abs(a[available]-b[available]))))
            assert np.allclose(a,b,atol=1e-10,rtol=0)
ns['all_one_step']=fast_values
# End-to-end equivalence for the three adaptive/reference policies and gate.
configure(10,30)
sc=scenario(10,30,'correlated',0,1.)
for policy in ['Independent_G','VAMP_AD_G','VAMP_EG','Informed_G']:
    ns['all_one_step']=old_values; a,_=ns['evaluate_policy'](policy,2,sc,2.)
    ns['all_one_step']=fast_values; b,_=ns['evaluate_policy'](policy,2,sc,2.)
    for key in ['total_loss','checks','repairs','stale_reuses']:
        assert np.isclose(a[key],b[key]),(policy,key)
print('Source equivalence prechecks PASS; max VOI error',max_error,flush=True)
protocol=dict(seed=seed,configs=configs,regimes=regimes,policies=policies,reps=reps,source_sha256=hashes,gate_threshold=2.,group_size=5,task_size=3,ttl=39,ttl_clock='since repair, not noisy verification',pilot=args.pilot)
(out/'frozen_protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]; start=time.perf_counter()
for cid,n,t,budget,mult in configs:
    configure(n,t)
    for regime in regimes:
        for rep in range(reps):
            sc=scenario(n,t,regime,rep,mult)
            for policy in policies:
                st=time.perf_counter(); r,trace=ns['evaluate_policy'](policy,budget,sc,2.)
                assert len(trace)==t
                assert r['checks']<=budget*t
                assert r['valid_budget'] and r['valid_repairs']
                assert r['max_mass_error']<1e-9
                assert np.isclose(sum(x['total_loss'] for x in trace),r['total_loss'],atol=1e-7,rtol=0)
                rows.append(dict(config=cid,n=n,horizon=t,budget=budget,cost_multiplier=mult,regime=regime,replication=rep,policy=policy,wall_seconds=time.perf_counter()-st,**r))
        pd.DataFrame(rows).to_csv(out/'checkpoint_trials.csv',index=False)
        print(cid,regime,len(rows),'elapsed',round(time.perf_counter()-start,1),flush=True)
df=pd.DataFrame(rows); keys=['config','regime','replication']; assert len(df)==len(configs)*len(regimes)*reps*len(policies); assert not df.duplicated(keys+['policy']).any()
df.to_csv(out/'trial_results.csv',index=False)
metrics=['loss_per_step','total_loss','checks','stale_reuses','repair_cost','verification_cost','stale_loss','wall_seconds','mean_brier']
summary=df.groupby(['config','regime','policy'])[metrics].mean().reset_index(); summary.to_csv(out/'policy_summary.csv',index=False)
p=df.pivot(index=keys,columns='policy',values='loss_per_step').reset_index(); p.to_csv(out/'paired_results.csv',index=False)
boot=[]; rng=np.random.default_rng(seed+1)
for (cid,regime),g in p.groupby(['config','regime']):
    for method in ['VAMP_AD_G','VAMP_EG']:
        for base in ['Independent_G','expected_loss','TTL','always_verify']:
            x=(g[base]-g[method]).to_numpy(); means=x[rng.integers(0,len(x),(2000,len(x)))].mean(1)
            boot.append(dict(config=cid,regime=regime,method=method,baseline=base,gain=x.mean(),ci_lower=np.quantile(means,.025) if reps>1 else np.nan,ci_upper=np.quantile(means,.975) if reps>1 else np.nan))
pd.DataFrame(boot).to_csv(out/'paired_bootstrap.csv',index=False)
for regime in regimes:
    g=summary[summary.regime==regime].pivot(index='config',columns='policy',values='loss_per_step'); ax=g.plot(kind='bar',figsize=(13,6)); ax.set_ylabel('Mean decision loss per step'); plt.tight_layout(); plt.savefig(out/f'{regime}_loss.png',dpi=600); plt.close()
report=dict(pilot=args.pilot,policy_evaluations=len(df),policy_time_steps=int(df.horizon.sum()),paired_conditions=len(p),max_voi_error=max_error,max_mass_error=float(df.max_mass_error.max()),elapsed_seconds=time.perf_counter()-start,validation='PASS')
(out/'summary.json').write_text(json.dumps(report,indent=2)); print(summary.to_string(index=False)); print(json.dumps(report,indent=2))
