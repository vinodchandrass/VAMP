"""Freeze local E06.1F.4 artefacts, then evaluate the independent registry once."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'V5/src'))
from e06_sequential import (
    HORIZON, BUDGET, MODES, COUNTS, EVENTS, N, WRONG, HazardProfile,
    PlannerFilter, independent, generate_with_seed, run, common_history,
)

N_TEST = 180
TEST_NAMESPACE = 81750329
N_BOOT = 20000
BOOT_NAMESPACE = 81750330
EXPECTED = {'ttl':[7,2],'immediate':[0,1.5],'sequential':[2,1.5]}
POLICIES = [
    ('TTL','ttl',(7,2),False),
    ('VAMP_Immediate','immediate',(0,1.5),False),
    ('VAMP_Sequential','sequential',(2,1.5),False),
    ('Immediate_NoReservation','immediate',(0,0.),False),
    ('Immediate_NoSharedShock','immediate',(0,1.5),True),
    ('Sequential_NoReservation','sequential',(2,0.),False),
    ('Sequential_NoSharedShock','sequential',(2,1.5),True),
    ('NoVerifyControlled','reuse',(),False),
    ('RandomSpread','random_spread',(),False),
    ('AlwaysVerify','always',(),False),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        raise ValueError('Empty results')
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def runtime():
    return dict(python=platform.python_version(),numpy=np.__version__,
                platform=platform.platform())


def code_hashes():
    paths = list((ROOT/'V5').rglob('*.py')) + [
        ROOT/'expected_development_sha256.json',ROOT/'E06_1G_protocol.md']
    return {x.relative_to(ROOT).as_posix():sha(x) for x in sorted(paths)}


def decode_fit(fit):
    params=[]
    for model in fit['hypotheses']:
        if len(model)!=2:
            raise ValueError('Expected two groups')
        groups=[]
        for group in model:
            d={r['event']:HazardProfile(tuple(r['local']),r['shared']) for r in group}
            if set(d)!=set(EVENTS) or any(len(v.local)!=3 for v in d.values()):
                raise ValueError('Unexpected event or group schema')
            groups.append(d)
        params.append(groups)
    weights=np.array(fit['prior_weights'],dtype=float)
    rates=np.array(fit['expected_targets_by_item_cost'],dtype=float)
    if len(params)!=5 or weights.shape!=(5,) or rates.shape!=(N,len(WRONG)):
        raise ValueError('Unexpected fit structure')
    if not np.all(np.isfinite(rates)) or np.any(rates<0) or not np.isclose(rates.sum(),2):
        raise ValueError('Invalid task frequencies')
    return PlannerFilter(params,weights),PlannerFilter(independent(params),weights),rates


def collect_frozen(development_dir):
    d=Path(development_dir).resolve()
    fit_path=d/'fit_manifest.json'
    rep_path=d/'E06_1F_4_report.json'
    val_path=d/'validation_selected_runs.csv'
    grid_path=d/'validation_grid.csv'
    fit,rep=read_json(fit_path),read_json(rep_path)
    if (rep['status']!='DEVELOPMENT_VALIDATION_COMPLETE'
        or rep['held_out_generated']!=0 or rep['new_llm_calls']!=0
        or rep['total_runs']!=1260 or rep['calibration_rows']!=2880
        or fit['partitions']!=COUNTS or fit['held_out_generated']!=0):
        raise ValueError('Development/validation gates not satisfied')
    expected=read_json(ROOT/'expected_development_sha256.json')
    actual={k.replace('\\','/'):v for k,v in fit['source_sha256'].items()}
    if actual!=expected:
        raise ValueError('Development source manifest does not match reviewed package')
    for k,v in expected.items():
        if sha(d.parent/k)!=v:
            raise ValueError('Development source file differs: '+k)
    if (fit['python']!=runtime()['python'] or fit['numpy']!=runtime()['numpy']):
        raise ValueError('Use the same Python and NumPy versions as the local development run')
    val=read_csv(val_path)
    grid=read_csv(grid_path)
    selected={}
    for family,cfg in EXPECTED.items():
        sel=rep['selected'][family]
        if sel['config']!=cfg:
            raise ValueError('Unexpected selected configuration: '+family)
        rr=[x for x in val if x['policy']==family]
        if len(rr)!=60 or {(int(x['rep']),x['mode']) for x in rr} != {
            (i,m) for i in range(30) for m in MODES}:
            raise ValueError('Incomplete paired validation rows for '+family)
        mean=float(np.mean([float(x['loss']) for x in rr]))
        if not np.isclose(mean,sel['mean_loss'],atol=1e-10,rtol=0):
            raise ValueError('Validation report/rows mismatch')
        options=[x for x in grid if x['family']==family]
        target=[x for x in options if x['label']==sel['label']]
        if len(target)!=1 or not np.isclose(float(target[0]['mean_loss']),mean,atol=1e-10,rtol=0):
            raise ValueError('Validation grid/report mismatch')
        if mean>min(float(x['mean_loss']) for x in options)+1e-10:
            raise ValueError('Selected configuration is not validation minimum')
        selected[family]=dict(config=cfg,mean_loss=mean)
    decode_fit(fit)
    return dict(protocol='E06.1G-REGISTRY-V1',
                analysis='paired scenario-average loss, stratified percentile bootstrap',
                test_n=N_TEST,test_namespace=TEST_NAMESPACE,bootstrap_n=N_BOOT,
                bootstrap_namespace=BOOT_NAMESPACE,
                selected=selected,policies=[dict(name=n,family=f,config=list(c),independent=i)
                                            for n,f,c,i in POLICIES],
                fit=fit,source_hashes=code_hashes(),runtime=runtime(),
                development_evidence={x.name:sha(x) for x in (fit_path,rep_path,val_path,grid_path)},
                primary='VAMP_Immediate minus TTL, averaged over hidden/signal within scenario',
                held_out_generated=0)


def freeze(development_dir, freeze_dir):
    bundle=collect_frozen(development_dir)
    f=Path(freeze_dir)
    f.mkdir(parents=True,exist_ok=False)
    write_json(f/'frozen_protocol.json',bundle)
    digest=sha(f/'frozen_protocol.json')
    (f/'frozen_protocol.sha256').write_text(digest+'\n',encoding='ascii')
    print('E06.1G PROTOCOL FROZEN')
    print('Validation source and configuration: PASS')
    print('Hold-out scenarios generated: 0')
    print('Frozen SHA256:',digest)
    print('Test sample:',N_TEST,'paired scenarios (60 per regime)')
    return bundle


def load_locked(freeze_dir):
    f=Path(freeze_dir)
    if sha(f/'frozen_protocol.json')!=(f/'frozen_protocol.sha256').read_text().strip():
        raise ValueError('Frozen protocol checksum mismatch')
    b=read_json(f/'frozen_protocol.json')
    if b['source_hashes']!=code_hashes():
        raise ValueError('Confirmation source changed after freeze')
    if b['runtime']!=runtime():
        raise ValueError('Runtime changed after freeze')
    if (b['protocol']!='E06.1G-REGISTRY-V1' or b['test_n']!=N_TEST
        or b['test_namespace']!=TEST_NAMESPACE or b['bootstrap_n']!=N_BOOT
        or b['bootstrap_namespace']!=BOOT_NAMESPACE or b['held_out_generated']!=0
        or b['policies']!=[dict(name=n,family=f,config=list(c),independent=i)
                          for n,f,c,i in POLICIES]):
        raise ValueError('Frozen evaluation settings mismatch')
    if {k:v['config'] for k,v in b['selected'].items()}!=EXPECTED:
        raise ValueError('Frozen configurations mismatch')
    return b


def bootstrap_delta(d, regimes, seed):
    d=np.asarray(d,dtype=float)
    regimes=np.asarray(regimes)
    if len(d)!=len(regimes) or not np.all(np.isfinite(d)):
        raise ValueError('Invalid paired effect series')
    rng=np.random.default_rng(seed)
    total=np.zeros(N_BOOT)
    for regime in ('stationary','abrupt','bursty'):
        x=d[regimes==regime]
        if len(x)==0:
            raise ValueError('Empty stratum')
        total+=rng.choice(x,size=(N_BOOT,len(x)),replace=True).sum(axis=1)
    lo,hi=np.quantile(total/len(d),[.025,.975])
    return float(lo),float(hi)


def contrast(rows, policy, comparator, mode, seed):
    def keyed(p):
        r={(x['rep'],x['mode']):float(x['loss']) for x in rows if x['policy']==p}
        if len(r)!=2*N_TEST:
            raise ValueError('Incomplete paired trajectories')
        return r
    a,b=keyed(policy),keyed(comparator)
    modes=MODES if mode=='paired_average' else (mode,)
    aa=np.array([np.mean([a[i,m] for m in modes]) for i in range(N_TEST)])
    bb=np.array([np.mean([b[i,m] for m in modes]) for i in range(N_TEST)])
    d=aa-bb
    regimes=[('stationary','abrupt','bursty')[i%3] for i in range(N_TEST)]
    lo,hi=bootstrap_delta(d,regimes,seed)
    sd=float(d.std(ddof=1))
    return dict(policy=policy,comparator=comparator,mode=mode,n=N_TEST,
                policy_loss=float(aa.mean()),comparator_loss=float(bb.mean()),
                delta=float(d.mean()),ci_lower=lo,ci_upper=hi,
                relative_reduction=float(100*(bb.mean()-aa.mean())/bb.mean()) if bb.mean()>0 else None,
                sd_delta=sd,paired_dz=float(d.mean()/sd) if sd else None,
                wins=int((d<0).sum()),ties=int((d==0).sum()),losses=int((d>0).sum()))


def summary(rows):
    result=[]
    for mode in MODES:
        for label,*_ in POLICIES:
            rr=[r for r in rows if r['mode']==mode and r['policy']==label]
            if len(rr)!=N_TEST:
                raise ValueError('Incomplete evaluation')
            c={k:sum(r[k] for r in rr) for k in ('checks','early_checks','stale_checks','correct','wrong','abstain','missed_invalid','contamination','stale_returns')}
            assert c['correct']+c['wrong']+c['abstain']==2*HORIZON*N_TEST
            result.append(dict(mode=mode,policy=label,scenarios=N_TEST,
                mean_loss=float(np.mean([r['loss'] for r in rr])),mean_checks=c['checks']/N_TEST,
                coverage=(c['correct']+c['wrong'])/(2*HORIZON*N_TEST),
                selective_error=c['wrong']/(c['correct']+c['wrong']) if c['correct']+c['wrong'] else None,
                check_precision=c['stale_checks']/c['checks'] if c['checks'] else None,
                early_share=c['early_checks']/c['checks'] if c['checks'] else None,**c))
    return result


def calibration_metrics(rows):
    result=[]
    for mode in MODES:
        for period in ('all','late'):
            rr=[r for r in rows if r['mode']==mode and (period=='all' or r['t']>=16)]
            y=np.array([r['invalid'] for r in rr],dtype=int)
            for model in ('joint','independent'):
                p=np.array([r[model] for r in rr],dtype=float)
                q=np.clip(p,1e-12,1-1e-12)
                # AUC via average ranks; avoids quadratic memory.
                order=np.argsort(p,kind='mergesort')
                sr=p[order]; ranks=np.empty(len(p))
                bounds=np.r_[0,np.flatnonzero(sr[1:]!=sr[:-1])+1,len(sr)]
                for l,h in zip(bounds[:-1],bounds[1:]):
                    ranks[order[l:h]]=(l+1+h)/2
                n1=int(y.sum()); n0=len(y)-n1
                auc=float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)) if n1*n0 else None
                result.append(dict(mode=mode,period=period,model=model,n=len(y),
                    predicted=float(p.mean()),observed=float(y.mean()),
                    brier=float(((p-y)**2).mean()),
                    logloss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),auc=auc))
    return result


def evaluate(freeze_dir,out):
    bundle=load_locked(freeze_dir)
    p,ind,rates=decode_fit(bundle['fit'])
    out=Path(out)
    # An exclusive directory records the one authorized run. A partial
    # failure must be investigated, not silently overwritten/restarted.
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'started.json',dict(frozen_sha256=sha(Path(freeze_dir)/'frozen_protocol.json'),
                                     planned_n=N_TEST,status='STARTED'))
    start=perf_counter()
    rows=[]; cal=[]
    # No test instance is created before the preceding freeze verification.
    for rep in range(N_TEST):
        s=generate_with_seed('confirmation',rep,[TEST_NAMESPACE,rep])
        for mode in MODES:
            for label,family,config,use_ind in POLICIES:
                r=run(s,mode,ind if use_ind else p,rates,family,config,rng_namespace=TEST_NAMESPACE)
                if r['checks']>(48 if family=='always' else BUDGET):
                    raise RuntimeError('Budget violation')
                rows.append(dict(policy=label,rep=rep,mode=mode,regime=s.regime,**r))
            cal.extend(dict(zip(('rep','regime','mode','t','key','joint','independent','invalid'),r))
                       for r in common_history(s,mode,p,ind,rng_namespace=TEST_NAMESPACE))
        if (rep+1)%30==0:
            print(f'Completed {rep+1}/{N_TEST} independent scenarios',flush=True)
    assert len(rows)==N_TEST*2*len(POLICIES)
    assert len(cal)==N_TEST*2*48
    write_csv(out/'trajectory_metrics.csv',rows)
    write_csv(out/'calibration_common_history.csv',cal)
    write_csv(out/'calibration_summary.csv',calibration_metrics(cal))
    summ=summary(rows)
    write_csv(out/'policy_summary.csv',summ)
    primary=contrast(rows,'VAMP_Immediate','TTL','paired_average',BOOT_NAMESPACE)
    comparisons=[primary]
    for name,base in [('VAMP_Immediate','TTL'),('VAMP_Sequential','TTL'),
                       ('VAMP_Sequential','VAMP_Immediate'),
                       ('VAMP_Immediate','Immediate_NoReservation'),
                       ('VAMP_Immediate','Immediate_NoSharedShock'),
                       ('VAMP_Sequential','Sequential_NoReservation'),
                       ('VAMP_Sequential','Sequential_NoSharedShock')]:
        for mode in ('paired_average','hidden','signal'):
            if name=='VAMP_Immediate' and base=='TTL' and mode=='paired_average':
                continue
            seed=np.random.SeedSequence([BOOT_NAMESPACE,len(comparisons)])
            comparisons.append(contrast(rows,name,base,mode,seed))
    write_csv(out/'paired_comparisons.csv',comparisons)
    if primary['ci_upper']<0:
        interpretation='Lower mean loss supported for this controlled registry population only.'
    elif primary['ci_lower']>0:
        interpretation='Higher mean loss supported for this controlled registry population only.'
    else:
        interpretation='Uncertain direction; no superiority or equivalence conclusion.'
    report=dict(status='INDEPENDENT_REGISTRY_COMPLETE',independent_scenarios=N_TEST,
                paired_conditions=list(MODES),trajectory_runs=len(rows),task_outcomes=len(rows)*48,
                common_history_rows=len(cal),new_llm_calls=0,budget_integrity='PASS',
                primary=primary,interpretation=interpretation,
                secondary='Descriptive unadjusted intervals; no multiplicity-controlled claims.',
                frozen_sha256=sha(Path(freeze_dir)/'frozen_protocol.json'),
                elapsed_seconds=perf_counter()-start)
    write_json(out/'E06_1G_report.json',report)
    print(json.dumps(report,indent=2),flush=True)
    for r in summ:
        print(r['mode'],r['policy'],'loss',round(r['mean_loss'],3),
              'checks',round(r['mean_checks'],3),'coverage',round(r['coverage'],3))
    print('E06.1G INDEPENDENT REGISTRY EVALUATION COMPLETED',flush=True)


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--freeze',action='store_true')
    modes.add_argument('--run',action='store_true')
    parser.add_argument('--development-dir',type=Path)
    parser.add_argument('--freeze-dir',type=Path,default=ROOT/'frozen')
    parser.add_argument('--out',type=Path,default=ROOT/'independent_results')
    a=parser.parse_args()
    if a.freeze:
        if a.development_dir is None:
            parser.error('--development-dir is required for freeze')
        freeze(a.development_dir,a.freeze_dir)
    else:
        evaluate(a.freeze_dir,a.out)


if __name__=='__main__':
    main()
