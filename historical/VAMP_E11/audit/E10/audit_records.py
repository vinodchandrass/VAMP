"""Read-only VAMP E10 analysis. No model calls, environment generation, probes,
or original simulation code. Usage: python audit_records.py evidence.zip manuscript_dir source_dir output_dir
Requires pandas, numpy, Pillow. Reads existing protocol truth and responses."""
import hashlib,itertools,json,sys,zipfile
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import pandas as pd
import numpy as np
from PIL import Image
Z, M, S, O = map(Path,sys.argv[1:5]); O.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(Z); ledger=[]; mismatches=[]
def check(id,source,detail,ok,scope='recomputed'):
    ledger.append(dict(id=id,source=source,detail=str(detail),status='PASS' if ok else 'FAIL',scope=scope))
def path(s):
    p=[x for x in z.namelist() if x.endswith('/'+s)]
    if len(p)!=1:raise ValueError((s,p))
    return p[0]
def c(s):return pd.read_csv(z.open(path(s)))
def j(s):return json.load(z.open(path(s)))
def rows(s):return [json.loads(l) for l in z.open(path(s))]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tab(n,d,key,scope='recomputed'):
    a=pd.read_csv(M/'tables'/f'Table_{n:02d}.csv').set_index(key).sort_index()
    b=d.set_index(key).sort_index()[a.columns]
    ok=a.index.equals(b.index) and np.allclose(a.to_numpy(float),b.to_numpy(float),rtol=1e-10,atol=1e-10)
    check(f'T{n:02d}',f'Table_{n:02d}.csv',f'{len(a)} rows, {len(a.columns)} numeric fields',ok,scope)
    b.reset_index().to_csv(O/f'recomputed_Table_{n:02d}.csv',index=False)
def unique(d,keys,n):return len(d)==n and not d.duplicated(keys).any()
# Synthetic summaries.
d=c('E01_2/trial_results.csv');g=d.groupby('correlation').agg(Independent=('independent_loss','mean'),Dependent=('dependency_loss','mean'),Misspecified=('misspecified_loss','mean')).reset_index().rename(columns={'correlation':'Correlation'})
g['Reduction (%)']=100*(g.Independent-g.Dependent)/g.Independent
tab(1,g,'Correlation')
check('E01.2','E01_2/trial_results.csv','5000 unique trial/correlation pairs, 1000 each; reduction at rho=1: %.8f%%'%g.iloc[-1]['Reduction (%)'],unique(d,['trial','correlation'],5000) and (d.groupby('correlation').size()==1000).all())
d=c('E01_4B/trial_results.csv');v=d[['ordinary_violations','ordinary_tests','adaptive_violations','adaptive_tests']];g=d.groupby('correlation')[list(v)].sum().reset_index();g.columns=['Correlation','Ord. violations','Ord. tests','Adapt. violations','Adapt. tests'];tab(2,g,'Correlation')
check('E01.4B','E01_4B/trial_results.csv',v.sum().to_dict(),unique(d,['trial','correlation'],1500) and tuple(v.sum())==(43838,240000,117637,420000))
d=c('E01_5B/trial_results.csv');p=d.pivot(index=['accuracy','error_correlation','correlation','trial'],columns='policy',values='total_loss')
rates={k:int((p[k]-p.no_verification>1e-9).sum()) for k in ['VAMP_BMA','overconfident','VAMP_R']}
check('E01.5B','E01_5B/trial_results.csv',f'{len(p)} paired cases, harmful (excess >1e-9): {rates}',len(p)==8100 and rates=={'VAMP_BMA':2152,'overconfident':3459,'VAMP_R':0})
d=c('E02_3C/trial_results.csv');p=d.pivot(index=['regime','budget','replication'],columns='policy',values='loss_per_step');diff=(p.Independent_G-p.VAMP_EG).groupby(level=[0,1]).mean().rename('Gain').reset_index()
ci=c('E02_3C/paired_bootstrap.csv');ci=ci[ci.baseline=='Independent_G'][['regime','budget','ci_lower','ci_upper']].rename(columns={'ci_lower':'CI lower','ci_upper':'CI upper'})
tab(3,diff.merge(ci).rename(columns={'regime':'Regime','budget':'Budget'}),['Regime','Budget'],'mean recomputed; interval endpoints matched to archive (not bootstrapped again)')
check('E02.3C','E02_3C/trial_results.csv','4000 unique records, decomposition and 500 matched conditions',unique(d,['regime','replication','budget','policy'],4000) and np.allclose(d.total_loss,d.stale_loss+d.verification_cost+d.repair_cost) and len(p)==500)
d=c('E02_2B/trial_results.csv');g=d.groupby(['budget','regime','method']).brier.mean()
a=[g.loc[4,r,m] for r in ['correlated','stationary'] for m in ['VAMP_AD','independent']]
check('E02.2B','E02_2B/trial_results.csv',f'B4 AD/independent, correlated and stationary: {a}',np.allclose(a,[.047190,.076768,.034808,.034559],atol=.0000005,rtol=0) and unique(d,['budget','regime','replication','method'],9600))
d=c('E02_3A/trial_results.csv');p=d.pivot(index=['regime','budget','replication'],columns='policy',values='loss_per_step');gain=(p.independent_VOI-p.VAMP_D_greedy).groupby(level=[0,1]).mean()
check('E02.3A','E02_3A/trial_results.csv',str(gain.to_dict()),unique(d,['regime','budget','replication','policy'],2400) and all(gain.loc[r,b]>0 for r in ['correlated_low','correlated_high'] for b in [1,2]) and all(gain.loc[r,2]<0 for r in ['abrupt','stationary_high']))
d=c('E03_5/trial_results.csv');g=d.groupby(['policy','budget']).loss.mean().unstack().reset_index();g.columns=['Policy','Budget 1','Budget 2'];tab(4,g,'Policy')
check('E03.5','E03_5/trial_results.csv','7200 unique replay outcomes; matched design',unique(d,['repository','replication','budget','policy'],7200))
# Executable benchmark, using archived results not re-executing code.
d=rows('E04_3R/runs.jsonl');a=[];ok=True;keys=set()
for r in d:
    key=(r['model'],r['policy'],r['snapshot'],tuple(r['task']));keys.add(key)
    counts=Counter(x['status'] for x in r['results'].values())
    loss=10*counts['FAIL']+3*counts['ABSTAIN']+len(r['checks'])+sum(x=='A' for x in r['choices'].values())
    ok &= (set(r['results'])==set(r['task']) and loss==r['loss'] and all(counts[k]==v for k,v in r['counts'].items()) and len({x['probe_id'] for x in r['checks']})==len(r['checks']))
    a.append(dict(policy=r['policy'],snapshot=r['snapshot'],**{k:counts[k] for k in ['PASS','FAIL','ABSTAIN']},checks=len(r['checks']),loss=loss))
g=pd.DataFrame(a);tab(5,g[g.snapshot=='new'].drop(columns='snapshot').groupby('policy').sum().reset_index(),'policy')
check('E04.3R','E04_3R/runs.jsonl',f'{len(keys)} unique calls; {sum(len(r["task"]) for r in d)} task choices; recorded loss decomposition',ok and len(d)==len(keys)==320 and g[['PASS','FAIL','ABSTAIN']].sum().sum()==640)
b=j('E05_1B/benchmark.json');p=j('E05_1B/raw.json');lookup={(group,x['id'],x['option']):x['status'] for group,L in p.items() for x in L}
check('E05.1B','E05_1B/benchmark.json + raw.json','21 accepted, 10 invalidated, 11 retained, 7 commits, 4 packages', len(b)==21 and sum(x['label']=='INVALIDATED' for x in b)==10 and len({x['commit']['commit'] for x in b if x['commit']})==7 and len({x['package'] for x in b})==4 and all(lookup[x['package']+'_old',x['id'],'H']=='PASS' and lookup[x['package']+'_new',x['id'],'A']=='PASS' and (lookup[x['package']+'_new',x['id'],'H']=='FAIL')==(x['label']=='INVALIDATED') for x in b))
d=rows('E05_1C/runs.jsonl');a=[];keys=set();ok=True;disagreement=0
for r in d:
    model,package,budget,policy=r['key'];keys.add(tuple(r['key']))
    counts=Counter(r['results'].values()); loss=10*counts['FAIL']+3*counts['ABSTAIN']+sum(x=='A' for x in r['choices'].values())+len(r['checks'])
    ok &= loss==r['loss'] and len(set(r['checks']))==len(r['checks']) and len(r['checks'])<=(len(r['results']) if policy=='AlwaysVerify' else budget)
    for k,v in r['results'].items():
        opt=r['choices'][k]; expected='ABSTAIN' if opt=='ABSTAIN' else lookup[package+'_new',k,opt]
        if v!=expected:disagreement+=1;mismatches.append(dict(experiment='E05.1C',key=str(r['key']),task=k,observed=v,expected=expected))
    a.append(dict(policy=policy,**{k:counts[k] for k in ['PASS','FAIL','ABSTAIN']},checks=len(r['checks']),loss=loss))
g=pd.DataFrame(a);tab(6,g.groupby('policy').sum().reset_index(),'policy')
check('E05.1C','E05_1C/runs.jsonl',f'{len(keys)} unique calls; {g[["PASS","FAIL","ABSTAIN"]].sum().sum()} decisions; cost and budget; cached/new execution disagreement={disagreement}',ok and len(d)==len(keys)==96 and g[['PASS','FAIL','ABSTAIN']].sum().sum()==504 and disagreement==0)
# Cross-domain: independent scoring from frozen case truth.
p=j('E05_2/protocol.json');cases={x['id']:x for x in p['cases']};d=rows('E05_2/runs.jsonl'); a=[];ok=True;keys=set()
for r in d:
    case=cases[r['case']]; keys.add((r['model'],r['case'],r['policy']))
    items={x['id']:x for x in case['items']}; parsed=r['llm']['parsed'] or {}; ct=Counter();stale=0
    for x in r['results']:
        t=items[x['id']];choice=dict(zip(['1','2','3'],t['options'])).get(parsed.get(x['id']),'ABSTAIN') if r['llm']['status']=='PASS' else 'ABSTAIN'
        status='ABSTAIN' if choice=='ABSTAIN' else 'PASS' if choice==t['current'] else 'FAIL'
        old=choice==t['old']!=t['current'];ct[status]+=1;stale+=old;ok &= (choice,status,old)==(x['choice'],x['status'],x['stale'])
    loss=len(r['checks'])+10*ct['FAIL']+3*ct['ABSTAIN']
    ok &= loss==r['loss'] and len(r['results'])==4 and len(set(r['checks']))==len(r['checks'])==(4 if r['policy']=='AlwaysVerify' else 0 if r['policy'] in ['NoMemory','Reuse'] else 2)
    ok &= set(r['checks'])==set(r['observations']) and all(r['observations'][k]==int(items[k]['old']!=items[k]['current']) for k in r['checks'])
    a.append(dict(policy=r['policy'],**{k:ct[k] for k in ['PASS','FAIL','ABSTAIN']},stale=stale,checks=len(r['checks']),loss=loss))
g=pd.DataFrame(a);tab(7,g.groupby('policy').sum().reset_index(),'policy')
check('E05.2','E05_2/protocol.json + runs.jsonl','504 calls, 2016 decisions; independently decoded predictions and scored against frozen truth; budget and observation audit',ok and len(keys)==len(d)==504 and len(cases)==36 and g[['PASS','FAIL','ABSTAIN']].sum().sum()==2016)
# Persistent trajectories: replay *logged* check evidence and logged answers against frozen states; no policy invocation.
p=j('E05_3/protocol.json');d=rows('E05_3/runs.jsonl');a=[];ok=True;keys=set();conflict=Counter()
for r in d:
    model,rep,policy=r['model'],r['rep'],r['policy'];keys.add((model,rep,policy))
    initial,steps=p['scenarios'][rep]; mem=list(initial); rem=p['B']; ct=Counter();stale=checks=loss=contam=0; supersession=[]
    ok &= len(r['steps'])==p['T']
    for t,(s,truth) in enumerate(zip(r['steps'],steps)):
        old=mem[:]; current=truth['state']; tg=truth['targets'];w=dict(zip(tg,truth['weights']));ids=s['checks'];e={int(k):v for k,v in s['evidence'].items()}
        ok &= (s['t']==t and len(ids)==len(set(ids))<=2 and set(ids)<=set(tg) and set(ids)==set(e) and all(e[k]==current[k] for k in ids))
        if policy!='AlwaysVerify':rem-=len(ids)
        ok &= rem==s['remaining'] and rem>=0
        for k in ids:
            if policy!='NoUpdate':
                if mem[k]!=current[k]:supersession.append(dict(key=k,old=mem[k],new=current[k],step=t))
                mem[k]=current[k]
            if policy in ['Independent','Dependent'] and old[k]!=current[k] and s['beliefs'][str(k)]==0:
                line=next(x for x in s['prompt'].splitlines() if x.startswith(f'K{k}:'))
                ok &= f'Historical value: {old[k]}.' in line and f'Authoritative current value: {current[k]}.' in line and 'Estimated historical invalidity: 0.000.' in line
                conflict[policy]+=1
        step_contam=sum(x!=y for x,y in zip(mem,current));contam+=step_contam;ok &= step_contam==s['contamination']
        step_loss=len(ids);checks+=len(ids); parsed=s['llm']['parsed'] or {}
        ok &= [x['key'] for x in s['results']]==tg
        for x in s['results']:
            k=x['key'];choice=str(parsed.get(f'K{k}','ABSTAIN')) if s['llm']['status']=='PASS' else 'ABSTAIN'
            status='ABSTAIN' if choice=='ABSTAIN' else 'PASS' if choice==str(current[k]) else 'FAIL'
            old_stale=choice==str(old[k]) and old[k]!=current[k]; l=w[k] if status=='FAIL' else 3 if status=='ABSTAIN' else 0
            ok &= (choice,status,old_stale,l)==(x['choice'],x['status'],x['stale'],x['loss']);ct[status]+=1;stale+=old_stale;step_loss+=l
        ok &= step_loss==s['loss'];loss+=step_loss
    ok &= supersession==r['supersession'] and checks==(48 if policy=='AlwaysVerify' else 0 if policy=='Reuse' else 12)
    a.append(dict(model=model,rep=rep,policy=policy,**{k:ct[k] for k in ['PASS','FAIL','ABSTAIN']},stale=stale,checks=checks,loss=loss,contamination=contam))
g=pd.DataFrame(a);g.to_csv(O/'recomputed_trajectory_metrics.csv',index=False)
tab(8,g.drop(columns=['model','rep']).groupby('policy').sum().reset_index(),'policy')
check('E05.3','E05_3/protocol.json + runs.jsonl',f'{len(keys)} trajectories; 2592 calls, 5184 decisions; truth, stored state, evidence, supersession, budget, loss, contamination; contradictory cue instances {dict(conflict)}',ok and len(keys)==len(d)==108 and g[['PASS','FAIL','ABSTAIN']].sum().sum()==5184)
piv=g.pivot(index=['rep','model'],columns='policy',values='loss');t=[]; delta={}
for name in sorted(set(g.policy)-{'VAMP'}):
    dd=(piv[name]-piv.VAMP).groupby(level='rep').mean().to_numpy(); delta[name]=dd.tolist(); observed=abs(sum(dd))
    pval=sum(abs(np.dot(dd,s))>=observed-1e-9 for s in itertools.product([-1,1],repeat=len(dd)))/(2**len(dd))
    t.append({'Comparator':name,'Mean gain':dd.mean(),'Exact p':pval})
q=pd.DataFrame(t);q=q.sort_values('Exact p');q['Holm p']=np.minimum(1,np.maximum.accumulate(q['Exact p'].to_numpy()*np.arange(len(q),0,-1)));tab(9,q,'Comparator')
pd.DataFrame(delta).to_csv(O/'paired_seed_differences.csv',index_label='environmental_seed')
check('STAT','E05.3 paired environmental seed differences','8 contrasts, 64 sign configurations each, min raw p=.03125 and min Holm p=.25; no multiplicity-adjusted significance',len(q)==8 and q['Holm p'].min()==.25)
# Integrity and closed-form case; avoid importing experiment modules.
for exp,fn,field in [('E04_3R','E04_3R_downstream(1).py','sha256'),('E05_1C','E05_1C_evaluate.py','source'),('E05_2','E05_2_cross_domain.py','source'),('E05_3','E05_3_long_horizon.py','source')]:
    check('HASH-'+exp,fn,'source SHA256 equals frozen protocol',sha(S/fn)==j(exp+'/protocol.json')[field])
check('HASH-BENCHMARK','E05_1B/benchmark.json','exact bytes match E05.1C protocol',hashlib.sha256(z.read(path('E05_1B/benchmark.json'))).hexdigest()==j('E05_1C/protocol.json')['benchmark'])
def risk(k):
    return sum(min(F(100)*F(1,10)*F(4,5)**sum(y)*F(1,5)**(k-sum(y)),F(30)*(F(1,10)*F(4,5)**sum(y)*F(1,5)**(k-sum(y))+F(9,10)*F(1,5)**sum(y)*F(4,5)**(k-sum(y)))) for y in itertools.product([0,1],repeat=k))
rr=[risk(k) for k in range(3)]
check('MATH','E01.4A exact rational arithmetic','risk 0/1/2 checks = '+str([float(v) for v in rr]),rr==[F(10),F(49,5),F(33,5)])
for im in sorted((M/'figures').glob('Figure_*.png')):
    with Image.open(im) as x:
        dpi=x.info.get('dpi',(0,0)); x.verify();check('PNG-'+im.stem,im.name,f'{x.size} px; {dpi} dpi',all(abs(v-600)<.1 for v in dpi),'metadata and decode, not pixel-level data provenance')
# Check the actual LaTeX table bodies against CSV rows (printed rounding allowed).
for n in range(1,10):
    a=pd.read_csv(M/'tables'/f'Table_{n:02d}.csv')
    lines=(M/'tables'/f'Table_{n:02d}.tex').read_text().split('\\midrule',1)[1].split('\\bottomrule',1)[0].strip().splitlines()
    ok=len(lines)==len(a)
    for line,row in zip(lines,a.itertuples(index=False,name=None)):
        cols=[x.strip().replace('\\_','_') for x in line.rstrip(' \\').split('&')]
        ok &= len(cols)==len(row)
        for actual,expected in zip(cols,row):
            if isinstance(expected,str):ok &= actual==expected
            else:ok &= abs(float(actual)-float(expected))<=0.0005000001
    check('TEX-%02d'%n,f'Table_{n:02d}.tex',f'{len(a)} printed rows match archived CSV to displayed precision',ok)
pd.DataFrame(ledger).to_csv(O/'claim_audit.csv',index=False)
(O/'audit_summary.json').write_text(json.dumps(dict(passed=sum(x['status']=='PASS' for x in ledger),failed=sum(x['status']=='FAIL' for x in ledger),checks=len(ledger),data_sha256=sha(Z),cue_conflicts=dict(conflict),comparison_mismatches=mismatches,scope='archived evidence only; no new experiments'),indent=2))
print(pd.DataFrame(ledger)[['id','status','detail']].to_string(index=False))

if any(x['status']!='PASS' for x in ledger):sys.exit(1)
