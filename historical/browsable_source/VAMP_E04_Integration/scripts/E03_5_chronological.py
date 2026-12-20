"""Historical-label replay pilot; no LLM calls. Python standard library only."""
import csv,json,random,math,statistics,hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'results/E03'; OUT=DATA/'E03_5'; OUT.mkdir(parents=True,exist_ok=True)
POLICIES=['Always_Reuse','Always_Verify','TTL','Expected_Loss','Independent_G','VAMP_D','VAMP_AD','VAMP_EG','Informed_reference']
ALPHAS=[0,.25,.5,.75,1]; P=.25; REPS=100; T=30; SEED=20261222

def load():
    d=defaultdict(dict)
    for stage in ['old','mid','new']:
        for family in ['numpy','api']:
            obj=json.loads((DATA/f'{family}_{stage}.json').read_text(encoding='utf-8-sig'))
            for r in obj['results']:
                repo=r.get('repository','numpy'); name=r['claim']; status=r['status']
                assert status in ['VALID','INVALID','EXCEPTION']
                d[repo].setdefault(name,{})[stage]=int(status!='VALID')
    assert sum(map(len,d.values()))==32
    assert all(x['old']==0 and x['mid']<=x['new'] for v in d.values() for x in v.values())
    assert sum(x['mid'] for v in d.values() for x in v.values())==12
    assert sum(x['new'] for v in d.values() for x in v.values())==17
    return d

def posterior(n,known,alpha):
    # Mixture of independent Bernoulli and a shared Bernoulli release shock.
    # Exact noiseless evidence, including known valid/invalid items.
    k=sum(known.values()); m=len(known)
    li=P**k*(1-P)**(m-k)
    ls=1 if m==0 else P if k==m else 1-P if k==0 else 0
    z=(1-alpha)*li+alpha*ls
    q=((1-alpha)*li*P+alpha*ls*(P if m==0 else k/m))/z if z else P
    return z,[known.get(i,q) for i in range(n)]

def run(truth,tasks,losses,costs,budget,policy):
    n=len(truth[0]); weights=[.2]*5; score=0.; checks=failures=repairs=0; total=0.; age=[0]*n
    for stage in range(2):
        known={}; prior=weights[:]; gate=score>2 and sum(a*w for a,w in zip(ALPHAS,prior))>.25
        def probs(k):
            if policy=='Informed_reference': return truth[stage][:]
            if policy in ['VAMP_AD','VAMP_EG'] and (policy=='VAMP_AD' or gate):
                vals=[posterior(n,k,a) for a in ALPHAS]; w=[v[0]*p for v,p in zip(vals,prior)]; z=sum(w)
                return [sum(wj*v[1][i] for wj,v in zip(w,vals))/z for i in range(n)]
            return posterior(n,k,.5 if policy=='VAMP_D' else 0)[1]
        for t,task in enumerate(tasks[stage]):
            age=[a+1 for a in age]; L=losses[stage][t]; R=costs
            def risk(p): return sum(min(p[i]*L[i],R[i]) for i in task)
            for _ in range(budget):
                candidates=[i for i in range(n) if i not in known]
                if not candidates or policy in ['Always_Reuse','Informed_reference']: break
                p=probs(known)
                if policy in ['Always_Verify','TTL','Expected_Loss']:
                    candidates=[i for i in candidates if i in task and (policy!='TTL' or age[i]>=10)]
                    if not candidates: break
                    i=max(candidates,key=lambda i:(p[i]*L[i] if policy=='Expected_Loss' else age[i],-i))
                else:
                    def value(i):
                        return risk(p)-sum(w*risk(probs(dict(known,**{}) | {i:y})) for y,w in [(0,1-p[i]),(1,p[i])] if w>0)-2
                    i=max(candidates,key=value)
                    if value(i)<=1e-10: break
                known[i]=truth[stage][i]; age[i]=0; checks+=1; total+=2
            p=probs(known)
            for i in task:
                repair=(known.get(i)==1) if policy in ['Always_Verify','TTL','Expected_Loss'] else (False if policy=='Always_Reuse' else p[i]*L[i]>R[i])
                if repair: repairs+=1; total+=R[i]
                elif truth[stage][i]: failures+=1; total+=L[i]
        # Update only from selected observations, not hidden labels.
        vals=[posterior(n,known,a)[0] for a in ALPHAS]; z=sum(w*v for w,v in zip(prior,vals)); score=.98*score+math.log(max(z,1e-300)/max(vals[0],1e-300)); weights=[.995*w*v/z+.001 for w,v in zip(prior,vals)]
    return dict(loss=total,checks=checks,stale_reuses=failures,repair_actions=repairs)

def main():
    d=load(); rows=[]
    for ri,(repo,claims) in enumerate(sorted(d.items())):
        names=sorted(claims); n=len(names); truth=[[claims[k][s] for k in names] for s in ['mid','new']]
        for rep in range(REPS):
            rng=random.Random(SEED+10000*ri+rep); tasks=[[rng.sample(range(n),3) for _ in range(T)] for _ in range(2)]; losses=[[[rng.uniform(30,150) for _ in names] for _ in range(T)] for _ in range(2)]; costs=[rng.uniform(5,35) for _ in names]
            for b in [1,2]:
                for pol in POLICIES:
                    rows.append(dict(repository=repo,replication=rep,budget=b,policy=pol,**run(truth,tasks,losses,costs,b,pol)))
    assert len(rows)==4*REPS*2*len(POLICIES)
    def save(name,rs):
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    save('trial_results.csv',rows); groups=defaultdict(list)
    for r in rows: groups[r['repository'],r['budget'],r['policy']].append(r)
    summary=[dict(repository=k[0],budget=k[1],policy=k[2],**{m:statistics.mean(r[m] for r in v) for m in ['loss','checks','stale_reuses','repair_actions']}) for k,v in groups.items()]; save('policy_summary.csv',summary)
    meta=dict(seed=SEED,claims=32,repositories=4,replications=REPS,task_steps_per_release=T,evaluations=len(rows),prior=P,verification_cost=2,limitations='Historical labels; simulated workload and costs; perfect checks; repair action is an assumed successful fallback, not executed here; repository-level shock model; two release transitions; no LLM; no independent-event inference.',inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob('*.json')}); (OUT/'summary.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
    for r in summary:
        if r['budget']==2: print(r)
if __name__=='__main__': main()
