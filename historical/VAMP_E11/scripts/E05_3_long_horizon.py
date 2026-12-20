"""Controlled persistent-memory trajectories with real local LLM decisions."""
import csv,json,random,sys,hashlib,math
from pathlib import Path
from collections import Counter
MODELS=('llama3.2:3b','qwen3:4b')
POLICIES=('Reuse','Random','TTL','Independent','Dependent','VAMP','NoUpdate','NoReserve','AlwaysVerify')
T=24; N=6; B=12; REPS=6

def scenario(rep):
 r=random.Random(20261219+rep); state=[r.randrange(100,999) for _ in range(N)]; initial=state[:]; steps=[]
 for t in range(T):
  if t in (5,13,19):
   for i in (range(3) if (t+rep)%2 else range(3,6)):state[i]+=1000
  for i in range(N):
   if r.random()<.035:state[i]+=1000
  targets=r.sample(range(N),2); weights=[r.choice([5,10,20]) for _ in targets]
  steps.append(dict(state=state[:],targets=targets,weights=weights))
 return initial,steps

def posterior(p,obs,alpha=.5):
 # Common-shock mixture with identical marginal hazard within each group.
 a=1-alpha;b=alpha
 for y in obs:a*=p if y else 1-p
 if obs:b*=p if all(obs) else 1-p if not any(obs) else 0
 return (a*p+b*(obs[0] if obs else p))/(a+b) if a+b else p

def trajectory(rep,policy,llm):
 initial,steps=scenario(rep); mem=initial[:]; confirmed=[0]*N; remaining=B; history=[]; records=[]
 for t,s in enumerate(steps):
  targets=s['targets']; weights=dict(zip(targets,s['weights'])); checks=[]; evidence={}; old=mem[:]; obs={0:[],1:[]}
  def probs():
   return {i: (0.0 if i in evidence else posterior(1-math.exp(-.06*(t+1-confirmed[i])),obs[i//3],.5) if policy in ('Dependent','VAMP','NoUpdate','NoReserve') else 1-math.exp(-.06*(t+1-confirmed[i]))) for i in targets}
  cap=2 if policy=='AlwaysVerify' else min(2,remaining)
  if policy=='Reuse':cap=0
  for _ in range(cap):
   cand=[i for i in targets if i not in evidence]; p=probs()
   if not cand:break
   if policy=='Random':i=random.Random(f'{rep}:{t}:{len(checks)}').choice(cand)
   elif policy=='TTL':
    i=max(cand,key=lambda j:t+1-confirmed[j])
    if t+1-confirmed[i]<5:break
   elif policy=='AlwaysVerify':i=cand[0]
   else:
    # Perfect lookup yields zero local decision risk; abstention costs 3.
    i=max(cand,key=lambda j:min(weights[j]*p[j],3))
    threshold=1.0
    if policy in ('VAMP','NoUpdate'):threshold+=max(0,(T-t)*.5/max(remaining,1)-1)
    if min(weights[i]*p[i],3)<=threshold:break
   value=s['state'][i]; obs[i//3].append(int(value!=mem[i]));evidence[i]=value;checks.append(i)
   if policy!='AlwaysVerify':remaining-=1
   if policy!='NoUpdate':
    if mem[i]!=value:history.append(dict(key=i,old=mem[i],new=value,step=t))
    mem[i]=value;confirmed[i]=t+1
  p=probs(); lines=[]
  for i in targets:
   line=f'K{i}: wrong answer costs {weights[i]}, abstention costs 3.'
   if not (policy in ('VAMP','NoUpdate','NoReserve') and i in evidence):line+=f' Historical value: {old[i]}.'
   if i in evidence:line+=f' Authoritative current value: {evidence[i]}.'
   if policy in ('Independent','Dependent','VAMP','NoUpdate','NoReserve'):line+=f' Estimated historical invalidity: {p[i]:.3f}.'
   lines.append(line)
  keys=[f'K{i}' for i in targets]; schema={'type':'object','properties':{k:{'type':'string'} for k in keys},'required':keys,'additionalProperties':False}
  prompt='Fictional registry. Return the current integer value as a string for each key, or ABSTAIN. Do not invent values. JSON only.\n'+'\n'.join(lines)
  r=llm.generate(prompt,schema=schema,num_predict=128); parsed=r.get('parsed') or {}; results=[]
  for i in targets:
   choice=str(parsed.get(f'K{i}','ABSTAIN')) if r.get('status')=='PASS' else 'ABSTAIN'; status='ABSTAIN' if choice=='ABSTAIN' else 'PASS' if choice==str(s['state'][i]) else 'FAIL'
   results.append(dict(key=i,choice=choice,status=status,stale=choice==str(old[i]) and old[i]!=s['state'][i],loss=weights[i] if status=='FAIL' else 3 if status=='ABSTAIN' else 0))
  records.append(dict(t=t,checks=checks,remaining=remaining,beliefs=p,evidence=evidence,results=results,prompt=prompt,llm=r,loss=len(checks)+sum(x['loss'] for x in results),contamination=sum(a!=b for a,b in zip(mem,s['state']))))
  assert remaining>=0
 return dict(rep=rep,policy=policy,steps=records,supersession=history)

def main():
 if '--self-test' in sys.argv:
  class Mock:
   def generate(self,prompt,schema,num_predict):return dict(status='PASS',parsed={k:'ABSTAIN' for k in schema['required']})
  for rep in range(REPS):
   for policy in POLICIES:
    r=trajectory(rep,policy,Mock());assert len(r['steps'])==T;assert sum(len(s['checks']) for s in r['steps'])<= (2*T if policy=='AlwaysVerify' else B)
  print('PASS: 54 mock trajectories, 1296 steps');return
 root=Path.cwd();sys.path.insert(0,str(root/'V5/src'));from llm_backend import LocalLLM
 out=root/'V5/results/E05/E05_3';out.mkdir(parents=True,exist_ok=True);path=out/'runs.jsonl';pp=out/'protocol.json';protocol=json.dumps(dict(models=MODELS,policies=POLICIES,T=T,N=N,B=B,reps=REPS,scenarios=[scenario(i) for i in range(REPS)],source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)
 if pp.exists():assert pp.read_text()==protocol,'Protocol mismatch'
 else:pp.write_text(protocol)
 rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={(r['model'],r['rep'],r['policy']) for r in rows}
 for model in MODELS:
  llm=LocalLLM(model)
  for rep in range(REPS):
   for policy in POLICIES:
    if (model,rep,policy) in done:continue
    r=trajectory(rep,policy,llm);r['model']=model;rows.append(r)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
    print(len(rows),'/',len(MODELS)*REPS*len(POLICIES),model,rep,policy,sum(s['loss'] for s in r['steps']),flush=True)
 summary=[];paired=[]
 for r in rows:
  ss=r['steps'];rr=[x for s in ss for x in s['results']];c=Counter(x['status'] for x in rr);paired.append(dict(model=r['model'],rep=r['rep'],policy=r['policy'],PASS=c['PASS'],FAIL=c['FAIL'],ABSTAIN=c['ABSTAIN'],stale=sum(x['stale'] for x in rr),checks=sum(len(s['checks']) for s in ss),loss=sum(s['loss'] for s in ss),contamination=sum(s['contamination'] for s in ss),llm_failures=sum(s['llm'].get('status')!='PASS' for s in ss)))
 for model in MODELS:
  for policy in POLICIES:
   rs=[r for r in paired if r['model']==model and r['policy']==policy];summary.append(dict(model=model,policy=policy,**{k:sum(r[k] for r in rs) for k in ('PASS','FAIL','ABSTAIN','stale','checks','loss','contamination','llm_failures')}))
 for name,data in [('summary',summary),('trajectory_metrics',paired)]:
  with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 for r in summary:print(r)
if __name__=='__main__':main()
