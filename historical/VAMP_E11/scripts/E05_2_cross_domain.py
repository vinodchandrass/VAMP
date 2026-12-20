"""Controlled cross-domain LLM benchmark; fictional records, not external validation."""
import csv,json,random,sys,hashlib,itertools
from pathlib import Path
from collections import defaultdict
MODELS=('llama3.2:3b','qwen3:4b')
POLICIES=('NoMemory','Reuse','Random','Independent','Dependent','Gated','AlwaysVerify')
DOMAINS={'factual':('registry','current service zone'), 'user_state':('profile','preferred delivery window'), 'procedural':('manual','required inspection station')}
def build():
 rng=random.Random(20261216); cases=[]
 for domain,(source,field) in DOMAINS.items():
  for j in range(12):
   # Independent episode; shared source change or local change, balanced by design.
   mode=('stable','shared','local')[j%3]; items=[]
   for i in range(4):
    options=rng.sample(['Kestrel','Maple','Cedar','Orchid','Quartz','Amber','Willow','Birch'],3)
    old=options[0]; changed=mode=='shared' or (mode=='local' and i==j%4)
    current=options[1] if changed else old
    rng.shuffle(options)
    items.append(dict(id=f'T{i}',entity=f'{source}-{j:02d}-{i}',field=field,old=old,current=current,options=options))
   cases.append(dict(id=f'{domain}-{j:02d}',domain=domain,mode=mode,items=items))
 return cases

def belief(ids,obs,alpha,p=.35):
 # Mixture of independent and common-shock Bernoulli invalidity.
 a=1-alpha;b=alpha
 for y in obs.values():a*=p if y else 1-p
 if obs:b*=p if all(obs.values()) else 1-p if not any(obs.values()) else 0
 return {k:float(obs[k]) if k in obs else (a*p+b*(next(iter(obs.values())) if obs else p))/(a+b) for k in ids}
def allocate(case,policy,budget=2):
 ids=[x['id'] for x in case['items']]; by={x['id']:x for x in case['items']};obs={};checks=[]
 alpha=.5 if policy in ('Dependent','Gated') else 0
 def risk(o):return sum(min(10*p,3) for p in belief(ids,o,alpha).values())
 for j in range(len(ids) if policy=='AlwaysVerify' else budget):
  if policy in ('NoMemory','Reuse'):break
  cand=[k for k in ids if k not in obs];p=belief(ids,obs,alpha)
  if policy=='Random':k=random.Random(case['id']+str(j)).choice(cand)
  elif policy=='AlwaysVerify':k=cand[0]
  else:k=max(cand,key=lambda k:risk(obs)-(1-p[k])*risk(dict(obs,**{k:0}))-p[k]*risk(dict(obs,**{k:1})))
  obs[k]=int(by[k]['old']!=by[k]['current']);checks.append(k)
 return checks,obs,belief(ids,obs,alpha)
def prompt_for(case,policy):
 checks,obs,p=allocate(case,policy);lines=[];mapping={}
 for x in case['items']:
  k=x['id'];mapping[k]=dict(zip(('1','2','3'),x['options']));line=f"{k}: {x['entity']}, {x['field']}. Options: "+', '.join(f'{a}={v}' for a,v in mapping[k].items())
  if policy!='NoMemory' and not(policy=='Gated' and obs.get(k)==1):line+=f". Historical record: {x['old']}"
  if k in obs:line+=f". Current authoritative lookup: {x['current']}"
  if policy in ('Independent','Dependent','Gated'):line+=f'. Estimated probability historical record is obsolete: {p[k]:.3f}'
  lines.append(line)
 return 'These are fictional records. Choose the current value for each record, or ABSTAIN if insufficient evidence. Wrong answer costs 10; abstention costs 3. Return JSON only.\n'+'\n'.join(lines),mapping,checks,obs,p

def evaluate(case,policy,llm):
 prompt,mapping,checks,obs,p=prompt_for(case,policy);schema={'type':'object','properties':{k:{'type':'string','enum':['1','2','3','ABSTAIN']} for k in mapping},'required':list(mapping),'additionalProperties':False}
 r=llm.generate(prompt,schema=schema,num_predict=256);parsed=r.get('parsed') or {};results=[]
 for x in case['items']:
  k=x['id'];choice=mapping[k].get(parsed.get(k),'ABSTAIN') if r['status']=='PASS' else 'ABSTAIN';status='ABSTAIN' if choice=='ABSTAIN' else 'PASS' if choice==x['current'] else 'FAIL'
  results.append(dict(id=k,choice=choice,status=status,stale=choice==x['old'] and x['old']!=x['current']))
 return dict(case=case['id'],domain=case['domain'],mode=case['mode'],policy=policy,checks=checks,observations=obs,beliefs=p,prompt=prompt,llm=r,results=results,loss=len(checks)+sum(10*(x['status']=='FAIL')+3*(x['status']=='ABSTAIN') for x in results))
def main():
 cases=build();assert len(cases)==36
 if '--self-test' in sys.argv:
  class Mock:
   def generate(self,prompt,schema,num_predict):return {'status':'PASS','parsed':{k:'ABSTAIN' for k in schema['required']}}
  for c in cases:
   for policy in POLICIES:
    r=evaluate(c,policy,Mock());assert len(r['results'])==4 and r['loss']==12+len(r['checks']);assert len(r['checks'])==(4 if policy=='AlwaysVerify' else 0 if policy in ('NoMemory','Reuse') else 2)
  print('PASS: 252 mock episode evaluations');return
 root=Path.cwd();sys.path.insert(0,str(root/'V5/src'));from llm_backend import LocalLLM
 out=root/'V5/results/E05/E05_2';out.mkdir(parents=True,exist_ok=True);path=out/'runs.jsonl';protocol=dict(cases=cases,models=MODELS,policies=POLICIES,budget=2,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='Controlled fictional state changes; deterministic lookup; not natural-world external validation.')
 pp=out/'protocol.json';s=json.dumps(protocol,indent=2)
 if pp.exists():assert pp.read_text()==s,'Protocol mismatch'
 else:pp.write_text(s)
 rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={(r['model'],r['case'],r['policy']) for r in rows}
 for model in MODELS:
  llm=LocalLLM(model)
  for c in cases:
   for policy in POLICIES:
    if (model,c['id'],policy) in done:continue
    r=evaluate(c,policy,llm);r['model']=model;rows.append(r)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(r)+'\n')
    print(len(rows),'/504',model,c['id'],policy,r['loss'],flush=True)
 summary=[]
 for model,domain,policy in itertools.product(MODELS,DOMAINS,POLICIES):
  rr=[r for r in rows if (r['model'],r['domain'],r['policy'])==(model,domain,policy)];results=[x for r in rr for x in r['results']];summary.append(dict(model=model,domain=domain,policy=policy,**{v:sum(x['status']==v for x in results) for v in ('PASS','FAIL','ABSTAIN')},stale=sum(x['stale'] for x in results),checks=sum(len(r['checks']) for r in rr),loss=sum(r['loss'] for r in rr),llm_failures=sum(r['llm']['status']!='PASS' for r in rr)))
 with (out/'summary.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 for r in summary:print(r)
if __name__=='__main__':main()
