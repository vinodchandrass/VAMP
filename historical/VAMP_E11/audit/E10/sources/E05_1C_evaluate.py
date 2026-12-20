"""Matched options, retrospective held-out evaluation; run from D:/VAMP."""
import json,csv,sys,os,subprocess,random,math,hashlib
from pathlib import Path
from collections import defaultdict

def posterior(ids,obs,alpha,p=.25):
 # mixture of independent Bernoulli and common Bernoulli shock
 n=len(obs); a=(1-alpha)*math.prod(p if y else 1-p for y in obs.values()); b=alpha*(1 if not n else p if all(obs.values()) else 1-p if not any(obs.values()) else 0)
 return {k:obs[k] if k in obs else (a*p+b*(next(iter(obs.values())) if n else p))/(a+b) for k in ids}

def main():
 root=Path.cwd();sys.path.insert(0,str(root/'V5/src'));from llm_backend import LocalLLM,SUPPORTED_MODELS
 base=root/'V5/results/E05/E05_1B'; tasks=json.loads((base/'benchmark.json').read_text());raw=json.loads((base/'raw.json').read_text());assert len(tasks)==21
 out=root/'V5/results/E05/E05_1C';out.mkdir(parents=True,exist_ok=True); path=out/'runs.jsonl'
 groups=defaultdict(list)
 for t in tasks:groups[t['package']].append(t)
 policies=['NoMemory','Reuse','AlwaysVerify','Random','Independent','Dependent']; versions=json.loads((base/'protocol.json').read_text())['versions']; worker=root/'V5/scripts/E05_1B_build.py'
 protocol=dict(policies=policies,budgets=[1,2],prior=.25,alpha=.5,loss={'FAIL':10,'ABSTAIN':3,'check':1,'alternative':1},scope='Fixed test outcomes from E05.1B serve as deterministic verification oracle; chosen implementations executed in actual environments. Package grouping only; no future labels in prompts or allocation.',source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),benchmark=hashlib.sha256((base/'benchmark.json').read_bytes()).hexdigest())
 pp=out/'protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol,'Protocol mismatch'
 else:pp.write_text(json.dumps(protocol,indent=2))
 rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={tuple(r['key']) for r in rows}
 for model in SUPPORTED_MODELS:
  for pkg,ts in groups.items():
   ids=[t['id'] for t in ts]; by={t['id']:t for t in ts}; gold={r['id']:int(r['status']!='PASS') for r in raw[pkg+'_new'] if r['option']=='H'}
   for budget in (1,2):
    for policy in policies:
     key=[model,pkg,budget,policy]
     if tuple(key) in done:continue
     obs={};alpha=.5 if policy=='Dependent' else 0; checks=[]
     def risk(o):return sum(min(10*x,1) for x in posterior(ids,o,alpha).values())
     for j in range(len(ids) if policy=='AlwaysVerify' else budget):
      cand=[k for k in ids if k not in obs]
      if not cand or policy in ('NoMemory','Reuse'):break
      p=posterior(ids,obs,alpha)
      if policy=='Random':k=random.Random(f'{pkg}:{budget}:{j}').choice(cand)
      elif policy=='AlwaysVerify':k=cand[0]
      else:
       def value(k):return risk(obs)-(1-p[k])*risk(dict(obs,**{k:0}))-p[k]*risk(dict(obs,**{k:1}))
       k=max(cand,key=value)
       # Fixed budget comparison: allocate even if proxy net VOI is nonpositive.
      obs[k]=gold[k];checks.append(k)
     p=posterior(ids,obs,alpha);mapping={};lines=[]
     for k in ids:
      t=by[k];order=['H','A'];random.Random(k).shuffle(order);mapping[k]=dict(zip(['1','2'],order));expr={'H':t['historical'],'A':t['alternative']};line=k+'\n'+ '\n'.join(a+': '+expr[v] for a,v in mapping[k].items())+'\nABSTAIN: no suitable option. Test objective: '+t['assertion']
      if policy!='NoMemory':line+='\nHistorical option '+next(a for a,v in mapping[k].items() if v=='H')+' passed in previous version.'
      if policy in ('Independent','Dependent'):line+=f' Estimated historical failure probability: {p[k]:.4f}.'
      if k in obs:line+=' Current verification of historical option: '+('FAIL' if obs[k] else 'PASS')
      lines.append(line)
     schema={'type':'object','properties':{k:{'type':'string','enum':['1','2','ABSTAIN']} for k in ids},'required':ids,'additionalProperties':False}
     prompt=f'Choose one implementation per task for {pkg} {versions[pkg][1]}. All options are available. Prefer historical implementation when equally suitable to avoid replacement cost. Failure costs 10, alternative costs 1, abstention costs 3. Return JSON only.\n'+'\n'.join(lines)
     llm=LocalLLM(model).generate(prompt,schema=schema,num_predict=256);parsed=llm.get('parsed') or {};choices={k:mapping[k].get(parsed.get(k),'ABSTAIN') if llm['status']=='PASS' else 'ABSTAIN' for k in ids}
     # Execute selected options only, using the frozen worker's fixed expressions.
     env=('vamp_numpy_' if pkg=='numpy' else 'vamp_api_')+'new'
     cp=subprocess.run([os.environ.get('CONDA_EXE','conda'),'run','-n',env,'python',str(Path(__file__).resolve()),'--worker',pkg,json.dumps(choices),str(worker)],capture_output=True,text=True,timeout=300,check=True)
     result=json.loads(cp.stdout.strip().splitlines()[-1]);assert set(result)==set(ids);assert all(v in ('PASS','FAIL','ABSTAIN') for v in result.values())
     row=dict(key=key,checks=checks,observations=obs,beliefs=p,choices=choices,results=result,llm=llm,prompt=prompt,loss=sum(10*(v=='FAIL')+3*(v=='ABSTAIN')+(choices[k]=='A') for k,v in result.items())+len(checks));rows.append(row)
     with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
     print(len(rows),key,'PASS',sum(v=='PASS' for v in result.values()),'checks',len(checks),'loss',row['loss'],flush=True)
 summary=[]
 for model in SUPPORTED_MODELS:
  for b in (1,2):
   for policy in policies:
    rr=[r for r in rows if r['key'][0]==model and r['key'][2:]==[b,policy]];summary.append(dict(model=model,budget=b,policy=policy,**{v:sum(list(r['results'].values()).count(v) for r in rr) for v in ('PASS','FAIL','ABSTAIN')},checks=sum(len(r['checks']) for r in rr),loss=sum(r['loss'] for r in rr),llm_failures=sum(r['llm']['status']!='PASS' for r in rr)))
 with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 for r in summary:print(r)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':
  import importlib.util
  spec=importlib.util.spec_from_file_location('build',sys.argv[4]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);choices=json.loads(sys.argv[3]);original=m.TASKS;m.TASKS=[t for t in original if choices.get(t[0]) in ('H','A')];r=m.worker(sys.argv[2]);print(json.dumps({k:'ABSTAIN' if a=='ABSTAIN' else next(x['status'] for x in r['rows'] if x['id']==k and x['option']==a) for k,a in choices.items()}))
 else:main()
