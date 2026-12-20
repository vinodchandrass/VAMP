"""Matched actual LLM API-availability pilot; run from D:\\VAMP."""
import sys,json,time,math,hashlib,ast,inspect,csv,urllib.request
from pathlib import Path
from collections import defaultdict
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/'V5/src'))
from llm_backend import LocalLLM,SUPPORTED_MODELS
from memory_store import MemoryStore
from verification_tools import execute_probe
from verification_worker import PROBES
OUT=ROOT/'V5/results/E04/E04_3_pilot'
OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'runs.jsonl').exists(): raise SystemExit('Existing pilot: archive directory before rerun.')
# Reuse exact historical posterior function, without executing its experiment.
source=ROOT/'V1/scripts/E03_5_chronological.py'
node=next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='posterior')
ns={'P':.25}; exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns); posterior=ns['posterior']
ALPHAS=[0,.25,.5,.75,1]; POLICIES=['No_Memory','Always_Reuse','Always_Verify','TTL','Independent_VOI','VAMP_D','VAMP_AD','VAMP_EG']
# Evaluation labels never passed to policy or model.
goldrows=json.loads((ROOT/'V5/results/E04/E04_2C/verification_results.json').read_text(encoding='utf-8-sig'))
gold={(r['probe_id'],r['snapshot']):r['outcome'] for r in goldrows}
assert len(gold)==40 and all(gold[k,'old']=='VALID' for k in PROBES)
groups=defaultdict(list)
for k in PROBES: groups[k[:2]].append(k)
# Two claims per task; each claim evaluated once per snapshot.
tasks=[(g,ids[i:i+2]) for g,ids in groups.items() for i in range(0,len(ids),2)]
L,R,C=10.,3.,1.; BUDGET=1
inventory=json.load(urllib.request.urlopen('http://localhost:11434/api/tags',timeout=30))
protocol=dict(policies=POLICIES,models=list(SUPPORTED_MODELS),tasks=tasks,snapshots=['old','new'],budget=BUDGET,loss_wrong=L,loss_unknown=R,check_cost=C,prior=.25,gate_threshold=2,ttl_tasks=3,inventory=inventory,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),limitations='API availability QA, not arbitrary code execution or validated repair; fixed costs and prior; small selected benchmark; gate adapted from E03 release model; no generalization inference.')
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]; start=time.perf_counter()
def label(k):
    m,e=PROBES[k]; return f'{m}.{e}' if ':' not in e else f'{m}.{e.split(":")[0]} accepts keyword {e.split(":")[1]}'
for model in SUPPORTED_MODELS:
 for policy in POLICIES:
    store=MemoryStore(OUT/f'{model.replace(":","_")}_{policy}.sqlite')
    for k in PROBES:
        store.create(k,label(k),'SOFTWARE',prior=.75)
        # Historical validity established by earlier executable tests.
        store.record_evidence(k,'VALID','E04.2C historical probe',gold_confirmed=True)
    weights={g:[.2]*5 for g in groups}; scores={g:0. for g in groups}; age={k:0 for k in PROBES}
    for snapshot in ['old','new']:
      known={g:{} for g in groups}; gate={g:scores[g]>2 and sum(a*w for a,w in zip(ALPHAS,weights[g]))>.25 for g in groups}
      for g,task in tasks:
        ids=groups[g]; n=len(ids); idx={k:i for i,k in enumerate(ids)}; obs=known[g]; checked=[]; evidence=[]
        for k in age: age[k]+=1
        def probs(o):
            if snapshot=='old': return [o.get(i,0.) for i in range(n)]
            if policy=='VAMP_AD' or (policy=='VAMP_EG' and gate[g]):
                vals=[posterior(n,o,a) for a in ALPHAS]; w=[v[0]*p for v,p in zip(vals,weights[g])]; z=sum(w)
                return [sum(wj*v[1][i] for wj,v in zip(w,vals))/z for i in range(n)]
            return posterior(n,o,.5 if policy=='VAMP_D' else 0)[1]
        def risk(p): return sum(min(p[idx[k]]*L,R) for k in task)
        for _ in range(len(task) if policy=='Always_Verify' else BUDGET):
            p=probs(obs); candidates=[k for k in ids if idx[k] not in obs and k not in checked]
            if policy in ('No_Memory','Always_Reuse'): break
            if policy in ('Always_Verify','TTL'):
                candidates=[k for k in candidates if k in task and (policy!='TTL' or age[k]>=3)]
                if not candidates: break
                k=max(candidates,key=lambda k:age[k])
            else:
                def voi(k):
                    i=idx[k]; return risk(p)-sum(w*risk(probs(obs|{i:y})) for y,w in [(0,1-p[i]),(1,p[i])] if w>0)-C
                if not candidates: break
                k=max(candidates,key=voi)
                if voi(k)<=1e-10: break
            r=execute_probe(k,snapshot); checked.append(k); evidence.append(r); age[k]=0
            if r['outcome'] in ('VALID','INVALID'):
                obs[idx[k]]=int(r['outcome']=='INVALID'); store.record_evidence(k,r['outcome'],'allowlisted executable probe',gold_confirmed=True)
        p=probs(obs); context=[]
        for k in task:
            i=idx[k]
            if policy=='No_Memory': continue
            if i in obs: context.append(f'{k}: current executable evidence: '+('INVALID' if obs[i] else 'VALID'))
            elif policy in ('Independent_VOI','VAMP_D','VAMP_AD','VAMP_EG') and p[i]*L>R:
                context.append(f'{k}: historical claim withheld because validity is uncertain.')
            else: context.append(f'{k}: historical memory: {store.get(k).value} was available in the original environment; not current verification.')
        schema={'type':'object','properties':{k:{'type':'string','enum':['VALID','INVALID','UNKNOWN']} for k in task},'required':task,'additionalProperties':False}
        prompt='Assess API availability in the target software environment. VALID means available, INVALID means unavailable, UNKNOWN means insufficient evidence. Answer each claim using its ID. Current executable evidence, when supplied, is authoritative. Historical memory may be stale.\nTarget: '+snapshot+' environment (original or updated release).\nClaims:\n'+'\n'.join(k+': '+label(k) for k in task)+'\nMemory/evidence:\n'+'\n'.join(context)
        r=LocalLLM(model).generate(prompt,schema=schema,num_predict=128); parsed=r.get('parsed') or {} if r['status']=='PASS' else {}
        answers={k:parsed.get(k,'UNKNOWN') for k in task}; expected={k:gold[k,snapshot] for k in task}
        correct=sum(answers[k]==expected[k] for k in task); unknown=sum(answers[k]=='UNKNOWN' for k in task); wrong=len(task)-correct-unknown
        row=dict(model=model,policy=policy,snapshot=snapshot,group=g,task=task,answers=answers,expected=expected,correct=correct,unknown=unknown,wrong=wrong,stale_positive=sum(answers[k]=='VALID' and expected[k]=='INVALID' for k in task),checks=len(checked),loss=L*wrong+R*unknown+C*len(checked),evidence=evidence,beliefs=dict(zip(ids,p)),gate=gate[g],context=context,prompt=prompt,llm=r)
        rows.append(row)
        with (OUT/'runs.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row)+'\n')
        print(model,policy,snapshot,g,task,'correct',correct,'checks',len(checked),'calls',len(rows),flush=True)
      for g,ids in groups.items():
        vals=[posterior(len(ids),known[g],a)[0] for a in ALPHAS]; z=sum(w*v for w,v in zip(weights[g],vals)); scores[g]=.98*scores[g]+math.log(max(z,1e-300)/max(vals[0],1e-300)); weights[g]=[.995*w*v/z+.001 for w,v in zip(weights[g],vals)]
    store.close()
summary=[]
for model in SUPPORTED_MODELS:
 for policy in POLICIES:
  for snapshot in ['old','new']:
    rr=[r for r in rows if (r['model'],r['policy'],r['snapshot'])==(model,policy,snapshot)]; n=sum(len(r['task']) for r in rr)
    summary.append(dict(model=model,policy=policy,snapshot=snapshot,claims=n,accuracy=sum(r['correct'] for r in rr)/n,unknown=sum(r['unknown'] for r in rr),stale_positive=sum(r['stale_positive'] for r in rr),checks=sum(r['checks'] for r in rr),loss=sum(r['loss'] for r in rr),llm_failures=sum(r['llm']['status']!='PASS' for r in rr),tokens=sum(r['llm'].get('generated_tokens',0)+r['llm'].get('prompt_tokens',0) for r in rr),llm_seconds=sum(r['llm']['latency_seconds'] for r in rr),verification_seconds=sum(e['latency_seconds'] for r in rr for e in r['evidence'])))
with (OUT/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print('FINAL SUMMARY (updated environment)')
for r in summary:
 if r['snapshot']=='new': print(r)
print('Calls:',len(rows),'Elapsed:',round(time.perf_counter()-start,2),'Output:',OUT)
