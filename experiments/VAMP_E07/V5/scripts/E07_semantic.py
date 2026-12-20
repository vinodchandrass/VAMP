"""E07: matched semantic downstream LLM evaluation. No real-world actions."""
import argparse, csv, hashlib, json, os, platform, sqlite3, sys, time
import urllib.request
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'V5/src'))
from e06_sequential import (HORIZON,BUDGET,N,MODES,ABSTAIN,COST,HazardProfile,
    PlannerFilter,condition,select,vector,terminal_action,generate_with_seed)

MODELS=('llama3.2:3b','qwen3:4b')
POLICIES=(('TTL','ttl',(7,2)),('VAMP_Immediate','immediate',(0,1.5)))
N_SCENARIOS=12
NAMESPACE=90817361
BOOT_SEED=90817362
URL='http://localhost:11434'
OPTIONS=dict(temperature=0,seed=42,num_ctx=4096,num_predict=192)
REASONS=('CAPACITY','DEADLINE','CLEARANCE','ELIGIBLE')
DOMAINS=('warehouse allocation','laboratory booking','field service dispatch')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest_json(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write_json(path,data):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def api(path,payload=None,timeout=300):
    request=urllib.request.Request(URL+path,
      data=None if payload is None else json.dumps(payload).encode(),
      headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=timeout) as f:
        return json.loads(f.read().decode())


def model_info():
    tags=api('/api/tags',timeout=20)['models']
    found={m.get('name',m.get('model')):m.get('digest') for m in tags}
    if any(not found.get(m) for m in MODELS):
        raise RuntimeError('Required models missing: '+str([m for m in MODELS if not found.get(m)]))
    return dict(ollama_version=api('/api/version',timeout=20)['version'],
                model_digests={m:found[m] for m in MODELS})


def code_hashes():
    paths=list((ROOT/'V5').rglob('*.py'))+[ROOT/'E07_protocol.md']
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def decode_fit(fit):
    params=[[{r['event']:HazardProfile(tuple(r['local']),r['shared']) for r in g}
             for g in model] for model in fit['hypotheses']]
    rates=np.asarray(fit['expected_targets_by_item_cost'],dtype=float)
    if len(params)!=5 or rates.shape!=(6,3) or not np.isclose(rates.sum(),2):
        raise ValueError('Unexpected frozen fit')
    return PlannerFilter(params,np.asarray(fit['prior_weights'],dtype=float)),rates


def verify_registry(registry):
    d=Path(registry)
    fp=d/'frozen/frozen_protocol.json'
    checksum=sha(fp)
    if checksum!=(d/'frozen/frozen_protocol.sha256').read_text().strip():
        raise ValueError('Registry freeze changed')
    b=read_json(fp)
    r=read_json(d/'independent_results/E06_1G_report.json')
    if (r['status']!='INDEPENDENT_REGISTRY_COMPLETE' or r['frozen_sha256']!=checksum
            or r['independent_scenarios']!=180 or r['trajectory_runs']!=3600
            or r['task_outcomes']!=172800 or r['budget_integrity']!='PASS'):
        raise ValueError('Registry completion not verified')
    if {k:v['config'] for k,v in b['selected'].items()} != {
        'ttl':[7,2],'immediate':[0,1.5],'sequential':[2,1.5]}:
        raise ValueError('Prior configurations do not match')
    for name in ('V5/src/e06_validity_core.py','V5/src/e06_sequential.py'):
        if sha(ROOT/name)!=b['source_hashes'][name] or sha(d/name)!=b['source_hashes'][name]:
            raise ValueError('Frozen policy source mismatch: '+name)
    if b['runtime']['python']!=platform.python_version() or b['runtime']['numpy']!=np.__version__:
        raise ValueError('Use same Python/NumPy versions as E06')
    decode_fit(b['fit'])
    return b['fit'],checksum,sha(d/'independent_results/E06_1G_report.json')


def runtime():
    return dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform())


def prepare(registry, directory):
    fit,source,report=verify_registry(registry)
    models=model_info()
    d=Path(directory);d.mkdir(parents=True,exist_ok=False)
    lock=dict(protocol='E07-SEMANTIC-V1',registry_frozen_sha256=source,
              registry_report_sha256=report,fit=fit,source_hashes=code_hashes(),
              runtime=runtime(),models=models,options=OPTIONS,n=N_SCENARIOS,
              namespace=NAMESPACE,bootstrap_seed=BOOT_SEED,policies=[list(p[:2])+[list(p[2])] for p in POLICIES],
              generated_scenarios=0)
    write_json(d/'frozen.json',lock)
    (d/'frozen.sha256').write_text(sha(d/'frozen.json')+'\n',encoding='ascii')
    print('E07 PROTOCOL FROZEN')
    print('Models:',models)
    print('Frozen SHA256:',sha(d/'frozen.json'))
    print('Semantic scenarios generated: 0')


def load_lock(d):
    d=Path(d)
    if sha(d/'frozen.json')!=(d/'frozen.sha256').read_text().strip():
        raise ValueError('E07 freeze checksum mismatch')
    b=read_json(d/'frozen.json')
    if (b['source_hashes']!=code_hashes() or b['runtime']!=runtime() or
        b['models']!=model_info() or b['n']!=N_SCENARIOS or b['namespace']!=NAMESPACE
        or b['options']!=OPTIONS):
        raise ValueError('Frozen E07 source/runtime/model identity changed')
    return b


def record(rep,key,value):
    # Stable injective version identity comes from the registry; semantic
    # attributes are a hash-derived projection, not the version itself.
    d=hashlib.sha256(f'e07-record:{rep}:{key}:{value}'.encode()).digest()
    return dict(capacity=3+d[0]%10,lead_hours=1+d[1]%8,
                cleared=bool(d[2]%3!=0))


def request_for(rep,t,key):
    d=hashlib.sha256(f'e07-request:{rep}:{t}:{key}'.encode()).digest()
    return dict(units=2+d[0]%9,deadline_hours=2+d[1]%8,
                needs_clearance=bool(d[2]%2))


def oracle(rec,req):
    if req['units']>rec['capacity']:
        return ('DENY','CAPACITY')
    if rec['lead_hours']>req['deadline_hours']:
        return ('DENY','DEADLINE')
    if req['needs_clearance'] and not rec['cleared']:
        return ('DENY','CLEARANCE')
    return ('APPROVE','ELIGIBLE')


def ledger(s,mode,p,rates,family,config):
    f=p.clone();mem=s.initial.copy();age=np.zeros(N,dtype=int)
    remaining=BUDGET
    rng=np.random.default_rng(np.random.SeedSequence([NAMESPACE,4,s.rep]))
    turns=[]
    for t in range(HORIZON):
        condition(f,mode,s.signals[t]);age+=1
        targets,weights=s.targets[t],s.weights[t]
        checked=[]
        for _ in range(min(2,remaining)):
            i=select(f,family,config,targets,weights,age,checked,remaining,t,rates,rng)
            if i is None:break
            value=s.values[t,i]
            f.authoritative_lookup(i//3,i%3,int(value!=mem[i]))
            mem[i]=value;age[i]=0;checked.append(i);remaining-=1
        probs=vector(f); tasks=[]
        for slot,(i,w) in enumerate(zip(targets,weights)):
            i=int(i); current=int(s.values[t,i]); cached=int(mem[i])
            action='REUSE' if i in checked else terminal_action(probs[i],w,ABSTAIN)
            req=request_for(s.rep,t,i)
            ev=record(s.rep,i,cached)
            truth=record(s.rep,i,current)
            tasks.append(dict(slot=str(slot+1),domain=DOMAINS[i%3],weight=float(w),
                  key=i,decision_gate=action,checked=i in checked,stale=cached!=current,
                  request=req,evidence=ev,truth_answer=list(oracle(truth,req)),
                  evidence_answer=list(oracle(ev,req))))
        turns.append(dict(rep=s.rep,regime=s.regime,mode=mode,t=t,checks=len(checked),tasks=tasks))
    assert sum(x['checks'] for x in turns)<=BUDGET
    return turns


def prompt_and_schema(tasks):
    accepted=[x for x in tasks if x['decision_gate']!='ABSTAIN']
    if not accepted:return None,None
    # Only accepted evidence and request, never truth answer, actual
    # freshness, policy label, posterior, simulator states or future.
    items=[dict(slot=x['slot'],domain=x['domain'],record=x['evidence'],request=x['request']) for x in accepted]
    prompt=('Apply the following fictional scheduling policy separately to each case. '
      'Evaluate rules in order: if requested units exceed capacity, DENY with reason CAPACITY; '
      'otherwise if lead_hours exceeds deadline_hours, DENY with reason DEADLINE; '
      'otherwise if needs_clearance is true and cleared is false, DENY with reason CLEARANCE; '
      'otherwise APPROVE with reason ELIGIBLE. '
      'Use only the supplied records. Equal capacity or deadline is permitted. '
      'Return a JSON object keyed by slot. Each value has exactly decision and reason. '
      'Do not return any other text. Cases: '+json.dumps(items,sort_keys=True,separators=(',',':')))
    obj={'type':'object','properties':{'decision':{'enum':['APPROVE','DENY']},
          'reason':{'enum':list(REASONS)}},'required':['decision','reason'],'additionalProperties':False}
    schema={'type':'object','properties':{x['slot']:obj for x in accepted},
            'required':[x['slot'] for x in accepted],'additionalProperties':False}
    return prompt,schema


def infer(model,prompt,schema):
    payload=dict(model=model,prompt=prompt,stream=False,format=schema,options=OPTIONS)
    if model.startswith('qwen3'):payload['think']=False
    start=time.perf_counter()
    # Transport errors propagate; no semantic success/failure fabricated.
    data=api('/api/generate',payload)
    return dict(raw=data.get('response',''),done=bool(data.get('done',False)),
         done_reason=data.get('done_reason'),prompt_tokens=int(data.get('prompt_eval_count',0)),
         generated_tokens=int(data.get('eval_count',0)),latency_seconds=time.perf_counter()-start)


def parse(response,schema):
    if response is None or not response['done'] or response['done_reason']=='length':
        return {}
    try:a=json.loads(response['raw'])
    except (ValueError,TypeError):return {}
    if not isinstance(a,dict) or not set(a)<=set(schema['required']):
        return {}
    result={}
    for slot,x in a.items():
        if (isinstance(x,dict) and set(x)=={'decision','reason'} and
            x['decision'] in ('APPROVE','DENY') and x['reason'] in REASONS):
            result[slot]=[x['decision'],x['reason']]
    return result


def score(task,answer):
    if task['decision_gate']=='ABSTAIN':
        return dict(loss=ABSTAIN,status='ABSTAIN',semantic_correct=0,
                    evidence_correct=None,stale_used=0,parse_failure=0)
    valid=answer is not None
    exact=valid and answer==task['truth_answer']
    return dict(loss=0. if exact else task['weight'],
                status='PASS' if exact else 'FAIL',
                semantic_correct=int(exact),evidence_correct=int(valid and answer==task['evidence_answer']),
                stale_used=int(task['stale']),parse_failure=int(not valid))


def make_plan(lock):
    p,rates=decode_fit(lock['fit']); turns=[]
    for rep in range(N_SCENARIOS):
        s=generate_with_seed('semantic_confirmation',rep,[NAMESPACE,rep])
        for mode in MODES:
            for label,family,cfg in POLICIES:
                turns.extend(dict(policy=label,**r) for r in ledger(s,mode,p,rates,family,cfg))
    return turns


def summarize(taskrows,turnrows):
    summaries=[]; traj=[]
    for model in MODELS:
        for policy,*_ in POLICIES:
            for mode in MODES:
                for rep in range(N_SCENARIOS):
                    tt=[x for x in taskrows if (x['model'],x['policy'],x['mode'],x['rep'])==(model,policy,mode,rep)]
                    tr=[x for x in turnrows if (x['model'],x['policy'],x['mode'],x['rep'])==(model,policy,mode,rep)]
                    assert len(tt)==48 and len(tr)==24
                    checks=sum(x['checks'] for x in tr)
                    assert checks<=12
                    traj.append(dict(model=model,policy=policy,mode=mode,rep=rep,
                        regime=tt[0]['regime'],loss=sum(x['loss'] for x in tt)+checks*COST,
                        checks=checks,correct=sum(x['semantic_correct'] for x in tt),
                        abstain=sum(x['status']=='ABSTAIN' for x in tt),
                        stale_used=sum(x['stale_used'] for x in tt),parse_failure=sum(x['parse_failure'] for x in tt),
                        evidence_supported=sum(x['evidence_correct']==1 for x in tt),
                        logical_calls=sum(x['logical_call'] for x in tr),
                        logical_tokens=sum(x['prompt_tokens']+x['generated_tokens'] for x in tr)))
                rr=[x for x in traj if (x['model'],x['policy'],x['mode'])==(model,policy,mode)]
                cov=sum(48-x['abstain'] for x in rr)
                def m(k):return float(np.mean([x[k] for x in rr]))
                summaries.append(dict(model=model,policy=policy,mode=mode,n=N_SCENARIOS,mean_loss=m('loss'),
                    mean_checks=m('checks'),coverage=cov/(48*N_SCENARIOS),
                    selective_error=1-sum(x['correct'] for x in rr)/cov if cov else None,
                    semantic_accuracy=sum(x['correct'] for x in rr)/(48*N_SCENARIOS),
                    stale_uses=sum(x['stale_used'] for x in rr),
                    evidence_utilization=sum(x['evidence_supported'] for x in rr)/cov if cov else None,
                    parse_failures=sum(x['parse_failure'] for x in rr),
                    logical_calls=sum(x['logical_calls'] for x in rr),logical_tokens=sum(x['logical_tokens'] for x in rr)))
    return traj,summaries


def paired(traj):
    a={(r['rep'],r['model'],r['mode'],r['policy']):r['loss'] for r in traj}
    d=np.array([np.mean([a[i,m,c,'VAMP_Immediate']-a[i,m,c,'TTL'] for m in MODELS for c in MODES])
                for i in range(N_SCENARIOS)])
    rng=np.random.default_rng(BOOT_SEED)
    boot=np.zeros(20000)
    for j in range(3):
        x=d[j::3];boot+=rng.choice(x,size=(len(boot),len(x)),replace=True).sum(axis=1)
    lo,hi=np.quantile(boot/N_SCENARIOS,[.025,.975])
    return dict(n=N_SCENARIOS,delta=float(d.mean()),ci_lower=float(lo),ci_upper=float(hi),
                wins=int((d<0).sum()),ties=int((d==0).sum()),losses=int((d>0).sum()),
                qualification='Exploratory paired scenario interval; 12 independent scenarios, not a superiority test.')


def execute(freeze_dir,out):
    lock=load_lock(freeze_dir);out=Path(out)
    frozen_sha=sha(Path(freeze_dir)/'frozen.json')
    # Resume only with the same freeze. Never overwrite completed results.
    out.mkdir(parents=True,exist_ok=True)
    if (out/'E07_report.json').exists():
        raise FileExistsError('E07 already completed; do not rerun')
    lockpath=out/'execution.json'
    if lockpath.exists():
        if read_json(lockpath)['frozen_sha256']!=frozen_sha:
            raise ValueError('Execution belongs to a different freeze')
    else:
        if list(out.iterdir()):raise ValueError('Unrecognized existing output directory')
        write_json(lockpath,dict(frozen_sha256=frozen_sha,status='STARTED'))
    db=sqlite3.connect(out/'responses.sqlite',timeout=60)
    db.execute('CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, model TEXT, response TEXT)')
    db.commit()
    # Deterministic plan generated only after lock verification. No new tuning.
    turns=make_plan(lock)
    plan_sha=digest_json(turns)
    if (out/'plan_sha256.txt').exists():
        if (out/'plan_sha256.txt').read_text().strip()!=plan_sha:raise RuntimeError('Plan mismatch')
    else:(out/'plan_sha256.txt').write_text(plan_sha+'\n')
    if (out/'plan.json').exists():
        if digest_json(read_json(out/'plan.json'))!=plan_sha:raise RuntimeError('Saved plan changed')
    else:write_json(out/'plan.json',turns)
    total=0;unique=set()
    for model in MODELS:
        for turn in turns:
            pr,sc=prompt_and_schema(turn['tasks'])
            if pr is not None:
                total+=1
                unique.add(digest_json([lock['models']['model_digests'][model],model,pr,sc,OPTIONS]))
    print('Logical LLM calls:',total,'unique planned requests:',len(unique),flush=True)
    taskrows=[];turnrows=[]
    for model in MODELS:
        for n,turn in enumerate(turns,1):
            pr,sc=prompt_and_schema(turn['tasks'])
            response=None; parsed={}; key=None
            if pr is not None:
                key=digest_json([lock['models']['model_digests'][model],model,pr,sc,OPTIONS])
                row=db.execute('SELECT response FROM cache WHERE key=?',(key,)).fetchone()
                if row:response=json.loads(row[0])
                else:
                    response=infer(model,pr,sc)
                    db.execute('INSERT INTO cache VALUES (?,?,?)',(key,model,json.dumps(response)))
                    db.commit()
                parsed=parse(response,sc)
            meta={k:turn[k] for k in ('rep','regime','mode','t','policy')}
            turnrows.append(dict(model=model,**meta,checks=turn['checks'],logical_call=int(pr is not None),
                      cache_key=key,prompt_tokens=0 if response is None else response['prompt_tokens'],
                      generated_tokens=0 if response is None else response['generated_tokens']))
            for task in turn['tasks']:
                answer=parsed.get(task['slot'])
                taskrows.append(dict(model=model,**meta,slot=task['slot'],key=task['key'],
                   domain=task['domain'],gate=task['decision_gate'],checked=task['checked'],stale=task['stale'],
                   weight=task['weight'],truth_answer=json.dumps(task['truth_answer']),
                   evidence_answer=json.dumps(task['evidence_answer']),answer=json.dumps(answer),
                   **score(task,answer)))
            if n%48==0:print(model,n,'/',len(turns),'turns resolved',flush=True)
    if model_info()!=lock['models']:
        raise ValueError('Model identity changed during evaluation; preserve responses for audit')
    traj,summ=summarize(taskrows,turnrows)
    assert len(traj)==96 and len(taskrows)==4608 and len(turnrows)==2304
    physical=[json.loads(x[0]) for x in db.execute('SELECT response FROM cache')]
    assert len(physical)==len(unique)
    db.close()
    write_csv(out/'task_outcomes.csv',taskrows)
    write_csv(out/'turn_metrics.csv',turnrows)
    write_csv(out/'trajectory_metrics.csv',traj)
    write_csv(out/'policy_summary.csv',summ)
    report=dict(status='E07_SEMANTIC_COMPLETE',scenarios=N_SCENARIOS,
        trajectories=len(traj),task_outcomes=len(taskrows),logical_calls=total,
        unique_completed_calls=len(physical),physical_prompt_tokens=sum(x['prompt_tokens'] for x in physical),
        physical_generated_tokens=sum(x['generated_tokens'] for x in physical),
        physical_completed_call_seconds=sum(x['latency_seconds'] for x in physical),
        budget_integrity='PASS',paired_semantic_loss=paired(traj),
        frozen_sha256=frozen_sha,plan_sha256=plan_sha,
        qualification='Controlled fictional semantic tasks with actual local LLM inference; acquisition remains an external frozen controller.')
    write_json(out/'E07_report.json',report)
    print(json.dumps(report,indent=2));print('E07 SEMANTIC LLM EVALUATION COMPLETED')


def main():
    a=argparse.ArgumentParser()
    g=a.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze',action='store_true');g.add_argument('--run',action='store_true')
    a.add_argument('--registry-dir',type=Path)
    a.add_argument('--freeze-dir',type=Path,default=ROOT/'frozen')
    a.add_argument('--out',type=Path,default=ROOT/'semantic_results')
    v=a.parse_args()
    if v.freeze:
        if v.registry_dir is None:a.error('--registry-dir required')
        prepare(v.registry_dir,v.freeze_dir)
    else:execute(v.freeze_dir,v.out)

if __name__=='__main__':main()
