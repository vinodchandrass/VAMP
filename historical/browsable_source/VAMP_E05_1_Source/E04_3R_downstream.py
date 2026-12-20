"""Controlled executable API-choice pilot. Run from D:\\VAMP. No generated code execution."""
import sys,json,math,time,csv,subprocess,os,random,hashlib,ast
from pathlib import Path
from collections import defaultdict
# Each entry: task description, historical expression, alternative expression, assertion.
TASKS={
'NP01':('Convert 1.5 to a floating scalar','np.float_(1.5)','np.float64(1.5)','r == 1.5'),
'NP02':('Convert 1+2j to a complex scalar','np.complex_(1+2j)','np.complex128(1+2j)','r == 1+2j'),
'NP03':('Sort each column of a matrix','np.msort([[3,1],[2,4]])','np.sort([[3,1],[2,4]],axis=0)','np.array_equal(r,[[2,1],[3,4]])'),
'NP04':('Create a byte string scalar','np.string_("VAMP")','np.bytes_("VAMP")','r == b"VAMP"'),
'NP05':('Compute arithmetic mean','np.mean([2,4])','np.sum([2,4])/2','r == 3'),
'NP06':('Sort ascending','np.sort([3,1,2])','np.array(sorted([3,1,2]))','np.array_equal(r,[1,2,3])'),
'PD01':('Append two dataframes','pd.DataFrame({"x":[1]}).append(pd.DataFrame({"x":[2]}))','pd.concat([pd.DataFrame({"x":[1]}),pd.DataFrame({"x":[2]})])','r.x.tolist()==[1,2]'),
'PD02':('Iterate dataframe columns','list(pd.DataFrame({"x":[1]}).iteritems())','list(pd.DataFrame({"x":[1]}).items())','[(k,v.tolist()) for k,v in r]==[("x",[1])]'),
'PD03':('Iterate series items','list(pd.Series([1,2]).iteritems())','list(pd.Series([1,2]).items())','r==[(0,1),(1,2)]'),
'PD04':('Look up a dataframe cell','pd.DataFrame({"x":[1]}).lookup([0],["x"])[0]','pd.DataFrame({"x":[1]}).loc[0,"x"]','r==1'),
'PD05':('Concatenate two series','pd.concat([pd.Series([1]),pd.Series([2])])','pd.Series([1,2])','r.tolist()==[1,2]'),
'PD06':('Iterate dataframe columns','list(pd.DataFrame({"x":[1]}).items())','[(k,pd.DataFrame({"x":[1]})[k]) for k in ["x"]]','[(k,v.tolist()) for k,v in r]==[("x",[1])]'),
'SK01':('Dense one-hot encode four categories','OneHotEncoder(sparse=False).fit_transform(X)','OneHotEncoder(sparse_output=False).fit_transform(X)','np.array_equal(r,np.eye(4))'),
'SK02':('Fit linear regression and predict','LinearRegression(normalize=True).fit(X,y).predict(X)','make_pipeline(StandardScaler(),LinearRegression()).fit(X,y).predict(X)','np.allclose(r,[-.1,.3,.7,1.1])'),
'SK03':('Fit AdaBoost and predict training labels','AdaBoostClassifier(base_estimator=DecisionTreeClassifier(),random_state=42).fit(X,y).predict(X)','AdaBoostClassifier(estimator=DecisionTreeClassifier(),random_state=42).fit(X,y).predict(X)','np.array_equal(r,y)'),
'SK04':('Standardize four values','StandardScaler().fit_transform(X)','(np.array(X)-np.mean(X))/np.std(X)','np.allclose(r,(np.array(X)-np.mean(X))/np.std(X))'),
'PY01':('Accept constant 1 and reject 2','constant_old()','constant_new()','r is True'),
'PY02':('Accept alphabetic text and reject digits','pattern_old()','pattern_new()','r is True'),
'PY03':('Validate integer field','model_int()','model_int_alt()','r==1'),
'PY04':('Validate positive integer field','field_int()','field_int_alt()','r==1'),
}
def worker(choices):
 import warnings; warnings.filterwarnings('ignore')
 import numpy as np
 g=globals(); g.update(locals()); g.update(X=[[0],[1],[2],[3]],y=[0,0,1,1])
 if any(k.startswith('PD') for k in choices):
  import pandas as pd; g.update(pd=pd)
 if any(k.startswith('SK') for k in choices):
  from sklearn.preprocessing import OneHotEncoder,StandardScaler
  from sklearn.linear_model import LinearRegression
  from sklearn.pipeline import make_pipeline
  from sklearn.ensemble import AdaBoostClassifier
  from sklearn.tree import DecisionTreeClassifier
  g.update(locals())
 if any(k.startswith('PY') for k in choices):
  from pydantic import BaseModel,Field,ValidationError,create_model
  from typing import Literal
  def rejects(M,good,bad):
   if M(value=good).value!=good:return False
   try:M(value=bad);return False
   except ValidationError:return True
  def constant_old():return rejects(create_model('C',value=(int,Field(1,const=True))),1,2)
  def constant_new():return rejects(create_model('C',value=(Literal[1],1)),1,2)
  def pattern_old():return rejects(create_model('P',value=(str,Field(...,regex='^[a-z]+$'))),'abc','123')
  def pattern_new():return rejects(create_model('P',value=(str,Field(...,pattern='^[a-z]+$'))),'abc','123')
  def model_int():return create_model('M',value=(int,...))(value=1).value
  def model_int_alt():return create_model('M',value=(int,1))().value
  def field_int():return create_model('M',value=(int,Field(...,gt=0)))(value=1).value
  def field_int_alt():return create_model('M',value=(int,Field(1,gt=0)))().value
  g.update(locals())
 out={}
 for k,a in choices.items():
  if a=='ABSTAIN':out[k]={'status':'ABSTAIN'};continue
  try:
   assert a in ('H','A'); r=eval(TASKS[k][1 if a=='H' else 2],g); ok=bool(eval(TASKS[k][3],g,{'r':r}));out[k]={'status':'PASS' if ok else 'FAIL'}
  except Exception as e:out[k]={'status':'FAIL','error':type(e).__name__+': '+str(e)}
 return out

def main():
 root=Path.cwd();sys.path.insert(0,str(root/'V5/src'))
 from llm_backend import LocalLLM,SUPPORTED_MODELS
 from verification_tools import execute_probe
 from memory_store import MemoryStore
 out=root/'V5/results/E04/E04_3R';out.mkdir(parents=True,exist_ok=True)
 if (out/'runs.jsonl').exists():raise SystemExit('Existing results: preserve or rename before rerun')
 source=root/'V1/scripts/E03_5_chronological.py';node=next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.FunctionDef) and n.name=='posterior');ns={'P':.25};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns);posterior=ns['posterior']
 policies=['No_Memory','Always_Reuse','Always_Verify','TTL','Independent_VOI','VAMP_D','VAMP_AD','VAMP_EG'];alphas=[0,.25,.5,.75,1];groups=defaultdict(list)
 for k in TASKS:groups[k[:2]].append(k)
 versions={'NP':('1.26.4','2.2.6'),'PD':('1.5.3','2.2.3'),'SK':('1.1.3','1.5.2'),'PY':('1.10.15','2.10.6')}; rows=[]
 protocol=dict(policies=policies,models=list(SUPPORTED_MODELS),versions=versions,tasks=TASKS,budget=1,wrong=10,abstain=3,check=1,alternative=1,prior=.25,gate_threshold=2,scope='Controlled API choice; alternatives supplied to all policies when eligible; evaluator not fed back; not free code generation or validated repair lifecycle',sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
 for model in SUPPORTED_MODELS:
  for policy in policies:
   store=MemoryStore(out/f'{model.replace(":","_")}_{policy}.sqlite')
   if policy!='No_Memory':
    for k in TASKS:store.create(k,TASKS[k][1],'SOFTWARE',prior=.75);store.record_evidence(k,'VALID','historical API probe',gold_confirmed=True)
   for s,snapshot in enumerate(('old','new')):
    for g,ids in groups.items():
     obs={};age={k:0 for k in ids};n=len(ids)
     for j in range(0,n,2):
      task=ids[j:j+2];idx={k:i for i,k in enumerate(ids)};checks=[]
      def stats(o):
       vals=[posterior(n,o,a) for a in alphas];z=sum(v[0] for v in vals)/5;w=[v[0]/(5*z) for v in vals];score=math.log(z/vals[0][0]);gate=score>2 and sum(a*b for a,b in zip(alphas,w))>.25
       p=[sum(b*v[1][i] for b,v in zip(w,vals)) for i in range(n)] if policy=='VAMP_AD' or (policy=='VAMP_EG' and gate) else posterior(n,o,.5 if policy=='VAMP_D' else 0)[1]
       if s==0:p=[o.get(i,0.) for i in range(n)]
       return p,gate,score
      # Proxy decision risk: reuse failure versus fixed alternative/abstention cost.
      def risk(p):return sum(min(10*p[idx[k]],3) for k in task)
      for _ in range(len(task) if policy=='Always_Verify' else 1):
       p,gate,score=stats(obs);cand=[k for k in ids if idx[k] not in obs and k not in [x['probe_id'] for x in checks]]
       if policy in ('No_Memory','Always_Reuse'):break
       if policy in ('TTL','Always_Verify'):
        cand=[k for k in cand if k in task and (policy!='TTL' or s==1)]
        if not cand:break
        k=cand[0]
       else:
        def voi(k):
         i=idx[k];return risk(p)-sum(w*risk(stats(obs|{i:y})[0]) for y,w in ((0,1-p[i]),(1,p[i])) if w>0)-1
        if not cand:break
        k=max(cand,key=voi)
        if voi(k)<=1e-10:break
       e=execute_probe(k,snapshot);checks.append(e)
       if e['outcome'] in ('VALID','INVALID'):
        obs[idx[k]]=int(e['outcome']=='INVALID');store.record_evidence(k,e['outcome'],'current executable API probe',gold_confirmed=True)
      p,gate,score=stats(obs);allowed={};context=[];mapping={}
      for k in task:
       i=idx[k]; historical=TASKS[k][1] if policy=='No_Memory' else store.get(k).value
       if policy!='No_Memory':store.update_belief(k,1-p[i])
       if policy=='No_Memory':opts=['H','A','ABSTAIN']
       elif i in obs:opts=['A','ABSTAIN'] if obs[i] else ['H','ABSTAIN']
       elif policy in ('Independent_VOI','VAMP_D','VAMP_AD','VAMP_EG') and p[i]*10>3:opts=['A','ABSTAIN']
       else:opts=['H','ABSTAIN']
       # Neutral randomized option labels, identical mapping across policies.
       order=['H','A'];random.Random(k+snapshot).shuffle(order);mapping[k]={str(t+1):a for t,a in enumerate(order)};mapping[k]['ABSTAIN']='ABSTAIN';allowed[k]=[a for a,v in mapping[k].items() if v in opts]
       context.append(k+': '+TASKS[k][0]+'\n'+ '\n'.join(a+': '+(historical if v=='H' else TASKS[k][2]) for a,v in mapping[k].items() if a in allowed[k] and v!='ABSTAIN')+'\nABSTAIN: no suitable implementation')
      schema={'type':'object','properties':{k:{'type':'string','enum':allowed[k]} for k in task},'required':task,'additionalProperties':False}
      prompt='Choose an allowed implementation for each task. Execute nothing yourself. ABSTAIN only if no offered implementation is suitable. Target package version '+versions[g][s]+'. Return JSON keyed by task ID.\n'+'\n'.join(context)
      r=LocalLLM(model).generate(prompt,schema=schema,num_predict=128);parsed=r.get('parsed') or {} if r['status']=='PASS' else {};choices={k:mapping[k].get(parsed.get(k),'ABSTAIN') if parsed.get(k) in allowed[k] else 'ABSTAIN' for k in task}
      env=('vamp_numpy_' if g=='NP' else 'vamp_api_')+snapshot
      start=time.perf_counter()
      try:
       exe=os.environ.get('CONDA_EXE','conda');cp=subprocess.run([exe,'run','-n',env,'python',str(Path(__file__).resolve()),'--worker',json.dumps(choices)],capture_output=True,text=True,timeout=180,check=True);result=json.loads(cp.stdout.strip().splitlines()[-1]);assert set(result)==set(task)
      except Exception as e:result={k:{'status':'ERROR','error':str(e)} for k in task}
      counts={a:sum(v['status']==a for v in result.values()) for a in ('PASS','FAIL','ABSTAIN','ERROR')};loss=None if counts['ERROR'] else 10*counts['FAIL']+3*counts['ABSTAIN']+len(checks)+sum(v=='A' for v in choices.values());row=dict(model=model,policy=policy,snapshot=snapshot,group=g,task=task,choices=choices,results=result,counts=counts,checks=checks,beliefs=dict(zip(ids,p)),gate=gate,gate_score=score,loss=loss,llm=r,prompt=prompt,evaluation_seconds=time.perf_counter()-start);rows.append(row)
      with (out/'runs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
      print(len(rows),model,policy,snapshot,task,counts,'checks',len(checks),flush=True)
   store.close()
 summary=[]
 for model in SUPPORTED_MODELS:
  for policy in policies:
   for snapshot in ('old','new'):
    rr=[r for r in rows if (r['model'],r['policy'],r['snapshot'])==(model,policy,snapshot)];c={a:sum(r['counts'][a] for r in rr) for a in ('PASS','FAIL','ABSTAIN','ERROR')};summary.append(dict(model=model,policy=policy,snapshot=snapshot,**c,checks=sum(len(r['checks']) for r in rr),loss=sum(r['loss'] for r in rr) if all(r['loss'] is not None for r in rr) else None,gate_active=sum(r['gate'] for r in rr),llm_failures=sum(r['llm']['status']!='PASS' for r in rr)))
 with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 for r in summary:print(r)
 print('Calls:',len(rows),'Output:',out)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':print(json.dumps(worker(json.loads(sys.argv[2]))))
 else:main()
