"""Freeze new task candidates, execute both alternatives in existing conda snapshots.
Run from D:/VAMP. No LLM calls, no previous tasks rerun. Only fixed authored code.
"""
import csv,json,os,sys,subprocess,hashlib,zipfile,io,warnings
from pathlib import Path
# id, package, change commit prefix (empty for controls), historical expression, alternative, assertion
TASKS=[
('N01','numpy','edcc33ff613b','np.product([2,3,4])','np.prod([2,3,4])','r==24'),
('N02','numpy','edcc33ff613b','np.cumproduct([2,3,4])','np.cumprod([2,3,4])','np.array_equal(r,[2,6,24])'),
('N03','numpy','edcc33ff613b','np.alltrue([True,False])','np.all([True,False])','not bool(r)'),
('N04','numpy','edcc33ff613b','np.sometrue([False,True])','np.any([False,True])','bool(r)'),
('N05','numpy','ceb78f2220de','who_old()','who_alt()','r is True'),
('N06','numpy','8bdb8c327696','dual_old()','np.linalg.inv(np.eye(2))','np.allclose(r,np.eye(2))'),
('N07','numpy','','np.prod([2,5])','2*5','r==10'),
('N08','numpy','','np.cumsum([1,2,3])','np.array([1,3,6])','np.array_equal(r,[1,3,6])'),
('N09','numpy','','np.linalg.det(np.eye(2))','1.0','np.isclose(r,1)'),
('N10','numpy','','np.any([False,True])','any([False,True])','bool(r)'),
('P01','pandas','01b432c3537','pd.date_range("2020-01-01",periods=2,freq="D")[0].freqstr','pd.date_range("2020-01-01",periods=2,freq="D").freqstr','r=="D"'),
('P02','pandas','7b393290f814','series.resample("2D",loffset="1D").sum()','shift_resample()','r.tolist()==[3,7] and str(r.index[0].date())=="2020-01-02"'),
('P03','pandas','1f836f16b15a','hasattr(pd.ExcelWriter,"save")','hasattr(pd.ExcelWriter,"close")','r is True'),
('P04','pandas','','series.resample("2D").sum()','pd.Series([3,7],index=series.index[::2])','r.tolist()==[3,7]'),
('P05','pandas','','pd.Timestamp("2020-01-01").day','1','r==1'),
('P06','pandas','','pd.Series([1,2,3]).median()','np.median([1,2,3])','r==2'),
('S01','scikit-learn','6f9064f0380e','PCA(n_components=1).fit(X).n_features_','PCA(n_components=1).fit(X).n_features_in_','r==2'),
('S02','scikit-learn','1a53241cdc34','MiniBatchDictionaryLearning(n_components=2,n_iter=2,random_state=0).fit(X).components_','MiniBatchDictionaryLearning(n_components=2,max_iter=2,random_state=0).fit(X).components_','r.shape==(2,2) and np.isfinite(r).all()'),
('S03','scikit-learn','','PCA(n_components=1).fit_transform(X)','PCA(n_components=1).fit(X).transform(X)','r.shape==(4,1) and np.isfinite(r).all()'),
('S04','scikit-learn','','MinMaxScaler().fit_transform(X)','(X-X.min(axis=0))/(X.max(axis=0)-X.min(axis=0))','np.allclose(r,(X-X.min(axis=0))/(X.max(axis=0)-X.min(axis=0)))'),
('Y01','pydantic','','create_model("M",x=(int,...))(x="2").x','create_model("M",x=(int,2))().x','r==2'),
('Y02','pydantic','','create_model("M",x=(str,...))(x="abc").x','create_model("M",x=(str,"abc"))().x','r=="abc"'),
]
VERS={'numpy':('1.26.4','2.2.6'),'pandas':('1.5.3','2.2.3'),'scikit-learn':('1.1.3','1.5.2'),'pydantic':('1.10.15','2.10.6')}
def worker(pkg):
 import numpy as np
 import importlib,contextlib
 warnings.simplefilter('always');g={'np':np,'__name__':'__main__'}
 mod=importlib.import_module({'scikit-learn':'sklearn'}.get(pkg,pkg))
 if pkg=='numpy':
  def who_old():
   import io,contextlib
   s=io.StringIO()
   with contextlib.redirect_stdout(s):np.who({'sample':np.array([1,2])})
   return 'sample' in s.getvalue()
  def who_alt():return isinstance({'sample':np.array([1,2])}['sample'],np.ndarray)
  def dual_old():
   from numpy.dual import inv
   return inv(np.eye(2))
  g.update(who_old=who_old,who_alt=who_alt,dual_old=dual_old)
 if pkg=='pandas':
  pd=mod;series=pd.Series([1,2,3,4],index=pd.date_range('2020-01-01',periods=4))
  def shift_resample():
   r=series.resample('2D').sum();r.index+=pd.Timedelta(days=1);return r
  g.update(pd=pd,series=series,shift_resample=shift_resample)
 if pkg=='scikit-learn':
  from sklearn.decomposition import PCA,MiniBatchDictionaryLearning
  from sklearn.preprocessing import MinMaxScaler
  g.update(PCA=PCA,MiniBatchDictionaryLearning=MiniBatchDictionaryLearning,MinMaxScaler=MinMaxScaler,X=np.array([[0.,1.],[1.,3.],[2.,4.],[3.,6.]]))
 if pkg=='pydantic':g.update(create_model=mod.create_model)
 rows=[]
 for tid,p,c,h,a,test in TASKS:
  if p!=pkg:continue
  for option,expr in [('H',h),('A',a)]:
   with warnings.catch_warnings(record=True) as ws:
    try:r=eval(expr,g);status='PASS' if bool(eval(test,g,{'r':r})) else 'FAIL';error=''
    except (AttributeError,TypeError,ValueError,ImportError) as e:status='FAIL';error=type(e).__name__+': '+str(e)
    except Exception as e:status='ERROR';error=repr(e)
   rows.append(dict(id=tid,option=option,status=status,error=error,warnings=[str(w.message) for w in ws]))
 return dict(version=mod.__version__,rows=rows)
def main():
 root=Path.cwd();out=root/'V5/results/E05/E05_1B';out.mkdir(parents=True,exist_ok=True)
 if (out/'protocol.json').exists():raise SystemExit('Existing protocol: preserve outputs; do not rerun automatically.')
 zpath=root/'VAMP_Change_Evidence.zip'
 with zipfile.ZipFile(zpath) as z:
  inventory=list(csv.DictReader(io.StringIO(z.read('E03_3_priority_candidates.csv').decode('utf-8-sig'))));names=z.namelist();tasks=[]
  for tid,p,c,h,a,test in TASKS:
   matches=[x for x in inventory if x['repository']==p and x['commit'].startswith(c)] if c else []
   if c and len(matches)!=1:raise ValueError((tid,c,matches))
   patch=f'{p}_{matches[0]["commit"][:12]}.patch' if c else None
   tasks.append(dict(id=tid,package=p,commit=matches[0] if c else None,patch_sha256=hashlib.sha256(z.read(patch)).hexdigest() if patch else None,historical=h,alternative=a,assertion=test,dependency_group=p))
 protocol=dict(tasks=tasks,versions=VERS,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),archive_sha256=hashlib.sha256(zpath.read_bytes()).hexdigest(),scope='Retrospective new API tasks, not prospective blind holdout. Package membership only; candidate labels not policy inputs. No LLM calls. P03 is API presence only, S02 shape/finite only.',inclusion='H passes old; A passes new; H new PASS or FAIL; exact versions; controls must pass H new; no infrastructure errors.')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
 raw={}
 for p,versions in VERS.items():
  for snap,version in zip(('old','new'),versions):
   env=('vamp_numpy_' if p=='numpy' else 'vamp_api_')+snap
   cp=subprocess.run([os.environ.get('CONDA_EXE','conda'),'run','-n',env,'python',str(Path(__file__).resolve()),'--worker',p],capture_output=True,text=True,timeout=300)
   if cp.returncode:raise RuntimeError(cp.stderr)
   r=json.loads(cp.stdout.strip().splitlines()[-1]);assert r['version']==version,(p,snap,r['version'],version);raw[p,snap]=r['rows'];print(p,snap,version,len(r['rows']),flush=True)
   (out/'raw.json').write_text(json.dumps({p+'_'+s:r for (p,s),r in raw.items()},indent=2),encoding='utf-8')
 accepted=[];audit=[]
 for t in tasks:
  p=t['package'];tid=t['id'];v={(s,r['option']):r['status'] for s in ('old','new') for r in raw[p,s] if r['id']==tid}
  ok=v['old','H']=='PASS' and v['new','A']=='PASS' and v['new','H'] in ('PASS','FAIL') and 'ERROR' not in v.values() and (t['commit'] is not None or v['new','H']=='PASS')
  label='INVALIDATED' if v['new','H']=='FAIL' else 'RETAINED';audit.append(dict(id=tid,package=p,old_H=v['old','H'],old_A=v['old','A'],new_H=v['new','H'],new_A=v['new','A'],included=ok,label=label if ok else 'EXCLUDED'))
  if ok:accepted.append(dict(**t,label=label))
 with (out/'audit.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
 (out/'benchmark.json').write_text(json.dumps(accepted,indent=2),encoding='utf-8')
 events={t['commit']['commit'] for t in accepted if t['label']=='INVALIDATED' and t['commit']};print('Accepted:',len(accepted),'Invalidated:',sum(t['label']=='INVALIDATED' for t in accepted),'Distinct candidate change commits:',len(events));print('Output:',out)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='--worker':print(json.dumps(worker(sys.argv[2])))
 else:main()
