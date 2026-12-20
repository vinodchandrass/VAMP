import zipfile, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
P=pathlib.Path(__file__).parent
z=zipfile.ZipFile(P.parent/'VAMP_E07_Evidence.zip')
def read(s): return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s+'.csv'))))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'figure.dpi':120,'savefig.dpi':600,'axes.linewidth':.7})
blue='#235789'; teal='#148078'; orange='#B45F35'; gray='#78838E'; dark='#253443'
def save(f,n):
 f.savefig(P/f'Figure_{n:02d}.png',dpi=600,bbox_inches='tight',pad_inches=.13,facecolor='white');plt.close(f)
def panel(a,s,t): a.set_title(s+'  '+t,loc='left',fontweight='bold',pad=10)
def grid(a): a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
# framework
f,a=plt.subplots(figsize=(7.2,4.6));a.set(xlim=(0,10),ylim=(0,7));a.axis('off')
def box(x,y,w,h,title,body,edge=blue,style='-'):
 a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.10',facecolor='white',edgecolor=edge,linewidth=1.3,linestyle=style));a.text(x+w/2,y+h*.69,title,ha='center',va='center',weight='bold',fontsize=10,color=dark);a.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=8,color=dark)
def arrow(x,y,u,v):a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',color=gray,lw=1.2,shrinkA=2,shrinkB=2))
box(.4,5.65,4.3,.95,'Persistent memory','Values, provenance, confirmation age');box(5.3,5.65,4.3,.95,'Task and environment','Losses, events, remaining budget');box(.4,3.95,4.3,1.05,'M1  Temporal validity','Latent invalidity and drift');box(5.3,3.95,4.3,1.05,'M2  Dependency inference','Joint evidence and reliability');box(2.35,2.15,5.3,1.15,'M3  Decision and verification','Reuse / verify / re-derive / abstain');box(2.35,.4,5.3,1.05,'M4  Persistent maintenance','Validate, update, supersede or retain');arrow(2.55,5.65,2.55,5);arrow(7.45,5.65,7.45,5);arrow(4.7,4.48,5.3,4.48);arrow(2.55,3.95,4.1,3.3);arrow(7.45,3.95,5.9,3.3);arrow(5,2.15,5,1.45);a.plot([2.35,.12,.12,.4],[.92,.92,6.12,6.12],color=gray,lw=1.1);arrow(.12,6.12,.4,6.12);a.text(.18,2.6,'Feedback',rotation=90,fontsize=8,color=gray);a.text(9.8,2.7,'Verification\nevidence',ha='right',fontsize=8,color=gray);a.annotate('',(8.8,3.95),(7.65,2.8),arrowprops=dict(arrowstyle='-|>',linestyle='--',color=gray));a.text(5,.03,'Conceptual V5 architecture; individual mechanisms evaluated separately.',ha='center',fontsize=8,color=gray);save(f,1)
# dependency
D=read('E01_2/correlation_summary');f,ax=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained');a,b=ax
for c,l,k,m in [('independent_loss','Independent',gray,'s'),('dependency_loss','Dependency-aware',blue,'o'),('misspecified_loss','Misspecified',orange,'^')]:a.plot(D.correlation,D[c],label=l,color=k,marker=m,lw=1.5,ms=4)
panel(a,'(a)','Expected loss');a.set(xlabel='Validity correlation',ylabel='Mean loss');a.legend(frameon=False);grid(a)
for c,l,k in [('allocation_gain','Allocation',teal),('inference_gain','Inference',blue)]:b.plot(D.correlation,D[c],label=l,color=k,marker='o',ms=4)
panel(b,'(b)','Sources of benefit');b.set(xlabel='Validity correlation',ylabel='Mean loss reduction');b.legend(frameon=False);grid(b);save(f,2)
D=read('E01_4B/condition_summary');E=read('E01_4C/policy_summary');f,(a,b)=plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained');a.plot(D.correlation,100*D.ordinary_violation_rate,'o-',color=blue,label='Ordinary');a.plot(D.correlation,100*D.adaptive_violation_rate,'s-',color=orange,label='Adaptive');a.set(xlabel='Validity correlation',ylabel='Violations (%)');panel(a,'(a)','Submodularity violations');a.legend(frameon=False);grid(a)
for pol,l,k,m in [('VAMP_G','Greedy',orange,'s'),('VAMP_L2','Depth-two lookahead',blue,'o')]:
 d=E[E.policy==pol];b.plot(d.correlation,d.mean_optimality_gap.clip(lower=0),marker=m,color=k,label=l)
b.set(xlabel='Validity correlation',ylabel='Mean excess loss vs exact');panel(b,'(b)','Planning regret');b.legend(frameon=False);grid(b);save(f,3)
D=read('E01_5B/paired_results');f,(a,b)=plt.subplots(1,2,figsize=(7.2,3.4),layout='constrained');cols=['overconfident','independence_assumption','VAMP_BMA','VAMP_R'];labels=['Overconfident','Independent errors','Model averaging','Finite-model robust'];v=[100*D[c+'_harmful'].mean() for c in cols];a.barh(labels[::-1],v[::-1],color=[teal,blue,gray,orange]);a.set(xlabel='Harmful comparisons (%)',xlim=(0,max(v)*1.22));panel(a,'(a)','Misspecification risk');
for i,x in enumerate(v[::-1]):a.text(x+.6,i,f'{x:.1f}',va='center',fontsize=8)
for c,l,k in [('overconfident_harmful','Overconfident',orange),('VAMP_BMA_harmful','Model averaging',blue),('VAMP_R_harmful','Finite-model robust',teal)]:
 d=D.groupby('error_correlation')[c].mean()*100;b.plot(d.index,d.values,'o-',label=l,color=k,ms=4)
b.set(xlabel='Verifier-error correlation',ylabel='Harmful comparisons (%)');panel(b,'(b)','Correlated verifier errors');b.legend(frameon=False);grid(b);save(f,4)
D=read('E02_3C/paired_bootstrap');E=read('E02_7/paired_bootstrap');f,(a,b)=plt.subplots(1,2,figsize=(7.2,4),layout='constrained')
def forest(a,d,labels,groups,cols):
 y=np.arange(len(labels));
 for j,(g,k) in enumerate(zip(groups,cols)):
  q=d(g);x=q[0];a.errorbar(x,y+(j-.5)*.22,xerr=[x-q[1],q[2]-x],fmt='o',ms=3.5,capsize=2,color=k,label=g,lw=1)
 a.axvline(0,color=gray,lw=.8,ls='--');a.set_yticks(y,labels);a.invert_yaxis();a.set_xlabel('Mean loss gain vs independent');a.legend(frameon=False,loc='best')
r=['abrupt','correlated_high','correlated_low','stationary_high','stationary_low'];d=D[D.baseline=='Independent_G'];forest(a,lambda g: d[d.budget==int(g[-1])].set_index('regime').loc[r,['mean_gain','ci_lower','ci_upper']].to_numpy().T,[x.replace('_',' ') for x in r],['Budget 1','Budget 2'],[gray,blue]);panel(a,'(a)','Predictive gate under drift')
r=sorted(E.regime.unique());d=E[(E.baseline=='Independent_G')&(E.config=='B02')];forest(b,lambda g:d[d.method=={'Adaptive':'VAMP_AD_G','Gated':'VAMP_EG'}[g]].set_index('regime').loc[r,['gain','ci_lower','ci_upper']].to_numpy().T,r,['Adaptive','Gated'],[orange,blue]);panel(b,'(b)','Out-of-distribution regimes');save(f,5)
D=read('E03_5/policy_summary');E=read('E05_1C/summary');G=read('E05_2/summary');f,(a,b)=plt.subplots(1,2,figsize=(7.2,3.8),layout='constrained');d=D[D.budget==2].groupby('policy').loss.mean().sort_values();a.barh([x.replace('_',' ') for x in d.index[::-1]],d.values[::-1],color=[blue if x=='VAMP_EG' else gray for x in d.index[::-1]]);a.set_xlabel('Mean replay loss (equal repository weight)');panel(a,'(a)','Historical software replay');
for j,(data,pols,lab) in enumerate([(E,['Independent','Dependent','Random','AlwaysVerify'],'Executable software'),(G,['Independent','Gated','Random','AlwaysVerify'],'Controlled cross-domain')]):
 s=data.groupby('policy').loss.sum(); print(lab,s.to_dict()); vals=[100*s[p]/s['Independent'] for p in pols];b.scatter(vals,np.arange(4)+(j-.5)*.22,label=lab,color=[blue,orange][j],marker=['o','s'][j],s=25)
b.set_yticks(range(4),['Independent','Dependent / Gated','Random','Always verify']);b.invert_yaxis();b.axvline(100,color=gray,ls='--',lw=.8);b.set_xlabel('Loss (% of independent baseline)');panel(b,'(b)','LLM decision evaluation');b.legend(frameon=False,fontsize=7,loc='lower right');save(f,6)
D=read('E05_3/summary').groupby('policy').sum(numeric_only=True).sort_values('loss');f,(a,b)=plt.subplots(1,2,figsize=(7.2,3.9),layout='constrained');names=D.index.tolist(); colors=[blue if x=='VAMP' else teal if x=='TTL' else gray for x in names];y=np.arange(len(names));a.barh(y,D.loss,color=colors);a.set_yticks(y,names);a.invert_yaxis();a.set_xlabel('Aggregate decision loss');panel(a,'(a)','Lifetime-budget performance');
for i,x in enumerate(D.loss):a.text(x+35,i,str(x),va='center',fontsize=7)
a.set_xlim(0,D.loss.max()*1.19)
for i,(c,k,l) in enumerate([('PASS',teal,'Pass'),('FAIL',orange,'Fail'),('ABSTAIN',gray,'Abstain')]):
 left=D[['PASS','FAIL','ABSTAIN'][:i]].sum(axis=1) if i else np.zeros(len(D));b.barh(y,D[c]/576*100,left=left/576*100,color=k,label=l)
b.set_yticks(y,[str(int(x)) for x in D.checks]);b.invert_yaxis();b.set(xlabel='Task outcomes (%)',ylabel='Verification operations',xlim=(0,100));panel(b,'(b)','Outcomes and resources');b.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.16));save(f,7)
for p in sorted(P.glob('*.png')):
 im=Image.open(p);print(p.name,im.size,im.info.get('dpi'))
