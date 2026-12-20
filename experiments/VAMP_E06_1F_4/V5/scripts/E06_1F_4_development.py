"""E06.1F.4 development/validation only; no independent test entry point."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'V5/src'))
from e06_sequential import (
    COUNTS, MODES, TTL_GRID, SEQUENTIAL_GRID, IMMEDIATE_GRID,
    SEED_NAMESPACE, generate, fit, independent, prototype, run, common_history,
)


def csvwrite(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def metric(p,y):
    p,y=np.asarray(p),np.asarray(y)
    q=np.clip(p,1e-12,1-1e-12)
    pos,neg=p[y==1],p[y==0]
    auc=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))) if len(pos)*len(neg) else None
    return dict(n=len(y),predicted=float(p.mean()),observed=float(y.mean()),
                brier=float(np.mean((p-y)**2)),
                logloss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),
                auc=auc)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'run_results')
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    dev=[generate('development',i) for i in range(COUNTS['development'])]
    val=[generate('validation',i) for i in range(COUNTS['validation'])]
    params,rates=fit(dev)
    p,ind=prototype(params),prototype(independent(params))
    print(f'Development: {len(dev)}; validation: {len(val)}; held-out: 0',flush=True)
    source_hashes={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest()
                   for x in sorted((ROOT/'V5').rglob('*.py'))}
    fit_data=dict(
        fit_contract='supervised simulator development local-event/shock labels; not deployment calibration',
        hypotheses=[[[dict(event=k,local=list(v.local),shared=v.shared)
                      for k,v in group.items()] for group in model] for model in params],
        prior_weights=[1./len(params)]*len(params),
        expected_targets_by_item_cost=rates.tolist(),source_sha256=source_hashes,
        seed_namespace=SEED_NAMESPACE,partitions=COUNTS,held_out_generated=0,
        numpy=np.__version__,python=platform.python_version())
    (out/'fit_manifest.json').write_text(json.dumps(fit_data,indent=2),encoding='utf-8')
    cal=[]
    for s in val:
        for mode in MODES:
            cal.extend(dict(zip(('rep','regime','mode','t','key','joint','independent','invalid'),r))
                       for r in common_history(s,mode,p,ind))
    csvwrite(out/'calibration_common_history.csv',cal)
    cs=[]
    for mode in MODES:
        for period in ('all','late'):
            rows=[x for x in cal if x['mode']==mode and (period=='all' or x['t']>=16)]
            for model in ('joint','independent'):
                cs.append(dict(mode=mode,period=period,model=model,
                         **metric([x[model] for x in rows],[x['invalid'] for x in rows])))
    csvwrite(out/'calibration_summary.csv',cs)
    print('COMMON-HISTORY CALIBRATION',flush=True)
    for x in cs:
        if x['period']=='all':
            print(x['mode'],x['model'],'Brier',round(x['brier'],5),'AUC',round(x['auc'],5),flush=True)
    rows=[]; grid=[]
    def evaluate(label,family,cfg,proto=p):
        rr=[]
        for s in val:
            for mode in MODES:
                result=run(s,mode,proto,rates,family,cfg)
                rr.append(dict(policy=label,family=family,config=str(cfg),
                               rep=s.rep,regime=s.regime,mode=mode,**result))
        rows.extend(rr)
        return rr
    chosen={}
    for family,configs in [('ttl',TTL_GRID),('immediate',IMMEDIATE_GRID),('sequential',SEQUENTIAL_GRID)]:
        scored=[]
        for cfg in configs:
            label=f'{family}_{cfg[0]}_{cfg[1]}'
            rr=evaluate(label,family,cfg)
            mean=float(np.mean([x['loss'] for x in rr]))
            grid.append(dict(family=family,config=str(cfg),label=label,mean_loss=mean,
                             mean_checks=float(np.mean([x['checks'] for x in rr]))))
            scored.append((mean,cfg,label))
            print('VALIDATION GRID',label,'mean loss',round(mean,3),flush=True)
        selected=min(scored)
        chosen[family]=dict(config=list(selected[1]),label=selected[2],mean_loss=selected[0])
    evaluate('Reuse','reuse',())
    evaluate('RandomSpread','random_spread',())
    evaluate('AlwaysVerify','always',())
    depth,price=chosen['sequential']['config']
    evaluate('Seq_NoFuture','immediate',(0,price))
    evaluate('Seq_NoReservation','sequential',(depth,0.))
    evaluate('Seq_NoSharedShock','sequential',(depth,price),ind)
    csvwrite(out/'validation_all_runs.csv',rows)
    csvwrite(out/'validation_grid.csv',grid)
    selected_map={v['label']:k for k,v in chosen.items()}
    for k in ('Reuse','RandomSpread','AlwaysVerify','Seq_NoFuture','Seq_NoReservation','Seq_NoSharedShock'):
        selected_map[k]=k
    sel=[dict(x,policy=selected_map[x['policy']]) for x in rows if x['policy'] in selected_map]
    csvwrite(out/'validation_selected_runs.csv',sel)
    summary=[]
    for mode in MODES:
        for policy in selected_map.values():
            rr=[r for r in sel if r['policy']==policy and r['mode']==mode]
            assert len(rr)==COUNTS['validation']
            counts={k:sum(x[k] for x in rr) for k in
                  ('checks','early_checks','stale_checks','correct','wrong','abstain','contamination','missed_invalid')}
            summary.append(dict(mode=mode,policy=policy,scenarios=len(rr),
                mean_loss=float(np.mean([x['loss'] for x in rr])),
                mean_checks=counts['checks']/len(rr),
                early_share=counts['early_checks']/counts['checks'] if counts['checks'] else None,
                check_precision=counts['stale_checks']/counts['checks'] if counts['checks'] else None,
                coverage=(counts['correct']+counts['wrong'])/(48*len(rr)),
                selective_error=counts['wrong']/(counts['correct']+counts['wrong']) if counts['correct']+counts['wrong'] else None,
                **counts))
    csvwrite(out/'validation_summary.csv',summary)
    print('VALIDATION SELECTED POLICIES',flush=True)
    for x in summary:
        print(x['mode'],x['policy'],'loss',round(x['mean_loss'],3),
              'checks',round(x['mean_checks'],3),'coverage',round(x['coverage'],3),flush=True)
    # Same scenario is the unit, with modes paired. Inferential p-values
    # inappropriate after validation selection. Report only descriptive gaps.
    gaps=[]
    for mode in MODES:
        ttl={x['rep']:x['loss'] for x in sel if x['policy']=='ttl' and x['mode']==mode}
        seq={x['rep']:x['loss'] for x in sel if x['policy']=='sequential' and x['mode']==mode}
        d=np.array([seq[k]-ttl[k] for k in sorted(ttl)])
        gaps.append(dict(mode=mode,mean_delta=float(d.mean()),sd_delta=float(d.std(ddof=1)),
                         wins=int((d<0).sum()),ties=int((d==0).sum()),losses=int((d>0).sum())))
    report=dict(status='DEVELOPMENT_VALIDATION_COMPLETE',held_out_generated=0,
                new_llm_calls=0,selected=chosen,validation_descriptive_gaps=gaps,
                total_runs=len(rows),calibration_rows=len(cal),
                elapsed_seconds=perf_counter()-start,
                note='Validation-selected performances are optimistic; not independent test evidence.')
    (out/'E06_1F_4_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    print('E06.1F.4 DEVELOPMENT AND VALIDATION COMPLETED',flush=True)


if __name__=='__main__':
    main()
