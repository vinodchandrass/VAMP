"""Read-only MR diagnostics, not new experimental runs.
Usage: python reanalyse_archives.py REPOSITORY OUTPUT_DIRECTORY [--historical ARCHIVE]
Requires numpy and pandas. No model, simulator, verifier or policy is executed.
"""
import argparse, hashlib, json, math, random, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('repository',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--historical',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    root=a.repository/'results'
    paths={'registry':root/'E06_1G/independent_results/trajectory_metrics.csv',
           'calibration':root/'E06_1G/independent_results/calibration_common_history.csv',
           'semantic':root/'E07_semantic/semantic_results/task_outcomes.csv'}
    d,cal,e=(pd.read_csv(paths[k]) for k in ('registry','calibration','semantic'))
    assert len(d)==3600 and len(cal)==17280 and len(e)==4608
    assert not d.duplicated(['policy','rep','mode']).any()
    assert len(d.rep.unique())==180 and len(e.rep.unique())==12
    q=d[d.policy.isin(['TTL','VAMP_Immediate','VAMP_Sequential'])]
    piv=q.pivot(index=['rep','regime','mode'],columns='policy',values='loss').reset_index()
    piv['immediate_minus_TTL']=piv.VAMP_Immediate-piv.TTL
    piv['sequential_minus_immediate']=piv.VAMP_Sequential-piv.VAMP_Immediate
    per=piv.groupby(['rep','regime'])[['TTL','VAMP_Immediate','VAMP_Sequential','immediate_minus_TTL','sequential_minus_immediate']].mean().reset_index()
    assert all(per.groupby('regime').size()==60)
    per.groupby('regime').agg(n=('rep','size'),mean_TTL=('TTL','mean'),mean_immediate=('VAMP_Immediate','mean'),mean_sequential=('VAMP_Sequential','mean'),immediate_minus_TTL=('immediate_minus_TTL','mean'),sequential_minus_immediate=('sequential_minus_immediate','mean')).to_csv(a.out/'registry_by_regime.csv')
    q.groupby('policy')[['checks','early_checks','stale_checks','missed_invalid','abstain','wrong','correct','contamination']].mean().to_csv(a.out/'registry_allocation.csv')
    assert abs(per.immediate_minus_TTL.mean()-(-2.0861111111111112))<1e-10
    cal['delta']=(cal.joint-cal.invalid)**2-(cal.independent-cal.invalid)**2
    rng=np.random.default_rng(8627); b=[]
    for mode,g in cal.groupby('mode',sort=True):
        x=g.groupby(['regime','rep']).delta.mean()
        boot=np.zeros(20000)
        for _,h in x.groupby(level=0,sort=True):
            v=h.to_numpy(); assert len(v)==60
            boot+=rng.choice(v,(20000,len(v)),replace=True).mean(axis=1)/3
        lo,hi=np.quantile(boot,[.025,.975])
        b.append(dict(mode=mode,n_scenarios=180,delta=float(x.mean()),ci_lower=float(lo),ci_upper=float(hi)))
    pd.DataFrame(b).to_csv(a.out/'registry_brier_intervals.csv',index=False)
    e.groupby(['policy','checked']).agg(n=('semantic_correct','size'),correct=('semantic_correct','sum'),accuracy=('semantic_correct','mean'),task_loss=('loss','sum'),abstain=('status',lambda s:sum(s=='ABSTAIN'))).to_csv(a.out/'semantic_by_check.csv')
    out=dict(qualification='Exploratory archived-record diagnostics; no new inference, simulation, policy retuning, or confirmatory analyses.',
             source_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
             median_primary_delta=float(per.immediate_minus_TTL.median()),bootstrap_seed=8627,resamples=20000,
             semantic_sign_test_p=2*sum(math.comb(12,j) for j in range(5))/2**12)
    if a.historical:
        out['historical_sha256']=hashlib.sha256(a.historical.read_bytes()).hexdigest()
        assert out['historical_sha256']=='aff388d67be535ecd1103849ce6a456480bdde59d261289b54967ac781abd614'
        with zipfile.ZipFile(a.historical) as z:
            def read(s):
                match=[n for n in z.namelist() if n.replace('\\','/').endswith(s)]
                assert len(match)==1,(s,match)
                return z.read(match[0])
            rows=[json.loads(l) for l in read('E05_1C/runs.jsonl').splitlines() if l.strip()]
            assert len(rows)==96
            index={tuple(r['key']):r for r in rows}
            raw=json.loads(read('E05_1B/raw.json'))
            counts=dict(paired_calls=0,paired_items=0,same_choices=0,same_status=0,identical_choice_maps=0,identical_prompts=0,identical_llm_objects=0,alwaysverify_checks=0,reuse_checks=0,alternative_reuse=0,alternative_alwaysverify=0,alwaysverify_prompt_missing_verification=0,identical_parsed=0,identical_raw=0,decoded_choice_mismatches=0,observation_label_mismatches=0,prompt_label_mismatches=0,raw_parse_mismatches=0)
            for key,reuse in index.items():
                if key[-1]!='Reuse':continue
                av=index[(*key[:-1],'AlwaysVerify')]
                counts['paired_calls']+=1
                counts['paired_items']+=len(reuse['choices'])
                counts['same_choices']+=sum(av['choices'][i]==c for i,c in reuse['choices'].items())
                counts['same_status']+=sum(av['results'][i]==s for i,s in reuse['results'].items())
                counts['identical_choice_maps']+=int(av['choices']==reuse['choices'])
                counts['identical_prompts']+=int(av['prompt']==reuse['prompt'])
                counts['identical_llm_objects']+=int(av.get('llm')==reuse.get('llm'))
                counts['identical_parsed']+=int(av['llm']['parsed']==reuse['llm']['parsed'])
                counts['identical_raw']+=int(av['llm']['raw']==reuse['llm']['raw'])
                gold={v['id']:int(v['status']!='PASS') for v in raw[key[1]+'_new'] if v['option']=='H'}
                counts['observation_label_mismatches']+=sum(gold[i]!=v for i,v in av['observations'].items())
                lines=av['prompt'].splitlines()
                offsets=sorted((lines.index(i),i) for i in av['choices'])
                for j,(start,i) in enumerate(offsets):
                    stop=offsets[j+1][0] if j+1<len(offsets) else len(lines)
                    expected='Current verification of historical option: '+('FAIL' if av['observations'][i] else 'PASS')
                    counts['prompt_label_mismatches']+=int(not any(line.strip().endswith(expected) for line in lines[start:stop]))
                for rec in (reuse,av):
                    if rec['llm']['status']=='PASS':
                        try: same=json.loads(rec['llm']['raw'])==rec['llm']['parsed']
                        except (ValueError,TypeError): same=False
                        counts['raw_parse_mismatches']+=int(not same)
                for rec in (reuse,av):
                    for i,c in rec['choices'].items():
                        order=['H','A']; random.Random(i).shuffle(order)
                        decoded=dict(zip(['1','2'],order)).get((rec['llm']['parsed'] or {}).get(i),'ABSTAIN') if rec['llm']['status']=='PASS' else 'ABSTAIN'
                        counts['decoded_choice_mismatches']+=int(decoded!=c)
                counts['alwaysverify_checks']+=len(av['checks'])
                counts['reuse_checks']+=len(reuse['checks'])
                counts['alternative_reuse']+=sum(c=='A' for c in reuse['choices'].values())
                counts['alternative_alwaysverify']+=sum(c=='A' for c in av['choices'].values())
                counts['alwaysverify_prompt_missing_verification']+=int(av['prompt'].count('Current verification of historical option:')!=len(av['checks']))
            assert counts['paired_calls']==16 and counts['paired_items']==84
            out['E05_1C_anomaly']=counts
            # Reconstruct E05.3 allocation against the recorded states, not a generated scenario.
            protocol=json.loads(read('E05_3/protocol.json'))
            trajectories=[json.loads(l) for l in read('E05_3/runs.jsonl').splitlines() if l.strip()]
            assert len(trajectories)==108
            metrics=[]
            for tr in trajectories:
                initial, states=protocol['scenarios'][tr['rep']]
                mem=list(initial)
                m=dict(model=tr['model'],policy=tr['policy'],rep=tr['rep'],checks=0,useful=0,redundant=0,missed=0,missed_weight=0,early_checks=0,contamination=0)
                for step,scenario in zip(tr['steps'],states):
                    assert len(step['results'])==len(scenario['targets'])
                    invalid={i:mem[i]!=scenario['state'][i] for i in scenario['targets']}
                    checked=set(step['checks'])
                    assert checked.issubset(invalid)
                    m['checks']+=len(checked)
                    m['useful']+=sum(invalid[i] for i in checked)
                    m['redundant']+=sum(not invalid[i] for i in checked)
                    m['missed']+=sum(invalid[i] and i not in checked for i in invalid)
                    m['missed_weight']+=sum(w for i,w in zip(scenario['targets'],scenario['weights']) if invalid[i] and i not in checked)
                    m['early_checks']+=len(checked) if step['t']<8 else 0
                    if tr['policy']!='NoUpdate':
                        for i in checked:
                            assert int(step['evidence'][str(i)])==scenario['state'][i]
                            mem[i]=scenario['state'][i]
                    contamination=sum(v!=s for v,s in zip(mem,scenario['state']))
                    assert contamination==step['contamination']
                    m['contamination']+=contamination
                metrics.append(m)
            pd.DataFrame(metrics).groupby(['model','policy']).sum(numeric_only=True).drop(columns='rep').to_csv(a.out/'persistent_allocation.csv')
            # Comparison-level diagnostic of ordinary/adaptive violation frequency.
            matches=[n for n in z.namelist() if 'E01_4B/' in n and n.endswith('.csv')]
            for n in matches:
                import io
                data=pd.read_csv(io.BytesIO(z.read(n)))
                if {'correlation','ordinary_violations','adaptive_violations'}.issubset(data) and len(data)==1500:
                    data.assign(ordinary_failure=data.ordinary_violations>0,adaptive_failure=data.adaptive_violations>0).groupby('correlation').agg(n=('correlation','size'),ordinary_failure=('ordinary_failure','mean'),adaptive_failure=('adaptive_failure','mean')).to_csv(a.out/'complementarity_scenario_rates.csv')
                    break
    (a.out/'diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
