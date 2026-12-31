"""Post-inspection, label-side diagnostics; never trains or retunes a predictor."""
import csv, hashlib, json, math, platform
from pathlib import Path
import numpy as np
from audit_data import load_market
from run_experiment import features, top_indices

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE/'neural_benchmark/controls_frontiers.csv'
OUT=HERE/'volatility_v10'
MARKETS=['NASDAQ','SP500']; TARGETS=['raw_winner','raw_loser','scaled_winner','scaled_loser']

def run():
    OUT.mkdir(exist_ok=True); rows=[]; summary={}
    with ARCHIVE.open(newline='',encoding='utf8') as f:
        original={(r['market'],int(r['origin'])):r for r in csv.DictReader(f) if r['model']=='Volatility20' and float(r['fraction'])==.9}
    for market in MARKETS:
        p,v,(b0,b1),_=load_market(market);core=v[:b0].all(0);p,v=p[:,core],v[:,core];x,e,_=features(p,v)
        good=x[35:b0,:,9];positive=good[np.isfinite(good)&(good>0)]
        floor=max(1e-8,float(np.quantile(positive,.01)))
        origins=[]
        for t in range(b1,len(p)-1):
            eligible=np.flatnonzero(e[t-15:t+1].all(0))
            if len(eligible)<10 or not v[t+1,eligible].all():continue
            n=len(eligible); m=math.ceil(.9*n); q=math.ceil(.25*n)
            sig=x[t,eligible,9]; order=top_indices(sig,n); c=order[:m]; hi=order[:q]
            raw=p[t+1,eligible]/p[t,eligible]-1; z=raw/np.maximum(sig,floor)
            orig=original[market,t]; assert int(orig['candidate_size'])==m
            origins.append(t)
            for target,scores in zip(TARGETS,[raw,-raw,z,-z]):
                ids=top_indices(scores,10); contained=int(np.isin(ids,c).all()); recall=float(np.isin(ids,c).mean())
                if target=='raw_winner':assert contained==int(orig['containment']) and np.isclose(recall,float(orig['recall']))
                rows.append(dict(market=market,origin=t,target=target,n=n,m=m,q=q,contained=contained,recall=recall,
                    high_vol_share=float(np.isin(ids,hi).mean()),uniform_high_vol_share=q/n,
                    uniform_containment=math.prod((m-j)/(n-j) for j in range(10)),floor_bound_fraction=float((sig<floor).mean())))
        assert set(origins)=={t for ma,t in original if ma==market}
        summary[market]=dict(n_origins=len(origins),floor=floor,targets={})
        for target in TARGETS:
            rr=[r for r in rows if r['market']==market and r['target']==target]
            blocks=np.array_split(np.arange(len(rr)),3)
            summary[market]['targets'][target]={k:float(np.mean([r[k] for r in rr])) for k in ['contained','recall','high_vol_share','uniform_high_vol_share','uniform_containment','floor_bound_fraction']}
            summary[market]['targets'][target]['contained_by_fixed_thirds']=[float(np.mean([rr[j]['contained'] for j in block])) for block in blocks]
    with (OUT/'origins.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    record=dict(status='complete',scope='post-inspection diagnostic on already inspected test origins; alternative targets, not causal estimates',
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),archived_frontiers_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        python=platform.python_version(),numpy=np.__version__,rows=len(rows),markets=summary)
    (OUT/'summary.json').write_text(json.dumps(record,indent=2),encoding='utf8');print(json.dumps(record,indent=2))

if __name__=='__main__':run()
