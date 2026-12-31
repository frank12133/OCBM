"""Post-inspection diagnostic controls, with immutable neural records retained."""
from pathlib import Path
import csv,json,hashlib,time,math
import numpy as np
from audit_data import load_market
from run_experiment import features,fit_forecaster,top_indices,conformal_quantile,rank_ic

HERE=Path(__file__).resolve().parent;OUT=HERE/'neural_benchmark'
source=json.loads((OUT/'completion.json').read_text());fractions=[.1,.2,.4,.6,.8,.9,1.];K=10;L=16
rows=[];daily=[];cases=[]
for market in ['NASDAQ','SP500']:
    p,v,(b0,b1),_=load_market(market);core=v[:b0].all(0);p,v=p[:,core],v[:,core]
    x,e,_=features(p,v);y=np.full(p.shape,np.nan);y[:-1]=p[1:]/p[:-1]-1
    eligible=np.zeros(e.shape,bool)
    for t in range(35,len(p)-1):eligible[t]=e[t-L+1:t+1].all(0)
    mid=b0+(b1-b0)//2
    cal=[t for t in range(mid,b1-1) if eligible[t].sum()>=K and v[t+1,eligible[t]].all()]
    test=[t for t in range(b1,len(p)-1) if eligible[t].sum()>=K and v[t+1,eligible[t]].all()]
    check=next(c for c in source['cases'] if c['market']==market)
    assert len(cal)==check['calibration_days'] and len(test)==check['test_days']
    ridge,_=fit_forecaster(x,y,np.arange(35,b0-1),'ridge',{'ridge_penalty':.01,'bootstrap_seeds':[]})
    for name,scores in [('Volatility20',x[:,:,9]),('Momentum20',x[:,:,7]),('Ridge',ridge)]:
        misses=[];ranks=[]
        for frac in fractions:
            hits=[]
            for t in cal:
                u=np.flatnonzero(eligible[t]);order=top_indices(scores[t,u],len(u));truth=top_indices(y[t,u],K)
                hits.append(set(truth)<=set(order[:math.ceil(frac*len(u))]))
            misses.append(1-np.mean(hits))
        gamma=math.sqrt(math.log(2*len(fractions)/.05)/(2*len(cal)))
        selected=next(f for f,r in zip(fractions,misses) if f==1 or r+gamma<=.1)
        for t in cal:
            u=np.flatnonzero(eligible[t]);order=top_indices(scores[t,u],len(u));rank=np.empty(len(u),int);rank[order]=np.arange(1,len(u)+1)
            ranks.append(float(rank[top_indices(y[t,u],K)].max()/len(u)))
        rankcut=conformal_quantile(ranks,.1)
        for t in test:
            u=np.flatnonzero(eligible[t]);nu=len(u);score=scores[t,u];order=top_indices(score,nu);truth=top_indices(y[t,u],K);ic=rank_ic(score,y[t,u])
            for frac in fractions:
                m=math.ceil(frac*nu);c=order[:m]
                rows.append(dict(market=market,model=name,seed='deterministic',origin=t,fraction=frac,candidate_size=m,
                    retained=m/nu,containment=int(set(truth)<=set(c)),recall=len(set(truth)&set(c))/K,rankic=ic))
            for policy in ['independent_fraction_test','max_winner_rank']:
                m=math.ceil(selected*nu) if policy=='independent_fraction_test' else nu if not np.isfinite(rankcut) else min(nu,max(K,math.ceil(rankcut*nu)))
                c=order[:m]
                daily.append(dict(market=market,model=name,seed='deterministic',origin=t,policy=policy,universe=nu,candidate_size=m,
                    retained=m/nu,containment=int(set(truth)<=set(c)),recall=len(set(truth)&set(c))/K,rankic=ic))
        cases.append(dict(market=market,model=name,selected_fraction=selected,test_days=len(test),calibration_days=len(cal)))
for name,data in [('controls_frontiers.csv',rows),('controls_daily.csv',daily)]:
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
report=dict(status='completed',cases=cases,selection='Added after observing neural results; exploratory mechanism checks, no tuned parameters.',
    finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/'controls_completion.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
