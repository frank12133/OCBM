"""Actual finite-population experiment for solver and calibration, not neural fitting."""
import csv
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from ordered_joint_solver import exact_frontier,containment,select_calibrated

HERE=Path(__file__).resolve().parent;OUT=HERE/'ordered_results';OUT.mkdir(exist_ok=True)
N=24;K=3;R=3;alpha=.1;ncal=2000;seeds=[1729,2026,31415,2718,57721,65537,104729,161803,8675309,999983]
protocol=dict(N=N,K=K,experts=R,groups=2,alpha=alpha,calibration_samples=ncal,seeds=seeds,
              posterior_logweight_noise=.15,source='Fully specified synthetic law; no fitted deep model',
              started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
subsets=list(itertools.combinations(range(N),K));rows=[]
gates=np.array([.3,.4,.3]);groups=[list(range(12)),list(range(12,24))]
score=np.tile(np.linspace(3,-3,12),2)
slopes=np.array([[1.3,.6],[.8,1.3],[1.1,1.1]])
bias=np.array([[.9,-.9],[-.8,.8],[0.,0.]])
W=np.concatenate([np.exp(slopes[:,g,None]*score[c]+bias[:,g,None]) for g,c in enumerate(groups)],axis=1)
true=exact_frontier(W,gates,groups,K)
p=np.array([containment(W,gates,s,K) for s in subsets]);assert np.isclose(p.sum(),1)
for seed in seeds:
    rng=np.random.default_rng(seed)
    qscore=score+rng.normal(scale=.15,size=N)
    V=np.concatenate([np.exp(slopes[:,g,None]*qscore[c]+bias[:,g,None]) for g,c in enumerate(groups)],axis=1)
    chains=[sorted(c,key=lambda i:-qscore[i]) for c in groups]
    learned=exact_frontier(V,gates,chains,K)
    q=np.array([containment(V,gates,s,K) for s in subsets])
    tv=float(.5*np.abs(p-q).sum());eta=float(np.sum(p*np.log(p/q)))
    winners=[subsets[i] for i in rng.choice(len(subsets),size=ncal,p=p)]
    m,gamma=select_calibrated(learned,winners,alpha,.05)
    target=1-alpha+2*tv+2*gamma
    candidates=np.flatnonzero(true['probabilities']>=target)
    bound=int(candidates[0]) if len(candidates) else N
    # Marginals computed from the same learned joint distribution; not trained separately.
    marginal=np.zeros(N)
    for s,prob in zip(subsets,q):marginal[list(s)]+=prob
    order=np.argsort(-marginal,kind='stable')
    for method,c in [('exact_ordered',learned['sets'][m]),('marginal_same_budget',tuple(order[:m]))]:
        prob=containment(W,gates,c,K)
        rows.append(dict(seed=seed,method=method,budget=m,retained=m/N,
                         exact_population_containment=prob,exact_population_miss=1-prob,
                         posterior_tv=tv,posterior_kl=eta,calibration_gamma=gamma,
                         robust_oracle_budget_bound=bound,budget_bound_nonvacuous=int(target<=1),
                         risk_target_satisfied=int(prob>=1-alpha),solver_states=learned['states']))
    # Check all population budget regret inequalities, independent of calibration event.
    for j,c in enumerate(learned['sets']):
        assert containment(W,gates,c,K)>=true['probabilities'][j]-2*tv-1e-10
with (OUT/'daily_seed_results.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
summary=[]
for method in ['exact_ordered','marginal_same_budget']:
    records=[r for r in rows if r['method']==method]
    for field in ['budget','retained','exact_population_containment','exact_population_miss']:
        v=np.array([r[field] for r in records]);summary.append(dict(method=method,metric=field,n=10,mean=float(v.mean()),std=float(v.std(ddof=1)),variance=float(v.var(ddof=1))))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
# Separately specified population illustrates low-budget regime dependence.
Wsep=np.concatenate([np.stack([np.exp(score[:12]+6),np.exp(score[:12]-6)]),
                      np.stack([np.exp(score[12:]-6),np.exp(score[12:]+6)])],axis=1)
sep=exact_frontier(Wsep,np.array([.5,.5]),groups,K)
ps=np.array([containment(Wsep,np.array([.5,.5]),s,K) for s in subsets])
ms=np.zeros(N)
for s,prob in zip(subsets,ps):ms[list(s)]+=prob
order=np.argsort(-ms,kind='stable')
curve=[dict(budget=m,joint_oracle=float(sep['probabilities'][m]),
            marginal_prefix=containment(Wsep,np.array([.5,.5]),tuple(order[:m]),K)) for m in range(N+1)]
with (OUT/'regime_separation_curve.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(curve[0]));writer.writeheader();writer.writerows(curve)
(OUT/'completion.json').write_text(json.dumps(dict(status='completed',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
    trials=10,neural_training=False,financial_results=False),indent=2),encoding='utf8')
print(json.dumps(summary,indent=2))
