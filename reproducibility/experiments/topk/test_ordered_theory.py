import itertools
import json
import math
from pathlib import Path
import numpy as np
from ordered_joint_solver import exact_frontier,containment

rng=np.random.default_rng(20261013)
checked=0;robust_checks=0
for trial in range(60):
    n=8;k=2+(trial%2);R=3
    groups=[list(range(0,4)),list(range(4,8))]
    score=rng.normal(size=n)
    slopes=rng.uniform(.2,1.8,size=(R,2));bias=rng.normal(size=(R,2))
    weights=np.zeros((R,n))
    chains=[]
    for g,c in enumerate(groups):
        chains.append(sorted(c,key=lambda i:-score[i]))
        weights[:,c]=np.exp(slopes[:,g,None]*score[c]+bias[:,g,None])
    gates=rng.dirichlet(np.ones(R))
    f=exact_frontier(weights,gates,chains,k)
    for m in range(n+1):
        oracle=max(containment(weights,gates,c,k) for c in itertools.combinations(range(n),m))
        assert abs(oracle-f['probabilities'][m])<1e-10
        checked+=1
    # Posterior risk transfer, measured exactly on finite K-subset laws.
    subsets=list(itertools.combinations(range(n),k))
    p=np.array([containment(weights,gates,s,k) for s in subsets])
    qweights=weights*np.exp(rng.normal(scale=.15,size=(R,n)))
    q=np.array([containment(qweights,gates,s,k) for s in subsets])
    tv=.5*np.abs(p-q).sum()
    for m in range(k,n+1):
        choices=list(itertools.combinations(range(n),m))
        pv=np.array([containment(weights,gates,c,k) for c in choices])
        qv=np.array([containment(qweights,gates,c,k) for c in choices])
        assert pv[qv.argmax()]>=pv.max()-2*tv-1e-10
        robust_checks+=1

def matchings(items):
    if not items:yield ();return
    a=items[0]
    for b in items[1:]:
        rest=[i for i in items if i not in [a,b]]
        for tail in matchings(rest):yield ((a,b),)+tail
lower_checks=0
for n in [4,6,8]:
    mats=list(matchings(list(range(n))))
    choices=list(itertools.combinations(range(n),2))
    pay=np.array([[float(c in M)/(n/2) for c in choices] for M in mats])
    assert np.allclose(pay.mean(0),1/((n/2)*(n-1)))
    assert np.allclose(pay.mean(1),1/math.comb(n,2))
    lower_checks+=len(mats)*len(choices)

# Strictly positive mixture / CLIQUE gap: exhaustive graph checks at N=5.
N=5;edges=list(itertools.combinations(range(N),2));hardness_checks=0
for bits in range(1,1<<len(edges)):
    graph=[e for i,e in enumerate(edges) if (bits>>i)&1];M=len(graph);epsilon=1/(12*N*M)
    W=np.full((M,N),epsilon)
    for r,e in enumerate(graph):W[r,list(e)]=1.
    for m in [2,3,4]:
        s=math.comb(m,2)
        if s>M:continue
        choices=list(itertools.combinations(range(N),m))
        clique=any(sum(set(e)<=set(c) for e in graph)==s for c in choices)
        result=max(containment(W,np.ones(M)/M,c,2) for c in choices)>=(s-.5)/M
        assert result==clique
        hardness_checks+=1
report=dict(status='passed',exact_solver_budget_checks=checked,posterior_transfer_checks=robust_checks,
            matching_lower_bound_entries_checked=lower_checks,positive_mixture_graph_checks=hardness_checks,
            clarification='Finite enumeration supports implementations; general results require written proofs and independent review.')
(Path(__file__).parent/'ordered_theory_checks.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
