"""Exact containment optimizer for supplied componentwise dominance chains."""
import itertools
import math
import numpy as np

def esp(weights,k):
    value=np.zeros(k+1);value[0]=1.
    for w in weights:
        value[1:]+=w*value[:-1].copy()
    return value

def containment(weights,gates,candidate,k):
    weights=np.asarray(weights,dtype=float);gates=np.asarray(gates,dtype=float)
    if len(candidate)<k:return 0.
    return float(sum(gates[r]*esp(weights[r,list(candidate)],k)[k]/esp(weights[r],k)[k] for r in range(len(gates))))

def exact_frontier(weights,gates,chains,k):
    weights=np.asarray(weights,dtype=float);gates=np.asarray(gates,dtype=float)
    r,n=weights.shape
    assert np.isfinite(weights).all() and (weights>0).all()
    assert (gates>=0).all() and np.isclose(gates.sum(),1)
    assert sorted(i for c in chains for i in c)==list(range(n))
    for c in chains:
        assert np.all(np.diff(weights[:,c],axis=1)<=1e-10), 'Invalid dominance chain certificate'
    normalizers=np.array([esp(w,k)[k] for w in weights])
    tables=[]
    for c in chains:
        table=np.zeros((r,len(c)+1,k+1));table[:,0,0]=1
        for j,i in enumerate(c):
            table[:,j+1]=table[:,j]
            table[:,j+1,1:]+=weights[:,i,None]*table[:,j,:-1]
        tables.append(table)
    values=np.full(n+1,-1.);best_counts=[None]*(n+1);states=0
    for counts in itertools.product(*(range(len(c)+1) for c in chains)):
        polynomial=np.zeros((r,k+1));polynomial[:,0]=1
        for table,count in zip(tables,counts):
            polynomial=np.array([np.convolve(polynomial[i],table[i,count])[:k+1] for i in range(r)])
        p=float(np.sum(gates*polynomial[:,k]/normalizers))
        m=sum(counts)
        if p>values[m]+1e-14 or (abs(p-values[m])<=1e-14 and (best_counts[m] is None or counts<best_counts[m])):
            values[m]=p;best_counts[m]=counts
        states+=1
    sets=[tuple(sorted(i for c,count in zip(chains,counts) for i in c[:count])) for counts in best_counts]
    return dict(probabilities=values,sets=sets,states=states,
                best_prefix_counts=best_counts,chain_count=len(chains),state_bound=math.prod(len(c)+1 for c in chains))

def select_calibrated(frontier,winner_sets,alpha,delta=.05):
    """IID held-out uniform risk test over all fixed-budget policies; nonnested OK."""
    n=len(winner_sets);N=len(frontier['sets'])-1
    # Full universe has analytically zero miss-risk and is the guaranteed fallback.
    gamma=math.sqrt(math.log(2*max(N,1)/delta)/(2*n))
    for m,c in enumerate(frontier['sets'][:-1]):
        selected=set(c);empirical=np.mean([not set(s)<=selected for s in winner_sets])
        if empirical+gamma<=alpha:return m,gamma
    return N,gamma
