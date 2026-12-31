"""Vectorized two-chain optimizer; the general reference solver is unchanged."""
import time
import numpy as np

def prefixes(w,k):
    w=np.asarray(w,dtype=np.float64)
    r,n=w.shape
    a=np.zeros((r,n+1,k+1));a[:,:,0]=1
    for j in range(1,k+1):
        a[:,1:,j]=np.cumsum(w*a[:,:-1,j-1],axis=1)
    return a

def exact_two_chains(w,pi,chains,k,materialize=True):
    start=time.perf_counter();w=np.asarray(w,dtype=np.float64);pi=np.asarray(pi,dtype=np.float64)
    r,n=w.shape
    assert len(chains)==2 and sorted(i for c in chains for i in c)==list(range(n))
    assert np.isfinite(w).all() and (w>0).all() and np.isclose(pi.sum(),1) and (pi>=0).all()
    for c in chains: assert (np.diff(w[:,c],axis=1)<=1e-10).all()
    a,b=[prefixes(w[:,c],k) for c in chains]
    den=prefixes(w,k)[:,-1,k]
    grid=np.zeros((a.shape[1],b.shape[1]))
    for j in range(r): grid+=(pi[j]/den[j])*(a[j]@b[j,:,::-1].T)
    values=np.zeros(n+1);counts=[]
    for m in range(n+1):
        ii=np.arange(max(0,m-len(chains[1])),min(m,len(chains[0]))+1)
        vv=grid[ii,m-ii]
        best=vv.max();chosen=int(ii[np.flatnonzero(vv>=best-1e-14)[0]])
        counts.append((chosen,m-chosen));values[m]=grid[chosen,m-chosen]
    sets=[tuple(sorted(chains[0][:i]+chains[1][:j])) for i,j in counts] if materialize else None
    return dict(probabilities=values,sets=sets,best_prefix_counts=counts,
                states=int(grid.size),seconds=time.perf_counter()-start)

def inclusion_marginals(w,pi,k):
    w=np.asarray(w,dtype=np.float64);pre=prefixes(w,k);suf=prefixes(w[:,::-1],k)
    n=w.shape[1]
    leave=np.zeros(w.shape)
    for j in range(k): leave+=pre[:,:n,j]*suf[:,n-1::-1,k-1-j]
    marg=np.sum(np.asarray(pi)[:,None]*w*leave/pre[:,-1,k,None],axis=0)
    assert np.isfinite(marg).all() and np.isclose(marg.sum(),k,rtol=1e-8,atol=1e-8)
    return marg

if __name__=='__main__':
    from ordered_joint_solver import exact_frontier
    import itertools,json
    rng=np.random.default_rng(60914);checks=0
    for n in range(6,15):
        chains=[list(range(n//2)),list(range(n//2,n))]
        for k in [2,3]:
            w=np.concatenate([np.sort(np.exp(rng.normal(size=(4,len(c)))),axis=1)[:,::-1] for c in chains],axis=1)
            pi=rng.dirichlet(np.ones(4));a=exact_frontier(w,pi,chains,k);b=exact_two_chains(w,pi,chains,k)
            assert np.allclose(a['probabilities'],b['probabilities'],atol=1e-10)
            marg=inclusion_marginals(w,pi,k);exact=np.zeros(n)
            for s in itertools.combinations(range(n),k):
                p=sum(pi[j]*np.prod(w[j,list(s)])/prefixes(w,k)[j,-1,k] for j in range(4));exact[list(s)]+=p
            assert np.allclose(marg,exact,atol=1e-10);checks+=n+1
    print(json.dumps(dict(status='passed',budget_comparisons=checks,marginal_enumeration_cases=18)))
