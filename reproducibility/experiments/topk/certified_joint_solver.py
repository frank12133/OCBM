"""Model-level lower/upper certificates and exception-parameterized exact search."""
import itertools,math
import numpy as np
from fast_ordered_solver import prefixes,inclusion_marginals

def prefix_grid(w,pi,chains,k):
    """Two arbitrary ordered groups; no common-order assumption is imposed."""
    a,b=[prefixes(w[:,c],k) for c in chains]
    z=prefixes(w,k)[:,-1,k];grid=np.zeros((a.shape[1],b.shape[1]))
    for r in range(len(pi)):grid+=pi[r]*(a[r]@b[r,:,::-1].T)/z[r]
    return grid

def certified_frontier(w,pi,groups,k):
    w=np.asarray(w,dtype=float);pi=np.asarray(pi,dtype=float)
    r,n=w.shape
    assert len(groups)==2 and sorted(i for g in groups for i in g)==list(range(n))
    assert np.isfinite(w).all() and (w>0).all() and (pi>=0).all() and np.isclose(pi.sum(),1)
    marginal=inclusion_marginals(w,pi,k)
    chains=[sorted(g,key=lambda i:(-marginal[i],i)) for g in groups]
    lowergrid=prefix_grid(w,pi,chains,k)
    uppergrid=np.zeros_like(lowergrid)
    for j in range(r):
        own=[sorted(g,key=lambda i:(-w[j,i],i)) for g in groups]
        uppergrid+=pi[j]*prefix_grid(w[j:j+1],np.ones(1),own,k)
    lower=[];upper=[];sets=[]
    for m in range(n+1):
        ii=np.arange(max(0,m-len(chains[1])),min(m,len(chains[0]))+1)
        values=lowergrid[ii,m-ii];a=int(ii[np.argmax(values)]);b=m-a
        lower.append(float(lowergrid[a,b]));upper.append(float(uppergrid[ii,m-ii].max()))
        sets.append(tuple(sorted(chains[0][:a]+chains[1][:b])))
    return dict(lower=np.array(lower),upper=np.array(upper),gap=np.maximum(0,np.array(upper)-lower),sets=sets,chains=chains,marginals=marginal)

def minimum_exception_certificate(w,groups):
    """Longest dominance chain in each prescribed group; all other tokens are exceptions."""
    w=np.asarray(w);r,n=w.shape;chains=[];exceptions=[]
    for group in groups:
        order=sorted(group,key=lambda i:tuple(-float(w[j,i]) for j in range(r))+(i,))
        if not order:chains.append([]);continue
        length=[1]*len(order);parent=[-1]*len(order)
        for b in range(len(order)):
            for a in range(b):
                if np.all(w[:,order[a]]>=w[:,order[b]]) and length[a]+1>length[b]:length[b]=length[a]+1;parent[b]=a
        end=max(range(len(order)),key=lambda j:length[j]);chain=[]
        while end>=0:chain.append(order[end]);end=parent[end]
        chain=chain[::-1];chains.append(chain);exceptions.extend(i for i in group if i not in chain)
    return chains,sorted(exceptions)

def exception_frontier(w,pi,groups,k,max_exceptions=16):
    w=np.asarray(w,dtype=float);pi=np.asarray(pi,dtype=float);r,n=w.shape
    chains,exceptions=minimum_exception_certificate(w,groups);d=len(exceptions)
    if d>max_exceptions:raise ValueError(f'Exception count {d} exceeds explicit resource limit {max_exceptions}')
    tables=[prefixes(w[:,c],k) for c in chains];den=prefixes(w,k)[:,-1,k]
    ep=np.zeros((1<<d,r,k+1));ep[:,:,0]=1
    for mask in range(1,1<<d):
        bit=mask&-mask;j=bit.bit_length()-1;prev=mask^bit
        ep[mask]=ep[prev];ep[mask,:,1:]+=w[:,exceptions[j],None]*ep[prev,:,:-1]
    best=np.full(n+1,-1.);chosen=[None]*(n+1);states=0
    for mask in range(1<<d):
        exc_count=mask.bit_count()
        for counts in itertools.product(*(range(len(c)+1) for c in chains)):
            pol=ep[mask].copy()
            for table,count in zip(tables,counts):pol=np.array([np.convolve(pol[j],table[j,count])[:k+1] for j in range(r)])
            value=float(np.sum(pi*pol[:,k]/den));m=exc_count+sum(counts);states+=1
            if value>best[m]:best[m]=value;chosen[m]=(mask,counts)
    sets=[tuple(sorted(tuple(exceptions[j] for j in range(d) if mask>>j&1)+tuple(i for chain,count in zip(chains,counts) for i in chain[:count]))) for mask,counts in chosen]
    return dict(probabilities=best,sets=sets,exceptions=exceptions,core_chains=chains,states=states)

def binomial_pvalue(misses,n,alpha):
    # Upper-risk null: r >= alpha; a low miss count is evidence of safety.
    return sum(math.comb(n,j)*alpha**j*(1-alpha)**(n-j) for j in range(misses+1))

def choose_binomial(counts,n,alpha=.1,zeta=.05,mode='bonferroni'):
    """Budgets in increasing order, excluding an analytically safe full-set fallback."""
    h=len(counts);p=np.array([binomial_pvalue(int(k),n,alpha) for k in counts])
    if mode=='bonferroni':passing=np.flatnonzero(p<=zeta/h);index=int(passing[0]) if len(passing) else h
    elif mode=='fixed_sequence':
        index=h
        for j in range(h-1,-1,-1):
            if p[j]>zeta:break
            index=j
    else:raise ValueError(mode)
    return index,p
