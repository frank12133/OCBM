"""Independent finite-distribution checks; these are not general proof certification."""
from pathlib import Path
import itertools,json,math,time
import numpy as np
from certified_joint_solver import certified_frontier,exception_frontier,binomial_pvalue
from fast_ordered_solver import prefixes

OUT=Path(__file__).parent/'theory_v7';OUT.mkdir(exist_ok=True)
rng=np.random.default_rng(20261020);counts=dict(moment_identities=0,parity_sharpness=0,certificate_budgets=0,exception_budgets=0,contrast_bounds=0,quadratic_support=0,fwer_laws=0)

def subset_law(w,pi,k):
    n=w.shape[1];p=np.zeros(1<<n);z=prefixes(w,k)[:,-1,k]
    for s in itertools.combinations(range(n),k):p[sum(1<<i for i in s)]=np.sum(pi*np.prod(w[:,list(s)],axis=1)/z)
    assert np.isclose(p.sum(),1);return p
def zeta(p,n):
    f=p.copy()
    for j in range(n):
        view=f.reshape(-1,1<<(j+1));view[:,1<<j:]+=view[:,:1<<j]
    return f
def moment(p,a):return sum(v for mask,v in enumerate(p) if mask&a==a)

# Exact budget-dependent moment order, including strictly positive parity examples.
for n in range(4,9):
    for k in range(1,n):
        masks=np.array([mask for mask in range(1<<n) if mask.bit_count()==k]);p=np.zeros(1<<n);p[masks]=rng.dirichlet(np.ones(len(masks)));f=zeta(p,n)
        for m in range(k,n):
            q=min(k,n-m)
            for c in range(1<<n):
                if c.bit_count()!=m:continue
                d=((1<<n)-1)^c;value=0.;a=d
                while True:
                    if a.bit_count()<=q:value+=(-1)**a.bit_count()*moment(p,a)
                    if a==0:break
                    a=(a-1)&d
                assert abs(value-f[c])<1e-11;counts['moment_identities']+=1
            # q pairs, K-q fixed winners, L-q excluded dummy labels.
            even=np.zeros(1<<n);odd=np.zeros(1<<n);fixed=list(range(2*q,2*q+k-q))
            for choices in itertools.product([0,1],repeat=q):
                mask=sum(1<<(2*j+bit) for j,bit in enumerate(choices))+sum(1<<i for i in fixed)
                (even if sum(choices)%2==0 else odd)[mask]+=2.**(1-q)
            smooth=.1*p;even=.9*even+smooth;odd=.9*odd+smooth
            for j in range(q):
                for a in itertools.combinations(range(n),j):assert abs(moment(even,sum(1<<i for i in a))-moment(odd,sum(1<<i for i in a)))<1e-10
            excluded=[2*j+1 for j in range(q)]+list(range(k+q,k+n-m))
            c=((1<<n)-1)^sum(1<<i for i in excluded)
            assert c.bit_count()==m
            assert abs(abs(zeta(even,n)[c]-zeta(odd,n)[c])-.9*2.**(1-q))<1e-10
            counts['parity_sharpness']+=1

rows=[]
for trial in range(100):
    n=10;k=2+trial%2;r=3;groups=[list(range(5)),list(range(5,10))]
    score=np.tile(np.linspace(2,-2,5),2);noise=[0,.1,.3,.6,1][trial%5]
    slopes=rng.uniform(.5,1.5,(r,2));w=np.exp(np.concatenate([slopes[:,g,None]*score[c]+rng.normal(0,noise,(r,len(c))) for g,c in enumerate(groups)],axis=1));pi=rng.dirichlet(np.ones(r))
    p=subset_law(w,pi,k);f=zeta(p,n);sizes=np.array([mask.bit_count() for mask in range(1<<n)])
    optimum=np.array([f[sizes==m].max() for m in range(n+1)])
    cert=certified_frontier(w,pi,groups,k);order=np.argsort(-cert['marginals'],kind='stable')
    for m in range(n+1):
        assert cert['lower'][m]<=optimum[m]+1e-10 and optimum[m]<=cert['upper'][m]+1e-10
        marginal_mask=sum(1<<int(i) for i in order[:m]);assert cert['lower'][m]>=f[marginal_mask]-1e-10
        counts['certificate_budgets']+=1
        true=rng.dirichlet(np.ones(math.comb(n,k)));pp=np.zeros(1<<n);pp[sizes==k]=true;fp=zeta(pp,n)
        error=fp[sizes==m]-f[sizes==m];osc=error.max()-error.min();c=sum(1<<i for i in cert['sets'][m])
        assert fp[sizes==m].max()-fp[c]<=cert['gap'][m]+osc+1e-10;counts['contrast_bounds']+=1
    if noise==0:assert np.allclose(cert['gap'],0,atol=1e-10)
    # Model-level near-order factor is checked against all subsets.
    loss=0
    for j in range(r):
        dj=0
        for chain in cert['chains']:
            lw=np.log(w[j,chain]);dj=max(dj,max((lw[b]-lw[a] for a in range(len(lw)) for b in range(a+1,len(lw))),default=0))
        loss=max(loss,dj)
    assert np.all(cert['lower']>=np.exp(-k*loss)*optimum-1e-10)
    rows.append(dict(trial=trial,noise=noise,budget=6,lower=float(cert['lower'][6]),optimum=float(optimum[6]),upper=float(cert['upper'][6]),gap=float(cert['gap'][6])))

# Exception search against independent all-subset population maximization.
for trial in range(60):
    n=10;k=2+trial%2;r=3;groups=[list(range(5)),list(range(5,10))]
    w=np.tile(np.exp(np.tile(np.linspace(2,-2,5),2)),(r,1));w[:,-2:]=np.exp(rng.normal(size=(r,2)));pi=rng.dirichlet(np.ones(r))
    p=subset_law(w,pi,k);f=zeta(p,n);sol=exception_frontier(w,pi,groups,k,max_exceptions=4)
    assert len(sol['exceptions'])<=2
    for m in range(n+1):assert abs(sol['probabilities'][m]-max(v for mask,v in enumerate(f) if mask.bit_count()==m))<1e-10;counts['exception_budgets']+=1

# K=2 fixed-rank supporting-score identity at actual global maxima.
for trial in range(100):
    n=9;r=2+trial%3;k=2;w=np.exp(rng.normal(size=(r,n)));pi=rng.dirichlet(np.ones(r));lam=pi/prefixes(w,k)[:,-1,k]
    f=zeta(subset_law(w,pi,k),n)
    for m in range(2,n):
        mask=max((j for j in range(1<<n) if j.bit_count()==m),key=lambda j:f[j]);c=[i for i in range(n) if mask>>i&1]
        s=w[:,c].sum(1);score=np.sum(lam[:,None]*(2*w*s[:,None]-w*w),axis=0)
        chosen=np.argsort(-score,kind='stable')[:m];assert abs(f[sum(1<<int(i) for i in chosen)]-f[mask])<1e-10;counts['quadratic_support']+=1

# Exact joint-history enumeration: dependent, nonnested two-policy losses.
n=8;alpha=.4;zeta_level=.1;patterns=np.array([[0,0],[0,1],[1,0],[1,1]])
hist=np.array(list(itertools.product(range(4),repeat=n)),dtype=np.int8);misses=patterns[hist].sum(1)
pvalues=np.array([[binomial_pvalue(int(k),n,alpha) for k in row] for row in misses]);bonf=pvalues<=zeta_level/2
sequence=np.column_stack([pvalues[:,0]<=zeta_level,(pvalues[:,0]<=zeta_level)&(pvalues[:,1]<=zeta_level)])
for trial in range(30):
    law=rng.dirichlet(np.ones(4));risk=law@patterns;null=risk>=alpha;prob=np.prod(law[hist],axis=1)
    for accepted in [bonf,sequence]:assert prob[np.any(accepted[:,null],axis=1)].sum()<=zeta_level+1e-10
    counts['fwer_laws']+=1

report=dict(status='passed',checks=counts,scope='Finite computations support implementations and examples; written proofs and independent review remain essential.',
    posterior_laws='Synthetic; not financial validation',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(OUT/'checks.json').write_text(json.dumps(report,indent=2));(OUT/'certificate_trials.json').write_text(json.dumps(rows,indent=2));print(json.dumps(report,indent=2))
