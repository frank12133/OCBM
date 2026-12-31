from pathlib import Path
import sys,itertools,json
import numpy as np
root=Path(__file__).resolve().parents[2]
from scipy.optimize import linprog
rng=np.random.default_rng(20261215)
cases=checks=changed=positive=0
errors=[]
for n in range(3,9):
 for k in range(1,min(4,n-1)+1):
  S=list(itertools.combinations(range(n),k))
  A=np.array([[i in s for s in S] for i in range(n)],float)
  for mode in ['point','box','floor']:
   for rep in range(3):
    p=rng.dirichlet(np.full(len(S),.3))
    marg=A@p
    h=p*rng.uniform(0,.9,len(p))*(rng.random(len(p))<.4) if mode=='floor' else np.zeros_like(p)
    width=.12 if mode!='point' else 0
    lo=np.maximum(0,marg-width*rng.random(n))
    hi=np.minimum(1,marg+width*rng.random(n))
    r=1-h.sum()
    l=np.maximum(0,lo-A@h)
    u=np.minimum(r,hi-A@h)
    for m in range(k,n):
     cases+=1
     vals={}
     for D in itertools.combinations(range(n),n-m):
      hit=(A[list(D)].sum(0)==0).astype(float)
      v=hit@h+max(0,r-min(u[list(D)].sum(),k*r-l.sum()+l[list(D)].sum()))
      res=linprog(hit,A_ub=np.vstack([A,-A]),b_ub=np.r_[hi,-lo],A_eq=np.ones((1,len(p))),b_eq=[1],bounds=[(x,None) for x in h],method='highs')
      assert res.success
      errors.append(abs(res.fun-v))
      vals[D]=v
     if mode!='floor':
      opt=max(vals[tuple(sorted(np.argsort(x)[:n-m]))] for x in [l,u])
      assert abs(opt-max(vals.values()))<1e-8
     else:
      base=max(0,1-min(sum(sorted(hi)[:n-m]),k-sum(sorted(lo)[-m:])))
      assert max(vals.values())>=base-1e-8
      positive+=int(max(vals.values())>base+1e-8)
      changed+=int(max(vals.values())>max(vals[tuple(sorted(np.argsort(x)[:n-m]))] for x in [lo,hi])+1e-8)
assert max(errors)<1e-8
report=dict(cases=cases,actions=len(errors),max_error=float(max(errors)),floor_cases=cases//3,strict_gain=positive,beats_both=changed)
print(report)
Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2))
