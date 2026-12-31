from pathlib import Path
import math
import numpy as np,itertools,json,sys
root=Path(__file__).resolve().parents[2]
from scipy.stats import beta
def solve(A,l,u,h,m):
 r=1-h.sum()
 L=np.maximum(l-h@A,0)
 U=np.minimum(u-h@A,r)
 k=int(A[0].sum())
 def score(c):
  return h[(A[:,c].sum(1)==k)].sum()+max(0,r-min(U.sum()-U[c].sum(),k*r-L[c].sum()))
 active=np.flatnonzero(h>0)
 ordering=[np.argsort(-v,kind='stable') for v in (L,U)]
 cand=set()
 for j in range(min(len(active),int(math.comb(m,k)))+1):
  for chosen in itertools.combinations(active,j):
   mandatory=set(np.flatnonzero(A[list(chosen)].sum(0)))
   if len(mandatory)>m:continue
   for o in ordering:
    c=sorted(mandatory)+[i for i in o if i not in mandatory]
    cand.add(tuple(sorted(c[:m])))
 best=max(sorted(cand),key=lambda c:score(list(c)))
 v=score(list(best))
 assert abs(v-max(score(list(c)) for c in itertools.combinations(range(A.shape[1]),m)))<1e-10
 return float(v),list(map(int,best)),len(cand)
if __name__=='__main__':
 import math
 ranks=np.loadtxt(Path(__file__).with_name('support_ranks.csv'),delimiter=',',dtype=int)
 n=700
 A=np.array([[i in s for i in range(10)] for s in itertools.combinations(range(10),2)],float)
 a=np.zeros((len(ranks),10))
 a[np.arange(len(a))[:,None],ranks]=1
 count=a[:n].sum(0)
 z=.05/65
 def lower(b):return np.where(b>0,beta.ppf(z,b,n-b+1),0)
 l=lower(count);u=1-lower(n-count)
 h=lower(((a[:n]@A.T)==2).sum(0))
 res=dict(active=int(sum(h>0)),floor_mass=h.sum(),results=[])
 for m in [2,3,4,5]:
  hits=int((a[:n,:m].sum(1)==2).sum())
  row=[float(beta.ppf(.05/4,hits,n-hits+1))]
  for floors in [h*0,h]:
   v,c,num=solve(A,l,u,floors,m)
   row.append([v,c,num,float((a[n:,c].sum(1)==2).mean())])
  res['results'].append(row)
 print(res)
 Path(__file__).with_suffix('.json').write_text(json.dumps(res,indent=2))
