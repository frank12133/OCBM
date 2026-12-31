from pair_features import *
P=fit(X[~test],Y[~test])
marg=P@A
order=np.argsort(-marg,axis=1,kind='stable')
rankhits=np.take_along_axis(A[Y[test]],order,axis=1)
np.savetxt(Path(__file__).with_name('support_ranks.csv'),np.where(rankhits)[1].reshape(-1,2),delimiter=',',fmt='%d')
rng=np.random.default_rng(2026)
with (out/'evidence.csv').open('w',newline='') as file:
 c=csv.writer(file);c.writerow(['id','budget','marginal','exact','adaptive','skip','gap','loss'])
 for b in [2,3,4,5]:
  sets=list(itertools.combinations(range(10),b))
  B=np.array([[i in s and j in s for i,j in pairs] for s in sets],float)
  idx=np.array([sets.index(tuple(sorted(z))) for z in np.argsort(-marg,axis=1,kind='stable')[:,:b]])
  val=(P*B[idx]).sum(1)
  upper=np.minimum(np.sort(P)[:,-b*(b-1)//2:].sum(1),np.sort(marg)[:,-b:].sum(1)/2)
  skip=upper-val<=.01
  ad=idx.copy();ad[~skip]=(P[~skip]@B.T).argmax(1)
  scores=P@B.T;best=scores.argmax(1);gap=scores.max(1)-val;loss=scores.max(1)-scores[np.arange(len(ad)),ad]
  assert max(loss)<=.01000001 and np.all(scores.max(1)<=upper+1e-9)
  h=np.array([B[z,Y[test]] for z in [idx,best,ad]])
  d=h[1]-h[0]
  ci=np.quantile(d[rng.integers(len(d),size=(5000,len(d)))].mean(1),[.025,.975])
  print(b,h.mean(1),skip.mean(),loss.max(),ci,flush=True)
  c.writerows(zip(np.array(ids)[test],[b]*len(ad),*h,skip,gap,loss))

from collections import defaultdict
g=defaultdict(dict)
for folder in ['membership_benchmark','neural_benchmark']:
 for r in csv.DictReader(open(out.parent/folder/'frontiers.csv')):
  if float(r['fraction'])==.9 and r['model'] in ['Ordered_joint','Point_BCE','Point_List']:
   g[r['market'],r['model']][int(r['origin']),int(r['seed'])]=float(r['containment'])
res={}
for market in ['NASDAQ','SP500']:
 a=g[market,'Ordered_joint'];keys=sorted(a)
 for method in ['Point_BCE','Point_List']:
  v=g[market,method];assert sorted(v)==keys
  d=np.array([a[k]-v[k] for k in keys]).reshape(-1,5).mean(1)
  n=len(d)
  ix=(rng.integers(n,size=(5000,(n+9)//10,1))+np.arange(10))%n
  ci=np.quantile(d[ix.reshape(5000,-1)[:,:n]].mean(1),[.025,.975])
  res[market+method]=[d.mean(),*ci]
print(res)
(out/'paired.json').write_text(json.dumps(res,indent=2))
