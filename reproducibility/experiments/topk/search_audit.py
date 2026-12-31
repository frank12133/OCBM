from pair_features import *
P=fit(X[~test],Y[~test])
import torch,time
from torch import nn
torch.set_num_threads(2)
torch.manual_seed(2026)
x=torch.tensor(X,dtype=torch.float32)
y=torch.tensor(Y)
tr=torch.where(torch.tensor(~test))[0]
model=nn.Sequential(nn.Linear(21,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
opt=torch.optim.AdamW(model.parameters(),lr=.002)
for epoch in range(20):
 for ix in tr[torch.randperm(len(tr))].split(128):
  loss=nn.functional.cross_entropy(model(x[ix]).squeeze(-1),y[ix])
  opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():net=model(x[test]).squeeze(-1).double().softmax(1).numpy()
rng=np.random.default_rng(20261215)
summary={}
for name,prob in [('linear',P),('mlp',net)]:
 marg=prob@A
 print(name,-np.log(prob[np.arange(len(prob)),Y[test]]).mean())
 for b in [2,3,4,5]:
  sets=list(itertools.combinations(range(10),b))
  B=np.array([[i in s and j in s for i,j in pairs] for s in sets],float)
  index={s:i for i,s in enumerate(sets)}
  idx=np.array([index[tuple(sorted(z))] for z in np.argsort(-marg,axis=1,kind='stable')[:,:b]])
  def adaptive():
   val=(prob*B[idx]).sum(1)
   upper=np.minimum(np.sort(prob)[:,-b*(b-1)//2:].sum(1),np.sort(marg)[:,-b:].sum(1)/2)
   skip=upper-val<=.01
   ad=idx.copy();ad[~skip]=(prob[~skip]@B.T).argmax(1)
   return ad,skip
  def exact():return (prob@B.T).argmax(1)
  best=exact();ad,skip=adaptive()
  times=[]
  for j in range(31):
   line=[]
   for f in ([adaptive,exact] if j%2 else [exact,adaptive]):
    start=time.perf_counter();f();line.append((time.perf_counter()-start)*1000)
   times.append(line[::-1] if j%2 else line)
  gain=(prob*(B[best]-B[ad])).sum(1)
  assert gain.max()<=.01000001
  h=np.array([B[z,Y[test]] for z in [idx,best,ad]])
  d=h[1]-h[0]
  ci=np.quantile(d[rng.integers(len(d),size=(5000,len(d)))].mean(1),[.025,.975])
  a=h[0].astype(int)
  from scipy.stats import fisher_exact
  fish=fisher_exact([[a[:700].sum(),700-a[:700].sum()],[a[700:].sum(),711-a[700:].sum()]]).pvalue
  result=[*h.mean(1),*ci,skip.mean(),gain.max(),d[skip].sum(),int(skip.sum()),*np.median(times[1:],axis=0),a[:700].mean(),a[700:].mean(),fish]
  print(name,b,np.round(result,5).tolist(),flush=True)
  summary[name+str(b)]=result
(out/'search_audit.json').write_text(json.dumps(summary,default=float))
