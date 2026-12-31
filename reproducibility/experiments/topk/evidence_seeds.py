from pair_features import *
P=fit(X[~test],Y[~test])
import torch,time
from torch import nn
torch.set_num_threads(2)
results=[]
for seed in [1729,2026,31415,2718,57721]:
 torch.manual_seed(seed)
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
 row=[-np.log(net[np.arange(len(net)),Y[test]]).mean()]
 marg=net@A
 for b in range(2,6):
  sets=list(itertools.combinations(range(10),b))
  B=np.array([[i in s and j in s for i,j in pairs] for s in sets],float)
  idx=np.array([sets.index(tuple(sorted(z))) for z in np.argsort(-marg,axis=1,kind='stable')[:,:b]])
  best=(net@B.T).argmax(1)
  skip=np.minimum(np.sort(net)[:,-b*(b-1)//2:].sum(1),np.sort(marg)[:,-b:].sum(1)/2)-(net*B[idx]).sum(1)<=.01
  ad=np.where(skip,idx,best)
  assert ((net*(B[best]-B[ad])).sum(1)<=.01000001).all()
  row.extend([100*B[z,Y[test]].mean() for z in [idx,best,ad]]+[100*skip.mean()])
 results.append(row)
 print(seed,np.round(row,4),flush=True)
np.savetxt(out/'seeds.csv',np.column_stack(([1729,2026,31415,2718,57721],results)),delimiter=',',header='seed,nll,'+','.join(k+str(b) for b in range(2,6) for k in ['marg','exact','adaptive','skip']),comments='')
print(np.round(np.mean(results,0),4),np.round(np.std(results,0,ddof=1),4))
