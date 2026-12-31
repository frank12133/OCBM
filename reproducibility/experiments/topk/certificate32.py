import nonfinancial_mlj as b
import numpy as np
import torch
import csv
from fast_ordered_solver import prefixes,inclusion_marginals

torch.set_num_threads(2)
rows=[]
with torch.no_grad():
 for dataset in ['electricity','traffic']:
  x,y,(_,_,ids),t,meta=b.prepare(dataset)
  x=torch.tensor(x)
  for name,cls in [('ordered',b.OrderedDeepJointWinner),('exceptions2',b.ExceptionDeepJointWinner)]:
   data=[]
   for seed in b.SEEDS:
    model=cls(lookback=8,features=14,hidden=32,regimes=4)
    model.load_state_dict(torch.load(b.OUT/f'{dataset}_{name}_{seed}.pt',map_location='cpu',weights_only=True))
    model.eval()
    for batch in np.array_split(ids,int(np.ceil(len(ids)/64))):
     if name=='ordered':
      lw,lg,_,g,q=model.forward_with_certificate(x[batch])
      em=torch.zeros_like(g,dtype=torch.bool)
     else:
      o=model.forward_certified(x[batch])
      lw,lg,g,q,em=[o[k] for k in ['log_weights','gate_logits','groups','common_score','exception_mask']]
     for w,p,h,s,e in zip(torch.exp(lw.double()).numpy(),lg.double().softmax(-1).numpy(),g.numpy(),q.numpy(),em.numpy()):
      chains=[sorted(np.flatnonzero((h==k)&~e),key=lambda i:(-s[i],i)) for k in [0,1]]
      v=b.decode(w,p,chains,np.flatnonzero(e).tolist(),4,[32])[32][0]
      order=np.argsort(-inclusion_marginals(w,p,4),kind='stable')
      groups=[order[h[order]==k] for k in [0,1]]
      assert sum(map(len,groups))==64
      i=np.arange(max(0,32-len(groups[1])),min(32,len(groups[0]))+1)
      scale=p/prefixes(w,4)[:,-1,4]
      def scores(upper):
       a,c=[prefixes(np.sort(w[:,j])[:,::-1] if upper else w[:,j],4) for j in groups]
       return scale@np.sum(a[:,i]*c[:,32-i,::-1],axis=2)
      lower=scores(False)
      l,u=lower.max(),scores(True).max()
      f=lower[np.sum(h[order[:32]]==0)-i[0]]
      assert f<=l+1e-10 and l<=v+1e-10 and v<=u+1e-10
      data.append([max(0,u-l),max(0,u-f),v-f])
   a=np.array(data)
   row=[dataset,name,len(a),a[:,0].mean(),np.quantile(a[:,0],.95),a[:,0].max(),a[:,1].mean(),np.mean(a[:,1]<=.01),a[:,2].mean()]
   print(row,flush=True)
   rows.append(row)
with (b.OUT/'certificate32.csv').open('w',newline='') as file:
 writer=csv.writer(file)
 writer.writerow('dataset,model,n,mean_g,p95_g,max_g,mean_bound_marginal,frac_le_01,mean_exact_gain'.split(','))
 writer.writerows(rows)
