import time,csv
import numpy as np
import torch
import nonfinancial_mlj as b
from fast_ordered_solver import prefixes,inclusion_marginals

torch.set_num_threads(1)
budgets=[4,5,6,7,8,32]
def exact(w,p,h,s,e,ms):
    chains=[sorted(np.flatnonzero((h==k)&~e),key=lambda i:(-s[i],i)) for k in [0,1]]
    return b.decode(w,p,chains,np.flatnonzero(e).tolist(),4,ms)

def bounds(w,p,h,s,e,ms):
    order=np.argsort(-inclusion_marginals(w,p,4),kind='stable')
    groups=[order[h[order]==k] for k in [0,1]]
    scale=p/prefixes(w,4)[:,-1,4]
    a,c=[prefixes(w[:,j],4) for j in groups]
    u,v=[prefixes(np.sort(w[:,j])[:,::-1],4) for j in groups]
    out={}
    for m in ms:
        i=np.arange(max(0,m-len(groups[1])),min(m,len(groups[0]))+1)
        lo=scale@np.sum(a[:,i]*c[:,m-i,::-1],axis=2)
        hi=scale@np.sum(u[:,i]*v[:,m-i,::-1],axis=2)
        out[m]=(lo[np.sum(h[order[:m]]==0)-i[0]],lo.max(),hi.max())
    return out

rows=[]
with torch.no_grad():
    for dataset in ['electricity','traffic']:
        x,_,(_,_,ids),_,_=b.prepare(dataset)
        x=torch.tensor(x)
        records=[]
        for seed in b.SEEDS:
            model=b.ExceptionDeepJointWinner(lookback=8,features=14,hidden=32,regimes=4)
            model.load_state_dict(torch.load(b.OUT/f'{dataset}_exceptions2_{seed}.pt',map_location='cpu',weights_only=True))
            model.eval()
            for batch in np.array_split(ids,int(np.ceil(len(ids)/64))):
                o=model.forward_certified(x[batch])
                lw,lg,g,q,em=[o[k] for k in ['log_weights','gate_logits','groups','common_score','exception_mask']]
                records.extend(zip(torch.exp(lw.double()).numpy(),lg.double().softmax(-1).numpy(),g.numpy(),q.numpy(),em.numpy()))
        data={m:[] for m in budgets}
        for r in records:
            sol=exact(*r,budgets)
            for m,(f,l,u) in bounds(*r,budgets).items():
                v=sol[m][0]
                assert f<=l+1e-10 and l<=v+1e-10 and v<=u+1e-10
                data[m].append([max(0,u-f),max(0,v-f)])
        for m in budgets:
            a,g=np.array(data[m]).T
            row=[dataset,m,len(a),a.mean(),g.mean(),*(int(sum(a<=t)) for t in [.01,.001,.0001,.000001])]
            print(row,flush=True)
            rows.append(row)
        sample=[records[i] for i in np.linspace(0,len(records)-1,128,dtype=int)]
        for m in [4,8,32]:
            times=[[],[]]
            for j in range(12):
                for k in [j%2,1-j%2]:
                    func=[exact,bounds][k]
                    start=time.perf_counter()
                    for r in sample:func(*r,[m])
                    times[k].append(1000*(time.perf_counter()-start)/len(sample))
            med=[float(np.median(t[2:])) for t in times]
            print(dataset,m,med,flush=True)
            rows[budgets.index(m)-len(budgets)].extend(med)
with (b.OUT/'certificate_audit.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('dataset,m,n,mean_bound,mean_gain,pass_1pp,pass_01pp,pass_001pp,pass_1ppm,exact_ms,bounds_ms'.split(','))
    for row in rows:writer.writerow(row+['']*(11-len(row)))
