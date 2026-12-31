"""Matched learning and decoding on real electricity/traffic shortlisting tasks."""
from pathlib import Path
import csv, hashlib, itertools, json, math, time
import numpy as np
import torch
from torch.nn import functional as F
from deep_joint_model import DeepJointWinner, OrderedDeepJointWinner, subset_log_probability
from exception_deep_joint import ExceptionDeepJointWinner
from fast_ordered_solver import prefixes, inclusion_marginals

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / 'nonfinancial_mlj_v9'
SEEDS = [1729, 2026, 31415, 2718, 57721]
N, K, LOOK, STRIDE, EPOCHS, BATCH = 64, 4, 8, 5, 8, 64
BUDGETS = [8, 16, 24, 32, 48, 56, 64]
MODELS = ['point_bce', 'ordered', 'exceptions2']

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(name):
    p = ROOT / f'data/timeseries/{name}/{name}.csv'
    with p.open(encoding='utf8', newline='') as f:
        fields = next(csv.reader(f))
    col = 1 + np.arange(N) * (len(fields)-1)//N
    raw = np.loadtxt(p, delimiter=',', skiprows=1, usecols=col)
    dates = np.loadtxt(p, delimiter=',', skiprows=1, usecols=0, dtype='U32')
    tlen = len(raw); train_end, val_end = int(.7*tlen), int(.8*tlen)
    assert fields[0]=='date' and np.isfinite(raw).all() and np.all(np.diff(col)>0)
    daily = np.zeros_like(raw); daily[24:] = raw[24:]-raw[:-24]
    scale = np.sqrt((daily[24:train_end]**2).mean(0)); scale[scale < 1e-12] = 1
    res = daily/scale; absolute = np.abs(res)
    mean = raw[:train_end].mean(0); sd = raw[:train_end].std(0); sd[sd<1e-12] = 1
    diff = np.zeros_like(raw); diff[1:] = np.diff(raw,axis=0)/scale
    def lag(a, h):
        out=np.zeros_like(a); out[h:]=a[:-h]; return out
    def trailing(a,h):
        c=np.vstack([np.zeros((1,N)),a.cumsum(0)]); o=np.zeros_like(a)
        o[h-1:] = (c[h:]-c[:-h])/h; return o
    h=np.asarray([int(t[11:13]) for t in dates]); phase=2*np.pi*h/24
    cyc=lambda a: np.broadcast_to(a[:,None],raw.shape)
    features=np.stack([(raw-mean)/sd,res,absolute,diff,*[lag(res,j) for j in [1,3,6,24,168]],
                       trailing(absolute,24),trailing(absolute,168),cyc(np.sin(phase)),cyc(np.cos(phase)),lag(absolute,167)],-1)
    features=np.clip(features,-12,12).astype('float32')
    t=np.arange(24+168+LOOK-1,tlen-1,STRIDE)
    # Assignment by target time; last observed input always precedes its target.
    target=t+1
    x=features[t[:,None]-np.arange(LOOK-1,-1,-1)].transpose(0,2,1,3).copy()
    winners=np.argsort(-absolute[target],axis=1,kind='stable')[:,:K].copy()
    split=[np.flatnonzero(target<train_end),np.flatnonzero((target>=train_end)&(target<val_end)),np.flatnonzero(target>=val_end)]
    assert np.all(np.diff(target)>0) and all(len(a)>0 for a in split)
    assert np.array_equal(x[:,:,-1,9],features[t,:,9])
    blocks=[dict(n=len(a),first_target=str(dates[target[a[0]]]),last_target=str(dates[target[a[-1]]])) for a in split]
    return x,winners,split,t,dict(source_sha256=sha(p),csv_rows=tlen,csv_channels=len(fields)-1,
        selected_channels=[fields[j] for j in col],target_boundaries=[train_end,val_end],blocks=blocks,
        row_time_gaps_not_one_hour=int(np.sum(np.diff(dates.astype('datetime64[h]')) != np.timedelta64(1,'h'))))

def decode(w,pi,chains,exc,k,budgets):
    """Exact enumeration with a two-chain grid per exception subset."""
    a,b=[prefixes(w[:,c],k) for c in chains]; den=prefixes(w,k)[:,-1,k]
    results={m:(-1.,None) for m in budgets}
    for mask in range(1<<len(exc)):
        used=[i for j,i in enumerate(exc) if mask>>j&1]; a1=a.copy()
        for i in used:
            a1[:,:,1:]+=w[:,i,None,None]*a1[:,:,:-1].copy()
        grid=np.zeros((a.shape[1],b.shape[1]))
        for r in range(len(pi)): grid+=pi[r]*(a1[r]@b[r,:,::-1].T)/den[r]
        for m in budgets:
            size=m-len(used)
            i=np.arange(max(0,size-len(chains[1])),min(size,len(chains[0]))+1)
            if not len(i):continue
            v=grid[i,size-i]; j=int(np.argmax(v)); f=float(v[j]); p=int(i[j])
            if f>results[m][0]: results[m]=(f,np.array(chains[0][:p]+chains[1][:size-p]+used,dtype=int))
    return results

def verify_decoder():
    rng=np.random.default_rng(84291); checks=0
    for d in [0,2]:
        for _ in range(16):
            w=np.exp(rng.normal(size=(3,8))); pi=rng.dirichlet(np.ones(3)); k=3
            exc=list(range(8-d,8)); chains=[list(range(4)),list(range(4,8-d))]
            for c in chains:w[:,c]=np.sort(w[:,c],axis=1)[:,::-1]
            den=prefixes(w,k)[:,-1,k]; out=decode(w,pi,chains,exc,k,range(k,9))
            for m,(p,s) in out.items():
                best=max(float(pi@(prefixes(w[:,c],k)[:,-1,k]/den)) for c in itertools.combinations(range(8),m))
                assert len(s)==len(set(s))==m and abs(best-p)<1e-12
                checks+=1
    return checks

def train(x,y,train_ids,val_ids,model_name,seed,device):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    params=dict(lookback=LOOK,features=14,hidden=32,regimes=4)
    cls={'point_bce':DeepJointWinner,'ordered':OrderedDeepJointWinner,'exceptions2':ExceptionDeepJointWinner}[model_name]
    model=cls(**params).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    def loss(ids):
        w,p,s=model(x[ids]); target=y[ids]
        if model_name=='point_bce':return F.binary_cross_entropy_with_logits(s,torch.zeros_like(s).scatter_(1,target,1.))
        return -subset_log_probability(w,p,target).mean()/K
    log=[]; best=math.inf; state=None; steps=0; epoch_best=0
    for epoch in range(1,EPOCHS+1):
        model.train(); values=[]
        for ids in np.array_split(rng.permutation(train_ids),math.ceil(len(train_ids)/BATCH)):
            opt.zero_grad(set_to_none=True); z=loss(ids); z.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            values.append((float(z.detach()),len(ids))); steps+=1
        model.eval()
        with torch.no_grad(): validation=sum(float(loss(ids))*len(ids) for ids in np.array_split(val_ids,math.ceil(len(val_ids)/BATCH)))/len(val_ids)
        assert math.isfinite(validation)
        log.append(dict(epoch=epoch,train_loss=sum(a*b for a,b in values)/len(train_ids),validation_loss=validation))
        if validation<best:
            best=validation;epoch_best=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-epoch_best>=2:break
    model.load_state_dict(state)
    return model,log,steps,epoch_best

def measure(records,t,true,budget,method,selection,prob=None,delta=None):
    assert len(selection)==len(set(selection))==budget
    hits=int(np.isin(true,selection).sum()); records.append([t,method,budget,int(hits==K),hits/K,prob,delta])

def assess(model,name,x,y_np,t,test_ids):
    rows=[]; model.eval(); nll_total=0.; core_checked=0
    with torch.no_grad():
        for batch in np.array_split(test_ids,math.ceil(len(test_ids)/BATCH)):
            xx=x[batch]
            if name=='point_bce':
                _,_,scores=model(xx); orders=np.argsort(-scores.cpu().numpy(),axis=1,kind='stable')
                for idx,order in zip(batch,orders):
                    for m in BUDGETS:measure(rows,int(t[idx]),y_np[idx],m,'point_bce',order[:m])
                continue
            if name=='exceptions2':
                o=model.forward_certified(xx); lw,lg,g,q,em=[o[k] for k in ['log_weights','gate_logits','groups','common_score','exception_mask']]
            else:
                lw,lg,_,g,q=model.forward_with_certificate(xx); em=torch.zeros_like(g,dtype=torch.bool)
            nll_total+=float(-subset_log_probability(lw,lg,torch.as_tensor(y_np[batch],device=x.device)).sum())
            items=[torch.exp(lw.double()),torch.softmax(lg.double(),-1),g,q,em]
            for idx,w,p,gg,qq,ee in zip(batch,*(v.cpu().numpy() for v in items)):
                exc=np.flatnonzero(ee).tolist(); chains=[sorted(np.flatnonzero((gg==k)&~ee).tolist(),key=lambda i:(-float(qq[i]),i)) for k in [0,1]]
                assert len(exc)==(2 if name=='exceptions2' else 0)
                assert all(np.all(np.diff(w[:,c],axis=1)<=1e-9) for c in chains); core_checked+=1
                exact=decode(w,p,chains,exc,K,BUDGETS)
                marg=np.argsort(-inclusion_marginals(w,p,K),kind='stable');den=prefixes(w,K)[:,-1,K]
                for m,(v,c) in exact.items():
                    mv=float(p@(prefixes(w[:,marg[:m]],K)[:,-1,K]/den)); assert v>=mv-1e-10
                    measure(rows,int(t[idx]),y_np[idx],m,name+'_exact',c,v,v-mv)
                    measure(rows,int(t[idx]),y_np[idx],m,name+'_marginal',marg[:m],mv)
    return rows,(nll_total/len(test_ids) if name!='point_bce' else None),core_checked

def save_rows(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        wr=csv.writer(f);wr.writerow(['origin','policy','budget','containment','recall','model_probability','exact_minus_marginal_probability']);wr.writerows(rows)

def main():
    start=time.time(); OUT.mkdir(exist_ok=True);torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    protocol=dict(status='running',device=device,torch_version=torch.__version__,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
        seeds=SEEDS,n=N,k=K,lookback=LOOK,stride=STRIDE,max_epochs=EPOCHS,batch_max=BATCH,budgets=BUDGETS,
        primary_budgets=[16,32,48],model_names=MODELS,decoder_exhaustive_comparisons=verify_decoder(),
        task='Next-row largest absolute deviation from the value 24 rows earlier, scaled by each channel training residual RMS',
        script_sha256=sha(Path(__file__)),datasets={},runs=[])
    dump(OUT/'protocol.json',protocol); print('START',device,flush=True)
    for name in ['electricity','traffic']:
        x_np,y_np,(tr,va,te),t,meta=prepare(name);protocol['datasets'][name]=meta
        x=torch.tensor(x_np,device=device); y=torch.tensor(y_np,device=device)
        base=[]
        for idx in te:
            for key,col in [('persistence',2),('trailing24',9),('seasonal_week',13)]:
                order=np.argsort(-x_np[idx,:,-1,col],kind='stable')
                for m in BUDGETS:measure(base,int(t[idx]),y_np[idx],m,key,order[:m])
        save_rows(OUT/f'{name}_deterministic.csv',base)
        for seed in SEEDS:
            for model_name in MODELS:
                st=time.time(); model,log,steps,selected=train(x,y,tr,va,model_name,seed,device)
                rows,nll,nchecks=assess(model,model_name,x,y_np,t,te)
                tag=f'{name}_{model_name}_{seed}'; metrics=OUT/(tag+'.csv');save_rows(metrics,rows)
                ck=OUT/(tag+'.pt');torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},ck)
                entry=dict(dataset=name,model=model_name,seed=seed,steps=steps,selected_epoch=selected,epochs=log,
                           test_joint_nll=nll,core_order_checks=nchecks,metric_sha256=sha(metrics),checkpoint_sha256=sha(ck),seconds=time.time()-st)
                protocol['runs'].append(entry);dump(OUT/'protocol.json',protocol)
                print(tag,steps,selected,round(entry['seconds'],1),flush=True)
    protocol['status']='complete';protocol['seconds']=time.time()-start;dump(OUT/'protocol.json',protocol)
    print('COMPLETE',len(protocol['runs']),sum(r['steps'] for r in protocol['runs']),flush=True)

if __name__=='__main__':main()
