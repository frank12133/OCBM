"""Actual chronological, same-feature comparison with published StockMixer.

This adapts the input and objective. It is not an original-paper reproduction.
Never selects configurations using test results. Public periods are exploratory.
"""
import csv,hashlib,json,math,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from audit_data import load_market
from run_experiment import features,top_indices,conformal_quantile
from deep_joint_model import DeepJointWinner,OrderedDeepJointWinner,subset_log_probability
from fast_ordered_solver import exact_two_chains,inclusion_marginals
from vendor.stockmixer.model import StockMixer
from master_adapter import BatchedMASTER

HERE=Path(__file__).resolve().parent;OUT=HERE/'master_benchmark';OUT.mkdir(exist_ok=True)
SEEDS=[1729,2026,31415,2718,57721];L=16;K=10
torch.set_num_threads(2)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
protocol=dict(version='v6_actual_published_baseline_comparison',markets=['NASDAQ','SP500'],
    seeds=SEEDS,models=['MASTER_adapted'],lookback=L,
    horizon=1,top_k=K,max_epochs=15,batch_days=2,early_stopping_patience=3,
    optimizer='AdamW',learning_rate=.001,weight_decay=.0001,gradient_clip=1,
    loss={'MASTER_adapted':'training-scaled cross-sectional return MSE + 0.1 pairwise ranking',
          'Transformer_point':'training-scaled cross-sectional return MSE + 0.1 pairwise ranking',
          'Ordered_joint':'joint winner NLL / K'},
    fractions=[.1,.2,.4,.6,.8,.9,1.],risk_alpha=.1,calibration_confidence=.95,
    split='author train boundary; first half of validation selects epoch, second half calibrates; author test boundary onward',
    master_commit=(HERE/'vendor/master/COMMIT.txt').read_text().strip(),
    master_code_sha256=hashlib.sha256((HERE/'vendor/master/master.py').read_bytes()).hexdigest(),
    master_adapter_sha256=hashlib.sha256((HERE/'master_adapter.py').read_bytes()).hexdigest(),
    stockmixer_commit='cce13598afd3ff33ae317700a85ae08db0554652',
    stockmixer_code_sha256=hashlib.sha256((HERE/'vendor/stockmixer/model.py').read_bytes()).hexdigest(),
    original_paper_reproduction=False,uninspected_test_period=False,
    disclaimer='MASTER core width32, four time/stock heads, dropout0.1; market gates use causal cross-sectional mean of shared features 0/7/9. Batch2; same 15-epoch ceiling but more optimizer updates than batch8. Not original-paper reproduction.',
    started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),device=str(device),torch=torch.__version__)
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))

class BatchedStockMixer(nn.Module):
    def __init__(self,n):
        super().__init__();self.core=StockMixer(n,L,14,20,3)
    def forward(self,x):
        b,n,t,f=x.shape;c=self.core;flat=x.reshape(b*n,t,f)
        conv=c.conv(flat.transpose(1,2)).transpose(1,2)
        y=c.channel_fc(c.mixer(flat,conv)).squeeze(-1).reshape(b,n,-1)
        sm=c.stock_mixer;z=y.transpose(1,2)
        z=sm.dense2(sm.activation(sm.dense1(sm.layer_norm_stock(z)))).transpose(1,2)
        return (c.time_fc(y)+c.time_fc_(z)).squeeze(-1)

def rankic(a,y):
    # Exact deterministic ordinal tie handling matches Top-K policy.
    ra=np.argsort(np.argsort(a,kind='stable'),kind='stable').astype(float)
    ry=np.argsort(np.argsort(y,kind='stable'),kind='stable').astype(float)
    return float(np.corrcoef(ra,ry)[0,1])

def objective(model,name,inp,target,winners):
    if name=='Ordered_joint':
        lw,gate,_=model(inp);return -subset_log_probability(lw,gate,winners).mean()/K
    pred=model(inp) if name in ['StockMixer_adapted','MASTER_adapted'] else model(inp)[2]
    mse=(pred-target).square().mean()
    dp=pred[:,:,None]-pred[:,None,:];dy=target[:,:,None]-target[:,None,:]
    return mse+.1*torch.relu(-dp*dy).mean()

cases=[];daily=[];frontiers=[];training=[]
for market in protocol['markets']:
    prices,valid,(b0,b1),audit=load_market(market);mid=b0+(b1-b0)//2
    core=valid[:b0].all(0);prices,valid=prices[:,core],valid[:,core];n=int(core.sum())
    x,eligible,_=features(prices,valid)
    origins=np.arange(35,b0-1)
    mu=x[origins].mean((0,1));sd=np.maximum(x[origins].std((0,1)),1e-8)
    xz=np.nan_to_num((x-mu)/sd,nan=0,posinf=0,neginf=0).astype(np.float32)
    y=np.full(prices.shape,np.nan);y[:-1]=prices[1:]/prices[:-1]-1
    yn=y-y.mean(1,keepdims=True);ys=float(yn[origins].std());yn=yn/ys
    eligible_history=np.zeros(eligible.shape,bool)
    for t in range(35,len(prices)-1): eligible_history[t]=eligible[t-L+1:t+1].all(0)
    select=[t for t in range(b0,mid-1) if eligible_history[t].all() and valid[t+1].all()]
    calibration=[t for t in range(mid,b1-1) if eligible_history[t].sum()>=K and valid[t+1,eligible_history[t]].all()]
    test=[t for t in range(b1,len(prices)-1) if eligible_history[t].sum()>=K and valid[t+1,eligible_history[t]].all()]
    assert select and calibration and test and max(origins)+1<b0 and max(select)+1<mid and max(calibration)+1<b1
    X=torch.tensor(xz,device=device);Y=torch.tensor(yn.astype(np.float32),device=device)
    wins=torch.tensor(np.argsort(-y[origins],axis=1,kind='stable')[:,:K].copy(),device=device)
    past=torch.arange(L-1,-1,-1,device=device)
    def history(ts):
        ids=torch.tensor(ts,device=device);return X[ids[:,None]-past[None]].permute(0,2,1,3).contiguous()
    for name in protocol['models']:
        for seed in SEEDS:
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
            model=(BatchedMASTER(n) if name=='MASTER_adapted' else BatchedStockMixer(n) if name=='StockMixer_adapted' else
                   DeepJointWinner(lookback=L) if name=='Transformer_point' else OrderedDeepJointWinner(lookback=L)).to(device)
            if name=='StockMixer_adapted':
                model.eval();probe=history([origins[0]])
                with torch.no_grad(): assert torch.allclose(model(probe)[0],model.core(probe[0]).squeeze(-1),atol=1e-6)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            best=float('inf');state=None;patience=0;begin=time.perf_counter();steps=0
            for epoch in range(1,16):
                model.train();permutation=rng.permutation(len(origins));losses=[]
                for start in range(0,len(origins),2):
                    ix=permutation[start:start+2];ts=origins[ix]
                    loss=objective(model,name,history(ts),Y[ts],wins[ix])
                    assert torch.isfinite(loss)
                    optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step()
                    losses.append(float(loss.detach()));steps+=1
                model.eval();vals=[]
                with torch.no_grad():
                    for start in range(0,len(select),2):
                        ts=select[start:start+2];ids=torch.tensor(np.argsort(-y[ts],axis=1,kind='stable')[:,:K].copy(),device=device)
                        vals.append((len(ts),float(objective(model,name,history(ts),Y[ts],ids))))
                vl=sum(count*v for count,v in vals)/len(select)
                training.append(dict(market=market,model=name,seed=seed,epoch=epoch,train_loss=np.mean(losses),validation_loss=vl,optimizer_steps=steps))
                if vl<best-1e-5:best=vl;bestepoch=epoch;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};patience=0
                else:patience+=1
                print(f'{market} {name} seed={seed} epoch={epoch} train={np.mean(losses):.5f} valid={vl:.5f}',flush=True)
                if patience>=3:break
            model.load_state_dict(state);model.eval();torch.save(state,OUT/f'{market}_{name}_{seed}.pt')
            train_seconds=time.perf_counter()-begin
            # Frozen scoring; future labels are accessed only after predictions/sets exist.
            generated={};solver_times=[];start_inference=time.perf_counter()
            with torch.no_grad():
                allorig=calibration+test
                for start in range(0,len(allorig),2):
                    ts=allorig[start:start+2];inp=history(ts)
                    if name=='Ordered_joint':lw,gate,_,groups,q=model.forward_with_certificate(inp)
                    else:pred=model(inp) if name in ['StockMixer_adapted','MASTER_adapted'] else model(inp)[2]
                    for j,t in enumerate(ts):
                        u=np.flatnonzero(eligible_history[t]);nu=len(u)
                        if name=='Ordered_joint':
                            a=lw[j,:,u].double().cpu().numpy();pi=gate[j].softmax(-1).double().cpu().numpy();pi=pi/pi.sum()
                            gg=groups[j,u].cpu().numpy();qq=q[j,u].cpu().numpy()
                            w=np.exp(a);chains=[list(np.flatnonzero(gg==g)[np.argsort(-qq[gg==g],kind='stable')]) for g in [0,1]]
                            solved=exact_two_chains(w,pi,chains,K);solver_times.append(solved['seconds'])
                            score=inclusion_marginals(w,pi,K);sets=solved['sets']
                            joint_probs=solved['probabilities']
                        else:
                            score=pred[j,u].cpu().numpy();order=top_indices(score,nu);sets=[tuple(order[:m]) for m in range(nu+1)];joint_probs=None
                        generated[t]=dict(u=u,score=score,sets=sets,probabilities=joint_probs)
            # Constant budget fraction calibrated on second validation half; temporal diagnostic.
            fractions=protocol['fractions'];gamma=math.sqrt(math.log(2*len(fractions)/.05)/(2*len(calibration)))
            rates=[]
            for frac in fractions:
                hit=[]
                for t in calibration:
                    d=generated[t];nu=len(d['u']);m=int(math.ceil(frac*nu));truth=top_indices(y[t,d['u']],K)
                    hit.append(set(truth)<=set(d['sets'][m]))
                rates.append(1-np.mean(hit))
            passing=[j for j,r in enumerate(rates) if fractions[j]==1 or r+gamma<=.1]
            selected=fractions[min(passing)]
            # Conformal max-winner-rank comparator uses this same independent calibration block.
            rank_scores=[]
            for t in calibration:
                d=generated[t];order=top_indices(d['score'],len(d['u']));rank=np.empty(len(order),int);rank[order]=np.arange(1,len(order)+1)
                rank_scores.append(float(rank[top_indices(y[t,d['u']],K)].max()/len(order)))
            rank_cut=conformal_quantile(rank_scores,.1)
            for t in test:
                d=generated[t];nu=len(d['u']);truth=top_indices(y[t,d['u']],K);ic=rankic(d['score'],y[t,d['u']])
                order=top_indices(d['score'],nu)
                for frac in fractions:
                    m=int(math.ceil(frac*nu));c=d['sets'][m];rec=len(set(c)&set(truth))/K
                    frontiers.append(dict(market=market,model=name,seed=seed,origin=t,fraction=frac,
                        candidate_size=m,retained=m/nu,containment=int(set(truth)<=set(c)),recall=rec,rankic=ic))
                    if name=='Ordered_joint':
                        mc=order[:m];frontiers.append(dict(market=market,model='Ordered_joint_marginal_ablation',seed=seed,origin=t,fraction=frac,
                            candidate_size=m,retained=m/nu,containment=int(set(truth)<=set(mc)),recall=len(set(mc)&set(truth))/K,rankic=ic))
                for policy in ['independent_fraction_test','max_winner_rank']:
                    m=int(math.ceil(selected*nu)) if policy=='independent_fraction_test' else nu if not np.isfinite(rank_cut) else min(nu,max(K,int(math.ceil(rank_cut*nu))))
                    c=d['sets'][m] if policy=='independent_fraction_test' else tuple(order[:m])
                    daily.append(dict(market=market,model=name,seed=seed,origin=t,policy=policy,universe=nu,candidate_size=m,
                        retained=m/nu,containment=int(set(truth)<=set(c)),recall=len(set(c)&set(truth))/K,rankic=ic))
            case=dict(market=market,model=name,seed=seed,assets=n,fit_days=len(origins),selection_days=len(select),
                calibration_days=len(calibration),test_days=len(test),test_origins_attempted=len(prices)-1-b1,
                excluded_test_origins=len(prices)-1-b1-len(test),best_epoch=bestepoch,epochs_completed=epoch,
                optimizer_steps=steps,validation_loss=best,selected_fraction=selected,calibration_gamma=gamma,
                train_seconds=train_seconds,total_inference_seconds=time.perf_counter()-start_inference,
                median_solver_seconds=float(np.median(solver_times)) if solver_times else None,
                parameters=sum(p.numel() for p in model.parameters()),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None)
            cases.append(case)
            (OUT/'progress.json').write_text(json.dumps(dict(status='running',completed_cases=cases),indent=2))
            def write_csv(filename,records):
                with (OUT/filename).open('w',newline='',encoding='utf8') as f:
                    writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
            write_csv('daily.csv',daily);write_csv('frontiers.csv',frontiers);write_csv('training.csv',training)
            print(f'COMPLETED {market} {name} seed={seed}: {len(test)} test days, train {train_seconds:.1f}s',flush=True)
            del model,optimizer;torch.cuda.empty_cache()
report=dict(status='completed',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),cases=cases,
    protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    deep_model_sha256=hashlib.sha256((HERE/'deep_joint_model.py').read_bytes()).hexdigest(),
    fast_solver_sha256=hashlib.sha256((HERE/'fast_ordered_solver.py').read_bytes()).hexdigest(),
    raw_output_sha256={f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in ['daily.csv','frontiers.csv','training.csv']},
    temporal_coverage_theorem=False,independent_test_confirmation=False)
(OUT/'completion.json').write_text(json.dumps(report,indent=2));print('ALL BENCHMARK CASES COMPLETED',flush=True)
