"""Post-inspection frozen-checkpoint calibration replay, not new neural training."""
from pathlib import Path
import csv,json,hashlib,math,time
import numpy as np
import torch
from audit_data import load_market
from run_experiment import features,top_indices
from deep_joint_model import OrderedDeepJointWinner
from fast_ordered_solver import exact_two_chains
from certified_joint_solver import choose_binomial
HERE=Path(__file__).resolve().parent;OLD=HERE/'neural_benchmark';OUT=HERE/'theory_v7';OUT.mkdir(exist_ok=True)
torch.set_num_threads(2);device='cuda' if torch.cuda.is_available() else 'cpu'
SEEDS=[1729,2026,31415,2718,57721];fractions=[.1,.2,.4,.6,.8,.9];records=[];loss_records=[]
raw=list(csv.DictReader((OLD/'frontiers.csv').open()))
for market in ['NASDAQ','SP500']:
    prices,valid,(b0,b1),_=load_market(market);core=valid[:b0].all(0);prices,valid=prices[:,core],valid[:,core]
    x,eligible,_=features(prices,valid);mu=x[35:b0-1].mean((0,1));sd=np.maximum(x[35:b0-1].std((0,1)),1e-8)
    norm=np.nan_to_num((x-mu)/sd,nan=0,posinf=0,neginf=0).astype(np.float32)
    eh=np.zeros_like(eligible)
    for t in range(35,len(prices)-1):eh[t]=eligible[t-15:t+1].all(0)
    mid=b0+(b1-b0)//2;cal=[t for t in range(mid,b1-1) if eh[t].sum()>=10 and valid[t+1,eh[t]].all()]
    for seed in SEEDS:
        path=OLD/f'{market}_Ordered_joint_{seed}.pt';model=OrderedDeepJointWinner(lookback=16).to(device)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True));model.eval();misses=np.zeros(6,dtype=int)
        with torch.no_grad():
            for start in range(0,len(cal),8):
                ts=cal[start:start+8];history=np.stack([norm[t-15:t+1].transpose(1,0,2) for t in ts]);lw,gate,_,groups,q=model.forward_with_certificate(torch.tensor(history,device=device))
                for j,t in enumerate(ts):
                    u=np.flatnonzero(eh[t]);w=np.exp(lw[j,:,u].double().cpu().numpy());pi=gate[j].softmax(-1).double().cpu().numpy();pi/=pi.sum()
                    gg=groups[j,u].cpu().numpy();qq=q[j,u].cpu().numpy();chains=[list(np.flatnonzero(gg==g)[np.argsort(-qq[gg==g],kind='stable')]) for g in [0,1]]
                    solved=exact_two_chains(w,pi,chains,10);truth=top_indices(prices[t+1,u]/prices[t,u]-1,10)
                    for fi,f in enumerate(fractions):
                        loss=int(not set(truth)<=set(solved['sets'][math.ceil(f*len(u))]));misses[fi]+=loss
                        loss_records.append(dict(market=market,seed=seed,origin=t,fraction=f,miss=loss))
        for mode in ['bonferroni','fixed_sequence']:
            index,p=choose_binomial(misses,len(cal),mode=mode);chosen=fractions[index] if index<6 else 1.
            rr=[r for r in raw if r['market']==market and r['model']=='Ordered_joint' and int(r['seed'])==seed and float(r['fraction'])==chosen]
            records.append(dict(market=market,seed=seed,rule=mode,calibration_days=len(cal),selected_fraction=chosen,test_days=len(rr),
                containment=float(np.mean([float(r['containment']) for r in rr])),retained=float(np.mean([float(r['retained']) for r in rr])),
                recall=float(np.mean([float(r['recall']) for r in rr])),misses=misses.tolist(),pvalues=p.tolist(),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(market,seed,'misses',misses.tolist(),'selected',[r['selected_fraction'] for r in records[-2:]],flush=True)
for name,rows in [('calibration_losses.csv',loss_records)]:
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
report=dict(status='completed',scope='Exploratory post-inspection replay of ten frozen original checkpoints; no neural refitting and no temporal coverage claim.',
    author_training_runs_added=0,nonfull_policies=6,alpha=.1,zeta=.05,records=records,
    finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/'calibration_replay.json').write_text(json.dumps(report,indent=2));print('Replay completed.',flush=True)
