import itertools
import json
from pathlib import Path
import torch
from deep_joint_model import DeepJointWinner, log_esp, subset_log_probability, containment_probability

torch.set_num_threads(2)
torch.manual_seed(20261013)
w=torch.randn(2,3,6,dtype=torch.float64,requires_grad=True)
g=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
k=2
subsets=list(itertools.combinations(range(6),k))
enumerated=torch.logsumexp(torch.stack([w[...,list(s)].sum(-1) for s in subsets],-1),-1)
assert torch.allclose(log_esp(w,k),enumerated,atol=1e-12)
probs=torch.stack([subset_log_probability(w,g,torch.tensor([s,s])).exp() for s in subsets],-1)
assert torch.allclose(probs.sum(-1),torch.ones(2,dtype=w.dtype),atol=1e-12)
ids=torch.tensor([[0,1,2],[0,1,2]])
direct=probs[:,[i for i,s in enumerate(subsets) if set(s)<=set([0,1,2])]].sum(-1)
assert torch.allclose(containment_probability(w,g,ids,k),direct,atol=1e-12)
(-subset_log_probability(w,g,torch.tensor([[0,1],[2,3]])).mean()).backward()
assert torch.isfinite(w.grad).all() and torch.isfinite(g.grad).all()

# Exchange proof is independently checked by enumeration for small random systems.
for seed in range(30):
    torch.manual_seed(seed)
    weights=torch.randn(6,dtype=torch.float64)
    order=weights.argsort(descending=True)
    for m in range(k,7):
        selected=log_esp(weights[order[:m]],k)
        optimum=max(float(log_esp(weights[list(c)],k)) for c in itertools.combinations(range(6),m))
        assert abs(float(selected)-optimum)<1e-12

# Same marginal inclusion probabilities, different optimal containment sets.
A={(0,1):.5,(2,3):.5}
B={(0,2):.5,(1,3):.5}
assert [sum(p for s,p in A.items() if i in s) for i in range(4)]==[sum(p for s,p in B.items() if i in s) for i in range(4)]
assert A.get((0,1),0)==.5 and B.get((0,1),0)==0

model=DeepJointWinner(lookback=3,features=2,hidden=16,regimes=3)
optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
losses=[]
for step in range(4):
    x=torch.randn(2,6,3,2)
    lw,gate,pred=model(x)
    loss=-subset_log_probability(lw,gate,torch.tensor([[0,1],[2,3]])).mean()+.1*pred.square().mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    assert torch.isfinite(loss)
    losses.append(float(loss.detach()))
report=dict(status='passed',torch=torch.__version__,device='cpu',
            checks=['ESP vs enumeration','mixture normalization','containment vs enumeration',
                    'finite likelihood gradients','30 finite oracle enumerations','same-marginal counterexample',
                    'four synthetic optimizer steps'],synthetic_optimizer_losses=losses,
            financial_experiment=False,novelty_certification=False)
out=Path(__file__).parent/'deep_joint_checks.json'
out.write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
