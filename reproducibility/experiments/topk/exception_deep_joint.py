"""Theory-preserving extension: arbitrary expert logits on d causal exception tokens."""
import torch
from torch import nn
from deep_joint_model import OrderedDeepJointWinner

class ExceptionDeepJointWinner(OrderedDeepJointWinner):
    def __init__(self,lookback=16,features=14,hidden=32,regimes=4,groups=2,exceptions=2):
        super().__init__(lookback,features,hidden,regimes,groups)
        self.exception_head=nn.Linear(hidden,regimes);self.exception_count=exceptions

    def forward_certified(self,x):
        z=self.cross_asset(self.temporal(x.flatten(-2)))
        q=self.common_score(z).squeeze(-1).clamp(-4,4);g=self.group_ids(x)
        slopes=torch.nn.functional.softplus(self.log_slopes[:,g].permute(1,0,2))
        biases=self.group_bias[:,g].permute(1,0,2)
        ordered=(slopes*q[:,None]+biases).clamp(-12,12)
        # A deterministic causal mask; a learned mask would need the same size bound.
        idx=torch.argsort(x[:,:,-1,9],dim=-1,descending=True,stable=True)[:,:min(self.exception_count,x.shape[1])]
        mask=torch.zeros(g.shape,dtype=torch.bool,device=x.device);mask.scatter_(1,idx,True)
        free=self.exception_head(z).transpose(1,2).clamp(-12,12)
        lw=torch.where(mask[:,None],free,ordered)
        return dict(log_weights=lw,gate_logits=self.regime_gate(z.mean(1)),return_prediction=self.return_head(z).squeeze(-1),
                    groups=g,common_score=q,exception_mask=mask)

    def forward(self,x):
        out=self.forward_certified(x);return out['log_weights'],out['gate_logits'],out['return_prediction']

    def forward_with_certificate(self,x):
        raise NotImplementedError('Use forward_certified: exception_mask is required; the base five-tuple cannot certify exception tokens.')

if __name__=='__main__':
    import itertools,json
    from pathlib import Path
    from deep_joint_model import subset_log_probability
    torch.manual_seed(714);model=ExceptionDeepJointWinner(lookback=4,regimes=3,exceptions=2)
    x=torch.randn(2,8,4,14);optimizer=torch.optim.AdamW(model.parameters(),lr=.001);losses=[]
    for step in range(6):
        out=model.forward_certified(x);lw=out['log_weights']
        for b in range(2):
            assert int(out['exception_mask'][b].sum())==2
            for g in range(2):
                ids=torch.where((out['groups'][b]==g)&~out['exception_mask'][b])[0]
                ids=ids[torch.argsort(out['common_score'][b,ids],descending=True,stable=True)]
                assert (torch.diff(lw[b,:,ids],dim=-1)<=1e-6).all()
        loss=-subset_log_probability(lw,out['gate_logits'],torch.tensor([[0,1,2],[3,4,5]])).mean();optimizer.zero_grad();loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);optimizer.step();losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        lw,gate,_=model(x);total=0
        for s in itertools.combinations(range(8),3):total=total+subset_log_probability(lw,gate,torch.tensor([s,s])).exp()
        assert torch.allclose(total,torch.ones_like(total),atol=1e-5)
    report=dict(status='passed',scope='Synthetic neural engineering check only; no financial training or test result',
        optimizer_steps=6,checked_core_order=True,checked_exception_cardinality=2,normalized_joint_law=True,losses=losses)
    p=Path(__file__).parent/'theory_v7/exception_neural_check.json';p.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
