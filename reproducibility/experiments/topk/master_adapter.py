"""Batched author MASTER core with causal market features derived from shared inputs."""
from pathlib import Path
import ast,math
import torch
from torch import nn
from torch.nn import functional as F

source=Path(__file__).parent/'vendor/master/master.py'
tree=ast.parse(source.read_text(encoding='utf8'))
names={'PositionalEncoding','SAttention','TAttention','Gate','TemporalAttention','MASTER'}
kept=[node for node in tree.body if isinstance(node,ast.Import) or
      isinstance(node,ast.ImportFrom) and node.module.startswith('torch') or
      isinstance(node,ast.ClassDef) and node.name in names]
assert {n.name for n in kept if isinstance(n,ast.ClassDef)}==names
space={};exec(compile(ast.Module(body=kept,type_ignores=[]),str(source),'exec'),space)

class BatchedMASTER(nn.Module):
    def __init__(self,n=None):
        super().__init__()
        self.core=space['MASTER'](d_feat=14,d_model=32,t_nhead=4,s_nhead=4,
             T_dropout_rate=.1,S_dropout_rate=.1,gate_input_start_index=14,gate_input_end_index=17,beta=1.)

    @staticmethod
    def augment(x):
        # Same information as shared close-ratio inputs; no external market data.
        market=x[:,:,:,[0,7,9]].mean(1,keepdim=True).expand(-1,x.shape[1],-1,-1)
        return torch.cat([x,market],dim=-1)

    def forward(self,x):
        c=self.core;x=self.augment(x);src=x[:,:,:,:14]
        gate=c.feature_gate(x[:,:,-1,14:17]);src=src*gate[:,:,None,:]
        z=c.layers[0](src);z=z+c.layers[1].pe[:z.shape[2]][None,None,:,:]
        for temporal,att in [(True,c.layers[2]),(False,c.layers[3])]:
            z0=att.norm1(z);b,n,t,d=z0.shape;h=att.nhead;dh=d//h
            # [B,N,H,T,D/H] for time; [B,T,H,N,D/H] for stocks.
            def split(a):
                a=a.reshape(b,n,t,h,dh)
                return a.permute(0,1,3,2,4) if temporal else a.permute(0,2,3,1,4)
            q,k,v=[split(layer(z0)) for layer in [att.qtrans,att.ktrans,att.vtrans]]
            out=F.scaled_dot_product_attention(q,k,v,dropout_p=.1 if self.training else 0.,
                scale=1. if temporal else 1./att.temperature)
            out=out.permute(0,1,3,2,4) if temporal else out.permute(0,3,1,2,4)
            out=out.reshape(b,n,t,d);z=att.norm2(z0+out);z=z+att.ffn(z)
        h=c.layers[4].trans(z);query=h[:,:,-1,:]
        lam=(h*query[:,:,None,:]).sum(-1).softmax(-1)
        pooled=(lam[:,:,:,None]*z).sum(2)
        return c.layers[5](pooled).squeeze(-1)

if __name__=='__main__':
    import json
    torch.manual_seed(1729);model=BatchedMASTER().eval();x=torch.randn(2,23,16,14)
    with torch.no_grad():
        batched=model(x);separate=torch.stack([model.core(model.augment(x)[j]) for j in range(2)])
    err=float((batched-separate).abs().max());assert torch.allclose(batched,separate,atol=2e-6,rtol=2e-6)
    model.train();loss=model(x).square().mean();loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(json.dumps(dict(status='passed',author_forward_max_error=err,finite_gradients=True)))
