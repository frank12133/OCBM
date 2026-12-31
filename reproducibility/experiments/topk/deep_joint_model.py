"""Research prototype, not an implementation of MASTER or StockMixer.

Variable-token attention + temporal MLP + mixture of conditional K-subset laws.
The conditional-Bernoulli family and ESP recursion are established tools.
"""
import torch
from torch import nn

def log_esp(log_weights, k):
    """Log elementary symmetric polynomial; shape (..., assets) -> (...)."""
    if not 0 <= k <= log_weights.shape[-1]:
        raise ValueError('Require 0 <= k <= number of assets')
    if k == 0:
        return torch.zeros_like(log_weights[..., 0])
    # Balanced polynomial multiplication avoids one CUDA dispatch per asset.
    n=log_weights.shape[-1]
    padded=1 << (n-1).bit_length()
    weights=torch.nn.functional.pad(log_weights,(0,padded-n),value=-1e30)
    state=torch.stack([torch.zeros_like(weights),weights],-1)
    degree=1
    while state.shape[-2]>1:
        left,right=state[...,::2,:],state[...,1::2,:]
        new_degree=min(k,2*degree)
        total=torch.arange(new_degree+1,device=state.device)[:,None]
        first=torch.arange(degree+1,device=state.device)[None,:]
        second=total-first
        valid=(second>=0)&(second<=degree)
        terms=left.unsqueeze(-2)+right[...,second.clamp(0,degree)]
        state=torch.logsumexp(terms.masked_fill(~valid,-1e30),-1)
        degree=new_degree
    return state[...,0,k]

def subset_log_probability(log_weights, gate_logits, winner_ids):
    # weights [batch, regimes, assets], winners [batch, K]
    ids = winner_ids[:, None, :].expand(-1, log_weights.shape[1], -1)
    component = log_weights.gather(-1, ids).sum(-1)-log_esp(log_weights, ids.shape[-1])
    return torch.logsumexp(torch.log_softmax(gate_logits, -1)+component, -1)

def containment_probability(log_weights, gate_logits, candidate_ids, k):
    if candidate_ids.shape[-1] < k:
        return torch.zeros(log_weights.shape[0], dtype=log_weights.dtype, device=log_weights.device)
    ids = candidate_ids[:, None, :].expand(-1, log_weights.shape[1], -1)
    component = log_esp(log_weights.gather(-1, ids), k)-log_esp(log_weights, k)
    return (torch.softmax(gate_logits,-1)*component.exp()).sum(-1)

class DeepJointWinner(nn.Module):
    """Compact temporal encoder and cross-asset Transformer; no pretrained weights."""
    def __init__(self, lookback=20, features=14, hidden=32, regimes=4):
        super().__init__()
        self.temporal = nn.Sequential(nn.Linear(lookback*features,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        layer = nn.TransformerEncoderLayer(hidden,4,hidden*2,dropout=.1,batch_first=True)
        self.cross_asset = nn.TransformerEncoder(layer,num_layers=1,enable_nested_tensor=False)
        self.regime_weights=nn.Linear(hidden,regimes)
        self.regime_gate=nn.Linear(hidden,regimes)
        self.return_head=nn.Linear(hidden,1)

    def forward(self, x):
        # x [batch, asset, historical time, feature], every feature causal.
        z=self.cross_asset(self.temporal(x.flatten(-2)))
        log_weights=self.regime_weights(z).transpose(1,2)
        # Constant shift is irrelevant for a fixed K; centering improves conditioning.
        log_weights=log_weights-log_weights.mean(-1,keepdim=True)
        return log_weights,self.regime_gate(z.mean(1)),self.return_head(z).squeeze(-1)

class OrderedDeepJointWinner(DeepJointWinner):
    """Neural mixture with certified common within-group order in every expert.

    Groups are balanced buckets of observed trailing volatility, not learned
    industry labels. Groups/order are allowed to depend on current causal input.
    """
    def __init__(self,lookback=20,features=14,hidden=32,regimes=4,groups=2):
        super().__init__(lookback,features,hidden,regimes)
        del self.regime_weights
        self.common_score=nn.Linear(hidden,1)
        self.log_slopes=nn.Parameter(.05*torch.randn(regimes,groups))
        self.group_bias=nn.Parameter(.05*torch.randn(regimes,groups))
        self.groups=groups

    def group_ids(self,x):
        order=torch.argsort(x[:,:,-1,9],dim=-1,stable=True)
        rank=torch.empty_like(order)
        rank.scatter_(1,order,torch.arange(x.shape[1],device=x.device)[None].expand_as(order))
        return torch.div(rank*self.groups,x.shape[1],rounding_mode='floor')

    def forward_with_certificate(self,x):
        z=self.cross_asset(self.temporal(x.flatten(-2)))
        q=self.common_score(z).squeeze(-1).clamp(-4,4)
        g=self.group_ids(x)
        slopes=torch.nn.functional.softplus(self.log_slopes[:,g].permute(1,0,2))
        biases=self.group_bias[:,g].permute(1,0,2)
        log_weights=(slopes*q[:,None]+biases).clamp(-12,12)
        return log_weights,self.regime_gate(z.mean(1)),self.return_head(z).squeeze(-1),g,q

    def forward(self,x):
        return self.forward_with_certificate(x)[:3]
