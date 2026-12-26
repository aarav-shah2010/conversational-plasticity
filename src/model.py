import torch,torch.nn as nn,torch.nn.functional as F
from env import VOC
class Block(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.h=h; s.n1=nn.LayerNorm(d); s.n2=nn.LayerNorm(d); s.qkv=nn.Linear(d,3*d); s.o=nn.Linear(d,d); s.f1=nn.Linear(d,4*d); s.f2=nn.Linear(4*d,d)
    def forward(s,x):
        B,L,d=x.shape; q,k,v=s.qkv(s.n1(x)).view(B,L,3,s.h,d//s.h).permute(2,0,3,1,4)
        x=x+s.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,L,d))
        return x+s.f2(F.gelu(s.f1(s.n2(x))))
class Net(nn.Module):
    """Causal transformer; memory is read once between the lower and upper stacks at the final query token."""
    def __init__(s,d=128,h=4,lo=3,up=2,dk=48,dv=64,beta=10.,ctx=160):
        super().__init__(); s.beta=beta; s.dk,s.dv=dk,dv
        s.e=nn.Embedding(len(VOC),d); s.p=nn.Embedding(ctx,d); s.lo=nn.ModuleList(Block(d,h) for _ in range(lo)); s.up=nn.ModuleList(Block(d,h) for _ in range(up))
        s.nm=nn.LayerNorm(d); s.wk=nn.Linear(d,dk); s.wv=nn.Linear(d,dv); s.rq=nn.Linear(d,dk); s.ro=nn.Linear(dv+1,d); s.nf=nn.LayerNorm(d); s.out=nn.Linear(d,len(VOC))
        for e in(s.e,s.p): nn.init.normal_(e.weight,std=.02)
    def lower(s,x):
        h=s.e(x)+s.p(torch.arange(x.shape[1],device=x.device))
        for b in s.lo: h=b(h)
        return h
    def last(s,h,l): return h[torch.arange(len(l),device=h.device),l-1]
    def encode_write(s,x,l):
        z=s.nm(s.last(s.lower(x),l)); return F.normalize(s.wk(z),dim=-1),F.normalize(s.wv(z),dim=-1)
    def upper(s,h,l,mem=None):
        if mem is not None:
            i=torch.arange(len(l),device=h.device); a=torch.zeros_like(h); a[i,l-1]=s.ro(mem); h=h+a
        for b in s.up: h=b(h)
        return s.out(s.nf(s.last(h,l)))
    def qkey(s,h,l): return F.normalize(s.rq(s.nm(s.last(h,l))),dim=-1)
    def plain(s,x,l): return s.upper(s.lower(x),l)
class RFF:
    """Random features for exp(-beta(1-k.k')): memory width D is a deployment choice, not a training one."""
    def __init__(s,dk,D,beta,seed=0,device='cpu'):
        g=torch.Generator().manual_seed(seed); s.w=(torch.randn(dk,D//2,generator=g)*beta**.5).to(device); s.D=D
    def __call__(s,k): z=k@s.w; return torch.cat([z.cos(),z.sin()],-1)*(2/s.D)**.5
