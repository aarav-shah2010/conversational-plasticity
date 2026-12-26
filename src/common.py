import sys,os,json,random,time,torch,torch.nn.functional as F
sys.path.insert(0,os.path.dirname(__file__))
from env import *; from model import *; from memory import *; from train import pad,BASE
DEV='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
MDEV=os.environ.get('MDEV') or ('cuda' if DEV=='cuda' else 'cpu')      # where memory matrices live
def load(seed):
    net=Net().to(DEV).eval(); net.load_state_dict(torch.load(f"results/ckpt/s{seed}.pt",map_location=DEV)['sd'])
    for p in net.parameters(): p.requires_grad_(False)
    return net
@torch.no_grad()
def enc_w(net,S): k,v=net.encode_write(*pad([ids(s) for s in S],DEV,24)); return k.to(MDEV),v.to(MDEV)
@torch.no_grad()
def enc_q(net,Q):
    x,l=pad([ids(s) for s in Q],DEV,24); h=net.lower(x); return h,l,net.qkey(h,l).to(MDEV)
@torch.no_grad()
def answer(net,h,l,m=None,c=None):
    mem=None if m is None else torch.cat([m,c.view(-1,1)],-1).to(DEV); return net.upper(h,l,mem).argmax(-1).cpu()
def acc(p,y): return (p==torch.as_tensor(y)).float().mean().item() if len(y) else float('nan')
def qheld(it,rng,wt):   # only phrasing pairs never co-trained
    while True:
        q,a,t=query(it,rng)
        if held_pair(it.kind,wt,t): return q,a
