import sys,time,random,torch,torch.nn.functional as F,json,os
sys.path.insert(0,os.path.dirname(__file__))
from env import *; from model import *
def pad(S,dev,L=None):
    L=L or max(map(len,S)); return torch.tensor([s+[0]*(L-len(s)) for s in S],device=dev),torch.tensor([len(s) for s in S],device=dev)
JIT=os.environ.get('JITTER')=='1'
KINDS=["fact"]*5+["voc"]*2+["pref"]*2+["rule"]*2
def session(rng,base,N=28,Q=40):
    """writes (with corrections; superseded writes get noise 1e4) and queries that never use a held-out phrasing pair"""
    items={}; W=[];noise=[];last={}
    while len(W)<N:
        if items and rng.random()<.2:
            it=rng.choice(list(items.values())); it.v=rng.choice([v for v in vals_for(it) if v!=it.v]); cor=True; noise[last[it.key()][0]]=1e4
        else:
            it=new_item(rng,rng.choice(KINDS)); cor=False
            if it.key() in items: continue
            items[it.key()]=it
        s,t=write(it,rng,cor=cor); last[it.key()]=(len(W),t); W.append(ids(s)); noise.append(.05)
    qs=[];a=[];tg=[]; L=list(items.values())
    while len(qs)<Q:
        z=rng.random()
        if z<.15: it=rng.choice(base); q,y,_=query(it,rng); g=-1
        elif z<.25:
            it=new_item(rng,rng.choice(["fact","voc","rule"])); q,_,_=query(it,rng); y=UNK; g=-1
        else:
            it=rng.choice(L); q,y,t=query(it,rng)
            if held_pair(it.kind,last[it.key()][1],t): continue
            g=last[it.key()][0]
        qs.append(ids(q)); a.append(y); tg.append(g)
    return W,noise,qs,a,tg
def icl(rng,B):
    S=[];a=[]
    for _ in range(B):
        W,_,q,y,_=session(rng,BASE,N=rng.randint(1,7),Q=1); S.append(sum([w+[T["<sep>"]] for w in W],[])+q[0]); a.append(y[0])
    return S,a
BASE=base_world()
def main(seed,steps,out,B=16):
    dev='cuda' if torch.cuda.is_available() else 'mps'; sd=dev if dev=='cuda' else 'cpu'; torch.manual_seed(seed); rng=random.Random(seed*7919+1); net=Net().to(dev); opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=.01,betas=(.9,.98)); t0=time.time(); log=[]
    for st in range(steps):
        lr=1.2e-3*min(1,(st+1)/200)*(1 if st<steps*.5 else max(.03,1-(st-steps*.5)/(steps*.5)))
        for g in opt.param_groups: g['lr']=lr
        S=[session(rng,BASE) for _ in range(B)]
        wx,wl=pad(sum([s[0] for s in S],[]),dev,16); qx,ql=pad(sum([s[2] for s in S],[]),dev,16); y=torch.tensor(sum([s[3] for s in S],[]),device=dev)
        R=torch.tensor([s[1] for s in S],device=sd)
        k,v=net.encode_write(wx,wl); k=k.view(B,-1,net.dk); v=v.view(B,-1,net.dv); h=net.lower(qx); q=net.qkey(h,ql).view(B,-1,net.dk)
        K=torch.exp(-net.beta*(1-k@k.transpose(1,2))); kq=torch.exp(-net.beta*(1-q@k.transpose(1,2)))
        A=torch.linalg.solve(K.to(sd)+torch.diag_embed(R),kq.transpose(1,2).to(sd)).to(dev)      # N x Q weights
        m=A.transpose(1,2)@v; c=(A.transpose(1,2)*kq).sum(-1,keepdim=True)
        if JIT: u=.3+.7*torch.rand(B,m.shape[1],1,device=dev); m,c=m*u,c*u     # random read strength: similarity must not carry the answer
        lg=net.upper(h,ql,torch.cat([m,c],-1).view(-1,net.dv+1)); loss=F.cross_entropy(lg,y); tg=torch.tensor([s[4] for s in S],device=dev)
        dup=(R.to(dev)>1)[:,None,:]; align=F.cross_entropy((net.beta*(q@k.transpose(1,2))).masked_fill(dup,-1e4).reshape(-1,k.shape[1]),tg.view(-1),ignore_index=-1)
        ix,ia=icl(rng,64); x2,l2=pad(ix,dev,96 if max(map(len,ix))<=96 else 160); lg2=net.plain(x2,l2); y2=torch.tensor(ia,device=dev); l2_=F.cross_entropy(lg2,y2)
        opt.zero_grad(); (loss+l2_+.3*align).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
        if st%250==0 or st==steps-1:
            r=dict(step=st,mem_loss=loss.item(),align=align.item(),mem_acc=(lg.argmax(-1)==y).float().mean().item(),icl_loss=l2_.item(),icl_acc=(lg2.argmax(-1)==y2).float().mean().item(),t=time.time()-t0); log.append(r); print({k:round(v,3) for k,v in r.items()},flush=True)
    torch.save(dict(sd=net.state_dict(),log=log,seed=seed,steps=steps),out)
if __name__=="__main__": main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
