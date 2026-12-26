"""Online gradient baselines on the same stream. Generous setup: an oracle converts each utterance into a clean QA pair.
args: model_seed stream_seed N method lr. methods: full, lora, full_er, lora_er"""
from common import *; import exp_stream,copy,torch.nn as nn
class LoRA(nn.Module):
    def __init__(s,l,r=8):
        super().__init__(); s.l=l; s.a=nn.Parameter(torch.randn(l.in_features,r,device=DEV)*.02); s.b=nn.Parameter(torch.zeros(r,l.out_features,device=DEV))
    def forward(s,x): return s.l(x)+x@s.a@s.b*2
def run(ms,ss,N,meth,lr,K=8):
    net=load(ms); rng=random.Random(9000+ss); S,ev=exp_stream.build(rng,N)
    if meth.startswith("lora"):
        for b in list(net.lo)+list(net.up): b.qkv=LoRA(b.qkv); b.f1=LoRA(b.f1); b.f2=LoRA(b.f2)
        ps=[p for n,p in net.named_parameters() if n.endswith(('.a','.b'))]
    else: ps=list(net.parameters())
    for p in ps: p.requires_grad_(True)
    opt=torch.optim.AdamW(ps,lr=lr,weight_decay=0); er=meth.endswith("er")
    iq=[qheld(it,rng,t) for it,t,_ in ev]; tq=[]
    for it,t,_ in ev:
        c=[query(it,rng) for _ in range(12)]; c=[(q,a) for q,a,tt in c if not held_pair(it.kind,t,tt)] or [c[0][:2]]; tq.append(c)
    base=[query(it,rng)[:2] for it in BASE]; cur={}; last=[]
    def ev_acc(L):
        x,l=pad([ids(q) for q,_ in L],DEV,24)
        with torch.no_grad(): return acc(net.plain(x,l).argmax(-1).cpu(),[a for _,a in L])
    r=dict(rule=f"online_{meth}",lr=lr,ms=ms,ss=ss,N=N); one=[];tm=0;steps=0; cks=[x for x in(1,50,200,500,1000,2000) if x<=N]; r["base@0"]=ev_acc(base)
    for i in range(N):
        cur[ev[i][0].key()]=i; t0=time.time(); new=tq[i]
        for k in range(K):
            B=[new[k%len(new)]]
            if er and i>0: B+= [rng.choice(tq[j]) for j in rng.sample(list(cur.values()),min(12,len(cur)))]+[rng.choice(base) for _ in range(3)]
            x,l=pad([ids(q) for q,_ in B],DEV,16); y=torch.tensor([a for _,a in B],device=DEV); L=F.cross_entropy(net.plain(x,l),y,reduction='none'); opt.zero_grad(); L.mean().backward(); torch.nn.utils.clip_grad_norm_(ps,1.); opt.step(); steps+=1
            if L[0].item()<.1: break
        tm+=time.time()-t0; one.append(ev_acc([iq[i]]))
        if i+1 in cks: ix=sorted(cur.values()); r[f"ret@{i+1}"]=ev_acc([iq[j] for j in ix]); r[f"base@{i+1}"]=ev_acc(base)
    r.update(one_shot=sum(one)/N,write_ms=1e3*tm/N,steps_per_write=steps/N); return r
if __name__=="__main__":
    ms,ss,N,meth,lr=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],float(sys.argv[5]); o=run(ms,ss,N,meth,lr); print({k:(round(v,4) if isinstance(v,float) else v) for k,v in o.items()},flush=True)
    json.dump(o,open(f"results/ft_{meth}_lr{lr}_m{ms}_s{ss}_N{N}.json","w"))
