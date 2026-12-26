"""Skills from examples. args: model_seed skill_seed [verbose]. Env: LAT_LR, LAT_STEPS, PRIOR, FT_LR, FT_STEPS, ONLY"""
from common import *; import copy,torch.nn as nn
from exp_ft import LoRA
E=os.environ; LR=float(E.get("LAT_LR",.1)); ST=int(E.get("LAT_STEPS",150)); PR=float(E.get("PRIOR",.01)); FLR=float(E.get("FT_LR",3e-4)); LLR=float(E.get("LORA_LR",3e-3)); FS=int(E.get("FT_STEPS",30)); ONLY=E.get("ONLY","").split(",") if E.get("ONLY") else None
def skill(rng,ty):
    n=name(rng,3,True)
    if ty=="plus": k=rng.randrange(1,10); f=[(x+k)%10 for x in range(10)]
    elif ty=="reflect": k=rng.randrange(10); f=[(k-x)%10 for x in range(10)]
    else: k=None; f=list(range(10)); rng.shuffle(f)
    return n,k,f
def ask(n,x,t): return fill(Q_RULE[t],S=[SYL[i] for i in n],N=DIG[x])
def lat_fit(net,h,l,y,own,M,g0,prior=None,R=6):
    """h,l,y: all examples; own: skill index per example. Returns one unit value per skill (best of R restarts, judged on the examples only)."""
    g=torch.Generator().manual_seed(0); y=y.to(DEV); own=own.to(DEV); dv=net.dv; E_=len(y)
    if prior is None: z=torch.randn(R,M,dv,generator=g).to(DEV)*.3; dec=lambda z: F.normalize(z,dim=-1)
    else: mu,L=prior; z=torch.randn(R,M,dv,generator=g).to(DEV)*.3; dec=lambda z: F.normalize(mu+z@L.T,dim=-1)
    z.requires_grad_(True); opt=torch.optim.Adam([z],lr=LR); H=h.repeat(R,1,1); Lh=l.repeat(R); Y=y.repeat(R)
    def ce(z): v=dec(z)[:,own].reshape(-1,dv); return F.cross_entropy(net.upper(H,Lh,torch.cat([v,torch.ones(len(v),1,device=DEV)],-1)*g0),Y,reduction='none').view(R,E_)
    for _ in range(ST): c=ce(z); loss=c.sum()+(PR*z.pow(2).sum() if prior is not None else 0); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        t=torch.zeros(R,M,device=DEV).index_add_(1,own,ce(z))+(PR*z.pow(2).sum(-1) if prior is not None else 0); b=t.argmin(0); return dec(z)[b,torch.arange(M,device=DEV)]
def finetune(net0,ex,base,rng,lora):
    net=copy.deepcopy(net0)
    if lora:
        for b in list(net.lo)+list(net.up): b.qkv=LoRA(b.qkv); b.f1=LoRA(b.f1); b.f2=LoRA(b.f2)
        ps=[p for n,p in net.named_parameters() if n.endswith(('.a','.b'))]
    else: ps=list(net.parameters())
    for p in ps: p.requires_grad_(True)
    opt=torch.optim.AdamW(ps,lr=LLR if lora else FLR,weight_decay=0); K=len(ex)
    for _ in range(FS):
        B=ex+[rng.choice(base) for _ in range(12)]; x,l=pad([ids(q) for q,_ in B],DEV,16); L=F.cross_entropy(net.plain(x,l),torch.tensor([a for _,a in B],device=DEV),reduction='none'); opt.zero_grad(); (L[:K].mean()+L[K:].mean()).backward(); torch.nn.utils.clip_grad_norm_(ps,1.); opt.step()
        if L[:K].max().item()<.05: break
    return net
@torch.no_grad()
def plain(net,Q): x,l=pad([ids(q) for q in Q],DEV); return net.plain(x,l).argmax(-1).cpu()
def run(ms,ss,M=12):
    net=load(ms); rng=random.Random(70000+ss); base=[query(it,rng)[:2] for it in BASE]; by=torch.tensor([a for _,a in base]); bh,bl,bk=enc_q(net,[q for q,_ in base]); out=[]; want=lambda n: ONLY is None or n in ONLY
    pv=enc_w(net,[write(new_item(rng,rng.choice(["fact","voc","pref","rule"])),rng)[0] for _ in range(800)])[1]; mu=pv.mean(0); L=torch.linalg.cholesky(torch.cov(pv.T)+1e-5*torch.eye(net.dv,device=pv.device)); prior=(mu.to(DEV),L.to(DEV))
    stm=enc_w(net,[write(Item("rule",n=name(rng,3),v=k),rng)[0] for k in range(1,10)])[1]; b0=acc(plain(net,[q for q,_ in base]),by)
    # g0: typical read strength in training, measured on training-name rules; every method reads near it
    ti=[new_item(rng,"rule") for _ in range(300)]; g0=torch.exp(-net.beta*(1-(enc_w(net,[write(i,rng)[0] for i in ti])[0]*enc_q(net,[query(i,rng)[0] for i in ti])[2]).sum(-1))).median().item()
    for ty in("plus","reflect","permute"):
        SK=[skill(rng,ty) for _ in range(M)]; order=[rng.sample(range(10),10) for _ in SK]; te=[rng.randrange(3) for _ in SK]
        for K in(1,2,4):
            ex=[(m,x,te[m]) for m in range(M) for x in order[m][:K]]; own=torch.tensor([m for m,_,_ in ex]); eq=[ask(SK[m][0],x,t) for m,x,t in ex]; ey=torch.tensor([T[DIG[SK[m][2][x]]] for m,x,_ in ex]); h,l,ek=enc_q(net,eq)
            ts=[(m,x,(te[m]+1+j)%3) for m in range(M) for x in order[m][K:] for j in(0,1)]; tq=[ask(SK[m][0],x,t) for m,x,t in ts]; ty_=torch.tensor([T[DIG[SK[m][2][x]]] for m,x,_ in ts]); th,tl,tk=enc_q(net,tq)
            key=F.normalize(torch.stack([ek[own==m].mean(0) for m in range(M)]),dim=-1)
            def through_table(v,q,key=key,g=g0):    # full path: the skill's name selects the stored value; nothing else is kept
                s=torch.exp(-net.beta*(1-q@key.T)); c,i=s.max(-1); c=c*(c>.3)*g; return v.cpu()[i]*c[:,None],c
            def rec(nm,p,pe,b,ms_=None): out.append(dict(exp="skill",rule=nm,ms=ms,ss=ss,type=ty,K=K,unseen=acc(p,ty_),seen=acc(pe,ey),base=b,ms_per_skill=ms_))
            def rec_v(nm,v,t0,**kw):
                dt=1e3*(time.time()-t0)/M; a,c=through_table(v,tk,**kw); a2,c2=through_table(v,ek,**kw); a3,c3=through_table(v,bk,**kw); rec(nm,answer(net,th,tl,a,c),answer(net,h,l,a2,c2),acc(answer(net,bh,bl,a3,c3),by),dt)
            for nm,pr in(("latent",None),("latent_prior",prior)):
                if want(nm): t0=time.time(); rec_v(nm,lat_fit(net,h,l,ey,own,M,g0,pr),t0)
            if want("known_family"):
                t0=time.time(); 
                with torch.no_grad(): c=torch.stack([F.cross_entropy(net.upper(h,l,(g0*torch.cat([stm[k].expand(len(ey),-1),torch.ones(len(ey),1)],-1)).to(DEV)),ey.to(DEV),reduction='none').cpu() for k in range(9)])
                rec_v("known_family",stm[torch.zeros(9,M).index_add_(1,own,c).argmin(0)],t0)
            if ty=="plus" and want("statement"): t0=time.time(); sk,sv=enc_w(net,[write(Item("rule",n=n,v=k),rng)[0] for n,k,_ in SK]); rec_v("statement",sv,t0,key=sk,g=1.)
            if want("example_store"): rec("example_store",torch.zeros(len(ty_)),ey,b0,0.)
            if want("context"):
                cx=lambda Q: [sum([ask(SK[m][0],x,te[m])+[DIG[SK[m][2][x]],"<sep>"] for x in order[m][:K]],[])+ask(SK[m][0],xx,t) for m,xx,t in Q]; rec("context",plain(net,cx(ts)),plain(net,cx(ex)),b0)
            for nm,lo in(("finetune_replay",False),("lora_replay",True)):
                if not want(nm): continue
                p=[];pe=[];b=[];dt=0
                for m in range(M):
                    t0=time.time(); n2=finetune(net,[(q,a.item()) for q,a,o in zip(eq,ey,own) if o==m],base,rng,lo); dt+=time.time()-t0; p.append(plain(n2,[q for q,z in zip(tq,ts) if z[0]==m])); pe.append(plain(n2,[q for q,o in zip(eq,own) if o==m])); b.append(acc(plain(n2,[q for q,_ in base]),by))
                rec(nm,torch.cat(p),torch.cat(pe),sum(b)/M,1e3*dt/M)
    return out
if __name__=="__main__":
    ms,ss=int(sys.argv[1]),int(sys.argv[2]); o=run(ms,ss); json.dump(o,open(f"results/skill_m{ms}_s{ss}.json","w"))
    if len(sys.argv)>3:
        for r in o: print(r["type"],r["K"],r["rule"],{k:(None if r[k] is None else round(r[k],3)) for k in("unseen","seen","base","ms_per_skill")})
