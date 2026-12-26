"""Retention stream: N interactions, context reset after each, no retrieval. args: model_seed stream_seed N D"""
from common import *; from calibrate import threshold
def build(rng,N):
    items={};S=[];ev=[]
    while len(S)<N:
        if items and rng.random()<.15:
            it=rng.choice(list(items.values())); o=it.v; nv=rng.choice([v for v in vals_for(it) if v!=o]); it.v=nv; cor=True
        else:
            it=new_item(rng,rng.choice(["fact"]*6+["voc"]*2+["rule"]*2),test=True); cor=False
            if it.key() in items: continue
            items[it.key()]=it
        s,t=write(it,rng,cor=cor); c=Item(it.kind,it.n,it.r,it.v,it.u); ev.append((c,t,cor)); S.append(s)
    return S,ev
def run(ms,ss,N,D):
    net=load(ms); rng=random.Random(9000+ss); S,ev=build(rng,N); k,v=enc_w(net,S); rff=RFF(net.dk,D,net.beta,seed=ss,device=MDEV); f=rff(k)
    iq=[qheld(it,rng,t) for it,t,_ in ev]; ih,il,iqk=enc_q(net,[q for q,_ in iq]); iy=torch.tensor([a for _,a in iq])
    last={};[last.__setitem__(it.key(),i) for i,(it,_,_) in enumerate(ev)]
    base=[query(it,rng) for it in BASE]; bh,bl,bk=enc_q(net,[q for q,_,_ in base]); by=torch.tensor([a for _,a,_ in base])
    unk=[query(new_item(rng,rng.choice(["fact","voc","rule"]),True),rng)[0] for _ in range(300)]; uh,ul,uk=enc_q(net,unk)
    kinds=[it.kind for it,_,_ in ev]; cks=[x for x in(1,50,200,500,1000,2000,4000) if x<=N]; out=[]
    for name,(cls,kw) in {**RULES,**EXTRA}.items():
        if os.environ.get("ONLY") and name not in os.environ["ONLY"].split(","): continue
        if name=='tribunal': continue
        kw=dict(kw,th=threshold(ms,net)) if name in('provenance_direct','slots','slots_soft','table_calibrated') else kw; Dr=int(D*(D+net.dv)/(net.dv+1))//2*2 if name=='wide_matched' else D; rf=rff if Dr==D else RFF(net.dk,Dr,net.beta,seed=ss,device=MDEV); m=cls(Dr,net.dv,dev=MDEV,**kw); g=torch.Generator().manual_seed(0); src=[0]*N if name in EXTRA or os.environ.get('ONE_TEACHER')=='1' else torch.randint(0,8,(N,),generator=g).tolist(); imm_m=[];imm_c=[];t0=time.time(); fq=rf(iqk); r=dict(rule=name,one_teacher=len(set(src))==1,Dr=Dr,ms=ms,ss=ss,N=N,D=D)
        wt=0
        # repaired variants are tested with one teacher (src=0); the pre-registered v1 keeps random speakers
        for i in range(N):
            fi=rf(k[i:i+1])[0]; t=time.time(); m.write(fi,v[i],src[i]); wt+=time.time()-t
            a,c=m.read(fq[i:i+1]); imm_m.append(a);imm_c.append(c)
            if i+1 in cks:
                cur={}
                for j in range(i+1): cur[ev[j][0].key()]=j
                ix=torch.tensor(sorted(cur.values())); a,c=m.read(fq[ix]); p=answer(net,ih[ix],il[ix],a,c); r[f"ret@{i+1}"]=acc(p,iy[ix])
                if i+1==N:
                    for K in("fact","voc","rule"):
                        s=[n for n,j in enumerate(ix.tolist()) if kinds[j]==K]; r[f"final_{K}"]=acc(p[s],iy[ix][s])
                    s=[n for n,j in enumerate(ix.tolist()) if ev[j][2]]; r["final_corrected"]=acc(p[s],iy[ix][s])
                    s=[n for n,j in enumerate(ix.tolist()) if j<N//4]; r["final_oldest_quarter"]=acc(p[s],iy[ix][s])
                a,c=m.read(rf(bk)); r[f"base@{i+1}"]=acc(answer(net,bh,bl,a,c),by)
        p=answer(net,ih,il,torch.cat(imm_m),torch.cat(imm_c)); r["one_shot"]=acc(p,iy); s=[i for i in range(N) if ev[i][2]]; r["one_shot_correction"]=acc(p[s],iy[s])
        a,c=m.read(rf(uk)); r["abstain"]=(answer(net,uh,ul,a,c)==UNK).float().mean().item(); r["write_ms"]=1e3*wt/N; out.append(r)
    z=torch.zeros(len(bk),net.dv); fr=dict(rule="frozen",ms=ms,ss=ss,N=N,D=D,one_shot=acc(answer(net,ih,il,torch.zeros(N,net.dv),torch.zeros(N)),iy)); fr[f"base@{N}"]=acc(answer(net,bh,bl,z,torch.zeros(len(bk))),by); out.append(fr)
    # retrieval (stores every utterance) and pure in-context (last 7 utterances)
    ix=torch.tensor(sorted(last.values())); sim=iqk[ix]@k.T
    def ctx(sel): 
        L=[sum([ids(S[j])+[T["<sep>"]] for j in sorted(js)],[])+ids(iq[i][0]) for i,js in zip(ix.tolist(),sel)]; P=[]
        for a in range(0,len(L),256):
            x,l=pad(L[a:a+256],DEV); 
            with torch.no_grad(): P.append(net.plain(x,l).argmax(-1).cpu())
        return acc(torch.cat(P),iy[ix])
    out.append(dict(rule="rag_top4",ms=ms,ss=ss,N=N,D=D,**{f"ret@{N}":ctx(sim.topk(min(4,N)).indices.tolist())})); out.append(dict(rule="icl_last7",ms=ms,ss=ss,N=N,D=D,**{f"ret@{N}":ctx([list(range(max(0,N-7),N))]*len(ix))}))
    return out
if __name__=="__main__":
    ms,ss,N,D=map(int,sys.argv[1:5]); o=run(ms,ss,N,D); json.dump(o,open(f"results/stream_m{ms}_s{ss}_N{N}_D{D}.json","w"))
    if len(sys.argv)>5:
        for r in o: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k not in("ms","ss","N","D")})
