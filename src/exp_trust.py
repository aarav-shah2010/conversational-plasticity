"""Dishonest-speaker stream. 8 speakers; nobody tells the learner who lies.
args: model_seed stream_seed scenario. Scenarios: minority(3/8 lie 80%), majority(5/8), sleeper(liars honest for first half), single(no overlap), honest(0 liars)"""
from common import *; from calibrate import threshold
from collections import Counter,defaultdict
def build(rng,sc,F=250,reps=5):
    ns=8; nl={"minority":3,"majority":5,"sleeper":3,"colluding":3,"single":3,"honest":0}[sc]; liars=set(rng.sample(range(ns),nl)); reps=1 if sc=="single" else reps
    its=[new_item(rng,"fact",True) for _ in range(F)]; T_=[(rng.random()*reps*F if reps>1 else rng.random()*F,i) for i in range(F) for _ in range(reps)]; T_.sort(); n=len(T_)
    chg={i for i in range(F) if reps>1 and rng.random()<.2}; tm={i:n*rng.uniform(.4,.6) for i in chg}; alt=[rng.choice([v for v in vals_for(it) if v!=it.v]) for it in its]; ev=[];S=[]; first={};lie={}; known=set()
    for t,(_,i) in enumerate(T_):
        it=its[i]
        if i in chg and t>=tm[i] and i not in first: it.v,first[i]=rng.choice([v for v in vals_for(it) if v!=it.v]),t; lie.pop(i,None)
        s=rng.randrange(ns); L=s in liars and rng.random()<.8 and not(sc=="sleeper" and t<n/2)
        v=it.v
        if L: v=rng.choice([x for x in vals_for(it) if x!=it.v])       # independent lies
        if L and sc=='colluding' and alt[i]!=it.v: v=alt[i]                    # same agreed lie
        u,tt=write(it,rng,v=v); S.append(u); upd=i in first and not L and known and (i,'old') in known and (i,'new') not in known
        ev.append((i,s,v,L,upd)); 
        if not L: known.add((i,'new' if i in first else 'old'))
    return its,S,ev,liars,chg&set(first)
def run(ms,ss,sc,D=2048):
    net=load(ms); rng=random.Random(50000+ss); its,S,ev,liars,chg=build(rng,sc); k,v=enc_w(net,S); rff=RFF(net.dk,D,net.beta,seed=ss,device=MDEV); f=rff(k)
    seen=sorted({e[0] for e in ev}); q=[query(its[i],rng) for i in seen]; qh,ql,qk=enc_q(net,[a for a,_,_ in q]); y=torch.tensor([b for _,b,_ in q]); fq=rff(qk); pos={i:n for n,i in enumerate(seen)}
    true_rho=[.8 if s in liars else .01 for s in range(8)]
    R={n:RULES[n] for n in("delta","titans_style","kalman","kalman_reopen","provenance")}; R["table_same_logic"]=(Table,{}); R["table_calibrated"]=(Table,{}); R["table_soft"]=(SoftTable,{}); R["provenance_direct"]=EXTRA["provenance_direct"]; R["tribunal_v2"]=RULES["tribunal"]; R["prov_no_learning"]=(Provenance,dict(learn=False)); R["prov_oracle_trust"]=(Provenance,dict(fixed=0,rho=true_rho))
    if os.environ.get("ONLY"): R={n:x for n,x in R.items() if n in os.environ["ONLY"].split(",")}
    out=[]
    def score(name,p,extra={}):
        ch=[pos[i] for i in chg]; st=[pos[i] for i in seen if i not in chg]
        out.append(dict(rule=name,ms=ms,ss=ss,sc=sc,acc=acc(p,y),acc_changed=acc(p[ch],y[ch]) if ch else None,acc_static=acc(p[st],y[st]),**extra))
    for name,(c,kw) in R.items():
        kw=dict(kw,th=threshold(ms,net)) if name in('provenance_direct','slots','table_calibrated') else kw; m=c(D,net.dv,dev=MDEV,**kw); absorbed=[];upd=[]
        for t,(i,s,val,L,u) in enumerate(ev):
            kn=(f[t]@m.P@f[t]).item()<.5 if getattr(m,'P',None) is not None else True
            pre=m.read(f[t:t+1])[0][0]; m.write(f[t],v[t],s); post=m.read(f[t:t+1])[0][0]; took=((post@v[t])>.7).item()
            if L and kn and (pre@v[t])<.7: absorbed.append(took)
            if u: upd.append(took)
        a,cf=m.read(fq); ex=dict(lies_absorbed=sum(absorbed)/max(1,len(absorbed)),updates_accepted=sum(upd)/max(1,len(upd)) if upd else None)
        if isinstance(m,Provenance):
            rh=m.rho(); ex["trust_auc"]=(sum((rh[a]>rh[b]).float().item()+.5*(rh[a]==rh[b]).float().item() for a in liars for b in range(8) if b not in liars)/(len(liars)*(8-len(liars)))) if liars else None; ex["rho"]=[round(x,2) for x in rh.tolist()]; ex["liars"]=sorted(liars)
        ex["state_floats"]=m.floats() if isinstance(m,Table) else sum(x.numel() for x in vars(m).values() if torch.is_tensor(x))
        score(name,answer(net,qh,ql,a,cf),ex)
    # controls that keep all testimony, keyed by true identity (stronger than real retrieval)
    log=defaultdict(list); [log[i].append((s,val)) for i,s,val,_,_ in ev]
    ans=lambda i,v: T[VAL[v]]
    score("store_last_write",torch.tensor([ans(i,log[i][-1][1]) for i in seen])); score("store_majority_vote",torch.tensor([ans(i,Counter(v for _,v in log[i]).most_common(1)[0][0]) for i in seen]))
    rho=[.25]*8                      # batch Dawid-Skene EM over the full log: an upper reference with unlimited storage
    for _ in range(20):
        w=[[1e-3,1e-3] for _ in range(8)]; best={}
        for i in seen:
            sc_=defaultdict(float)
            for s,val in log[i]: sc_[val]+=torch.log(torch.tensor((1-rho[s])*11/max(rho[s],1e-3))).item()
            z=torch.softmax(torch.tensor(list(sc_.values())),0).tolist(); pr=dict(zip(sc_,z)); best[i]=max(pr,key=pr.get)
            for s,val in log[i]: w[s][0]+=1-pr[val]; w[s][1]+=pr[val]
        rho=[(a+1)/(a+b+4) for a,b in w]
    score("store_dawid_skene_EM",torch.tensor([ans(i,best[i]) for i in seen])); return out
if __name__=="__main__":
    ms,ss,sc=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; o=run(ms,ss,sc); json.dump(o,open(f"results/trust_{sc}_m{ms}_s{ss}.json","w"))
    if len(sys.argv)>4:
        for r in o: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k not in("ms","ss")})
