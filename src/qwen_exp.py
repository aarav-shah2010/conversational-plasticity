import os,sys,random,time,json,math,torch,torch.nn as nn,torch.nn.functional as F
from collections import defaultdict
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from qwen_data import *; from memory import *; from model import RFF
from transformers import AutoModelForCausalLM,AutoTokenizer
SMOKE=os.environ.get("SMOKE")=="1"; EVAL=os.environ.get('EVAL_ONLY')=='1'      # re-score saved heads: soft table added, one teacher in the retention stream
SEED=int(sys.argv[1]); TAG=f"{'rich' if RICH else 'narrow'}_s{SEED}"; dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(SEED); MID="Qwen/Qwen2.5-0.5B-Instruct"; LYR=12
tok=AutoTokenizer.from_pretrained(MID); lm=AutoModelForCausalLM.from_pretrained(MID,dtype=torch.float32).to(dev).eval(); [p.requires_grad_(False) for p in lm.parameters()]
PAD=tok.pad_token_id; first=lambda w: tok(w,add_special_tokens=False).input_ids[0]
for c in C:                                     # answers scored on first token: keep only values whose first token is unique in the category
    seen=set(); C[c]=[w for w in C[c] if not(first(w) in seen or seen.add(first(w)))]
Q="<|im_start|>system\nAnswer with one word. If you do not know, answer unknown.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"; UNK=first("unknown")
class Heads(nn.Module):
    """The only trained parameters: write key/value heads, question key head, and the projection back into the frozen model."""
    def __init__(s,d,dk=64,dv=128):
        super().__init__(); s.dk,s.dv=dk,dv; s.beta=10.; s.n=nn.LayerNorm(d); s.att=nn.ModuleDict({k:nn.Sequential(nn.Linear(d,128),nn.Tanh(),nn.Linear(128,4)) for k in("k","v","q")})
        s.pr=nn.ModuleDict({k:nn.Sequential(nn.Linear(4*d,512),nn.GELU(),nn.Linear(512,o)) for k,o in(("k",dk),("v",dv),("q",dk))}); s.ro=nn.Sequential(nn.Linear(dv+1,512),nn.GELU(),nn.Linear(512,d))
    def pool(s,w,h,m): h=s.n(h.float()); a=s.att[w](h).masked_fill(~m[...,None],-1e4).softmax(1); return F.normalize(s.pr[w]((a.transpose(1,2)@h).flatten(1)),dim=-1)
H=Heads(lm.config.hidden_size).to(dev)
def batch(S,side='right'):
    T=[tok(x,add_special_tokens=False).input_ids for x in S]; L=max(map(len,T)); x=torch.full((len(T),L),PAD); m=torch.zeros(len(T),L,dtype=torch.bool)
    for i,t in enumerate(T):
        if side=='left': x[i,L-len(t):]=torch.tensor(t); m[i,L-len(t):]=True
        else: x[i,:len(t)]=torch.tensor(t); m[i,:len(t)]=True
    return x.to(dev),m.to(dev)
class Stop(Exception): pass
hook={}
def pre(mod,args,kw):
    h=args[0] if args else kw["hidden_states"]
    if hook.get("grab"): hook["h"]=h; raise Stop
    if "add" in hook: h=h.clone(); h[:,-1]=h[:,-1]+hook["add"].to(h.dtype); return ((h,)+tuple(args[1:]),kw) if args else (args,{**kw,"hidden_states":h})
lm.model.layers[LYR].register_forward_pre_hook(pre,with_kwargs=True)
def lower(S,side='right'):
    x,m=batch(S,side); hook["grab"]=True
    with torch.no_grad(),torch.autocast('cuda',torch.float16):
        try: lm.model(input_ids=x,attention_mask=m.long())
        except Stop: pass
    hook.pop("grab"); return x,m,hook.pop("h")
def run_lm(x,m,add=None):
    if add is not None: hook["add"]=add
    with torch.autocast('cuda',torch.float16): h=lm.model(input_ids=x,attention_mask=m.long()).last_hidden_state[:,-1]
    hook.pop("add",None); return lm.lm_head(h.float() if lm.lm_head.weight.dtype==torch.float32 else h).float()
def fact(rng,test=False,rels=None,heldv=None):
    r=rng.choice(rels or range(NTR)); vs=C[R[r][0]]; ix=[i for i in range(len(vs)) if heldv is None or held_value(0,i)==heldv]; return [name(rng,test),r,rng.choice(ix)]
val=lambda f: C[R[f[1]][0]][f[2]]
def session(rng,N,Qn):
    F_={};W=[];nz=[];last={}
    while len(W)<N:
        if F_ and rng.random()<.2:
            f=rng.choice(list(F_.values())); vs=C[R[f[1]][0]]; f[2]=rng.choice([i for i in range(len(vs)) if i!=f[2] and not held_value(0,i)]); nz[last[f[0],f[1]]]=1e4; cor=True
        else:
            f=fact(rng,heldv=False)
            if F_ and rng.random()<.4: f[0]=rng.choice(list(F_.values()))[0]    # several facts per person
            if (f[0],f[1]) in F_: continue
            F_[f[0],f[1]]=f; cor=False
        last[f[0],f[1]]=len(W); W.append(decl(rng,f[1],f[0],val(f),cor=cor)); nz.append(.05)
    qs=[];y=[];tg=[]
    for _ in range(Qn):
        if rng.random()<.1: g=rng.choice(GTR); qs.append(g); y.append(GA[g]); tg.append(-1); continue     # locality: keep the frozen model's answer
        if rng.random()<.15:
            f=fact(rng)
            if rng.random()<.5: f[0]=rng.choice(list(F_.values()))[0]
            if (f[0],f[1]) not in F_: qs.append(ques(rng,f[1],f[0])); y.append(UNK); tg.append(-1); continue
        f=rng.choice(list(F_.values())); qs.append(ques(rng,f[1],f[0])); y.append(first(val(f))); tg.append(last[f[0],f[1]])
    return W,nz,qs,y,tg
GTR=[f"What is the capital of {c}?" for c in "Germany Russia China India Canada Greece Portugal Norway Austria Ireland Cuba Peru Poland Kenya".split()]+[f"What is the opposite of {w}?" for w in "cold down small fast light old happy open wet early hard rich".split()]+["How many legs does a dog have?","How many hours are in a day?","How many months are in a year?","What color is snow?","What color is a banana?","What color is blood?","Which animal says moo?","Which animal lays eggs and says cluck?","What is three plus four?","What is nine minus five?","What do cows produce?","What is the hottest season?","Which language is spoken in France?","Which language is spoken in Japan?","Who painted the Mona Lisa?","What is the tallest animal?","What is the chemical symbol for oxygen?","How many wheels does a car have?","What is the past tense of eat?","What is the plural of mouse?","What is the largest planet?","What is boiled water turned into?"]
GA={}
def train(steps,B=6,N=20,Qn=20):
    rng=random.Random(SEED+77); opt=torch.optim.AdamW(H.parameters(),lr=1e-3,weight_decay=.01); sc=torch.amp.GradScaler('cuda'); t0=time.time()
    for st in range(steps):
        for g in opt.param_groups: g['lr']=6e-4*min(1,(st+1)/100)*max(.03,min(1,2*(1-st/steps)))
        S=[session(rng,N,Qn) for _ in range(B)]; _,wm,wh=lower(sum([s[0] for s in S],[])); qx,qm,qh=lower([Q.format(q=q) for s in S for q in s[2]],'left')
        k=H.pool("k",wh,wm).view(B,N,-1); v=H.pool("v",wh,wm).view(B,N,-1); q=H.pool("q",qh,qm).view(B,Qn,-1); R_=torch.tensor([s[1] for s in S],device=dev)
        K=torch.exp(-H.beta*(1-k@k.transpose(1,2))); kq=torch.exp(-H.beta*(1-q@k.transpose(1,2))); A_=torch.linalg.solve(K+torch.diag_embed(R_),kq.transpose(1,2)).transpose(1,2); m=A_@v; c=(A_*kq).sum(-1,keepdim=True)
        lg=run_lm(qx,qm,H.ro(torch.cat([m,c],-1)).flatten(0,1)); y=torch.tensor(sum([s[3] for s in S],[]),device=dev); tg=torch.tensor(sum([s[4] for s in S],[]),device=dev)
        al=F.cross_entropy((H.beta*(q@k.transpose(1,2))).masked_fill((R_>1)[:,None],-1e4).flatten(0,1),tg,ignore_index=-1); loss=F.cross_entropy(lg,y)+.3*al
        opt.zero_grad(); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(H.parameters(),1.); sc.step(opt); sc.update()
        if st%200==0 or st==steps-1: print(dict(seed=SEED,step=st,loss=round(loss.item(),3),align=round(al.item(),3),acc=round((lg.argmax(-1)==y).float().mean().item(),3),t=round(time.time()-t0)),flush=True)
@torch.no_grad()
def encw(S): 
    k=[];v=[]
    for i in range(0,len(S),128): _,m,h=lower(S[i:i+128]); k.append(H.pool("k",h,m)); v.append(H.pool("v",h,m))
    return torch.cat(k),torch.cat(v)
@torch.no_grad()
def encq(S):
    o=[]
    for i in range(0,len(S),128): _,m,h=lower([Q.format(q=q) for q in S[i:i+128]],'left'); o.append(H.pool("q",h,m))
    return torch.cat(o)
@torch.no_grad()
def ans(S,m=None,c=None,raw=False):
    o=[]
    for i in range(0,len(S),64):
        x,mk=batch([q if raw else Q.format(q=q) for q in S[i:i+64]],'left'); o.append(run_lm(x,mk,None if m is None else H.ro(torch.cat([m[i:i+64],c[i:i+64].view(-1,1)],-1))).argmax(-1).cpu())
    return torch.cat(o)
acc=lambda p,y: (p==torch.tensor(y)).float().mean().item() if len(y) else None
def word_ok(t,w): t=tok.decode([int(t)]).strip().lower(); return len(t)>=2 and w.lower().startswith(t)      # case-insensitive first token
def score(p,ws): return sum(word_ok(t,w) for t,w in zip(p.tolist(),ws))/max(1,len(ws))
@torch.no_grad()
def gen_acc(S,ws,n=10):      # baselines: free greedy generation, right if the word appears anywhere (lenient)
    import re; ok=0
    for i in range(0,len(S),48):
        x,m=batch(S[i:i+48],'left')
        with torch.autocast('cuda',torch.float16): o=lm.generate(input_ids=x,attention_mask=m.long(),max_new_tokens=n,do_sample=False,pad_token_id=PAD)
        for t,w in zip(tok.batch_decode(o[:,x.shape[1]:],skip_special_tokens=True),ws[i:i+48]): ok+=re.search(r"\b"+re.escape(w.lower())+r"s?\b",t.lower()) is not None
    return ok/len(S)
GEN=["What is the capital of France?","What is the capital of Japan?","What is the capital of Italy?","What is the capital of Egypt?","What is the capital of Spain?","What is the opposite of hot?","What is the opposite of up?","What is the opposite of big?","How many legs does a spider have?","How many days are in a week?","What color is the sky on a clear day?","What color is grass?","What planet do we live on?","Which animal says meow?","Which animal says woof?","What is two plus two?","What is ten minus three?","What is the first month of the year?","What is the last month of the year?","What do bees make?","What gas do humans need to breathe?","What is frozen water called?","Which language is spoken in Brazil?","Which language is spoken in Germany?","Who wrote Hamlet?","What is the largest ocean?","What is the chemical symbol for gold?","What star is at the center of the solar system?","How many wheels does a bicycle have?","What is the past tense of go?"]
def events(ss,N):
    rng=random.Random(9000+ss); F_={};ev=[];S=[]
    while len(S)<N:
        if F_ and rng.random()<.15: f=rng.choice(list(F_.values())); vs=C[R[f[1]][0]]; f[2]=rng.choice([i for i in range(len(vs)) if i!=f[2]]); cor=True
        else:
            f=fact(rng,True,rels=range(16)); cor=False
            if (f[0],f[1]) in F_: continue
            F_[f[0],f[1]]=f
        ev.append((tuple(f),cor)); S.append(decl(rng,f[1],f[0],val(f),cor=cor))
    return rng,ev,S
def stream(ss,N,D=4096):
    rng,ev,S=events(ss,N); k,v=encw(S); rff=RFF(H.dk,D,H.beta,seed=ss,device=dev); f=rff(k); lastix={}; [lastix.__setitem__(e[0][:2],i) for i,e in enumerate(ev)]; ix=sorted(lastix.values()); y=[val(ev[i][0]) for i in range(N)]
    qs=[ques(rng,e[0][1],e[0][0]) for e in ev]; qh=[ques(rng,e[0][1],e[0][0],held=True) for e in ev]; KS=encq(qs); KH=encq(qh); fs=rff(KS); fh=rff(KH); uf=[fact(rng,True) for _ in range(150)]; uq=[ques(rng,a[1],a[0]) for a in uf]; KU=encq(uq); fu=rff(KU); g0=ans(GEN); KG=encq(GEN); fg=rff(KG); out=[]
    grp=dict(all=ix,trained_rel=[i for i in ix if ev[i][0][1]<NTR],new_rel=[i for i in ix if ev[i][0][1]>=NTR],seen_value=[i for i in ix if ev[i][0][1]<NTR and not held_value(0,ev[i][0][2])],new_value=[i for i in ix if ev[i][0][1]<NTR and held_value(0,ev[i][0][2])],oldest_quarter=[i for i in ix if i<N//4])
    f0,fs0,fh0,fu0,fg0=f,fs,fh,fu,fg
    for nme in("hebbian","delta","titans_style","kalman_reopen","provenance","provenance_direct","slots","slots_soft","wide_matched"):
        cls,kw={**RULES,**EXTRA}[nme]; f,fs,fh,fu,fg=f0,fs0,fh0,fu0,fg0; Dr=D
        if nme=="wide_matched": Dr=int(D*(D+H.dv)/(H.dv+1))//2*2; rw=RFF(H.dk,Dr,H.beta,seed=ss,device=dev); f=None; fs,fh,fu,fg=KS,KH,KU,KG
        m=cls(Dr,H.dv,dev=dev,**{**kw,'th':TH}); a1=[];c1=[];t=0; rd=(lambda z,m=m: m.read(z)) if f is not None else (lambda z,m=m: tuple(torch.cat(x) for x in zip(*[m.read(rw(z[j:j+100])) for j in range(0,len(z),100)])))
        for i in range(N): t0=time.time(); fi=f[i] if f is not None else rw(k[i]); m.write(fi,v[i],0 if EVAL else i%8); torch.cuda.synchronize(); t+=time.time()-t0; a,c=rd(fh[i:i+1]); a1.append(a); c1.append(c)
        r=dict(exp="stream",rule=nme,seed=SEED,ss=ss,N=N,write_ms=1e3*t/N,one_shot_newphrasing=score(ans(qh,torch.cat(a1),torch.cat(c1)),y))
        for tag,fq,qq in(("",fs,qs),("_newphrasing",fh,qh)): a,c=rd(fq); p=ans([qq[i] for i in ix],a[ix],c[ix]); [r.__setitem__(f"final_{g}{tag}",score(p[[ix.index(i) for i in j]],[y[i] for i in j])) for g,j in grp.items() if j]
        a,c=rd(fu); r["abstain"]=(ans(uq,a,c)==UNK).float().mean().item(); a,c=rd(fg); r["general_same_answer"]=(ans(GEN,a,c)==g0).float().mean().item(); out.append(r)
    st=torch.exp(-H.beta*(1-(KS*k).sum(-1))); pm=st[torch.randperm(N,generator=torch.Generator().manual_seed(0)).to(st.device)]
    out.append(dict(exp="strength",rule="direct_read",seed=SEED,ss=ss,N=N,real=score(ans(qs,v*st[:,None],st),y),shuffled=score(ans(qs,v*pm[:,None],pm),y),full=score(ans(qs,v,torch.ones_like(st)),y),strength_mean=st.mean().item()))
    Y=[y[i] for i in ix]; qk=encq(qh); P=lambda js,i: "<|im_start|>system\nAnswer with one word, using the notes. Later notes override earlier ones.\nNotes:\n"+"\n".join(S[j] for j in js)+f"<|im_end|>\n<|im_start|>user\n{qh[i]}<|im_end|>\n<|im_start|>assistant\n"
    sim=qk@k.T; near=lambda i,n: sorted(sim[i].topk(min(n,N)).indices.tolist())
    for nm,pr in dict(frozen=[Q.format(q=qh[i]) for i in ix],rag_top4=[P(near(i,4),i) for i in ix],rag_top1=[P(near(i,1),i) for i in ix],given_exact_statement=[P([i],i) for i in ix],icl_last20=[P(range(max(0,N-20),N),i) for i in ix]).items(): out.append(dict(exp="stream",rule=nm,seed=SEED,ss=ss,N=N,final_all_newphrasing=gen_acc(pr,Y)))
    return out
def trust(ss,sc,Fn=200,reps=5,D=4096):
    rng=random.Random(50000+ss); nl=dict(minority=3,colluding=3,majority=5,honest=0)[sc]; liars=set(rng.sample(range(8),nl)); fs={}
    while len(fs)<Fn: f=fact(rng,True,rels=range(16)); fs[f[0],f[1]]=f
    fs=list(fs.values()); T=sorted((rng.random(),i) for i in range(Fn) for _ in range(reps)); n=len(T); cp={i:n*rng.uniform(.4,.6) for i in range(Fn) if rng.random()<.2}; alt=[rng.choice([j for j in range(len(C[R[f[1]][0]])) if j!=f[2]]) for f in fs]; ch=set();S=[];src=[]
    for t,(_,i) in enumerate(T):
        f=fs[i]; vs=C[R[f[1]][0]]
        if i in cp and t>=cp[i] and i not in ch: ch.add(i); f[2]=rng.choice([j for j in range(len(vs)) if j!=f[2]])
        s=rng.randrange(8); L=s in liars and rng.random()<.8; vi=f[2]
        if L: vi=alt[i] if sc=="colluding" and alt[i]!=f[2] else rng.choice([j for j in range(len(vs)) if j!=f[2]])
        S.append(decl(rng,f[1],f[0],vs[vi])); src.append(s)
    k,v=encw(S); rff=RFF(H.dk,D,H.beta,seed=ss,device=dev); f=rff(k); qs=[ques(rng,a[1],a[0],held=True) for a in fs]; fq=rff(encq(qs)); y=[val(a) for a in fs]; out=[]
    for nme,(cls,kw) in dict(delta=RULES["delta"],kalman=RULES["kalman"],kalman_reopen=RULES["kalman_reopen"],provenance=RULES["provenance"],provenance_direct=EXTRA["provenance_direct"],oracle=(Provenance,dict(fixed=0,rho=[.8 if s in liars else .01 for s in range(8)])),table=(Table,{}),table_soft=(SoftTable,{})).items():
        m=cls(D,H.dv,dev=dev,**{**kw,'th':TH}); [m.write(f[t],v[t],src[t]) for t in range(n)]; a,c=m.read(fq); r=dict(exp="trust",sc=sc,rule=nme,seed=SEED,ss=ss,acc=score(ans(qs,a,c),y))
        if isinstance(m,Provenance) and nl: rh=m.rho(); r["auc"]=sum((rh[a]>rh[b]).float().item() for a in liars for b in range(8) if b not in liars)/(nl*(8-nl))
        out.append(r)
    return out
if __name__=="__main__":
    GA.update(zip(GTR,ans(GTR).tolist())); steps=300 if SMOKE else 2000
    if EVAL:
        import glob; H.load_state_dict(torch.load(glob.glob(f"/kaggle/input/**/qwen_heads_{TAG}.pt",recursive=True)[0],map_location=dev))
    else: train(steps); torch.save(H.state_dict(),f"qwen_heads_{TAG}.pt")
    H.eval()
    rng=random.Random(4242); fs=[fact(rng,False,heldv=False) for _ in range(300)]     # threshold from TRAINING names/relations/values only
    _,a=encw([decl(rng,x[1],x[0],val(x)) for x in fs]); _,b=encw([decl(rng,x[1],x[0],val(x)) for x in fs]); o=[[x[0],x[1],rng.choice([j for j in range(len(C[R[x[1]][0]])) if j!=x[2]])] for x in fs]; _,d=encw([decl(rng,x[1],x[0],val(x)) for x in o])
    ds=((a-b)**2).sum(-1); dd=((a-d)**2).sum(-1); TH=float((ds.quantile(.95)+dd.quantile(.05))/2); print("threshold",TH,"same95",ds.quantile(.95).item(),"diff5",dd.quantile(.05).item(),flush=True); res=[dict(exp="calib",seed=SEED,th=TH,same95=ds.quantile(.95).item(),diff5=dd.quantile(.05).item())]
    for ss in range(1 if SMOKE else 3):
        res+=stream(ss,60 if SMOKE else 1000); json.dump(res,open(f"qwen_results_{TAG}.json","w"))
        for sc in("honest","minority","colluding","majority"): res+=trust(ss,sc,*( (20,3) if SMOKE else ())); json.dump(res,open(f"qwen_results_{TAG}.json","w"))
        print("done stream seed",ss,flush=True)
    for r in res: r["cond"]="rich" if RICH else "narrow"
    json.dump(res,open(f"qwen_results_{TAG}.json","w"))
