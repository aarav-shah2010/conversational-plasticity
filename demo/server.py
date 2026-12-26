"""Local demo. Binds to 127.0.0.1 only; no network access; learning is OFF until switched on. Run: python demo/server.py [model] [port]
model 10 (default) is the retrained network; model 0 is the first one, kept so that older checkpoints still open.
Every lesson is written to two separate memories: a fixed-size weight matrix, and a table with one entry per lesson."""
import sys,os,json,re,copy,random,torch,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Lock
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0,ROOT+"/src")
import common; common.DEV='cpu'
from common import *; import torch.nn.functional as F; from calibrate import threshold
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 10; PORT=int(sys.argv[2]) if len(sys.argv)>2 else 8765; D=2048; CK=ROOT+"/demo/checkpoints"; os.makedirs(CK,exist_ok=True)
net=load(SEED); TH=threshold(SEED,net); rff=RFF(net.dk,D,net.beta,seed=0); lock=Lock(); base_hash=sum(p.double().sum().item() for p in net.parameters())
class St: pass
S=St(); S.mem=ProvenanceDirect(D,net.dv,th=TH); S.tab=SoftTable(D,net.dv,th=TH); S.learn=False; S.ctx=[]; S.store=[]; S.undo=[]; S.n=0; S.last=None
SY=set(SYL)
def tok(text,user):
    t=text.lower().strip().replace("’","'").replace("'s"," 's ").replace("?"," ? ").replace(":"," : ").replace(","," ").rstrip("."); out=[]; low={w.lower():w for w in VOC}
    for w in t.split():
        if w in low: out.append(low[w])
        elif w.isdigit() and len(w)==1: out.append("n"+w)
        elif len(w)%2==0 and all(w[i:i+2] in SY for i in range(0,len(w),2)): out+= [w[i:i+2] for i in range(0,len(w),2)]
        else: raise ValueError(f"This tiny model does not know the word “{w}”. It only speaks a small synthetic language. Try the example buttons.")
    if "?" not in out and (out[:1]==["I"] or out[:1]==["my"]): out=[f"user{user}","says"]+out
    if len(out)>24: raise ValueError("Sentence too long for this model (24 tokens).")
    return out
@torch.no_grad()
def ask(toks,mem):
    h,l,k=enc_q(net,[toks]); a,c=mem.read(rff(k)); return F.softmax(net.upper(h,l,torch.cat([a,c.view(-1,1)],-1)),-1)[0],c.item(),k
@torch.no_grad()
def plain(ut,q):
    x=sum([ids(u)+[T["<sep>"]] for u in ut[-7:]],[])+ids(q); X,l=pad([x],'cpu'); return F.softmax(net.plain(X,l),-1)[0]
def top(p): v,i=p.max(-1); return dict(answer=VOC[i.item()],p=round(v.item(),3))
def item_of(t):
    while t and t[0] in('no','actually','correction',':'): t=t[1:]          # 'no' is also a name syllable
    s=[SYL.index(w) for w in t if w in SY]; r=[w for w in t if w in REL or w in REL2]; v=[w for w in t if w in VAL]; dg=[w for w in t if w in DIG]; u=[w for w in t if w in USERS]
    ri=(REL.index(r[0]) if r and r[0] in REL else REL2.index(r[0]) if r else None)
    if u and r and v: return Item("pref",r=ri,v=VAL.index(v[0]),u=USERS.index(u[0]))
    if len(s)==3 and dg: return Item("rule",n=tuple(s),v=DIG.index(dg[0]))
    if len(s)==3 and r and v: return Item("fact",n=tuple(s),r=ri,v=VAL.index(v[0]))
    if len(s)==2 and v: return Item("voc",n=tuple(s),v=VAL.index(v[0]))
def probe(it,mem):
    rng=random.Random(0); n={"fact":6,"voc":3,"pref":3,"rule":10}[it.kind]; ps=[]
    for i in range(n):
        q,a,_=query(it,rng,t=i%(6 if it.kind=="fact" else 3),n=i if it.kind=="rule" else None); p,_,_=ask(q,mem); ps.append((p[a].item(),p.argmax().item()==a))
    return dict(p=sum(x for x,_ in ps)/n,right=sum(b for _,b in ps),n=n)
def pool(M,r=16,c=64): return F.adaptive_avg_pool2d(M.abs()[None,None],(r,c))[0,0].tolist()
def teach(toks,user):
    it=item_of(toks)
    if it is None: raise ValueError("Could not parse that as a fact, definition, preference or rule. Try the example buttons.")
    if not S.learn: return dict(kind="heard",note="Learning is off. This sits in the conversation context only and will be lost on reset.")
    S.undo.append((copy.deepcopy(S.mem),copy.deepcopy(S.tab),S.n)); S.undo=S.undo[-50:]; b=S.undo[-1][0]; pre=probe(it,b); tpre=probe(it,S.tab); t=time.time(); k,v=enc_w(net,[toks]); S.mem.write(rff(k)[0],v[0],user); ms=1e3*(time.time()-t); post=probe(it,S.mem); tn=len(S.tab.K); S.tab.write(rff(k)[0],v[0],user); tpost=probe(it,S.tab); tact=S.tab.log[-1][0]; act=S.mem.log[-1][0]; S.n+=1
    ch={n:((getattr(S.mem,a)-getattr(b,a)).norm().item(),getattr(S.mem,a).numel()) for n,a in(("belief weights W","W"),("author weights A","A"),("confidence P","P"),("speaker trust","b"))}
    S.last=dict(table=dict(action=tact,before=tpre,after=tpost,entries=len(S.tab.K),added=len(S.tab.K)-tn),action=act,ms=round(ms,2),before=pre,after=post,delta=pool(S.mem.W-b.W),change=[dict(name="language model (frozen)",norm=0.,params=sum(p.numel() for p in net.parameters()))]+[dict(name=n,norm=round(x,4),params=m) for n,(x,m) in ch.items()],per_entry=net.dk+net.dv+1)
    return dict(kind="learned",**S.last)
def state():
    return dict(learn=S.learn,context=[" ".join(u) for u in S.ctx],n=S.n,table_entries=len(S.tab.K),table_trust=[round(1-x,3) for x in S.tab.rho().tolist()],trust=[round(1-x,3) for x in S.mem.rho().tolist()],seen=[round(x-4,2) for x in S.mem.b.sum(1).tolist()],last=S.last,W=pool(S.mem.W),undo=len(S.undo),checkpoints=sorted(f[:-3] for f in os.listdir(CK) if f.endswith(".pt")),rel=REL[:NR],val=VAL,syl=SYL,ncat=NCAT,frozen_ok=abs(sum(p.double().sum().item() for p in net.parameters())-base_hash)<1e-9,seed=SEED)
def act(path,d):
    if path=="/api/say":
        u=int(d.get("user",0)); t=tok(d["text"],u); q="?" in t
        if q:
            p,c,k=ask(t,S.mem); tp,tc,_=ask(t,S.tab); r=dict(kind="answer",weights=dict(top(p),conf=round(c,3)),table=dict(top(tp),conf=round(tc,3)) if S.tab.K else None,context=top(plain(S.ctx,t)) if S.ctx else None)
            z=[(float((k[0]@x).item()),w) for x,w in S.store]; z=sorted(z,key=lambda a:-a[0])[:3]; r["retrieval"]=top(plain([w for _,w in z][::-1],t)) if z else None
        else:
            r=teach(t,u); S.ctx.append(t); S.ctx=S.ctx[-7:]; k,_=enc_w(net,[t]); S.store.append((k[0],t)) if d.get("store") else None
        r["parsed"]=" ".join(t); return r
    if path=="/api/learn": S.learn=bool(d["on"])
    if path=="/api/reset": S.ctx=[]; S.store=[]
    if path=="/api/undo" and S.undo: S.mem,S.tab,S.n=S.undo.pop(); S.last=None
    if path=="/api/wipe": S.undo.append((S.mem,S.tab,S.n)); S.mem=ProvenanceDirect(D,net.dv,th=TH); S.tab=SoftTable(D,net.dv,th=TH); S.n=0; S.last=None
    if path in("/api/save","/api/load"):
        n=re.sub(r"[^a-zA-Z0-9_-]","",d["name"])[:40] or "checkpoint"; f=f"{CK}/{n}.pt"
        if path=="/api/save": torch.save(dict(W=S.mem.W,A=S.mem.A,P=S.mem.P,b=S.mem.b,n=S.n,model=SEED,K=S.tab.K,V=S.tab.V,Au=S.tab.Au,tb=S.tab.b),f)
        else:
            z=torch.load(f,weights_only=True); om=z.get("model",0)
            if om!=SEED: raise ValueError(f"This checkpoint belongs to model {om}, and this demo is running model {SEED}. Open it with: python demo/server.py {om}")
            t=SoftTable(D,net.dv,th=TH); t.K,t.V,t.Au=z.get("K",[]),z.get("V",[]),z.get("Au",[]); t.b=z.get("tb",t.b); m=ProvenanceDirect(D,net.dv,th=TH); m.W,m.A,m.P,m.b=z["W"],z["A"],z["P"],z["b"]; S.undo.append((S.mem,S.tab,S.n)); S.mem=m; S.tab=t; S.n=z["n"]; S.last=None; S.ctx=[]; S.store=[]
    return dict(ok=True)
class H(BaseHTTPRequestHandler):
    def out(s,b,ct="application/json",c=200): s.send_response(c); s.send_header("Content-Type",ct); s.send_header("Content-Length",str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        if s.path=="/api/state": 
            with lock: return s.out(json.dumps(state()).encode())
        if s.path=="/": return s.out(open(ROOT+"/demo/index.html","rb").read(),"text/html; charset=utf-8")
        s.out(b"not found","text/plain",404)
    def do_POST(s):
        if s.headers.get("Host","").split(":")[0] not in("127.0.0.1","localhost") or "json" not in s.headers.get("Content-Type",""): return s.out(b"{}",c=403)
        try:
            d=json.loads(s.rfile.read(int(s.headers.get("Content-Length",0))) or b"{}")
            with lock: r=act(s.path,d); r["state"]=state()
            s.out(json.dumps(r).encode())
        except (ValueError,KeyError,FileNotFoundError) as e: s.out(json.dumps(dict(error=str(e))).encode(),c=400)
    def log_message(s,*a): pass
if __name__=="__main__": print(f"http://127.0.0.1:{PORT}",flush=True); ThreadingHTTPServer(("127.0.0.1",PORT),H).serve_forever()
