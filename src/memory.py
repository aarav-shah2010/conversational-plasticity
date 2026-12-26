"""Persistent fast-weight memories. State is fixed-size tensors only; no utterance is ever stored.
All rules share the same encoder, the same random features and the same readout."""
import torch,math
class Mem:
    prov=False
    def __init__(s,D,dv,ns=8,dev='cpu',**kw):
        s.D,s.dv,s.ns=D,dv,ns; s.W=torch.zeros(dv,D,device=dev); s.kw=kw; s.init()
    def init(s): pass
    def read(s,f): return f@s.W.T, s.conf(f)
    def conf(s,f): return (f@s.W.T).norm(dim=-1).clamp(max=1)
class Hebb(Mem):
    def write(s,f,v,src=None): s.W+=torch.outer(v,f)
class Delta(Mem):               # DeltaNet / NLMS with fixed gain; optional decay+momentum = Titans-style rule
    def init(s): s.lr=s.kw.get('lr',1.); s.dec=s.kw.get('decay',0.); s.mom=s.kw.get('mom',0.); s.S=torch.zeros_like(s.W)
    def write(s,f,v,src=None):
        s.S=s.mom*s.S+s.lr*torch.outer(v-s.W@f,f); s.W=(1-s.dec)*s.W+s.S
class Kalman(Mem):              # exact dense-covariance filter with uniform noise (KDN's ideal filter; RLS when q=0)
    def init(s): s.P=torch.eye(s.D,device=s.W.device); s.r=s.kw.get('r',.05); s.q=s.kw.get('q',0.)
    def conf(s,f): return 1-((f@s.P)*f).sum(-1)
    def _upd(s,f,v,r,M=None,mv=None):
        Pf=s.P@f; S=f@Pf; g=Pf/(S+r); s.W+=torch.outer(v-s.W@f,g); s.P-=torch.outer(g,Pf)
        if M is not None: M+=torch.outer(mv-M@f,g)
    def reopen(s,f,amt):         # H5: raise variance only along the contradicted key
        Pf=s.P@f; c=(f@Pf).clamp(min=1e-6); u=Pf/c; s.P+=amt*torch.outer(u,u)
    def write(s,f,v,src=None):
        if s.q: s.reopen(f,s.q)
        s._upd(f,v,s.r)
class KalmanReopen(Kalman):     # accepts every contradiction (last-write-wins with protected neighbours); no source model
    def write(s,f,v,src=None):
        S=(f@s.P@f).item(); e=v-s.W@f
        if S<.5 and (e@e).item()>s.kw.get('th',.5): s.reopen(f,1-S)
        s._upd(f,v,s.r)
class Provenance(Kalman):
    """H4+H5. Adds A (ns x D), an associative map key->author written with the same gain, and Beta counts per source.
    Conflict between speaker a and stored author distribution b is resolved by online EM over
    {a wrong, b wrong, world changed}; the responsibilities both gate the write and update trust."""
    prov=True; nov=.5
    def init(s):
        super().init(); s.A=torch.zeros(s.ns,s.D,device=s.W.device); p=s.kw.get('prior',(1.,3.)); s.b=torch.tensor([[p[0],p[1]]]*s.ns)  # (wrong,right)
        s.h=s.kw.get('hazard',.05); s.th=s.kw.get('th',.5); s.nv=s.kw.get('nv',12); s.learn=s.kw.get('learn',True); s.fixed=s.kw.get('rho'); s.log=[]
    def rho(s): return torch.tensor(s.fixed) if s.fixed is not None else s.b[:,0]/s.b.sum(1)
    def write(s,f,v,src):
        S=(f@s.P@f).item(); e=v-s.W@f; e2=(e@e).item(); rho=s.rho(); ra=rho[src].item(); on=torch.zeros(s.ns,device=f.device); on[src]=1
        act='novel'; acc=1.
        if S<s.nov:
            b=(s.A@f).clamp(min=0).cpu(); b=b/b.sum().clamp(min=1e-6); rb=(b*rho).sum().item(); other=1-b[src].item()
            if e2<s.th:
                act='agree'; both=ra*rb/s.nv; ok=(1-ra)*(1-rb); w=both/(both+ok)
                if s.learn and other>.5:
                    s.b[src]+=torch.tensor([w,1-w]); s.b+=other*b[:,None]*torch.tensor([w,1-w])
                s._upd(f,v,s.r,s.A,on if ra<rb else s.A@f); s.log.append((act,src,1.)); return
            aw=ra*(1-rb); bw=rb*(1-ra); ch=s.h*(1-ra)*(1-rb); bo=ra*rb; Z=aw+bw+ch+bo; aw,bw,ch,bo=aw/Z,bw/Z,ch/Z,bo/Z
            if other<.5: aw,bw,ch,bo=0,0,1,0            # a speaker revising their own statement is an update, not a dispute
            acc=bw+ch+bo*.5; act='accept' if acc>.5 else 'reject'
            if s.learn and other>.5:
                s.b[src]+=torch.tensor([aw+bo,bw+ch]); s.b+=b[:,None]*torch.tensor([bw+bo,aw+ch])
            if act=='reject': s.log.append((act,src,acc)); return
            s.reopen(f,1-S)
        s._upd(f,v,s.r+0.*ra,s.A,on); s.log.append((act,src,acc))
RULES=dict(hebbian=(Hebb,{}),delta=(Delta,dict(lr=1.)),titans_style=(Delta,dict(lr=.5,decay=.0005,mom=.3)),kalman=(Kalman,{}),kalman_q=(Kalman,dict(q=.3)),kalman_reopen=(KalmanReopen,{}),provenance=(Provenance,{}))
class Tribunal(Kalman):
    """v2 of Provenance. Per key, held in associative maps that all share ONE covariance P:
      W belief value, L belief log-odds, A belief authors, C challenger value, M challenger log-odds, B challenger authors.
    Claim weight of source a: w_a = log((1-rho_a)(nv-1)/rho_a). Log-odds are capped at `cap`, which encodes that the world may change.
    A challenger that accumulates more evidence than the belief replaces it; blame then flows to the losing authors."""
    prov=True
    def init(s):
        super().init(); D=s.D; dev=s.W.device; p=s.kw.get('prior',(1.,3.)); s.b=torch.tensor([[p[0],p[1]]]*s.ns)
        s.C=torch.zeros_like(s.W); s.A=torch.zeros(s.ns,D,device=dev); s.B=torch.zeros(s.ns,D,device=dev); s.L=torch.zeros(1,D,device=dev); s.M=torch.zeros(1,D,device=dev)
        s.cap=s.kw.get('cap',5.); s.th=s.kw.get('th',.5); s.nv=s.kw.get('nv',12); s.learn=s.kw.get('learn',True); s.fixed=s.kw.get('rho'); s.chg=s.kw.get('chg',.3); s.use_ch=s.kw.get('challenger',True); s.log=[]
    def rho(s): return torch.tensor(s.fixed) if s.fixed is not None else s.b[:,0]/s.b.sum(1)
    def state(s): return dict(W=s.W,C=s.C,A=s.A,B=s.B,L=s.L,M=s.M,P=s.P)
    def _set(s,X,u,f,x): X+=torch.outer(x-X@f,u)          # exact key-local overwrite, u.f=1
    def _credit(s,who,wrong):
        if s.learn: s.b+=who.cpu()[:,None]*torch.tensor([wrong,1-wrong])
    def write(s,f,v,src):
        Pf=s.P@f; S=(f@Pf).item(); u=Pf/max(S,1e-6); on=torch.zeros(s.ns,device=f.device); on[src]=1; rho=s.rho()[src].clamp(.01,.99).item()
        w=max(.05,math.log((1-rho)*(s.nv-1)/rho)); w=min(w,s.cap+1); one=lambda x: torch.tensor([x],device=f.device); act='novel'
        nb=lambda X: (lambda a: a/a.sum().clamp(min=1e-6))((X@f).clamp(min=0))
        if S>.5:
            s._set(s.W,u,f,v); s._set(s.A,u,f,on); s._set(s.L,u,f,one(min(w,s.cap))); s._set(s.C,u,f,0*v); s._set(s.M,u,f,one(0.)); s._set(s.B,u,f,0*on)
            g=Pf/(S+s.r); s.P-=torch.outer(g,Pf); s.log.append((act,src,1.)); return
        L=(s.L@f).item(); M=(s.M@f).item(); a=nb(s.A); self_=a[src].item()>.5
        if ((v-s.W@f)**2).sum()<s.th:
            act='agree'
            if not self_: p=1/(1+math.exp(min(30,L+w-math.log(s.nv-1)))); s._credit(on,p); s._credit(a,p); s._set(s.L,u,f,one(min(s.cap,L+w))); s._set(s.A,u,f,(a+on)/2)
        elif self_ and a[src]>.9:
            act='revise'; s._set(s.W,u,f,v); s._set(s.L,u,f,one(min(w,s.cap)))
        else:
            c=nb(s.B); same=s.use_ch and M>.05 and ((v-s.C@f)**2).sum()<s.th
            if same: M=M+(0 if c[src]>.4 else w); c=(c+on)/(c+on).sum()
            else: M,c=w,on
            if M>L:
                act='accept'; lose=1/(1+math.exp(min(30,M-L))); bw=(1-lose)*(1-s.chg); s._credit(a,bw*1.); s._credit(on,lose)
                s._set(s.C,u,f,s.W@f); s._set(s.M,u,f,one(max(0.,L-w))); s._set(s.B,u,f,a); s._set(s.W,u,f,v); s._set(s.L,u,f,one(min(s.cap,M))); s._set(s.A,u,f,c)
            else:
                act='reject'; pw=1/(1+math.exp(min(30,M-L))); s._credit(on,pw); s._credit(a,(1-pw)*(1-s.chg))
                if s.use_ch: s._set(s.C,u,f,v); s._set(s.M,u,f,one(M)); s._set(s.B,u,f,c)
        s.log.append((act,src,0. if act=='reject' else 1.))
RULES['tribunal']=(Tribunal,{})
class Table(Provenance):
    """Kill-criterion control: identical trust logic, but beliefs live in an explicit growing table (nearest-key lookup), not in weights."""
    def init(s):
        super().init(); s.P=None; s.K=[];s.V=[];s.Au=[]
    def _hit(s,f):
        if not s.K: return None
        z=torch.stack(s.K)@f; i=int(z.argmax()); return i if z[i]>.5 else None
    def read(s,f):
        if not s.K: return torch.zeros(len(f),s.dv,device=f.device),torch.zeros(len(f),device=f.device)
        z,i=(f@torch.stack(s.K).T).max(-1); h=(z>.5).float(); return torch.stack(s.V)[i]*h[:,None],h
    def write(s,f,v,src):
        i=s._hit(f)
        if i is None: s.K.append(f);s.V.append(v);s.Au.append(src);s.log.append(('novel',src,1.));return
        rho=s.rho(); ra=rho[src].item(); b=s.Au[i]; rb=rho[b].item(); e=v-s.V[i]
        if e@e<s.th:
            if b!=src and s.learn: w=(ra*rb/s.nv); w=w/(w+(1-ra)*(1-rb)); s.b[src]+=torch.tensor([w,1-w]); s.b[b]+=torch.tensor([w,1-w])
            if ra<rb: s.Au[i]=src
            s.log.append(('agree',src,1.)); return
        aw,bw,ch,bo=ra*(1-rb),rb*(1-ra),s.h*(1-ra)*(1-rb),ra*rb; Z=aw+bw+ch+bo; aw,bw,ch,bo=aw/Z,bw/Z,ch/Z,bo/Z
        if b==src: aw,bw,ch,bo=0,0,1,0
        elif s.learn: s.b[src]+=torch.tensor([aw+bo,bw+ch]); s.b[b]+=torch.tensor([bw+bo,aw+ch])
        ok=bw+ch+bo*.5>.5; s.log.append(('accept' if ok else 'reject',src,0.))
        if ok: s.V[i]=v; s.Au[i]=src
    def floats(s): return len(s.K)*(48+s.dv+1)
class Wide(Mem):
    """Spends the covariance's storage on more features instead: delta rule plus one learned 'was I told?' channel."""
    def init(s): s.c=torch.zeros(1,s.D,device=s.W.device)
    def conf(s,f): return (f@s.c.T)[:,0].clamp(0,1)
    def write(s,f,v,src=None): s.W+=torch.outer(v-s.W@f,f); s.c+=torch.outer(1-s.c@f,f)
EXTRA=dict(slots=(Table,{}),wide_matched=(Wide,{}))     # added AFTER the first dev look (see lab log); not part of the pre-registered set
class ProvenanceDirect(Provenance):
    """Repair found on dev data. In v1 an accepted contradiction is written along P*phi, which after the first write is mostly the
    wording-jitter residual, so reworded questions miss it. Here contradictions are written along phi itself; P is left alone."""
    nov=1-.5**2/1.05      # same cutoff as Table: kernel similarity .5 to a stored key gives S = 1 - .5^2/(1+r)
    def reopen(s,f,amt): s._direct=True
    def _upd(s,f,v,r,M=None,mv=None):
        if getattr(s,'_direct',False):
            s._direct=False; s.W+=torch.outer(v-s.W@f,f)
            if M is not None: M+=torch.outer(mv-M@f,f)
        else: super()._upd(f,v,r,M,mv)
EXTRA['provenance_direct']=(ProvenanceDirect,{})
class SoftTable(Table):
    """Table read at the strength the network was trained with (key similarity), not at full strength. The hard read of `Table` is out of
    distribution for the decoder: facts survive it, but rule arithmetic drops to about 50% (see lab log)."""
    def read(s,f):
        if not s.K: return super().read(f)
        z,i=(f@torch.stack(s.K).T).max(-1); z=z*(z>.5); return torch.stack(s.V)[i]*z[:,None],z
EXTRA['slots_soft']=(SoftTable,{})
