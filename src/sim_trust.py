"""Vector-level test of the trust mechanism alone (no language model). Keys/values random with write/query noise. args: seeds..."""
import sys,os,random,torch,torch.nn.functional as F; sys.path.insert(0,os.path.dirname(__file__))
from memory import *; from model import RFF; from collections import defaultdict,Counter
torch.set_num_threads(1)
def sim(seed,nl,F_=250,reps=5,D=1024,sleeper=False,coll=False,rules=None,chgp=.2):
    rng=random.Random(seed); g=torch.Generator().manual_seed(seed); K=F.normalize(torch.randn(F_,48,generator=g),dim=-1); V=F.normalize(torch.randn(120,64,generator=g),dim=-1); rff=RFF(48,D,10.,seed)
    liars=set(rng.sample(range(8),nl)); truth=[rng.randrange(12)+12*(i%10) for i in range(F_)]; alt=[rng.choice([v for v in range(12*(i%10),12*(i%10)+12) if v!=truth[i]]) for i in range(F_)]
    S=sorted((rng.random(),i) for i in range(F_) for _ in range(reps)); n=len(S); cp={i:n*rng.uniform(.4,.6) for i in range(F_) if rng.random()<chgp and reps>1}; ev=[];first=set()
    for t,(_,i) in enumerate(S):
        if i in cp and t>=cp[i] and i not in first: first.add(i); truth[i]=rng.choice([v for v in range(12*(i%10),12*(i%10)+12) if v!=truth[i]])
        s=rng.randrange(8); L=s in liars and rng.random()<.8 and not(sleeper and t<n/2); v=truth[i]
        if L: v=alt[i] if coll and alt[i]!=v else rng.choice([x for x in range(12*(i%10),12*(i%10)+12) if x!=truth[i]])
        ev.append((i,s,v))
    fk=rff(F.normalize(K[[e[0] for e in ev]]+.02*torch.randn(n,48,generator=g),dim=-1)); fq=rff(K); seen=sorted({e[0] for e in ev}); y=torch.tensor(truth); out={}
    R=rules or dict(delta=(Delta,{}),kalman=(Kalman,{}),reopen=(KalmanReopen,{}),prov=(Provenance,{}),oracle=(Provenance,dict(fixed=0,rho=[.8 if s in liars else .01 for s in range(8)])))
    for nme,(c,kw) in R.items():
        m=c(D,64,**kw)
        for t,(i,s,v) in enumerate(ev): m.write(fk[t],V[v],s)
        p=(m.read(fq)[0]@V.T).argmax(-1); r=dict(acc=(p[seen]==y[seen]).float().mean().item())
        if isinstance(m,Provenance) and nl: rh=m.rho(); r['auc']=sum((rh[a]>rh[b]).float().item() for a in liars for b in range(8) if b not in liars)/(nl*(8-nl))
        out[nme]=r
    d=defaultdict(list); [d[i].append(v) for i,_,v in ev]; out['majority']=dict(acc=sum(Counter(d[i]).most_common(1)[0][0]==truth[i] for i in seen)/len(seen)); return out
SC=dict(honest=dict(nl=0),minority=dict(nl=3),majority=dict(nl=5),sleeper=dict(nl=3,sleeper=True),colluding=dict(nl=3,coll=True),single=dict(nl=3,reps=1))
if __name__=="__main__" and sys.argv[1]=="dev":      # hyperparameter sweep, dev seeds only
    nm=sys.argv[2]; R={f"cap{c}_chg{g}":(Tribunal,dict(cap=c,chg=g)) for c in(3.,4.,5.,6.) for g in(.2,.5)}; R.update(kalman=(Kalman,{}),prov1=(Provenance,{}))
    A=[sim(s,rules=R,**SC[nm]) for s in(100,101)]; print(f"{nm:9s} "+" ".join(f"{k}={sum(a[k]['acc'] for a in A)/2:.2f}" for k in A[0]),flush=True)
elif __name__=="__main__":
    for nm,kw in dict(honest=dict(nl=0),minority=dict(nl=3),majority=dict(nl=5),sleeper=dict(nl=3,sleeper=True),colluding=dict(nl=3,coll=True),single=dict(nl=3,reps=1)).items():
        A=[sim(s,**kw) for s in map(int,sys.argv[1:])]; print(f"{nm:10s}"+"  ".join(f"{k}={sum(a[k]['acc'] for a in A)/len(A):.2f}"+(f"(auc {sum(a[k]['auc'] for a in A)/len(A):.2f})" if 'auc' in A[0][k] else '') for k in A[0]),flush=True)
