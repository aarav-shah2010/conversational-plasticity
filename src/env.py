"""Synthetic conversational world. Every utterance is a short token sequence; entities are 3-syllable
names so unseen names are compositional. Names with sum(syllables)%5==0 are never used in meta-training."""
import random
SYL=[a+b for a in "bdfgklmnprstvz" for b in "aeiou"][:48]
NV=120; NR=20; NCAT=10; NU=16
CATW=["color","city","pet","food","sport","tool","plant","drink","metal","fabric"]
VAL=[f"{CATW[c]}{i}" for c in range(NCAT) for i in range(NV//NCAT)]
REL=[f"{CATW[r%NCAT]}{'A' if r<NCAT else 'B'}" for r in range(NR)]; REL2=[r+"~" for r in REL]   # synonym surface forms
USERS=[f"user{i}" for i in range(NU)]
FN="<pad> <sep> ? 's is the of for equals has when asked about should be what tell me which does have : means word stands meaning mean I prefer prefers says my favorite as adds to a number rule plus no actually correction unknown".split()
DIG=[f"n{i}" for i in range(10)]
VOC=list(dict.fromkeys(FN+DIG+USERS+REL+REL2+VAL+SYL)); T={w:i for i,w in enumerate(VOC)}
UNK=T["unknown"]
W_FACT=["S 's R is V","the R of S is V","V is the R of S","for S the R equals V","S has R V","when asked about S : R should be V"]
Q_FACT=["what is the R of S ?","S 's R ?","tell me S 's R ?","the R of S is ?","which R does S have ?","about S : R ?"]
W_VOC=["S means V","the word S stands for V","V is what S means"]; Q_VOC=["what does S mean ?","meaning of S ?","S stands for ?"]
W_PREF=["U says I prefer V as R","U prefers V for R","U says my favorite R is V"]; Q_PREF=["what does U prefer for R ?","U 's favorite R ?","which R does U prefer ?"]
W_RULE=["S adds K to a number","rule S : plus K","to S a number is plus K"]; Q_RULE=["S of N ?","what is S of N ?","tell me S N ?"]
COR=["no","actually","correction :"]
def held_name(n): return sum(n)%5==0
def name(rng,k=3,test=False):
    while True:
        n=tuple(rng.randrange(len(SYL)) for _ in range(k))
        if held_name(n)==test: return n
def fill(t,**m):
    o=[]
    for w in t.split():
        x=m.get(w,w); o+= x if isinstance(x,list) else [x]
    return o
class Item:
    """one teachable unit; key identifies the belief, val the answer"""
    __slots__=("kind","n","r","v","u")
    def __init__(s,kind,n=None,r=None,v=None,u=None): s.kind,s.n,s.r,s.v,s.u=kind,n,r,v,u
    def key(s): return (s.kind,s.n,s.r,s.u)
def vals_for(it):
    if it.kind in("fact","pref"): c=it.r%NCAT; return list(range(c*NV//NCAT,(c+1)*NV//NCAT))
    return list(range(NV)) if it.kind=="voc" else list(range(1,10))
def new_item(rng,kind,test=False):
    if kind=="pref": it=Item(kind,r=rng.randrange(NCAT),u=rng.randrange(NU))
    elif kind=="fact": it=Item(kind,n=name(rng,3,test),r=rng.randrange(NR))
    else: it=Item(kind,n=name(rng,2 if kind=="voc" else 3,test))
    it.v=rng.choice(vals_for(it)); return it
def _m(it,rng):
    m={}
    if it.n is not None: m["S"]=[SYL[i] for i in it.n]
    if it.r is not None: m["R"]=(REL if rng.random()<.5 else REL2)[it.r]
    if it.u is not None: m["U"]=USERS[it.u]
    return m
def write(it,rng,v=None,cor=False,t=None):
    v=it.v if v is None else v; W={"fact":W_FACT,"voc":W_VOC,"pref":W_PREF,"rule":W_RULE}[it.kind]
    t=rng.randrange(len(W)) if t is None else t; m=_m(it,rng)
    if it.kind=="rule": m["K"]=DIG[v]
    else: m["V"]=VAL[v]
    s=fill(W[t],**m); return (rng.choice(COR).split()+s if cor else s),t
def query(it,rng,t=None,n=None):
    Q={"fact":Q_FACT,"voc":Q_VOC,"pref":Q_PREF,"rule":Q_RULE}[it.kind]
    t=rng.randrange(len(Q)) if t is None else t; m=_m(it,rng)
    if it.kind=="rule": n=rng.randrange(10) if n is None else n; m["N"]=DIG[n]; a=DIG[(n+it.v)%10]
    else: a=VAL[it.v]
    return fill(Q[t],**m),T[a],t
def held_pair(kind,w,q):   # phrasing pairs never co-occurring in meta-training
    return (w+q)%({"fact":6}.get(kind,3))==0
def base_world(seed=1234,n=400):
    rng=random.Random(seed); d={}
    while len(d)<n:
        it=new_item(rng,"fact"); d[it.key()]=it
    return list(d.values())
def ids(s): return [T[w] for w in s]
