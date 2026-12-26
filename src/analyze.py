"""Aggregate result JSON into tables with 95% bootstrap CIs, resampling models then streams. usage: analyze.py small_all.json|qwen_results_s*.json ..."""
import sys,json,random,collections
def load(fs):
    o=[]
    for f in fs:
        d=json.load(open(f)); L=d.values() if isinstance(d,dict) else [d]
        for x in L: o+= x if isinstance(x,list) else [x]
    for r in o: r["m"]=r.get("ms",r.get("seed")); r.setdefault("exp","ft" if "steps_per_write" in r else "trust" if "sc" in r else "stream")
    return o
def boot(v,n=2000):          # v: {model:{stream:value}}
    rng=random.Random(0); M=list(v); f=lambda ms: (lambda x: sum(x)/len(x))([sum(s)/len(s) for s in ms]); pt=f([list(v[m].values()) for m in M]); b=[]
    for _ in range(n): b.append(f([[rng.choice(list(v[m].values())) for _ in v[m]] for m in [rng.choice(M) for _ in M]]))
    b.sort(); return pt,b[int(.025*n)],b[int(.975*n)]
def table(R,key): 
    d=collections.defaultdict(dict)
    for r in R:
        if r.get(key) is not None and r[key]==r[key]: d[r["m"]][r["ss"]]=r[key]
    return boot(d) if d else None
def paired(R,a,b,key="acc"):
    x={(r["m"],r["ss"]):r[key] for r in R if r["rule"]==a}; y={(r["m"],r["ss"]):r[key] for r in R if r["rule"]==b}; d=collections.defaultdict(dict)
    for k in x:
        if k in y: d[k[0]][k[1]]=x[k]-y[k]
    return boot(d)
fmt=lambda t: "-" if t is None else f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
if __name__=="__main__":
    R=load(sys.argv[1:]); 
    for e in("stream","ft"):
        Q=[r for r in R if r["exp"]==e and r.get("ss",0)<50 and r.get("N",0)==max([x.get("N",0) for x in R if x["exp"]==e and x.get("ss",0)<50] or [0]) and r.get("D",2048)==2048]
        if not Q: continue
        ks=[k for k in Q[0] if k not in("ms","ss","m","N","D","rule","exp","seed","lr","write_ms","steps_per_write")]; print("\n##",e); print("| rule | "+" | ".join(ks)+" | write ms |"); print("|"+"---|"*(len(ks)+2))
        for u in dict.fromkeys(r["rule"] for r in Q): q=[r for r in Q if r["rule"]==u]; w=[r["write_ms"] for r in q if "write_ms" in r]; print(f"| {u} | "+" | ".join(fmt(table(q,k)) for k in ks)+f" | {sum(w)/len(w):.2f} |" if w else f"| {u} | "+" | ".join(fmt(table(q,k)) for k in ks)+" | - |")
    Q=[r for r in R if r["exp"]=="trust"]; sc=list(dict.fromkeys(r["sc"] for r in Q))
    if Q:
        for key in("acc","acc_static","acc_changed","lies_absorbed","updates_accepted"):
            if not any(r.get(key) is not None for r in Q): continue
            print(f"\n## trust: {key}\n| rule | "+" | ".join(sc)+" |\n|"+"---|"*(len(sc)+1))
            for u in dict.fromkeys(r["rule"] for r in Q): print(f"| {u} | "+" | ".join(fmt(table([r for r in Q if r["rule"]==u and r["sc"]==s],key)) for s in sc)+" |")
        names={r["rule"] for r in Q}
        print("\n## paired difference in final accuracy: provenance minus X (points)")
        for b in("kalman","kalman_reopen","delta","table_same_logic","table","prov_oracle_trust","oracle"):
            if b in names: print(f"| {b} | "+" | ".join(fmt(paired([r for r in Q if r["sc"]==s],"provenance",b)) for s in sc)+" |")
