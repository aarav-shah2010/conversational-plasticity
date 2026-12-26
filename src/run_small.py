"""Full small-model study on 1-2 GPUs. SMOKE=1 for a quick path check."""
import os,sys,json,glob,subprocess,time,torch
SM=os.environ.get("SMOKE")=="1"; P=sys.executable; H=os.path.dirname(os.path.abspath(__file__)); G=max(1,torch.cuda.device_count()); os.makedirs("results/ckpt",exist_ok=True); T0=time.time()
def pool(jobs,per):
    run=[];q=list(jobs);bad=0;slot=[g for g in range(G) for _ in range(per)]
    while q or run:
        while q and slot:
            g=slot.pop(0); j=q.pop(0); log=open("results/"+"_".join(map(str,j)).replace("/","_")+".log","w"); run.append((subprocess.Popen([P,f"{H}/{j[0]}",*map(str,j[1:])],env={**os.environ,"CUDA_VISIBLE_DEVICES":str(g),"OMP_NUM_THREADS":"1"},stdout=log,stderr=subprocess.STDOUT),g,j,log.name))
        time.sleep(1)
        for r in list(run):
            if r[0].poll() is not None:
                run.remove(r); slot.append(r[1])
                if r[0].returncode: bad+=1; print("FAILED",r[2],open(r[3]).read()[-1500:],flush=True)
    return bad
ms=[0] if SM else [0,1,2]; ss=[0] if SM else [0,1,2,3,4]
print("train failures",pool([("train.py",m,300 if SM else 9000,f"results/ckpt/s{m}.pt") for m in ms],2),round(time.time()-T0),flush=True)
for m in ms: print(m,open(f"results/train.py_{m}_{300 if SM else 9000}_results_ckpt_s{m}.pt.log").read().strip().split("\n")[-1],flush=True)
N=60 if SM else 2000
J=[("exp_stream.py",m,s,N,2048) for m in ms for s in ss]+[("exp_trust.py",m,s,c) for m in ms for s in ss for c in("honest","minority","majority","sleeper","colluding","single")]
if not SM: J+=[("exp_stream.py",0,0,2000,D) for D in(256,512,1024,4096)]
print("eval failures",pool(J,2),round(time.time()-T0),flush=True)
M={"full":[1e-4,3e-4,1e-3,3e-3],"lora":[1e-3,3e-3,1e-2],"full_er":[1e-4,3e-4,1e-3,3e-3],"lora_er":[1e-3,3e-3,1e-2]}; Nd=20 if SM else 300
print("ft dev failures",pool([("exp_ft.py",0,100,Nd,k,l) for k,L in M.items() for l in L],2),round(time.time()-T0),flush=True)
best={}                                              # learning rate chosen on dev stream 100 only
for k,L in M.items():
    sc={}
    for l in L:
        f=f"results/ft_{k}_lr{float(l)}_m0_s100_N{Nd}.json"
        if os.path.exists(f): r=json.load(open(f)); sc[l]=r["one_shot"]+max(v for a,v in r.items() if a==f"ret@{200 if not SM else 1}")+r[f"base@{200 if not SM else 1}"]
    best[k]=max(sc,key=sc.get) if sc else L[0]
print("chosen lr",best,flush=True); print("ft failures",pool([("exp_ft.py",m,s,20 if SM else 1000,k,best[k]) for m in ms for s in ss[:2] for k in M],2),round(time.time()-T0),flush=True)
json.dump({os.path.basename(f):json.load(open(f)) for f in glob.glob("results/*.json")},open("small_all.json","w")); print("files",len(glob.glob("results/*.json")),"total s",round(time.time()-T0),flush=True)
