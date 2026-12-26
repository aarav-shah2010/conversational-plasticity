"""Corrected small-model study. Models are retrained with random read strength (JITTER=1); see lab log. SMOKE=1 for a path check."""
import os,sys,json,glob,time
os.environ["JITTER"]="1"; SM=os.environ.get("SMOKE")=="1"; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import importlib.util,subprocess,torch
P=sys.executable; G=max(1,torch.cuda.device_count()); os.makedirs("results/ckpt",exist_ok=True); T0=time.time()
def pool(jobs,per):
    run=[];q=list(jobs);bad=0;slot=[g for g in range(G) for _ in range(per)]
    while q or run:
        while q and slot:
            g=slot.pop(0); env,*j=q.pop(0); log=open("results/"+"_".join(map(str,j)).replace("/","_")+".log","w"); run.append((subprocess.Popen([P,f"{H}/{j[0]}",*map(str,j[1:])],env={**os.environ,**env,"CUDA_VISIBLE_DEVICES":str(g),"OMP_NUM_THREADS":"1"},stdout=log,stderr=subprocess.STDOUT),g,j,log.name))
        time.sleep(1)
        for r in list(run):
            if r[0].poll() is not None:
                run.remove(r); slot.append(r[1])
                if r[0].returncode: bad+=1; print("FAILED",r[2],open(r[3]).read()[-1500:],flush=True)
    return bad
ms=[0] if SM else [0,1,2]; ss=[0] if SM else range(5); st=30 if SM else 9000; N=60 if SM else 2000
print("train failures",pool([({},"train.py",m,st,f"results/ckpt/s{m}.pt") for m in ms],2),round(time.time()-T0),flush=True)
for m in ms: print(m,open(f"results/train.py_{m}_{st}_results_ckpt_s{m}.pt.log").read().strip().split("\n")[-1],flush=True)
print("calibration failures",pool([({},"calibrate.py",m) for m in ms],1),flush=True)
A=dict(ONE_TEACHER="1",ONLY="delta,titans_style,kalman,provenance,provenance_direct,slots,slots_soft,wide_matched"); B=dict(ONLY="delta,kalman,provenance,provenance_direct,table_same_logic,table_soft,prov_oracle_trust")
J=[({},"exp_skill.py",m,s) for m in ms for s in ss]+[(A,"exp_stream.py",m,s,N,2048) for m in ms for s in ss]+[(B,"exp_trust.py",m,s,c) for m in ms for s in ss for c in(("minority",) if SM else ("honest","minority","majority","sleeper","colluding"))]+[({},"exp_ft.py",m,s,N,k,l) for m in ms for s in list(ss)[:2] for k,l in(("full_er",3e-4),("lora_er",3e-3))]
print("eval failures",pool(J,2),round(time.time()-T0),flush=True)
json.dump({os.path.basename(f):json.load(open(f)) for f in glob.glob("results/*.json")},open("small2_all.json","w")); print("files",len(glob.glob("results/*.json")),"total s",round(time.time()-T0),flush=True)
