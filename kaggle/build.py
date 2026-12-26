"""Packs src/*.py into one private Kaggle script. usage: build.py small|qwen smoke|full"""
import sys,json,os,base64
w,mode=sys.argv[1:3]; R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); F={f:open(f"{R}/src/{f}").read() for f in os.listdir(R+"/src") if f.endswith(".py")}
s="import base64,json,os,sys,subprocess\nF=json.loads(base64.b64decode('"+base64.b64encode(json.dumps(F).encode()).decode()+"'))\nos.makedirs('src',exist_ok=True)\nfor k,v in F.items(): open('src/'+k,'w').write(v)\n"+f"os.environ['SMOKE']='{int(mode=='smoke')}'\n"
if w=="small": s+="sys.exit(subprocess.call([sys.executable,'src/run_small.py']))\n"
elif w=="small2": s+="sys.exit(subprocess.call([sys.executable,'src/run_small2.py']))\n"
elif w in("skill","family"): s+=f"sys.exit(subprocess.call([sys.executable,'src/run_{w}.py']))\n"
elif w=="qwenft": s+="""import torch,transformers,time; print(torch.__version__,transformers.__version__,torch.cuda.device_count(),flush=True)
G=max(1,torch.cuda.device_count()); from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')
SM=os.environ['SMOKE']=='1'; J=[('search','1'),('search','0'),('full_er_qa','0'),('lora_er_qa','0'),('lora_er_text','0'),('lora_qa','0')]; rc=0; run=[]; free=list(range(G))
while J or run:
    while J and free:
        m,r=J.pop(0); g=free.pop(0); n=f"log_{m}{r}.txt"; run.append((subprocess.Popen([sys.executable,'src/qwen_ft.py','0',m],env={**os.environ,'RICH':r,'CUDA_VISIBLE_DEVICES':str(g)},stdout=open(n,'w'),stderr=subprocess.STDOUT),g,n))
    time.sleep(3)
    for x in list(run):
        if x[0].poll() is not None: run.remove(x); free.append(x[1]); rc|=x[0].returncode; print(x[2],x[0].returncode,open(x[2]).read()[-2500:],flush=True)
sys.exit(rc)
"""
elif w=="qwenft2": s+="""import torch,transformers,time; print(torch.__version__,transformers.__version__,torch.cuda.device_count(),flush=True)
G=max(1,torch.cuda.device_count()); from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')
J=JOBS_HERE; rc=0; run=[]; free=list(range(G))
while J or run:
    while J and free:
        m,z=J.pop(0); g=free.pop(0); n=f"log2_{m}{z}.txt"; run.append((subprocess.Popen([sys.executable,'src/qwen_ft2.py','0',m],env={**os.environ,'RICH':'0','STREAMS':z or '0,1,2','TAGS':z and '_s'+z,'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','CUDA_VISIBLE_DEVICES':str(g)},stdout=open(n,'w'),stderr=subprocess.STDOUT),g,n))
    time.sleep(3)
    for x in list(run):
        if x[0].poll() is not None: run.remove(x); free.append(x[1]); rc|=x[0].returncode; print(x[2],x[0].returncode,open(x[2]).read()[-3500:],flush=True)
sys.exit(rc)
"""
else: s+="""import torch,transformers; print(torch.__version__,transformers.__version__,torch.cuda.device_count(),flush=True)
G=max(1,torch.cuda.device_count()); from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')
J=[(1,0),(0,0)] if os.environ['SMOKE']=='1' else [(r,s) for s in (0,1,2) for r in (1,0)]; rc=0
import time; run=[]; free=list(range(G))
while J or run:
    while J and free:
        r,s=J.pop(0); g=free.pop(0); n=f"log_{'rich' if r else 'narrow'}_{s}.txt"; run.append((subprocess.Popen([sys.executable,'src/qwen_exp.py',str(s)],env={**os.environ,'RICH':str(r),'CUDA_VISIBLE_DEVICES':str(g)},stdout=open(n,'w'),stderr=subprocess.STDOUT),g,n))
    time.sleep(3)
    for x in list(run):
        if x[0].poll() is not None: run.remove(x); free.append(x[1]); rc|=x[0].returncode; print(x[2],x[0].returncode,open(x[2]).read()[-2500:],flush=True)
sys.exit(rc)
"""
if w=="qwen" and mode=="rescore": s=s.replace("os.environ['SMOKE']='0'","os.environ['SMOKE']='0'; os.environ['EVAL_ONLY']='1'")
s=s.replace("JOBS_HERE",repr({"parta":[("full_er_self_qa","0"),("full_er_self_qa","1")],"partb":[("full_er_self_qa","2"),("reader","")],"smoke":[("full_er_self_qa","0"),("reader","")]}.get(mode,[(m,"") for m in ("full_er_kl_qa","full_er_text","reader","full_er_qa")])))
if mode=="replicate": s=s.replace("os.environ['SMOKE']='0'","os.environ['SMOKE']='0'; os.environ['REPLICATE']='1'")
d=f"{R}/kaggle/{w}{'_replicate' if mode=='replicate' else ''}{'_rescore' if mode=='rescore' else ''}"; os.makedirs(d,exist_ok=True); open(d+"/run.py","w").write(s); slug=f"contlearn-{w}-{mode}"
json.dump(dict(id=f"{os.environ['KUSER']}/{slug}",title=slug,code_file="run.py",language="python",kernel_type="script",is_private=True,enable_gpu=True,enable_internet=w.startswith("qwen"),dataset_sources=[],competition_sources=[],kernel_sources=[f"{os.environ['KUSER']}/contlearn-qwen-full"] if mode=='rescore' else [f"{os.environ['KUSER']}/contlearn-small2-full"] if w in('skill','family') else []),open(d+"/kernel-metadata.json","w"),indent=1); print(slug)
