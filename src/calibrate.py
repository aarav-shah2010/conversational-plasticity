"""Agreement threshold from TRAINING-distribution names only: midpoint between same-value and different-value distances. Writes results/ckpt/th{seed}.json"""
from common import *
def calib(seed,net=None):
    net=net or load(seed); rng=random.Random(4242); A=[];B=[];C=[]
    for _ in range(600):
        it=new_item(rng,rng.choice(["fact","voc","rule","pref"])); A.append(write(it,rng)[0]); B.append(write(it,rng)[0]); it.v=rng.choice([v for v in vals_for(it) if v!=it.v]); C.append(write(it,rng,cor=rng.random()<.5)[0])
    a,b,c=(enc_w(net,x)[1] for x in(A,B,C)); s=((a-b)**2).sum(-1); d=((a-c)**2).sum(-1); q=dict(same99=s.quantile(.99).item(),diff1=d.quantile(.01).item(),diff_below_half=(d<.5).float().mean().item()); q["th"]=(q["same99"]+q["diff1"])/2; return q
def threshold(seed,net=None):
    f=f"results/ckpt/th{seed}.json"
    if not os.path.exists(f): json.dump(calib(seed,net),open(f,"w"))
    return json.load(open(f))["th"]
if __name__=="__main__":
    for s in sys.argv[1:]: print(s,threshold(int(s)),open(f"results/ckpt/th{s}.json").read())
