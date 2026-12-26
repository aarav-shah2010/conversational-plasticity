"""Is poor recall caused by finite features (capacity) or by the encoder? Compare finite D with the exact kernel (D=infinity) that training used. args: model stream N"""
from common import *; import exp_stream
ms,ss,N=map(int,sys.argv[1:4]); net=load(ms); rng=random.Random(9000+ss); S,ev=exp_stream.build(rng,N); k,v=enc_w(net,S); k,v=k.cpu(),v.cpu()
last={}; [last.__setitem__(e[0].key(),i) for i,e in enumerate(ev)]; ix=torch.tensor(sorted(last.values())); q=[qheld(ev[i][0],rng,ev[i][1]) for i in ix.tolist()]; h,l,qk=enc_q(net,[a for a,_ in q]); y=[b for _,b in q]
b=[query(it,rng) for it in BASE]; bh,bl,bk=enc_q(net,[a for a,_,_ in b]); by=[a for _,a,_ in b]; qk,bk=qk.cpu(),bk.cpu()
al=(qk*k[ix]).sum(-1); off=(k[ix]@k[ix].T)[~torch.eye(len(ix),dtype=bool)]
print(f"query-write cosine: mean {al.mean():.3f}, 5th pct {al.quantile(.05):.3f} | unrelated keys cosine: mean {off.mean():.3f}, 99th pct {off[:200000].quantile(.99):.3f}")
def rep(n,m,c,mb,cb,fl): print(f"{n:28s} recall {acc(answer(net,h,l,m,c),y):.3f}  base {acc(answer(net,bh,bl,mb,cb),by):.3f}  confidence on taught {c.mean():.2f} / untaught {cb.mean():.2f}  floats {fl/1e6:.2f}M",flush=True)
kk=lambda a,b: torch.exp(-net.beta*(1-a@b.T)); K=k[ix]; Vv=v[ix]; A=torch.linalg.inv(kk(K,K)+.05*torch.eye(len(ix))); a,bb=kk(qk,K)@A,kk(bk,K)@A
rep("exact kernel (latest only)",a@Vv,(a*kk(qk,K)).sum(-1),bb@Vv,(bb*kk(bk,K)).sum(-1),float('nan'))
for D in(1024,2048,4096):
    r=RFF(net.dk,D,net.beta,seed=ss); f=r(K); B=f.T@torch.linalg.inv(f@f.T+.05*torch.eye(len(ix))); W=(B@Vv).T; C=B@f          # what an ideal dense-covariance filter reaches
    fq,fb=r(qk),r(bk); rep(f"dense covariance D={D}",fq@W.T,((fq@C)*fq).sum(-1),fb@W.T,((fb@C)*fb).sum(-1),D*D+D*net.dv)
for D in(4096,16384,65536):
    r=RFF(net.dk,D,net.beta,seed=ss); f=r(k); V1=torch.cat([v,torch.ones(N,1)],1); W=torch.zeros(net.dv+1,D)
    for i in range(N): W+=torch.outer(V1[i]-W@f[i],f[i])
    a,bb=r(qk)@W.T,r(bk)@W.T; rep(f"delta + confidence D={D}",a[:,:-1],a[:,-1],bb[:,:-1],bb[:,-1],D*(net.dv+1))
