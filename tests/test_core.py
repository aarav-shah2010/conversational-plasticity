import sys,random,torch; sys.path.insert(0,'src')
from env import *; from memory import *; from model import RFF,Net
def feats(n,D=512,seed=0):
    g=torch.Generator().manual_seed(seed); k=torch.nn.functional.normalize(torch.randn(n,48,generator=g),dim=-1); return RFF(48,D,10.)(k)
def vals(n,seed=1): return torch.nn.functional.normalize(torch.randn(n,64,generator=torch.Generator().manual_seed(seed)),dim=-1)
def test_kalman_equals_batch_ridge():
    f,v=feats(40),vals(40); m=Kalman(512,64,r=.05)
    for a,b in zip(f,v): m.write(a,b)
    W=torch.linalg.solve(f@f.T+.05*torch.eye(40),v).T@f; assert torch.allclose(W,m.W,atol=1e-3)
def test_reopen_only_moves_contradicted_key():
    f,v=feats(20),vals(20); m=KalmanReopen(512,64)
    for a,b in zip(f,v): m.write(a,b)
    old=m.read(f)[0].clone(); nv=vals(1,9)[0]; m.write(f[3],nv); new=m.read(f)[0]
    assert new[3]@nv>.8; keep=[i for i in range(20) if i!=3]; assert (new[keep]-old[keep]).abs().max()<.1
def test_provenance_remembers_author_and_blames_liar():
    f,v=feats(60),vals(60); bad=vals(60,5); m=Provenance(512,64,ns=4)
    for i in range(60):
        m.write(f[i],v[i],i%3); m.write(f[i],v[i],(i+1)%3)
        if i>20: m.write(f[i],bad[i],3)
    assert m.rho()[3]>.8 and m.rho()[:3].max()<.2; assert ((m.read(f)[0]*v).sum(-1)>.7).all()
def test_state_is_fixed_size():
    m=Provenance(256,64); n=lambda: sum(t.numel() for t in (m.W,m.P,m.A,m.b)); a=n(); f,v=feats(50,256),vals(50)
    for x,y in zip(f,v): m.write(x,y,0)
    assert n()==a
def test_test_names_never_in_training():
    rng=random.Random(0); assert all(not held_name(name(rng)) for _ in range(200)) and all(held_name(name(rng,3,True)) for _ in range(200))
def test_rule_answer_is_correct():
    rng=random.Random(0); it=new_item(rng,"rule"); _,a,_=query(it,rng,n=4); assert VOC[a]==f"n{(4+it.v)%10}"
def test_table_matches_parametric_trust_decisions():
    f,v=feats(60),vals(60); bad=vals(60,5); a,b=Provenance(512,64,ns=4),Table(512,64,ns=4)
    for i in range(60):
        for m in(a,b):
            m.write(f[i],v[i],i%3); m.write(f[i],v[i],(i+1)%3); m.write(f[i],bad[i],3)
    agree=sum(x[0]==y[0] for x,y in zip(a.log,b.log))/len(a.log); assert agree>.95
def test_wide_channel_separates_taught_from_untaught():
    f=feats(80,8192); v=vals(80); m=Wide(8192,64)
    for a,b in zip(f[:40],v): m.write(a,b)
    c=m.conf(f); assert c[:40].min()>.8 and c[40:].max()<.35
def _reword(k,c,seed): 
    n=torch.randn(k.shape,generator=torch.Generator().manual_seed(seed)); n=n-(n*k).sum(-1,keepdim=True)*k; return c*k+(1-c*c)**.5*torch.nn.functional.normalize(n,dim=-1)
def test_correction_survives_rewording():      # keys of rewordings have cosine ~0.98 in the trained model
    k=torch.nn.functional.normalize(torch.randn(20,48,generator=torch.Generator().manual_seed(0)),dim=-1); r=RFF(48,2048,10.); v,n=vals(20),vals(20,9); ok={}
    for c in(Provenance,ProvenanceDirect):
        m=c(2048,64); [m.write(r(_reword(k,.98,1))[i],v[i],0) for i in range(20)]; [m.write(r(_reword(k,.98,2))[i],n[i],0) for i in range(20)]; x=m.read(r(_reword(k,.98,3)))[0]; ok[c]=((x*n).sum(-1)>(x*v).sum(-1)).float().mean().item()
    assert ok[ProvenanceDirect]>.95 and ok[Provenance]<.8

def test_soft_table_reads_at_key_similarity():
    k=torch.nn.functional.normalize(torch.randn(8,48,generator=torch.Generator().manual_seed(0)),dim=-1); r=RFF(48,2048,10.); v=vals(8); m=SoftTable(2048,64); [m.write(r(k)[i],v[i],0) for i in range(8)]
    q=_reword(k,.95,1); x,c=m.read(r(q)); want=torch.exp(-10*(1-(q*k).sum(-1))); assert (c-want).abs().max()<.1 and (x-c[:,None]*v).abs().max()<1e-5
