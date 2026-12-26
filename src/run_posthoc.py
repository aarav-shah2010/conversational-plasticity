"""Post-hoc follow-up on the reserved streams 0-4 with the three Kaggle models. Run from a folder holding results/ckpt/s{0,1,2}.pt.
All rules, v1 included, get one teacher in the retention stream, so the comparison isolates the memory and not the confound."""
import subprocess,sys,os,time,json,glob
H=os.path.dirname(os.path.abspath(__file__)); W=int(sys.argv[1]) if len(sys.argv)>1 else 4
E1=dict(os.environ,OMP_NUM_THREADS="2",ONE_TEACHER="1",ONLY="delta,kalman,provenance,provenance_direct,slots,wide_matched"); E2=dict(os.environ,OMP_NUM_THREADS="2",ONLY="delta,provenance,provenance_direct,table_same_logic,table_calibrated")
for m in range(3): subprocess.run([sys.executable,H+"/calibrate.py",str(m)],check=True)
J=[(E1,["exp_stream.py",m,s,2000,2048],f"stream_m{m}_s{s}_N2000_D2048") for s in range(5) for m in range(3)]+[(E2,["exp_trust.py",m,s,c],f"trust_{c}_m{m}_s{s}") for s in range(5) for m in range(3) for c in("honest","minority","majority","sleeper","colluding")]
J=[j for j in J if not os.path.exists(f"results/{j[2]}.json")]; run=[]; bad=0; t0=time.time(); n=len(J)
while J or run:
    while J and len(run)<W: e,a,f=J.pop(0); run.append((subprocess.Popen([sys.executable,f"{H}/{a[0]}",*map(str,a[1:])],env=e,stdout=open(f"results/{f}.log","w"),stderr=subprocess.STDOUT),f))
    time.sleep(.5)
    for r in list(run):
        if r[0].poll() is not None:
            run.remove(r)
            if r[0].returncode: bad+=1; print("FAILED",r[1],open(f"results/{r[1]}.log").read()[-800:],flush=True)
json.dump({os.path.basename(f):json.load(open(f)) for f in sorted(glob.glob("results/*_m*_s*.json"))},open("posthoc_all.json","w")); print("jobs",n,"failed",bad,"seconds",round(time.time()-t0))
