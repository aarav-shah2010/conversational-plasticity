"""Practice study: 3 models x practice seeds 0-2 x 3 variants, learning rate fixed on development seed 100 (see docs/10). SMOKE=1: path check."""
import glob, json, os, shutil, subprocess, sys, time, torch
H = os.path.dirname(os.path.abspath(__file__)); G = max(1, torch.cuda.device_count()); SM = os.environ.get("SMOKE") == "1"; os.makedirs("results/ckpt", exist_ok=True); T0 = time.time()
for f in glob.glob("/kaggle/input/**/results/ckpt/s?.pt", recursive=True): shutil.copy(f, "results/ckpt/")
REP = os.environ.get("REPLICATE") == "1"; PAIRS = ("0,6", "1,8", "2,5", "4,9")     # replication: every other constant held out once
q = [(m, 10 + i, "reflect") for m in ((0,) if SM else (0, 1, 2)) for i in range(1 if SM else 4)] if REP else [(m, s, v) for m in ((0,) if SM else (0, 1, 2)) for s in ((0,) if SM else (0, 1, 2)) for v in ("reflect", "permute", "reflect_norehearse")]; run = []; bad = 0; slot = [g for g in range(G) for _ in range(2)]
env = {**os.environ, "MDEV": "cpu", "NET_LR": "1e-3", "OMP_NUM_THREADS": "1", **(dict(BLOCKS="1", STEPS="4", LAT_STEPS="5") if SM else {})}
while q or run:
    while q and slot:
        g = slot.pop(0); j = q.pop(0); lg = open("results/log_" + "_".join(map(str, j)) + ".txt", "w"); run.append((subprocess.Popen([sys.executable, H + "/exp_family.py", *map(str, j)], env={**env, "CUDA_VISIBLE_DEVICES": str(g), **(dict(HELD=PAIRS[j[1] - 10]) if REP else {})}, stdout=lg, stderr=subprocess.STDOUT), g, lg.name))
    time.sleep(1)
    for r in list(run):
        if r[0].poll() is not None:
            run.remove(r); slot.append(r[1]); print(r[2], r[0].returncode, open(r[2]).read()[-700:], flush=True)
            if r[0].returncode: bad += 1; print("FAILED", r[2], flush=True)
json.dump({os.path.basename(f): json.load(open(f)) for f in glob.glob("results/family_*.json")}, open("family_all.json", "w")); print("failures", bad, "seconds", round(time.time() - T0), flush=True)
