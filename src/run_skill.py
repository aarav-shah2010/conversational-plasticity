"""Skills from examples on the corrected models. Step sizes are chosen on model 0, development seed 100; then 3 models x reserved seeds 0-4. SMOKE=1: path check."""
import glob, json, os, shutil, subprocess, sys, time, torch
H = os.path.dirname(os.path.abspath(__file__)); G = max(1, torch.cuda.device_count()); SM = os.environ.get("SMOKE") == "1"; T0 = time.time(); os.makedirs("results/ckpt", exist_ok=True)
for f in glob.glob("/kaggle/input/**/results/ckpt/s?.pt", recursive=True): shutil.copy(f, "results/ckpt/")
print(os.listdir("results/ckpt"), flush=True)
def go(jobs, per=2):
    q = list(jobs); run = []; bad = 0; slot = [g for g in range(G) for _ in range(per)]
    while q or run:
        while q and slot:
            g = slot.pop(0); d, env, m, s = q.pop(0); os.makedirs(d + "/results", exist_ok=True)
            if not os.path.exists(d + "/results/ckpt"): os.symlink(os.path.abspath("results/ckpt"), d + "/results/ckpt")
            lg = open(f"{d}/log_{m}_{s}.txt", "w"); run.append((subprocess.Popen([sys.executable, H + "/exp_skill.py", str(m), str(s), "v"], cwd=d, env={**os.environ, **env, "MDEV": "cpu", "CUDA_VISIBLE_DEVICES": str(g), "OMP_NUM_THREADS": "1"}, stdout=lg, stderr=subprocess.STDOUT), g, lg.name))
        time.sleep(1)
        for r in list(run):
            if r[0].poll() is not None:
                run.remove(r); slot.append(r[1])
                if r[0].returncode: bad += 1; print("FAILED", r[2], open(r[2]).read()[-1500:], flush=True)
    return bad
grid = {}
for a in ("0.03", "0.1", "0.3"):
    for p in ("0.001", "0.01", "0.1"): grid[f"lat_{a}_{p}"] = dict(LAT_LR=a, PRIOR=p, ONLY="latent,latent_prior")
for a in ("1e-4", "3e-4", "1e-3"): grid["ft_" + a] = dict(FT_LR=a, ONLY="finetune_replay")
for a in ("1e-3", "3e-3", "1e-2"): grid["lora_" + a] = dict(LORA_LR=a, ONLY="lora_replay")
if SM: grid = {k: dict(v, LAT_STEPS="3", FT_STEPS="1") for k, v in grid.items() if k in ("lat_0.1_0.01", "ft_3e-4", "lora_3e-3")}
print("dev failures", go([("dev/" + n, e, 0, 100) for n, e in grid.items()]), round(time.time() - T0), flush=True)
dev = {n: json.load(open(f"dev/{n}/results/skill_m0_s100.json")) for n in grid}; pick = {}
for r in ("latent", "latent_prior", "finetune_replay", "lora_replay"):      # criterion: unseen accuracy on `plus`, averaged over K
    sc = {n: sum(x["unseen"] for x in d if x["rule"] == r and x["type"] == "plus") / 3 for n, d in dev.items() if any(x["rule"] == r for x in d)}; pick[r] = max(sc, key=sc.get); print(r, {k: round(v, 3) for k, v in sc.items()}, "->", pick[r], flush=True)
J = []
for r, n in pick.items(): J += [("final/" + r, dict(grid[n], ONLY=r), m, s) for m in ((0,) if SM else (0, 1, 2)) for s in ((0,) if SM else range(5))]
J += [("final/ref", dict(ONLY="known_family,statement,example_store,context"), m, s) for m in ((0,) if SM else (0, 1, 2)) for s in ((0,) if SM else range(5))]
print("final failures", go(J), round(time.time() - T0), flush=True)
json.dump(dict(pick=pick, dev=dev, final={f: json.load(open(f)) for f in glob.glob("final/*/results/skill_*.json")}), open("skill_all.json", "w"))
