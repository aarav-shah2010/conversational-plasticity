"""Tables for skill_all.json: accuracy on inputs never shown, 95% bootstrap over models then skill seeds."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze import table, fmt, boot
d = json.load(open(sys.argv[1])); R = [dict(r, m=r["ms"]) for v in d["final"].values() for r in v]; print("chosen on development seed:", d["pick"], "| files", len(d["final"]))
for n, key in (("accuracy on unseen inputs", "unseen"), ("accuracy on the shown examples", "seen"), ("base knowledge after learning", "base"), ("ms per skill (divide by 100)", "ms_per_skill")):
    print(f"\n## {n}\n\n| type | method | K=1 | K=2 | K=4 |\n|---|---|---|---|---|")
    for t in ("plus", "reflect", "permute"):
        for u in dict.fromkeys(r["rule"] for r in R):
            q = [r for r in R if r["type"] == t and r["rule"] == u]
            if q: print(f"| {t} | {u} | " + " | ".join(fmt(table([r for r in q if r["K"] == K], key)) for K in (1, 2, 4)) + " |")
print("\n## paired differences on unseen inputs")
for a, b in (("latent_prior", "finetune_replay"), ("latent_prior", "lora_replay"), ("latent_prior", "latent"), ("latent", "finetune_replay"), ("latent", "lora_replay")):
    for t in ("plus", "reflect", "permute"):
        o = []
        for K in (1, 2, 4):
            x = {(r["m"], r["ss"]): r["unseen"] for r in R if (r["rule"], r["type"], r["K"]) == (a, t, K)}; y = {(r["m"], r["ss"]): r["unseen"] for r in R if (r["rule"], r["type"], r["K"]) == (b, t, K)}; z = {}
            for k in x: z.setdefault(k[0], {})[k[1]] = x[k] - y[k]
            o.append(fmt(boot(z)))
        print(f"| {t} | {a} - {b} | " + " | ".join(o) + " |")
