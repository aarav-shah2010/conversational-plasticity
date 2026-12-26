"""Tables for family_all.json; 95% bootstrap over models then practice seeds."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze import table, fmt, boot
R = [dict(r, m=r["ms"]) for v in json.load(open(sys.argv[1])).values() for r in v]; D = sorted({r["done"] for r in R}); V = ["reflect", "permute", "reflect_norehearse"]
print("runs", len({(r["ms"], r["ss"], r["variant"]) for r in R}))
for t in ("reflect", "reflect_heldout", "plus"):
    print(f"\n## learning new `{t}` skills from K examples, by number of skills practised\n\n| practice | K | " + " | ".join(map(str, D)) + " |\n|" + "---|" * (len(D) + 2))
    for v in V:
        for K in (1, 2, 4): print(f"| {v} | {K} | " + " | ".join(fmt(table([r for r in R if (r["variant"], r["test"], r.get("K"), r["done"]) == (v, t, K, d)], "unseen")) for d in D) + " |")
print("\n## what is kept (read with the right memory in hand)\n\n| practice | measure | " + " | ".join(map(str, D)) + " |\n|" + "---|" * (len(D) + 2))
for v in V:
    for k in ("base", "fact", "rule"): print(f"| {v} | {k} | " + " | ".join(fmt(table([r for r in R if (r["variant"], r["test"], r["done"]) == (v, "kept", d)], k)) for d in D) + " |")
print("\nper model, reflect practice, 300 done:"); 
for t in ("reflect", "reflect_heldout", "plus"): print(t, {(r["ms"], r["ss"]): round(100 * r["unseen"], 1) for r in R if r["variant"] == "reflect" and r["test"] == t and r.get("K") == 2 and r["done"] == 300})
print("seconds per practised skill", [round(r["s_per_skill"], 2) for r in R if r["test"] == "kept" and r["done"] == 300 and r["variant"] == "reflect"])
