"""Baseline for docs/10: keep every practised skill's solved examples; for a new skill, copy the stored skill that agrees with most of its K examples.
No network. Same generator for skills as exp_family (practice uses eight constants, the held-out test uses the other two)."""
import random, statistics as st
HELD = (3, 7)
def f(held, rng): c = rng.choice(HELD if held else [c for c in range(10) if c not in HELD]); return [(c - x) % 10 for x in range(10)]
for held in (False, True):
    for K in (1, 2, 4):
        row = []
        for n in (10, 30, 100, 300):
            a = []
            for s in range(200):
                rng = random.Random(s); lib = [f(False, rng) for _ in range(n)]; t = f(held, rng); o = rng.sample(range(10), 10)
                b = max(lib, key=lambda g: sum(g[x] == t[x] for x in o[:K])); a.append(sum(b[x] == t[x] for x in o[K:]) / (10 - K))
            row.append(round(100 * st.mean(a), 1))
        print("held-out constants" if held else "practised constants", "K", K, dict(zip((10, 30, 100, 300), row)))
