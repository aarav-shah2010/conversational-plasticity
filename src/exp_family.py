"""Practice a new skill family by weight updates, then learn new members from K examples by memory search alone. See docs/10.
args: model_seed practice_seed variant[reflect|reflect_norehearse|permute]. env: NET_LR, BLOCKS"""
import os; os.environ.setdefault("LAT_LR", ".03")
from exp_skill import *
NLR = float(E.get("NET_LR", 3e-4)); BLOCKS = int(E.get("BLOCKS", 30)); STEPS = int(E.get("STEPS", 60)); HELD = tuple(map(int, E.get("HELD", "3,7").split(","))); PER = 10
def mk(rng, ty, test, held=None):
    n = name(rng, 3, test)
    if ty == "permute": f = list(range(10)); rng.shuffle(f); return n, f
    k = rng.choice([c for c in range(1, 10)]) if ty == "plus" else rng.choice(HELD if held else [c for c in range(10) if c not in HELD])
    return n, [((x + k) if ty == "plus" else (k - x)) % 10 for x in range(10)]
def lessons(net, rng, n, kinds=("fact", "voc", "pref", "rule"), test=False):
    L = [new_item(rng, rng.choice(kinds), test) for _ in range(n)]; W = [write(i, rng) for i in L]; k, v = enc_w(net, [w for w, _ in W]); Q = []
    for i, (_, t) in zip(L, W):
        while True:
            q, a, qt = query(i, rng)
            if held_pair(i.kind, t, qt) == test: break
        Q.append((q, a))
    return v.to(DEV), [q for q, _ in Q], torch.tensor([a for _, a in Q])
def evaluate(net, g0, seed, done, info):
    out = []; rng = random.Random(880000 + seed)
    for ty, held in (("reflect", False), ("reflect", True), ("plus", False)):
        SK = [mk(rng, ty, True, held) for _ in range(24)]
        for K in (1, 2, 4):
            od = [rng.sample(range(10), 10) for _ in SK]; te = [rng.randrange(3) for _ in SK]; ex = [(m, x) for m in range(len(SK)) for x in od[m][:K]]; own = torch.tensor([m for m, _ in ex])
            h, l, _ = enc_q(net, [ask(SK[m][0], x, te[m]) for m, x in ex]); y = torch.tensor([T[DIG[SK[m][1][x]]] for m, x in ex]); v = lat_fit(net, h, l, y, own, len(SK), g0)
            ts = [(m, x, (te[m] + 1) % 3) for m in range(len(SK)) for x in od[m][K:]]; h2, l2, _ = enc_q(net, [ask(SK[m][0], x, t) for m, x, t in ts]); j = torch.tensor([m for m, _, _ in ts])
            out.append(dict(info, done=done, test=ty + ("_heldout" if held else ""), K=K, unseen=acc(answer(net, h2, l2, v.cpu()[j] * g0, torch.full((len(ts),), g0)), torch.tensor([T[DIG[SK[m][1][x]]] for m, x, _ in ts]))))
    r2 = random.Random(5); q = [query(i, r2)[:2] for i in BASE]; r = dict(info, done=done, test="kept", base=acc(plain(net, [a for a, _ in q]), torch.tensor([b for _, b in q])))
    for kd in ("fact", "rule"): v, Q, a = lessons(net, r2, 400, (kd,), True); h, l, _ = enc_q(net, Q); r[kd] = acc(answer(net, h, l, v.cpu() * g0, torch.full((400,), g0)), a)
    return out + [r]
def go(ms, ps, var):
    net = load(ms); rng = random.Random(70000 + 1000 * ms + ps); torch.manual_seed(ps); ti = [new_item(rng, "rule") for _ in range(300)]
    g0 = torch.exp(-net.beta * (1 - (enc_w(net, [write(i, rng)[0] for i in ti])[0] * enc_q(net, [query(i, rng)[0] for i in ti])[2]).sum(-1))).median().item()
    P = [p for m in (net.up, net.ro, net.nf, net.out) for p in m.parameters()]; info = dict(exp="family", ms=ms, ss=ps, variant=var); ty = var.split("_")[0]; reh = "norehearse" not in var; res = evaluate(net, g0, ps, 0, info); SK = []; Z = torch.zeros(0, net.dv, device=DEV); t = 0
    for b in range(1, BLOCKS + 1):
        t0 = time.time(); [p.requires_grad_(True) for p in P]; SK += [mk(rng, ty, False) for _ in range(PER)]; Z = torch.cat([Z.detach(), .3 * torch.randn(PER, net.dv, device=DEV)]).requires_grad_(True); opt = torch.optim.Adam([dict(params=P, lr=NLR), dict(params=[Z], lr=.03)])
        for _ in range(STEPS):
            new = len(SK) - PER; pick = [rng.randrange(new, len(SK)) for _ in range(40)] + ([rng.randrange(new) for _ in range(40)] if new else []); X = [rng.randrange(10) for _ in pick]; h, l, _ = enc_q(net, [ask(SK[m][0], x, rng.randrange(3)) for m, x in zip(pick, X)])
            s = torch.empty(len(pick), 1, device=DEV).uniform_(.5, 1); L = F.cross_entropy(net.upper(h, l, torch.cat([F.normalize(Z[pick], dim=-1), torch.ones(len(pick), 1, device=DEV)], -1) * s), torch.tensor([T[DIG[SK[m][1][x]]] for m, x in zip(pick, X)], device=DEV))
            bq = [query(rng.choice(BASE), rng)[:2] for _ in range(24)]; h, l, _ = enc_q(net, [q for q, _ in bq]); L = L + .5 * F.cross_entropy(net.upper(h, l), torch.tensor([a for _, a in bq], device=DEV))
            if reh: v, Q, a = lessons(net, rng, 48); h, l, _ = enc_q(net, Q); s = torch.empty(48, 1, device=DEV).uniform_(.5, 1); L = L + F.cross_entropy(net.upper(h, l, torch.cat([v, torch.ones(48, 1, device=DEV)], -1) * s), a.to(DEV))
            opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(P, 1.); opt.step()
        [p.requires_grad_(False) for p in P]; t += time.time() - t0
        if b * PER in (10, 30, 100, 300) or b == BLOCKS: r = evaluate(net, g0, ps, b * PER, info); r[-1]["s_per_skill"] = t / (b * PER); r[-1]["practice_loss"] = L.item(); res += r; print(var, b * PER, {(x["test"], x["K"]): round(x["unseen"], 2) for x in r[:-1]}, {k: round(v, 3) for k, v in r[-1].items() if isinstance(v, float)}, flush=True)
    return res
if __name__ == "__main__":
    ms, ps, var = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; r = go(ms, ps, var); json.dump(r, open(f"results/family_{var}_m{ms}_s{ps}.json", "w"))
