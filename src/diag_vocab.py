"""Why does the table keep only ~74% of vocabulary lessons? Development data (generator seed 5), new names only.
alone: the lesson's own memory is handed over. top1: is the right lesson the nearest key among N stored lessons? table: answer from the nearest lesson."""
from common import *
from collections import defaultdict
for ms in (0, 1, 2):
    net = load(ms); rng = random.Random(5); its = {}
    while len(its) < 1600: it = new_item(rng, rng.choice(["fact", "voc", "pref", "rule"]), True); its.setdefault(it.key(), it)
    its = list(its.values()); k, v = enc_w(net, [write(i, rng)[0] for i in its]); Q = [query(i, rng) for i in its]; h, l, q = enc_q(net, [a for a, _, _ in Q]); y = torch.tensor([b for _, b, _ in Q])
    own = torch.exp(-net.beta * (1 - (q * k).sum(-1))); one = torch.ones(len(its)); S = q @ k.T
    al = answer(net, h, l, v, one) == y; out = {}
    for N in (100, 400, 1600):
        j = S[:N, :N].argmax(-1); p = answer(net, h[:N], l[:N], v[j], one[:N]) == y[:N]
        for kd in ("fact", "voc", "pref", "rule"):
            m = [i for i in range(N) if its[i].kind == kd]; t = [int(j[i]) == i for i in m]; w = [its[int(j[i])].kind for i in m if int(j[i]) != i]
            out[kd, N] = (round(100 * al[m].float().mean().item(), 1), round(100 * sum(t) / len(m), 1), round(100 * p[m].float().mean().item(), 1), round(own[m].mean().item(), 2), {a: w.count(a) for a in set(w)})
    print("model", ms, "(alone, top1, table, own strength, kinds of wrong neighbour)"); [print("  ", a, b) for a, b in out.items()]
