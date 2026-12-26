"""Does read strength carry part of the answer? Compares true strengths with strengths shuffled between questions.
Run from a folder containing results/ckpt/s*.pt. New names, 1500 lessons per kind, one lesson per read (no interference)."""
from common import *
for ms in (0, 1, 2):
    net = load(ms); rng = random.Random(5)
    for kind in ("rule", "fact"):
        its = [new_item(rng, kind, True) for _ in range(1500)]; k, v = enc_w(net, [write(i, rng)[0] for i in its]); Q = [query(i, rng) for i in its]; h, l, q = enc_q(net, [a for a, _, _ in Q]); y = torch.tensor([b for _, b, _ in Q])
        s = torch.exp(-net.beta * (1 - (q * k).sum(-1))); p = s[torch.randperm(len(s), generator=torch.Generator().manual_seed(0))]; r = dict(true=s, shuffled=p, full=torch.ones_like(s), half=torch.full_like(s, .5))
        print("model", ms, kind, {n: round(100 * acc(answer(net, h, l, v * c[:, None], c), y), 1) for n, c in r.items()}, end=" ")
        if kind == "rule": d = torch.tensor([int(VOC[b][1:]) for b in y.tolist()]); print("strength by answer digit", [round(s[d == a].mean().item(), 2) for a in range(10)], end="")
        print()
