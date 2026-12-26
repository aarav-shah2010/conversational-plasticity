"""Online gradient learning in Qwen itself, plus a keyword-search baseline, on the same lesson streams as qwen_exp.stream.
usage: qwen_ft.py 0 METHOD    METHOD: search | lora_er_qa | lora_er_text | lora_qa | full_er_qa
Lessons arrive one at a time. *_qa methods are GIVEN a question-answer version of the lesson (training wordings only); lora_er_text sees only the
sentence the teacher typed. *_er methods replay current lessons and general questions. Learning rate is chosen on development stream 100 only."""
import copy, math, re, sys
from qwen_exp import *
METHOD = sys.argv[2]; N = 40 if SMOKE else 1000; NDEV = 20 if SMOKE else 200; STEPS, REPLAY, GENQ = 4, 6, 2
chat = lambda q: Q.format(q=q); LMH = lm.lm_head
class LoRA(nn.Module):
    def __init__(s, base, r=8):
        super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(r, base.in_features, device=dev) / r ** .5 * .1); s.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
    def forward(s, x): return s.base(x) + (x @ s.A.T.to(x.dtype)) @ s.B.T.to(x.dtype)
KEEP = None      # set by qwen_ft2: a penalty for changing answers to general questions
FROZEN = {n: p.detach().clone() for n, p in lm.named_parameters()}
PLAIN = [(m, n, getattr(m, n)) for l in lm.model.layers for m, n in ((l.self_attn, 'q_proj'), (l.self_attn, 'v_proj'), (l.mlp, 'down_proj'))]
def fresh(kind, seed):
    """Restore the original model, then attach new trainable parameters."""
    for m, n, b in PLAIN: setattr(m, n, b)
    with torch.no_grad(): [p.copy_(FROZEN[n]) for n, p in lm.named_parameters()]
    torch.manual_seed(seed); [p.requires_grad_(False) for p in lm.parameters()]
    if kind == 'none': return []
    if kind == 'full': P = [p for n, p in lm.named_parameters()]; [p.requires_grad_(True) for p in P]; return P
    P = []
    for m, n, b in PLAIN: w = LoRA(b); setattr(m, n, w); P += [w.A, w.B]
    return P
def lossf(T, starts):
    """Next-token loss over the part of each text after character position start."""
    ids = [tok(t[:s], add_special_tokens=False).input_ids for t, s in zip(T, starts)]; tail = [tok(t[s:], add_special_tokens=False).input_ids for t, s in zip(T, starts)]
    L = max(len(a) + len(b) for a, b in zip(ids, tail)); x = torch.full((len(T), L), PAD); y = torch.full((len(T), L), -100); m = torch.zeros(len(T), L, dtype=torch.long)
    for i, (a, b) in enumerate(zip(ids, tail)): n = len(a) + len(b); x[i, :n] = torch.tensor(a + b); m[i, :n] = 1; y[i, max(1, len(a)):n] = x[i, max(1, len(a)):n]
    with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'): h = lm.model(input_ids=x.to(dev), attention_mask=m.to(dev)).last_hidden_state[:, :-1]
    y = y[:, 1:].to(dev); k = y != -100; w = k.float() / k.sum(1, keepdim=True).clamp(min=1); return (F.cross_entropy(LMH(h[k].float()).float(), y[k], reduction='none') * w[k]).sum() / len(T)
OPEN = ["Write two sentences about the sea.", "Explain why it rains.", "Give a tip for sleeping well.", "What is a computer?", "Describe a forest in autumn.", "How do you boil an egg?", "Why do people exercise?", "Tell me about the Moon.", "What does a teacher do?", "Give one reason to read books.", "How does a bicycle stay upright?", "Write a short greeting for a friend."]
@torch.no_grad()
def openend():
    out = []
    for q in OPEN:
        x, m = batch([f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"], 'left'); o = lm.generate(input_ids=x, attention_mask=m.long(), max_new_tokens=8 if SMOKE else 48, do_sample=False, pad_token_id=PAD); lp = F.log_softmax(lm(input_ids=o).logits[0, x.shape[1] - 1:-1].float(), -1); out.append((o, x.shape[1], lp))
    return out
@torch.no_grad()
def drift():      # mean KL per token from the untouched model, on its own answers to open questions unrelated to the lessons
    return sum((lp.exp() * (lp - F.log_softmax(lm(input_ids=o).logits[0, n - 1:-1].float(), -1))).sum(-1).mean().item() for o, n, lp in REF) / len(REF)
def bm25(S, qs):
    tk = lambda s: re.findall(r"[a-z]+", s.lower()); D = [tk(s) for s in S]; n = len(D); L = sum(map(len, D)) / n; post = {}
    for i, d in enumerate(D): [post.setdefault(w, []).append(i) for w in set(d)]
    def one(q):
        sc = {}
        for w in set(tk(q)):
            p = post.get(w, [])
            for j in p: c = D[j].count(w); sc[j] = sc.get(j, 0) + math.log(1 + (n - len(p) + .5) / (len(p) + .5)) * c * 2.5 / (c + 1.5 * (.25 + .75 * len(D[j]) / L))
        return sorted(sc, key=lambda j: (-round(sc[j], 6), -j))
    return [one(q) for q in qs]
def current(ev): d = {e[0][:2]: i for i, e in enumerate(ev)}; return sorted(d.values())
def summary(ev, qh, qs, y, n):
    ix = current(ev[:n]); r = dict(n=n, facts=len(ix)); new = [i for i in ix if ev[i][0][1] >= NTR or held_value(0, ev[i][0][2])]; old = [i for i in ix if i < n // 4]; fixed = [i for i in ix if ev[i][1]]
    for k, qq, j in (('new_wording', qh, ix), ('taught_wording', qs, ix), ('oldest_quarter', qh, old), ('corrected', qh, fixed)):
        if j: r[k] = gen_acc([chat(qq[i]) for i in j], [y[i] for i in j])
    r['general_same_answer'] = (ans(GEN) == G0).float().mean().item(); r['drift_kl'] = drift(); return r
def learn(kind, lr, ss, n):
    rng, ev, S = events(ss, n); y = [val(e[0]) for e in ev]; qh = [ques(rng, e[0][1], e[0][0], held=True) for e in ev]; tq = random.Random(ss); qs = [ques(tq, e[0][1], e[0][0]) for e in ev]
    P = fresh('full' if kind.startswith('full') else 'lora', ss); opt = torch.optim.AdamW(P, lr=lr, weight_decay=0.); sc = torch.amp.GradScaler('cuda', init_scale=1024., enabled=dev == 'cuda'); er = '_er' in kind; qa = kind.endswith('_qa'); live = {}; hit = []; t = 0; out = []
    def item(i):
        if not qa: return S[i], 0
        p = chat(ques(tq, ev[i][0][1], ev[i][0][0])); return p + y[i] + "<|im_end|>", len(p)
    for i in range(n):
        t0 = time.time(); old = [j for k, j in live.items() if k != ev[i][0][:2]]; live[ev[i][0][:2]] = i
        for _ in range(STEPS):
            b = [item(i)] + ([item(j) for j in tq.sample(old, min(REPLAY, len(old)))] if er else []); lo = lossf(*zip(*b))
            if KEEP: lo = lo + KEEP(tq)
            elif er: gq = tq.sample(GTR, GENQ); x, m = batch([chat(q) for q in gq], 'left'); lo = lo + .25 * F.cross_entropy(run_lm(x, m), torch.tensor([GA[g] for g in gq], device=dev))
            opt.zero_grad(); sc.scale(lo).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P, 1.); sc.step(opt); sc.update()
        if dev == 'cuda': torch.cuda.synchronize()
        t += time.time() - t0
        if i % 10 == 0: hit.append(gen_acc([chat(qh[i])], [y[i]]))
        if i + 1 in (n // 10, n // 4, n): out.append(dict(summary(ev, qh, qs, y, i + 1), one_shot=sum(hit) / len(hit), lesson_ms=1e3 * t / (i + 1), exp='ft', rule=kind, lr=lr, ss=ss)); print(out[-1], flush=True)
    return out
def search(ss, n, rich):
    rng, ev, S = events(ss, n); y = [val(e[0]) for e in ev]; qh = [ques(rng, e[0][1], e[0][0], held=True) for e in ev]; ix = current(ev); hits = bm25(S, [qh[i] for i in ix]); Y = [y[i] for i in ix]
    P = lambda js, i: "<|im_start|>system\nAnswer with one word, using the notes. Later notes override earlier ones.\nNotes:\n" + "\n".join(S[j] for j in js) + f"<|im_end|>\n<|im_start|>user\n{qh[i]}<|im_end|>\n<|im_start|>assistant\n"
    return [dict(exp='search', rule=nm, ss=ss, n=n, rich=rich, found=sum(i in js for i, js in zip(ix, J)) / len(ix), new_wording=gen_acc([P(js, i) for i, js in zip(ix, J)], Y)) for nm, J in (('bm25_top1', [h[:1] for h in hits]), ('bm25_top4', [sorted(h[:4]) for h in hits]), ('exact', [[i] for i in ix]))]
if __name__ == '__main__':
    GA.update(zip(GTR, ans(GTR).tolist())); G0 = ans(GEN); res = []; save = lambda: json.dump(res, open(f"qwen_ft_{METHOD}{'_rich' if RICH else ''}.json", 'w'))
    if METHOD == 'search':
        for ss in range(1 if SMOKE else 3): res += search(ss, N, RICH); print(res[-3:], flush=True); save()
    else:
        REF = openend(); print('drift of the untouched model', drift(), flush=True); grid = (1e-5, 3e-5, 1e-4) if METHOD.startswith('full') else (3e-4, 1e-3, 3e-3); best = []
        for lr in grid[:2] if SMOKE else grid: r = learn(METHOD, lr, 100, NDEV); res += [dict(x, dev=True) for x in r]; best.append((r[-1]['new_wording'], lr)); save()
        lr = max(best)[1]; print('chosen', lr, best, flush=True)
        for ss in range(1 if SMOKE else 3): res += learn(METHOD, lr, ss, N); save()
