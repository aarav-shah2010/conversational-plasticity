"""Follow-up to qwen_ft.py: is the damage real, can it be avoided, and does a trained reader close the gap for search?
usage: qwen_ft2.py 0 VARIANT    VARIANT: full_er_qa | full_er_kl_qa | full_er_self_qa | full_er_text | reader     env STREAMS=0,1,2
Adds to every checkpoint: correctness (not sameness) on general questions, answers in ordinary chat, invented answers about people never mentioned,
and the ability to read a note placed in the prompt."""
import qwen_ft as B
from qwen_ft import *
GOLD = dict(zip(GEN, "paris tokyo rome cairo madrid cold down small|little eight|8 seven|7 blue green earth cat dog four|4 seven|7 january december honey oxygen ice portuguese german shakespeare pacific au sun two|2 went".split()))
HARD = {"What is the capital of Turkey?": "ankara", "What is the capital of Sweden?": "stockholm", "What is the capital of Argentina?": "buenos", "What is the capital of Thailand?": "bangkok", "What is the capital of England?": "london",
 "What is the opposite of full?": "empty", "What is the opposite of loud?": "quiet|silent|soft", "What is the opposite of strong?": "weak", "What is the opposite of left?": "right", "How many minutes are in an hour?": "sixty|60", "How many sides does a triangle have?": "three|3",
 "How many continents are there?": "seven|7", "What is five plus five?": "ten|10", "What is six times two?": "twelve|12", "What is one hundred divided by ten?": "ten|10", "What color is coal?": "black", "What color do you get by mixing blue and yellow?": "green",
 "Which animal says neigh?": "horse", "Which insect makes webs?|spider": "spider", "What is the closest star to Earth?": "sun", "Which planet is known as the red planet?": "mars", "What is the longest river in South America?": "amazon", "What is the tallest mountain in the world?": "everest",
 "Who developed the theory of relativity?": "einstein", "Who wrote Romeo and Juliet?": "shakespeare", "Which language is spoken in Mexico?": "spanish", "Which language is spoken in Italy?": "italian", "What is the past tense of run?": "ran", "What is the plural of child?": "children",
 "What metal is attracted to magnets?": "iron", "What is the chemical formula for water?": "h2o|h₂o", "What organ pumps blood?": "heart", "What do you call a baby dog?": "puppy|pup", "What season comes after winter?": "spring", "What day comes after Monday?": "tuesday", "What month comes after June?": "july",
 "What currency is used in Japan?": "yen", "In which country are the pyramids of Giza?": "egypt", "What fruit is used to make wine?": "grape|grapes", "What do caterpillars turn into?": "butterfly|butterflies|moth"}
GQ = [(q.split('|')[0], a) for q, a in {**GOLD, **HARD}.items()]
CHAT = lambda q: f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
OPENTR = ["Describe your favorite season.", "Why is the sky blue?", "Give two tips for cooking pasta.", "Explain what a bank does.", "Write a short poem about rain.", "How do plants grow?", "What is a good way to learn a language?", "Tell me about dogs.", "Why should people drink water?", "Describe a busy market.", "What is electricity?", "How do airplanes fly?",
 "Give advice for a job interview.", "What is a library for?", "Write a thank-you note to a neighbor.", "Explain how to plant a tree.", "Why do we have seasons?", "Describe a mountain view.", "What makes a good leader?", "How do you clean a window?", "Tell a very short story about a fox.", "What is recycling?", "Why do cats purr?", "How do you make tea?"]
NOTE = lambda notes, q: "<|im_start|>system\nAnswer with one word, using the notes. Later notes override earlier ones.\nNotes:\n" + "\n".join(notes) + f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
@torch.no_grad()
def gen(S, n):
    out = []
    for i in range(0, len(S), 48):
        x, m = batch(S[i:i + 48], 'left')
        with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'): o = lm.generate(input_ids=x, attention_mask=m.long(), max_new_tokens=n, do_sample=False, pad_token_id=PAD)
        out += tok.batch_decode(o[:, x.shape[1]:], skip_special_tokens=True)
    return out
right = lambda t, a: re.search(r"\b(" + "|".join(map(re.escape, a.split('|'))) + r")\b", t.lower()) is not None
def extras():
    rng = random.Random(4242); T = [f for f in (fact(rng, True, rels=range(16)) for _ in range(200)) if f[0] not in TAUGHT][:150]; assert len(T) == 150; r = {}     # people never taught in any stream
    a = gen([chat(q) for q, _ in GQ], 10); b = gen([CHAT(q) for q, _ in GQ], 40); r['general_right'] = sum(right(t, g) for t, (_, g) in zip(a, GQ)) / len(GQ); r['general_right_chat'] = sum(right(t, g) for t, (_, g) in zip(b, GQ)) / len(GQ)
    u = gen([chat(ques(rng, f[1], f[0])) for f in T], 10); r['invents'] = sum('unknown' not in t.lower() for t in u) / len(T)
    r['reads_note'] = gen_acc([NOTE([decl(rng, f[1], f[0], val(f))], ques(rng, f[1], f[0], held=True)) for f in T], [val(f) for f in T]); r['samples'] = gen([CHAT(q) for q in OPEN[:4]], 40) + a[:6]; r['wrong'] = [q + ' -> ' + t for t, (q, g) in zip(a, GQ) if not right(t, g)][:12]
    return r
_sum = B.summary; B.summary = lambda *z: {**_sum(*z), **extras()}
@torch.no_grad()
def teacher():
    out = []
    for p in [chat(q) for q in GTR] + [CHAT(q) for q in OPENTR]:
        x, m = batch([p], 'left'); o = lm.generate(input_ids=x, attention_mask=m.long(), max_new_tokens=8 if p.startswith('<|im_start|>system') else 40, do_sample=False, pad_token_id=PAD); out.append((o, x.shape[1], F.log_softmax(lm(input_ids=o).logits[0, x.shape[1] - 1:-1].float(), -1).half()))
    return out[:len(GTR)], out[len(GTR):]
def keep(rng):          # KL from the untouched model on one short general question and one open question
    lo = 0.
    for o, n, lp in (rng.choice(TE[0]), rng.choice(TE[1])):
        with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'): h = lm.model(input_ids=o).last_hidden_state[0, n - 1:-1]
        q = F.log_softmax(LMH(h.float()).float(), -1); p = lp.float(); lo = lo + (p.exp() * (p - q)).sum(-1).mean()
    return lo / 2
POOLN = 24 if SMOKE else 512
@torch.no_grad()
def selfpool():
    """Diverse general prompts written by Qwen itself (sampled after an empty user turn), with its own answers. No outside data."""
    torch.manual_seed(5); Q_ = []; seen = {re.sub(r"\W+", " ", q.lower()).strip() for q in [q for q, _ in GQ] + OPEN}; drop = 0
    while len(Q_) < POOLN:
        x, m = batch(["<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"] * 48, 'left')
        with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'): o = lm.generate(input_ids=x, attention_mask=m.long(), max_new_tokens=40, do_sample=True, temperature=1., top_p=.95, top_k=0, pad_token_id=PAD, eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"))
        for t in o[:, x.shape[1]:]:
            q = tok.decode(t, skip_special_tokens=True).strip(); k = re.sub(r"\W+", " ", q.lower()).strip()
            if len(q) < 8: continue
            if any(z in k for z in seen): drop += 1; continue
            Q_.append(q)
    Q_ = Q_[:POOLN]; P = [CHAT(q) if i % 2 else chat(q) for i, q in enumerate(Q_)] + [chat(q) for q in GTR]; out = []
    for p in P: x, m = batch([p], 'left'); o = lm.generate(input_ids=x, attention_mask=m.long(), max_new_tokens=40, do_sample=False, pad_token_id=PAD); out.append((o[0], x.shape[1]))
    print('self-written prompts', len(Q_), 'dropped as test questions', drop, Q_[:8], flush=True); return out
def keep_self(rng):     # KL from a frozen copy on four self-written prompts, plus "unknown" for one person nobody has mentioned
    B4 = rng.sample(POOL, 4); L = max(len(o) for o, _ in B4); x = torch.full((4, L), PAD, device=dev); m = torch.zeros(4, L, dtype=torch.long, device=dev); w = torch.zeros(4, L - 1, device=dev)
    for i, (o, n) in enumerate(B4): x[i, :len(o)] = o; m[i, :len(o)] = 1; w[i, n - 1:len(o) - 1] = 1. / (len(o) - n)
    k = w > 0
    with torch.autocast('cuda', torch.float16, enabled=dev == 'cuda'):
        h = lm.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]
        with torch.no_grad(): h0 = OLD.model(input_ids=x, attention_mask=m).last_hidden_state[:, :-1]
    q = F.log_softmax(LMH(h[k].float()).float(), -1)
    with torch.no_grad(): p = F.log_softmax(OLD.lm_head(h0[k].to(OLD.lm_head.weight.dtype)).float(), -1)
    f = fact(rng, False); u = chat(ques(rng, f[1], f[0])); return ((p.exp() * (p - q)).sum(-1) * w[k]).sum() / 4 + .5 * lossf([u + "unknown<|im_end|>"], [len(u)])
def reader(ss_list, n):
    """Train Qwen once to read search results about OTHER people, then freeze it and let keyword search do all the learning."""
    P = fresh('full', 0); opt = torch.optim.AdamW(P, lr=1e-5, weight_decay=0.); sc = torch.amp.GradScaler('cuda', init_scale=1024., enabled=dev == 'cuda'); rng = random.Random(77); steps = 20 if SMOKE else 1000
    for s in range(steps):
        T = []; A = []
        while len(T) < 6:
            ev = []; seen = set()
            while len(ev) < 80:
                f = fact(rng, False, heldv=False)
                if ev and rng.random() < .5: f[0] = rng.choice(ev)[0]
                c = (f[0], f[1]) in seen; seen.add((f[0], f[1])); ev.append(f + [decl(rng, f[1], f[0], val(f), cor=c)])
            cur = {(f[0], f[1]): f for f in ev}; pick = rng.sample(list(cur.values()), 3); qs = [ques(rng, f[1], f[0]) for f in pick]; a = [val(f) for f in pick]
            if rng.random() < .3: g = fact(rng, False, heldv=False); g[0] = pick[0][0]; miss = (g[0], g[1]) not in cur; qs += [ques(rng, g[1], g[0])] * miss; a += ['unknown'] * miss
            H4 = bm25([f[3] for f in ev], qs); T += [NOTE([ev[j][3] for j in sorted(h[:4])], q) for h, q in zip(H4, qs)]; A += [x + "<|im_end|>" for x in a]
        opt.zero_grad(); k = keep(rng); sc.scale(k).backward(); lo = k.detach()
        for i in range(0, len(T), 2): x = lossf([t + a for t, a in zip(T[i:i + 2], A[i:i + 2])], [len(t) for t in T[i:i + 2]]) * len(T[i:i + 2]) / len(T); sc.scale(x).backward(); lo = lo + x.detach()     # in pieces: long batches ran out of memory
        sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P, 1.); sc.step(opt); sc.update()
        if s % 100 == 0: print('reader', s, lo.item(), flush=True)
    ex = dict(extras(), drift_kl=drift(), general_same_answer=(ans(GEN) == G0).float().mean().item()); return [dict(r, rule='reader_' + r['rule'], **ex) for ss in ss_list for r in search(ss, n, False)]
if __name__ == '__main__':
    V = sys.argv[2]; G0 = B.G0 = ans(GEN); GA.update(zip(GTR, ans(GTR).tolist())); B.REF = REF = openend(); res = []; save = lambda: json.dump(res, open(f"qwen_ft2_{V}{os.environ.get('TAGS', '')}.json", 'w')); SS = [0] if SMOKE else [int(z) for z in os.environ.get('STREAMS', '0,1,2').split(',')]
    TAUGHT = {e[0][0] for ss in (0, 1, 2, 100) for e in events(ss, 1000)[1]}
    res.append(dict(extras(), rule='untouched', drift_kl=drift(), general_same_answer=1.)); print(res[-1], flush=True); save()
    if V == 'reader' or '_kl' in V: TE = teacher()
    if '_kl' in V: B.KEEP = keep
    if '_self' in V: OLD = copy.deepcopy(lm).half(); POOL = selfpool(); B.KEEP = keep_self
    if V == 'reader': res += reader(SS, N); print(res[1:], flush=True); save()
    else:
        lr = 1e-5
        if V == 'full_er_text' and not SMOKE:
            best = []
            for l in (1e-5, 3e-5, 1e-4): r = learn(V, l, 100, NDEV); res += [dict(x, dev=True) for x in r]; best.append((r[-1]['new_wording'], l)); save()
            lr = max(best)[1]; print('chosen', lr, best, flush=True)
        for ss in SS: res += learn(V, lr, ss, N); save()
