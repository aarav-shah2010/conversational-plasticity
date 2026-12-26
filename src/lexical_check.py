"""How often does plain word-overlap search (BM25, newest wins ties) find the right note in the Qwen stream? No model needed.
Same generator as qwen_exp.stream; the answer lists are not filtered by Qwen's tokenizer here, so streams match in kind, not item by item."""
import math, random, re, sys, os, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_data import *
tk = lambda s: re.findall(r"[a-z]+", s.lower())
def stream(ss, N):
    rng = random.Random(9000 + ss); F = {}; ev = []; S = []
    while len(S) < N:
        if F and rng.random() < .15:
            f = rng.choice(list(F.values())); vs = C[R[f[1]][0]]; f[2] = rng.choice([i for i in range(len(vs)) if i != f[2]]); cor = True
        else:
            r = rng.choice(range(16)); f = [name(rng, True), r, rng.randrange(len(C[R[r][0]]))]; cor = False
            if (f[0], f[1]) in F: continue
            F[f[0], f[1]] = f
        ev.append((f[0], f[1])); S.append(decl(rng, f[1], f[0], C[R[f[1]][0]][f[2]], cor=cor))
    return ev, S, [ques(rng, e[1], e[0], held=True) for e in ev]
for N in (1000, 5000):
    out = []
    for ss in range(3):
        ev, S, Q = stream(ss, N); D = [tk(s) for s in S]; df = {}; post = {}
        for i, d in enumerate(D):
            for w in set(d): df[w] = df.get(w, 0) + 1; post.setdefault(w, []).append(i)
        L = st.mean(map(len, D)); last = {e: i for i, e in enumerate(ev)}; h1 = h4 = 0
        for i in last.values():
            sc = {}
            for w in set(tk(Q[i])):
                for j in post.get(w, []): c = D[j].count(w); sc[j] = sc.get(j, 0) + math.log(1 + (N - df[w] + .5) / (df[w] + .5)) * c * 2.5 / (c + 1.5 * (.25 + .75 * len(D[j]) / L))
            o = sorted(sc, key=lambda j: (-round(sc[j], 6), -j)); h1 += o[:1] == [i]; h4 += i in o[:4]
        out.append((h1 / len(last), h4 / len(last)))
    print(f'N={N}: right note first {100*st.mean(a for a,_ in out):.1f}%, in top 4 {100*st.mean(b for _,b in out):.1f}%', [tuple(round(100*x, 1) for x in o) for o in out])
