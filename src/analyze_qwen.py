"""Summarise qwen_results_*.json: python3 src/analyze_qwen.py DIR
Means over training seeds x streams; the interval is a t-interval over training-seed means (n=3)."""
import json, sys, glob, statistics as st
from collections import defaultdict
rows = []
for f in sorted(glob.glob(sys.argv[1] + '/qwen_results_*.json')):
    rows += json.load(open(f))
T = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
def agg(rs, k):
    by = defaultdict(list)
    for r in rs:
        if r.get(k) is not None: by[r['seed']].append(r[k])
    m = [st.mean(v) for v in by.values()]
    if not m: return '-'
    h = T.get(len(m), 0) * st.stdev(m) / len(m) ** .5 if len(m) > 1 else 0
    return f'{100*st.mean(m):.1f} ±{100*h:.1f}'
def table(title, head, body):
    print(f'\n### {title}\n'); print('| ' + ' | '.join(head) + ' |'); print('|' + '---|' * len(head))
    for b in body: print('| ' + ' | '.join(b) + ' |')
for c in ('rich', 'narrow'):
    R = [r for r in rows if r.get('cond') == c]
    if not R: continue
    print(f'\n## {c}: training seeds {sorted({r["seed"] for r in R})}')
    S = [r for r in R if r['exp'] == 'stream']
    keys = ['one_shot_newphrasing', 'final_all', 'final_all_newphrasing', 'final_new_rel_newphrasing',
            'final_new_value_newphrasing', 'final_oldest_quarter_newphrasing', 'general_same_answer']
    for N in sorted({r['N'] for r in S}):
        table(f'stream, N={N}', ['method'] + [k.replace('final_', '').replace('phrasing', '') for k in keys] + ['write ms'],
              [[u] + [agg([r for r in S if r['rule'] == u and r['N'] == N], k) for k in keys] +
               [next((f"{r['write_ms']:.2f}" for r in S if r['rule'] == u and r['N'] == N and 'write_ms' in r), '-')]
               for u in dict.fromkeys(r['rule'] for r in S if r['N'] == N)])
    X = [r for r in R if r['exp'] == 'trust']; sc = list(dict.fromkeys(r['sc'] for r in X))
    table('trust accuracy', ['method'] + sc, [[u] + [agg([r for r in X if r['rule'] == u and r['sc'] == s], 'acc') for s in sc]
          for u in dict.fromkeys(r['rule'] for r in X)])
    table('trust ranking (AUC)', ['method'] + sc, [[u] + [agg([r for r in X if r['rule'] == u and r['sc'] == s], 'auc') for s in sc]
          for u in dict.fromkeys(r['rule'] for r in X if 'auc' in r)])
    G = [r for r in R if r['exp'] == 'strength']
    if G: print('\nstrength test:', *G[:6], sep='\n  ')
