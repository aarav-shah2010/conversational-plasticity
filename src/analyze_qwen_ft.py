"""Tables for the Qwen online fine-tuning study. usage: analyze_qwen_ft.py DIR"""
import json, sys, glob
D = sys.argv[1]; L = lambda f: json.load(open(f'{D}/qwen_ft_{f}.json'))
M = ('lora_er_qa', 'full_er_qa', 'lora_er_text', 'lora_qa'); K = ('one_shot', 'new_wording', 'taught_wording', 'oldest_quarter', 'corrected', 'general_same_answer', 'drift_kl', 'lesson_ms')
R = {m: L(m) for m in M}; sc = lambda k: 1 if k in ('drift_kl', 'lesson_ms') else 100
def cell(v, k): v = [x * sc(k) for x in v]; return f"{sum(v)/len(v):.1f} ({min(v):.1f}-{max(v):.1f})"
print('chosen learning rate on development stream 100:')
for m in M: print(' ', m, {r['lr']: round(100 * r['new_wording'], 1) for r in R[m] if r.get('dev') and r['n'] == 200}, 'used', {r['lr'] for r in R[m] if not r.get('dev')})
for n in (100, 250, 1000):
    print(f'\nafter {n} lessons, mean (range over 3 streams)'); print('| method |', ' | '.join(K), '|')
    for m in M: T = [r for r in R[m] if not r.get('dev') and r['n'] == n]; assert len(T) == 3; print('|', m, '|', ' | '.join(cell([r[k] for r in T], k) for k in K), '|')
print('\nsearch, 1000 lessons')
for f in ('search', 'search_rich'):
    for r in ('bm25_top1', 'bm25_top4', 'exact'): T = [x for x in L(f) if x['rule'] == r]; print('|', f, r, '|', cell([x['found'] for x in T], 'f'), '|', cell([x['new_wording'] for x in T], 'n'), '|')
print('\nper stream, new wording at 1000'); 
for m in M: print(m, {r['ss']: round(100 * r['new_wording'], 1) for r in R[m] if not r.get('dev') and r['n'] == 1000})
print('bm25_top4', {x['ss']: round(100 * x['new_wording'], 1) for x in L('search') if x['rule'] == 'bm25_top4'}, 'bm25_top1', {x['ss']: round(100 * x['new_wording'], 1) for x in L('search') if x['rule'] == 'bm25_top1'})
