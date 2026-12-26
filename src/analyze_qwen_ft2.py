"""Tables for the second Qwen follow-up. usage: analyze_qwen_ft2.py DIR"""
import json, sys
D = sys.argv[1]; L = lambda f: json.load(open(f'{D}/qwen_ft2_{f}.json')); K = ('new_wording', 'corrected', 'one_shot', 'general_right', 'general_right_chat', 'invents', 'reads_note', 'general_same_answer', 'drift_kl', 'lesson_ms')
def cell(T, k):
    v = [r[k] * (1 if k in ('drift_kl', 'lesson_ms') else 100) for r in T if k in r]; return f"{sum(v)/len(v):.1f} ({min(v):.1f}-{max(v):.1f})" if v else '-'
print('| method | lessons | runs |', ' | '.join(K), '|'); u = L('reader')[0]; print('| untouched | 0 | 1 |', ' | '.join(cell([u], k) for k in K), '|')
for m in ('full_er_qa', 'full_er_kl_qa', 'full_er_text'):
    for n in (100, 250, 1000): T = [r for r in L(m) if r.get('n') == n and not r.get('dev')]; print('|', m, '|', n, '|', len(T), '|', ' | '.join(cell(T, k) for k in K), '|')
for m in ('bm25_top1', 'bm25_top4', 'exact'): T = [r for r in L('reader') if r['rule'] == 'reader_' + m]; print('| reader', m, '| 1000 |', len(T), '|', ' | '.join(cell(T, k) for k in K), '|')
print('\nper stream at 1000');
for m in ('full_er_qa', 'full_er_kl_qa', 'full_er_text'): print(m, [{k: round(100 * r[k], 1) for k in ('new_wording', 'general_right', 'general_right_chat', 'reads_note')} for r in L(m) if r.get('n') == 1000 and not r.get('dev')])
print('text learning rate, dev:', {r['lr']: round(100 * r['new_wording'], 1) for r in L('full_er_text') if r.get('dev') and r['n'] == 200})
for m in ('full_er_qa', 'full_er_kl_qa', 'full_er_text', 'reader'): r = L(m)[-1]; print('\n', m, '\n  wrong:', r['wrong'], '\n  says:', [s[:140] for s in r['samples'][:4]])
