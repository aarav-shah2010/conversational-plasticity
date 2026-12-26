# Lab log (2026-12-25)

**Development-only results. Synthetic vectors, no language model, dev seeds. Not evidence for the final claims.**

Final accuracy, 8 speakers, 250 facts, 5 statements each, 20% of facts change midway (`src/sim_trust.py 100 101 102`, 3 seeds):

| Scenario | last-write (delta) | Kalman | provenance v1 | v1 told who lies | majority vote over full log |
|---|---|---|---|---|---|
| nobody lies | 1.00 | 0.93 | 0.96 | 0.96 | 0.93 |
| 3 of 8 lie 80% | 0.72 | 0.87 | 0.93 | 0.93 | 0.85 |
| 5 of 8 lie | 0.51 | 0.71 | 0.80 | 0.80 | 0.70 |
| liars honest for first half | 0.74 | 0.90 | 0.92 | 0.93 | 0.89 |
| 3 colluding liars | 0.71 | 0.74 | 0.89 | 0.90 | 0.74 |
| one statement per fact | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 |

- Learned trust matches the oracle. As predicted, there is no gain when speakers never overlap.
- **Warning for P4:** the gain over Kalman is 6-9 points except under collusion (15). The pre-registered bar is 10. P4 may fail; the bar stays.
- Provenance costs 4 points against last-write-wins when everybody is honest.

**Negative result: v2 ("tribunal", stored log-odds plus one challenger belief per key).** Worse than v1 on 2 dev seeds in every scenario with liars
(minority 0.83 v 0.94, colluding 0.77 v 0.90, majority 0.63 v 0.81; cap 5). On seed 100 it stayed below v1 even with oracle trust (0.92 v 0.96), so the design is at fault, not only trust estimation. Dropped. v1 is frozen.

**Training note.** First run sat at the guessing level for memory reads (about 0.15) through step 750. Adding a key-alignment loss raised it to 0.29 by step 500.
That run was stopped early, so we did not show it would never have learned.

## First look with a trained model (local seed 0, dev streams 100-102 only)

All numbers in this section are single-model development results.

1. **The pre-registered v1 does badly.** 500 lessons, D=1024: one-shot 0.68, retention 0.52, base knowledge 1.00 -> 0.23. P1, P2 and P3 look set to fail.
2. **Kill criterion (c) looks triggered.** Same trust logic in an explicit table: 0.94, v1 in weights: 0.62 (minority liars), with about 150x fewer stored numbers.
3. **Cause A: finite features.** `src/diag_capacity.py`: the exact kernel used in training gives recall 0.965 / base 0.947; dense covariance at D=2048 gives 0.80 / 0.50;
   the same storage spent on a wider matrix without covariance gives 0.78 / 0.74. Storing N facts exactly needs N(dk+dv) numbers; the covariance needs D^2 with D >> N.
   For isolated facts, a fixed-size matrix is therefore the wrong shape until N is in the tens of thousands.
4. **Cause B: a flaw in H5.** Re-opening along P*phi writes corrections into the wording-jitter residual. On 40 isolated corrections: v1 25%, delta rule 93%, table 90%.
   The earlier vector simulation used key noise of 0.02 and hid this. Standard Kalman writes share the weakness whenever keys vary by wording.
5. **Repair, `provenance_direct`:** write accepted contradictions along phi; match the novelty cutoff to the table's; calibrate the agreement threshold on training names
   (at 0.5, 16% of *different* values counted as agreement). Lying-speaker accuracy on dev streams 100/101/102: v1 0.62/0.61/0.68 -> repaired 0.84/0.82/0.89
   (the repair was still being changed between streams 100 and 102). Table 0.94/0.92/0.92.
6. **Confound found:** the retention stream gave corrections to random speakers, so trust logic disputed them. Repaired variants now use one teacher.
   With that, 400 lessons at D=2048: one-shot correction 0.86, base knowledge at 200 lessons 0.77 (table 1.00).
7. Baseline scoring in the Qwen study was unfairly strict about capital letters; fixed before any Qwen result existed.

Status of claims: v1 is reported as pre-registered. Repaired variants are exploratory and must be judged on streams 0-4 with all three models.

## The network was hiding part of the answer in the read strength (found on dev skill seed 100)

- **Symptom.** With the rule stated outright, the skills experiment scored exactly 50%. Two independently trained models failed on identical items:
  every even answer right, every odd answer wrong.
- **Cause.** Read strength is the similarity between question and lesson. In the Kaggle models 0 and 1 it averages about 0.92 for even answers and 0.6 for odd ones.
  The encoders learned to pass one bit of (x + k) through it. Shuffling only the strengths between items cuts rule accuracy from 100% to 51-58% in all three models.
  Facts are hardly affected (93-99% at a fixed strength of 0.5).
- **What it affected.**
  - The hard-reading `Table` always returns strength 1, so it lost about half of the rules. It was *under*-rated in every retention result so far.
  - Every noisy memory lost the same bit, so the P6 numbers mix interference with this shortcut.
  - The Qwen study's table has the same hard read. Its task has no arithmetic, but the table will be re-scored with the soft read.
- **Fixes.** `SoftTable` reads at key similarity. `JITTER=1` retrains with read strength multiplied by a random factor in [0.3, 1], so strength cannot carry the answer.
- **General lesson.** A differentiable memory trained end to end can leak answer information through any scalar it exposes. Shuffling that scalar is a cheap test.

### Expectations for the corrected study (`src/run_small2.py`), written before launch

- C1 A stated rule, tested alone, gives >= 90% on all inputs (P6 without interference), and shuffling strengths no longer matters.
- C2 The soft table keeps >= 90% of lessons after 2000, base knowledge within 1 point.
- C3 The repaired weight matrix still trails the soft table in every trust scenario.
- C4 Skill predictions S1-S4 in `07_skills_preregistration.md` stand unchanged. The earlier skill numbers came from dev seed 100 with the faulty read and are discarded.
- Fine-tuning with replay now runs for the full 2000 interactions, so it can be compared directly.

## Outcome of the corrected study

C1, C2 and C3 held; see `09_results_small_corrected.md`. The skills jobs crashed on the GPU because a tensor was created on the CPU. The local smoke test ran without a GPU and could not see it.

**Skills job, second crash.** The first rerun failed on another GPU/CPU mix-up of the same kind; no numbers came out of it.
The job now uses the same device split as the Mac (`MDEV=cpu`), where the full path had already run without errors.
