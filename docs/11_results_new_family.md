# Practice can teach a new family of skills

Predictions and method: `10_new_family_preregistration.md`. 27 of 27 runs worked (3 models x 3 practice seeds x 3 variants).
Full tables: `results/kaggle_family/tables.md`. After practice the weights are fixed; each new skill is learned only by searching for its memory value.
Accuracy on new names and inputs not shown, 95% bootstrap intervals over models, then practice seeds.

| New `reflect` skill from 2 examples | before | 10 practised | 30 | 100 | 300 |
|---|---|---|---|---|---|
| Constants met in practice | 6.1 | 44.4 | 79.6 | 95.4 | 97.9 [96.5, 99.5] |
| Constants never met in practice (3 and 7) | 5.7 | 20.9 | 32.5 | 52.4 | 51.6 [17.9, 77.5] |
| Control: practised random functions instead | 6.1 | 8.9 | 9.3 | 10.0 | 10.5 [8.7, 12.2] |

## Predictions

| | Prediction | Result |
|---|---|---|
| F1 | At least 80% with practised constants, K = 2 | **Held**: 97.9 |
| F2 | At most 40% with held-out constants, K = 2 | **Failed as written**: 51.6. It generalises more than I expected, but the interval still includes 40 |
| F3 | Practising random functions leaves `reflect` at 20% or less | **Held**: 10.5 |
| F4 | With rehearsal, base, facts and stated rules stay within 2 points; without, at least one falls > 10 | **Held**: at most 0.1 lost. Without rehearsal facts fall to 18.7 and stated rules to 11.7 |

## What learning adds over storing

A store that keeps every practised example and copies the best-matching old skill (`src/case_store.py`):

| After 300 skills | Practised constants, K = 2 | Held-out constants, K = 2 | Held-out, K = 4 |
|---|---|---|---|
| Store of examples | 100 | **0** | **0** |
| Weights | 97.9 | **51.6 [17.9, 77.5]** | **62.0 [33.6, 85.9]** |

On skills like those practised, the store is as good and simpler. On members of the family it never saw, the store cannot be right, and the weights often are.
**This is the only result in the project where changing weights does something a store of the same experience does not.** The replication below gives a smaller number, 46.1 with K = 4.

## Limits

- **Models differ a lot** on held-out constants (K = 4): 32.6, 67.6 and 85.9. Three models cannot say how typical success is.
- Only two constants were held out here. The replication below covers the other eight.
- **There is a cost.** Learning `plus` skills from 2 examples falls from 99.3 to 70.0, and from one example to 27.7 (one example fits both families).
  Practising random functions costs about as much (70.4), so this comes from the weight change itself. Rehearsal covered stated rules, not this ability.
- It needs rehearsal, all ten answers for each practised skill, and one memory value per practised skill during practice. About 0.3 s of training per skill on a T4.
- One small synthetic family of ten functions. This says nothing yet about large models.
- The ingredients are known: learned task codes, meta-learning and rehearsal. No novelty is claimed.

## Replication on the other constants (written before running)

Held-out pairs 0/6, 1/8, 2/5 and 4/9, the same three models, one practice seed each, same settings. Prediction G1: mean accuracy on held-out constants with K = 4
is at least 40%, and the interval excludes 20%. If G1 fails, the generalisation claim above is withdrawn.

### Outcome

12 of 12 runs worked (`results/kaggle_family_replicate/tables.md`). After 300 practised skills, on held-out constants:

| K | 1 | 2 | 4 |
|---|---|---|---|
| Accuracy | 21.7 [12.0, 31.3] | 35.5 [17.4, 51.9] | 46.1 [24.7, 64.6] |
| Store of examples | 0 | 0 | 0 |

| K = 4, by run | 0 and 6 | 1 and 8 | 2 and 5 | 4 and 9 |
|---|---|---|---|---|
| Model 0 | 21.5 | 70.8 | 36.8 | 68.8 |
| Model 1 | 68.8 | 52.1 | 40.3 | 86.8 |
| Model 2 | 4.9 | 5.6 | 36.1 | 61.1 |

- **G1 held**: 46.1, interval above 20. The effect is real on average, and smaller than the first estimate (62.0).
- **It is unreliable.** Two runs of twelve did not generalise at all. Model 2 was the best in the first study and the worst here,
  so success depends on the run and the constants, not on a "good" model.
- With two examples the mean is 35.5, below the 40% I predicted as the ceiling in F2. The first study's 51.6 was on the high side.
- Practised constants replicate closely: 98.7 with two examples (97.9 before). So does the cost to `plus`: 70.0 both times.
