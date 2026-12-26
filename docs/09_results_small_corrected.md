# Corrected small-model study

Three models retrained with random read strength, so match strength can no longer carry part of an answer. Same reserved streams, one teacher,
2000 lessons about invented things, five streams per model (two for online fine-tuning). Run on Kaggle (`src/run_small2.py`).
All 102 memory, trust and fine-tuning runs worked. All 15 skills runs crashed on a GPU/CPU mix-up in `src/exp_skill.py`; fixed and rerun by `src/run_skill.py`.
Percentages with 95% bootstrap intervals over models, then streams. Full tables: `results/kaggle_small2/tables.md`.

## The shortcut is gone

Rule questions about new names, one lesson at a time (`src/diag_strength.py`):

| | true strength | shuffled strength |
|---|---|---|
| Old models | 99.8 to 100 | 51.5 to 58.4 |
| Retrained models | 100 | 99.9 to 100 |

## Keeping 2000 lessons

| | One-shot | Kept after 2000 | Base knowledge | Lesson time |
|---|---|---|---|---|
| Table | 99.6 [99.3, 99.8] | 94.7 [94.3, 95.0] | 99.8 [99.7, 99.9] | 1 ms |
| Online fine-tuning with replay (2 streams) | 85.8 [84.4, 87.1] | 88.4 [87.1, 89.7] | 98.8 [98.6, 99.1] (a) | 110 ms |
| Wide matrix, 66.5 thousand features (4.3 M numbers) | 97.3 [96.7, 98.0] | 80.5 [78.8, 82.0] | 25.2 [22.8, 27.9] | 0.4 ms |
| Retrieval, top 4 | - | 71.0 [66.2, 78.2] | - | - |
| Online LoRA with replay (2 streams) | 90.1 [89.1, 91.8] | 65.8 [63.8, 67.5] | 90.6 [88.9, 92.3] (a) | 120 ms |
| Delta rule | 77.2 [73.9, 80.2] | 23.7 [22.0, 25.0] | 7.9 [6.9, 8.6] | 0.2 ms |
| Repaired v1 | 66.4 [62.9, 68.7] | 22.4 [20.8, 23.6] | 8.2 [6.9, 10.0] | 1.6 ms |
| v1 | 45.5 [42.9, 47.4] | 22.0 [20.8, 23.7] | 4.4 [3.7, 5.3] | 2.1 ms |

(a) Fine-tuning rehearses the very base questions it is tested on, so these two numbers show rehearsal, not proven protection of untested knowledge.

- **Weights can absorb a long stream**: ordinary fine-tuning with replay keeps 88.4% with context empty and nothing looked up.
  It is a known method, and it is given three advantages: every lesson is stored for replay, each lesson arrives as clean question-answer pairs,
  and outdated lessons are removed from the replay store for it.
- **The table beats it by 6.4 points [5.0, 8.2] on the same streams**, about 100 times faster, and with no loss on general questions.
- **The table's weak spot is vocabulary** (73.5%, against 98.8% for facts and 97.2% for rules). The cause is mixed-up addresses, not lost content.
  With its own lesson handed over, every vocabulary question is answered correctly. Among 1600 stored lessons, the nearest one is the wrong lesson
  4 to 19% of the time, and it is always another vocabulary word (`src/diag_vocab.py`, development data, three models). Invented words have two syllables
  while other names have three, so they look more alike. A table keyed on the exact word would avoid this, which again favours plain lookup.
  This check stores each lesson once. In the full stream a mix-up can also overwrite the older lesson, which probably explains the rest of the gap.
- **The table says "unknown" to only 71.4%** of questions it was never taught.

## Speakers who lie

| | honest | 3/8 lie | turn later | 5/8 lie | same lie |
|---|---|---|---|---|---|
| Table, same trust logic | 97.9 | 93.3 | 88.9 | 81.3 | 92.7 |
| Repaired v1 | 91.9 | 84.3 | 77.0 | 71.2 | 84.2 |
| v1 | 77.7 | 55.8 | 49.2 | 40.3 | 55.3 |
| Last statement wins (store) | 100 | 70.2 | 70.4 | 49.6 | 70.2 |
| Batch Dawid-Skene over the full log | 90.9 | 90.6 | 89.3 | 84.8 | 89.7 |

- Table minus batch reference: +2.7 [1.3, 4.2] with 3/8 liars, -3.5 [-5.4, -1.6] with 5/8, level when liars turn later.
- Trust costs 2.1 points when nobody lies.
- The retrained models are worse for the weight matrices (v1 68.5 -> 55.8 with 3/8 liars). Fixed read strength was apparently helping them.

## Expectations written before this run

| | Expectation | Result |
|---|---|---|
| C1 | A rule stated once, tested alone, >= 90%; shuffling strength no longer matters | **Held**: 100; shuffled 99.9 to 100 |
| C2 | Table keeps >= 90% after 2000, base within 1 point | **Held**: 94.7; base 99.8 |
| C3 | Repaired matrix trails the table in every trust scenario | **Held**: by 6.0 to 11.9 points, every interval excludes zero |
| C4 | Skill predictions S1-S4 | S1, S2 and S4 **held**; S3 **failed** as written (below) |

# Learning a skill from examples

`src/run_skill.py`: 3 models x 5 reserved seeds x 12 skills of each type, 75 of 75 runs worked. Full tables: `results/kaggle_skill/tables.md`.
Step sizes were chosen on development seed 100 with model 0. Two earlier attempts crashed before producing any number.
Accuracy on inputs never shown, context empty:

| `plus` (a family known from training) | 1 example | 2 | 4 | Base knowledge at 4 |
|---|---|---|---|---|
| Search for a memory value (`latent`) | 96.9 [94.0, 98.9] | 97.9 [95.9, 99.5] | 99.2 [97.8, 100] | 100 |
| Same with a prior (`latent_prior`) | 87.2 [77.6, 95.4] | 95.8 [91.6, 99.7] | 98.9 [96.3, 100] | 100 |
| Fine-tuning with replay | 36.2 [14.8, 67.7] | 56.1 [36.4, 81.1] | 75.1 [62.7, 93.4] | 97.9 |
| LoRA with replay | 29.4 [13.1, 55.2] | 59.3 [39.6, 85.1] | 82.4 [71.9, 95.6] | 95.2 |
| Stored examples only | 0 | 0 | 0 | 100 |
| Reference: told the family, picks the best of 9 rules | 100 | 100 | 100 | 100 |

| 4 examples | `reflect` (new family) | `permute` (nothing to generalise) |
|---|---|---|
| Search for a memory value | 4.3 | 5.4 |
| Fine-tuning with replay | 3.8 | 3.5 |
| LoRA with replay | 7.1 | 5.7 |

## Predictions

| | Prediction | Result |
|---|---|---|
| S1 | `latent_prior` >= 80% on `plus` from one example, and >= 20 points above fine-tuning | **Held**: 87.2, +51.0 [28.0, 67.3]. The interval for 87.2 reaches below 80 |
| S2 | No method exceeds 30% on `reflect` with 4 examples | **Held**: best learner 7.1 |
| S3 | On `permute` every method stays within 5 points of chance (10%) | **Failed as written**, on the low side: fine-tuning drops to 3.5, LoRA to 4.8. Nothing exceeds 12.6, so there is no sign of leakage |
| S4 | Memory search leaves base knowledge unchanged; fine-tuning loses < 5 points per skill | **Held**: 0; at most 2.1 for fine-tuning (LoRA 4.8) |

## Reading

- **This is the one place where learning beats storing.** One solved example gives 97% on inputs never shown; stored examples cannot answer them at all.
- **It is recognition, not invention.** The search finds which already-known rule fits. On a family absent from training, every method is at or below guessing.
  A nine-way choice among known rules does as well, so what is learned from one example is roughly "which of the skills I have is this".
- **The prior I added made it worse** with one example (-9.7 points [-17.9, -2.8]). The plain version is the better method.
- **Fitting is not learning.** On `reflect` and `permute`, fine-tuning and LoRA reproduce the shown examples (99 to 100%) and generalise to nothing.
- Below-guessing scores are expected: both types use each answer once, so repeating a shown answer is always wrong.
- Placing examples in the prompt scores about 3 to 5%, but these models were never trained to read that format, so it is not a fair picture of in-context learning.
- Searching for a memory value or prompt by gradient descent is established work (prompt tuning, CAVIA, LEO). No novelty is claimed.
- Cost: about 0.1 to 0.25 s per skill on a T4 for the search, 0.07 to 0.34 s for fine-tuning and LoRA.

