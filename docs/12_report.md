# Can a language model learn while you talk to it? Report

**Status: draft.** Two Qwen runs are outstanding (a trained note reader for keyword search, and a stronger safeguard). Sections that depend on them say so.

## Short answer

No, not in the sense asked. Three partial results, each with a price:

1. **Storing works.** A slot table beside a small network learns from one lesson (99.6%), keeps 94.7% after 2000 lessons and takes about 1 ms.
   It is a trainable memory, but what it does is closer to storage than to learning.
2. **Updating a real model's weights teaches it facts and ruins the rest.** Qwen2.5-0.5B with all weights updated after each lesson answers 93.9% of reworded
   questions after 1000 lessons, while its correct answers to general questions in chat fall from 94.3% to 27.6%.
3. **Practice can teach something storage cannot, unreliably.** After practising 300 rules of a new kind, small networks solve 46.1% [24.7, 64.6] of cases with
   constants never practised, from four examples. A store of the same examples scores 0. Two of twelve runs did not generalise at all.

No new memory method here beats existing ones, and none is claimed.

## What was compared

Small models (trained from scratch, 2000 lessons; `docs/09`):

| Method | One-shot | Kept | Earlier abilities kept | ms per lesson |
|---|---|---|---|---|
| Slot table | 99.6 | 94.7 | 99.8 | 1 |
| All weights + replay | 85.8 | 88.4 | 98.8 | 110 |
| LoRA + replay | 90.1 | 65.8 | 90.6 | 120 |
| Wide fast-weight matrix | 97.3 | 80.5 | 25.2 | 0.4 |
| Delta rule | 77.2 | 23.7 | 7.9 | |
| My repaired trust-weighted rule | 66.4 | 22.4 | 8.2 | |

Qwen2.5-0.5B-Instruct (1000 lessons, questions in new wordings; `docs/08`):

| Method | Right |
|---|---|
| All weights + replay, given a question and answer per lesson | 93.9 |
| The correct note handed to untrained Qwen | 77.4 |
| Keyword search, best note, untrained Qwen reading | 66.5 |
| LoRA + replay, given questions and answers | 48.1 |
| All weights + replay, teacher's sentence only | 29.3 |
| Best add-on memory (wide matrix) | 22.0 |
| LoRA without replay | 4.6 |
| Untouched | 2.0 |
| Keyword search, trained reader | *outstanding* |

## Why things failed

- **Fast-weight matrices blur.** Lessons share the same numbers, so names that look alike overwrite one another. My own trust-weighted rule inherited this.
  Its trust estimate worked, but attached to a table it does better (93.3% against 84.3% with three liars among eight teachers), so the matrix was the wrong home for it.
- **A shortcut invalidated the first small models.** The strength of a memory match leaked the answer to rule questions. Shuffling it dropped them to 51 to 58%, near guessing.
  Retraining with random strengths removed it (99.9 to 100%). All conclusions use the retrained models.
- **Add-on memory in Qwen cannot find what it stored.** Handing over the right memory gives 62 to 67%; finding it from a new wording brings that to about 11%.
- **Rehearsal protects what is rehearsed.** Holding Qwen to its old answers on 72 prompts left 58 points of general knowledge lost.
  Average drift looked small at the same time, so it is not a safe warning light.
- **My damage measure was wrong at first.** It counted any change in the first token. Correct answers are now counted instead. The correction made the damage look worse, not better.
- **Practice has a cost.** Learning the new rule family cut an older skill, "add a number" from two examples, from 98.7% to 70.0%, although rehearsed facts and rules held at 99.8%.

## Predictions

Written before the runs. Failures are listed because they show where my understanding was wrong.

| Study | Held | Failed |
|---|---|---|
| First small study (models later found faulty) | P5, half of P3 | P1, P2, P6, the other half of P3; P4 as shown in `docs/06` |
| Corrected small models | C1, C2, C3 | |
| Skills from examples | S1, S2, S4 | S3 |
| New skill family, and replication | F1, F3, F4, G1 | F2 (did better than predicted) |
| Online fine-tuning of Qwen | Q2, Q3 | Q1, Q4, Q5 |
| Damage and safeguards | R1, R3, R4 | R2 |
| Reader and stronger safeguard | *outstanding: R5 to R8* | |

## Limits

- All lessons are synthetic: invented people, 16 kinds of fact, one-word answers. Real conversation is messier.
- One real model, of 0.5 billion parameters. Larger ones may be damaged less; this was not tested.
- Intervals come from three to twelve runs.
- The winning Qwen method keeps every current lesson and rehearses it, so it does not remove the need for a store.

## Not tested

Withdrawing a lesson after late feedback, changes of preference or intent, unseen task formats, answer latency, and teachers who earn trust and then lie (on Qwen).

## What to work on next, in order

1. Update weights without losing general ability. Nothing else matters for a real model until this holds.
2. Learn from the teacher's sentence alone, by having the model write its own questions and answers.
3. Make generalisation from practice reliable: two failures in twelve runs, cause unknown.
4. Better question matching for add-on memory, and copying words from the note instead of reconstructing them.
5. Say "I don't know" about things never taught.
