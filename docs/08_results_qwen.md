# Qwen2.5-0.5B-Instruct results

Frozen base model. The only trained parts are the memory's key, value and question heads and a projection back into layer 12.
Six training runs: three seeds with 2 teaching wordings per relation ("narrow") and three with 6 or more ("rich").
Each is tested on three streams of 1000 lessons about invented people. The final questions use wordings never seen in training.
Full tables: `results/kaggle_qwen/tables.md` (`python3 src/analyze_qwen.py results/kaggle_qwen`).
Intervals are 95% t-intervals over three training seeds, so they are wide.

## After 1000 lessons, % correct

| | narrow, taught wording | narrow, new wording | rich, new wording |
|---|---|---|---|
| Delta rule | 37.5 ±1.6 | 12.8 ±1.2 | 12.7 ±18.4 |
| Repaired v1 | 38.5 ±3.1 | 11.8 ±2.3 | 13.1 ±20.2 |
| Table (hard read) | 49.8 ±2.2 | 10.7 ±7.1 | 16.5 ±28.0 |
| Wide matrix | 48.7 ±4.6 | 22.0 ±2.6 | 18.3 ±34.0 |
| Retrieval with the learned keys, best 1 | - | 55.1 ±3.0 | 35.8 ±69.3 |
| Correct note handed to the model | - | 77.4 | 77.4 |
| Last 20 lessons in context | - | 4.2 | 3.7 |
| No memory | - | 2.0 | 2.1 |

## What this shows

1. **Learned memories lose clearly to retrieval on new wordings**: 22.0 at best against 55.1 with narrow training.
2. **They cannot say a word they were not trained to say.** Accuracy on answer words held out of training is 0 to 2.4%.
   The read-out learned a mapping for the training answers, not a general way to write a word into the model.
3. **They disturb unrelated answers.** With a full memory, the model's answers to general questions stay the same only 6 to 61% of the time, depending on the method.
4. **More training wordings did not reliably help.** One of the three rich runs had not converged (training accuracy 0.717, against 0.99 to 1.0 elsewhere)
   and scored about 5%. The other two gave 13.5 to 32.3 on new wordings. With three seeds the two conditions cannot be separated.
5. **Working out who lies does transfer**: liars rank below honest speakers in every narrow run. But final accuracy is limited by finding 1
   (at most 25% with 3/8 liars), so this has no practical value yet.

## Weaknesses in this comparison

- **The retrieval baseline is too weak.** It searches with the learned keys. Plain keyword search (BM25, newest wins ties) puts the right note first
  85.2% of the time and in the top 4 100.0% of the time at 1000 lessons, and 77.5% and 98.7% at 5000 (`src/lexical_check.py`, no language model involved).
  These questions always contain the person's exact name, which favours keyword search.
- Memories are scored on the first token, baselines on whether the word appears in a short generated answer, which is more lenient.
- The table was read at full strength, and lessons came from random speakers. Both were fixed in the re-scoring below; the conclusions did not change.
- Online gradient learning in Qwen itself was missing. It is added below.

## Re-scoring with a fair table and one teacher

Same trained heads, nothing retrained (`results/kaggle_qwen_rescore/tables.md`).

- **The table does not improve.** With narrow training it scores 51.3 on taught wordings and 10.9 on new ones when read at true match strength,
  against 51.6 and 11.0 at full strength.
- **Qwen's memory does not have the shortcut found in the small models.** Shuffling match strength between questions leaves accuracy unchanged
  (within 1.2 points in all six runs).
- **Two separate losses explain the low scores** (narrow training). Handing over the correct memory gives 62 to 67%, so about a third is lost
  in turning a stored memory into a word, mostly words never seen in training. Finding the memory with taught wordings brings that to about 51%,
  and with new wordings to about 11%. The question side of the matching is the larger failure.
- The unconverged run (rich, seed 2) reads handed-over memories as well as the others (60 to 65%) but cannot find them: 6.4% with taught wordings.

## Follow-up: online gradient learning in Qwen (predictions written before any result)

`src/qwen_ft.py`: 4 gradient steps per lesson, same streams, learning rate chosen on development stream 100 only.
The `qa` methods are given a question-and-answer version of each lesson, which is generous. The `text` method sees only the teacher's sentence.

- Q1. LoRA with replay, `qa`: at least 60% on new wordings after 1000 lessons, so well above every learned memory.
- Q2. LoRA with replay, `text`: at least 25 points below `qa`.
- Q3. LoRA without replay: under 20%.
- Q4. Full fine-tuning with replay: within 10 points of LoRA with replay.
- Q5. Keyword search, top 4: at least as accurate as every gradient method, with no update cost and no drift.

### Outcome (12 runs, 3 lesson streams, 1000 lessons)

Means over streams, range in brackets. Full tables, including 100 and 250 lessons: `results/kaggle_qwen_ft/tables.md`.

| Method | New wording | Taught wording | One-shot | Corrected facts | Drift (KL) | ms per lesson |
|---|---|---|---|---|---|---|
| All weights + replay, given Q&A | 93.9 [93.4, 94.2] | 97.4 | 98.7 | 93.7 | 2.6 | 1881 |
| LoRA + replay, given Q&A | 48.1 [45.6, 51.3] | 65.4 | 78.0 | 52.8 | 14.6 | 1148 |
| LoRA + replay, teacher's sentence only | 7.0 [5.3, 8.7] | 9.0 | 9.0 | 7.4 | 6.8 | 1143 |
| LoRA, no replay, given Q&A | 4.6 [2.5, 6.4] | 7.0 | 66.7 | 5.9 | 6.6 | 615 |
| Keyword search, best note / best four | 66.5 / 64.5 | | | | 0 | 0 |
| The correct note handed over | 77.4 | | | | 0 | 0 |

- **Q1 failed**: 48.1, not 60. It is still above every learned memory. LoRA was at 75.6 after 250 lessons and then lost ground.
  Its learning rate was chosen on a 200-lesson stream, so it may be too high for 1000 lessons.
- **Q2 held**: 41 points lower without the Q&A version. **Q3 held**: 4.6.
- **Q4 failed**: training all weights is 46 points *better* than LoRA, on every stream.
- **Q5 failed**: training all weights beats keyword search by 27 to 29 points. I expected search to win.

Three reasons not to read this as "solved":
1. The winner stores every current lesson and rehearses it, and is handed a clean question and answer for each. It needs the store that search needs.
2. Search finds the right note 85% of the time first, and 99.9% in the top four. What limits it is untrained Qwen reading notes (77.4 with the correct one).
   The winner had 4000 training steps on this format and the reader had none.
3. "Unrelated answers unchanged" was only 27%. **That measure is too crude**: it compares the first token, so "4" for "four" counts as damage.
   The same applies to the 6 to 61% quoted for the learned memories above. It shows change, not harm.

## Second follow-up (predictions written before any result)

`src/qwen_ft2.py`, same streams. All variants train all weights. New measures: correct answers on 70 general questions (40 of them never used anywhere before),
with the one-word prompt and in ordinary chat; how often it invents an answer about a person never mentioned; and whether it still reads a note in the prompt.

- R1. After 1000 lessons the plain method answers general questions correctly at least 10 points less often than untouched Qwen.
- R2. Adding a penalty for drifting from the original model on general prompts (a known technique) brings that loss under 5 points and costs under 5 points of new-wording accuracy.
- R3. It invents answers about unknown people more than 80% of the time, with or without the penalty.
- R4. With only the teacher's sentence, new-wording accuracy is under 50%.
- R5. Keyword search with a reader trained once, on other people, then frozen: at least 90%, so within 5 points of the winner or above it.

### Outcome, except R5

Three streams, 1000 lessons, means with ranges in `results/kaggle_qwen_ft2/tables.md`.

| Trained on every lesson | New wording | General questions, one word | General questions, chat | Reads a note in the prompt | Invents about unknown people |
|---|---|---|---|---|---|
| Untouched Qwen | | 81.4 | 94.3 | 76.7 | 68.7 |
| All weights + replay, given Q&A | 93.9 | 28.1 | 27.6 | 14.0 | 100 |
| The same + drift penalty | 94.5 | 27.1 | 36.7 | 25.8 | 100 |
| All weights + replay, teacher's sentence only | 29.3 | 42.9 | 42.4 | 15.8 | 100 |

- **R1 held**, by far more than the 10 points predicted: 67 points lost in chat, 53 with the one-word prompt. The damage is real, not a change of format.
  Most of it is already there after 100 lessons (43.3 in chat).
- **R2 failed.** The penalty costs no accuracy on lessons, but 58 points are still lost in chat. It only covers 72 fixed prompts, and
  holding those still does not hold the rest. Average drift looks small (0.8) while two thirds of the answers are wrong, so drift is a poor safety measure here.
- **R3 held**: 100% in every run. Untouched Qwen already does it 69% of the time.
- **R4 held**: 29.3.
- **R5 not measured**: the reader ran out of GPU memory after about 200 of 1000 steps. It is rerun with the batch split into pieces, otherwise unchanged.

## Third follow-up (predictions written before any result)

Guess at the cause of R2's failure: too few and too similar protection prompts. New variant, `full_er_self_qa`: 512 prompts that Qwen writes itself,
half answered with the one-word prompt and half in chat, four per step, held to a frozen copy of the original model. Prompts containing a test question are dropped.
It also rehearses answering "unknown" about one invented person per step (names from the training set, never the test names).
The two changes are made together, so their effects cannot be separated. Nothing is tuned.

- R6. New-wording accuracy stays at 90% or more.
- R7. General questions in chat: at least 70%, which recovers more than half of the loss. I would call the damage *fixed* only at 84% or more, within 10 points of untouched.
- R8. Invented answers about unknown people: under 30%.
