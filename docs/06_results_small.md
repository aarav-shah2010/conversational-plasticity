# Small-model results against the pre-registered predictions

Three independently trained models x five reserved streams, run on Kaggle (147 result files, no failed jobs).
Percentages; brackets are 95% bootstrap intervals over models, then streams. Full tables: `results/kaggle_small/tables.md`.
The method judged here is the pre-registered v1 (`Provenance`, D=2048), unchanged.

| | Prediction | Measured | Verdict |
|---|---|---|---|
| P1 | One-shot accuracy >= 90% | 54.7 [52.2, 57.5]; delta rule 84.3 | **Failed** |
| P2 | Retention >= 80% after 2000 interactions; delta rule and online fine-tuning lower | 33.5 [31.0, 36.4]; delta rule 30.2 [26.7, 32.4] | **Failed** |
| P3 | Base knowledge changes < 1 point; online fine-tuning loses > 10 | memory 100 -> 10.9; full fine-tuning 100 -> 9.6 (1000 interactions) | **Failed** for the memory; the fine-tuning half held |
| P4 | Beats uniform Kalman and last-write-wins by >= 10 points with 3/8 liars | vs Kalman +26.6 [25.1, 27.9]; vs delta rule (last write wins in weights) +5.4 [2.2, 8.9]; vs a last-write store -1.8, 6 wins of 15 | **Failed**: only the Kalman half held |
| P5 | Updates accepted >= 80%, lies on known facts absorbed <= 30% | 93.5 and 13.2 (3/8 liars) | **Held** for a steady minority of liars |
| P6 | One rule statement generalises >= 90% | 26.1 [24.9, 27.4] | **Failed** as measured; tested after 2000 interactions, so interference and generalisation are mixed |

## Kill criteria for the main hypothesis

- (a) Gain < 10 points: not met against Kalman, met against last-write-wins.
- (b) Trust collapses with an honest majority: not met. Liars were ranked below every honest speaker in all 15 runs of each overlapping scenario.
- (c) A store with the same trust logic matches it at equal storage: **met, decisively.** Explicit table 95.5 against 68.4, with 28 thousand stored numbers against 4.3 million.

**By the rule written down beforehand, storing trust-weighted beliefs in a fixed-size random-feature matrix is dropped as a contribution.**

## Other findings

- **P5 depends on the attack.** When liars behave for the first half and then turn, v1 absorbs 61.0% of lies on known facts [56.1, 65.4].
- **Trust itself carries over to the table**: 91.2 with sleepers, 84.3 when 5 of 8 speakers lie. The batch Dawid-Skene reference, which keeps the full log, gets 89.3 and 84.8.
- **Accepting an update is not the same as answering with it.** v1 accepts 93.5% of updates but answers only 37.9% of changed facts correctly, because of the write-direction flaw in the lab log.
- **The strongest learner in weights is ordinary fine-tuning with replay**: 96.5 retention, 96.9 one-shot, 89.7 base knowledge after 1000 interactions.
  It keeps every past lesson plus base-world questions, is given clean question-answer pairs by an oracle, and needs about 114 ms per lesson on a T4.
  It ran for 1000 interactions on 2 streams per model, so it is not directly comparable with the 2000-interaction rows.
- **Retrieval of the top 4 utterances** gets 74.9 after 2000 interactions.
- **When each fact is asserted once**, trust cannot be inferred; the weights stay at their starting value, as expected.

## Measurement notes

- The retention stream assigned lessons, corrections included, to random speakers. That penalises v1 through its trust logic. `results/posthoc_small` repeats it with one teacher.
- The first analysis scored tied trust values as ranking failures, giving a misleading 0.08 in the asserted-once scenario. Ties now count as one half.

# Follow-up on the same reserved streams (exploratory, not pre-registered)

`results/posthoc_small`: three models x five streams, 90 jobs, none failed, run on a Mac. Everything here was designed after seeing dev results.
In the retention stream every method, v1 included, now gets a single teacher.

| 2000 lessons | One-shot | Retention | Base knowledge | Stored numbers |
|---|---|---|---|---|
| v1 | 56.8 | 32.5 | 9.9 | 4.3 M |
| Repaired v1 | 75.6 | 29.0 | 25.6 | 4.3 M |
| Delta rule | 84.3 | 30.2 | 24.1 | 0.26 M |
| Wide matrix, storage matched to v1 | 92.6 | 77.6 | 43.9 | 4.3 M |
| Table | 89.7 | 85.0 | 99.6 | about 0.2 M, grows with lessons |
| Retrieval, top 4 | - | 74.9 | not measured | full text |

Final accuracy with untrustworthy speakers:

| | honest | 3/8 lie | turn later | 5/8 lie | same lie |
|---|---|---|---|---|---|
| v1 | 86.7 | 68.5 | 60.7 | 51.7 | 66.1 |
| Repaired v1 | 96.9 | 91.4 | 83.3 | 78.4 | 90.4 |
| Table, same trust logic | 99.3 | 95.5 | 91.2 | 84.3 | 94.7 |

- **The repair is real.** +22.9 points over v1 [20.9, 24.9] with 3/8 liars, on data not used to design it.
- **It does not rescue the idea.** The table stays ahead in every scenario, by 2.4 to 7.9 points, and every interval excludes zero.
- **It fixes corrections, not capacity.** The trust streams hold 250 facts. At 2000 lessons the repaired version retains no more than v1.
- **The single-teacher confound was small for v1**: retention 33.5 with random speakers, 32.5 with one.
- **It costs some openness to change.** With 3/8 liars it accepts 79.5% of real updates (v1 93.5%), just under the 80% bar set in P5.
- **Removing the covariance and widening the matrix is the better use of the same memory**, though base knowledge still falls to 43.9.
- **Correction.** An earlier version of this file said that even the table answers only 50.4% of rule questions, so the encoder limits rules. That was wrong: see the next section.

## Known fault in the results above

The trained models passed one bit of rule answers through read strength (`05_lab_log.md`). Consequences for this file:
- P6 mixes interference, generalisation and this fault. It should not be read as a measure of rule generalisation.
- The table read at full strength and lost about half of its rule answers, so **the table's retention numbers here are too low**, which only strengthens the case for it.
- The trust results use facts only, which are hardly affected.
The corrected study with retrained models is in `09_results_small_corrected.md`.
