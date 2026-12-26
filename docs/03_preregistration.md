# Pre-registered predictions and kill criteria

Fixed before running. Results are reported whichever way they fall.

P1 One-shot: after one interaction, context reset, retrieval off, accuracy on held-out phrasings of unseen entities >= 90%.
P2 Retention: after 2000 further interactions, covariance-gated writes keep >= 80%; delta-rule and online fine-tuning keep less.
P3 Base knowledge: memory writes change base-knowledge accuracy by < 1 point; online fine-tuning loses > 10 points.
P4 (main claim) With 3 of 8 speakers lying 80% of the time, provenance trust gives higher final accuracy than uniform-gain Kalman and than last-write-wins, by >= 10 points, WITHOUT being told who lies.
P5 Legitimate updates by reliable speakers are still accepted (>= 80%) while lies on known facts are mostly rejected (<= 30% absorbed).
P6 Rules: one statement of a rule generalises to all 10 inputs >= 90%.

Kill criteria for H4: (a) gain < 10 points, or (b) trust collapses with an honest majority present in > 1 of the runs, or
(c) a store-everything retrieval baseline with the same trust logic matches it at equal storage (then the parametric form adds nothing).

Known unfavourable cases to test on purpose: majority of speakers lie; each fact asserted once only (no overlap, so trust is unidentifiable);
liars who build trust first and then attack.

Protocol: hyperparameters chosen on dev stream seeds (100-102); reported on seeds 0-4 x 3 independently trained models; 95% bootstrap CIs over model x stream.
