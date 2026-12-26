# Learning a skill from examples: predictions written before the first run

**Question.** Can an update to neural state learn a *skill* from a few examples and apply it to inputs never shown? A store of examples cannot, by construction.

**Setup.** The model has only met rules as statements ("rule S : plus 3"). Here it gets K solved examples ("what is S of 4 ?" -> 7) for an unseen name, never the statement.
Tests use inputs not among the examples, a question wording not used in the examples, and no context. Chance is about 10%.

**Skill types.** `plus`: x+k mod 10, a family known from pretraining. `reflect`: c-x mod 10, an unseen family with the same amount of structure.
`permute`: a random permutation, with nothing to generalise; a check for leakage.

**Methods.**
- `latent`: gradient descent on one 64-number memory value through the frozen network until it explains the examples; the value is then stored in the table under the skill's name.
- `latent_prior`: the same, with a Gaussian prior fitted to memory values of training-name lessons of all kinds.
- `finetune_replay`, `lora_replay`: gradient steps on the network with base-world replay.
- `example_store`: exact lookup of stored examples. `context`: examples placed in the prompt (the model was never trained on this format).
- `known_family`: picks among the nine stated rules the one that best explains the examples. It is told the family, so it is a reference and not a competitor.
- `statement`: the rule is stated outright.

**Predictions.**
- S1 `latent_prior` gets >= 80% on unseen inputs of `plus` from one example, and beats `finetune_replay` by >= 20 points.
- S2 `reflect`: no method exceeds 30% with 4 examples. Few-shot skill learning then only recombines what pretraining supplied.
- S3 `permute`: every method stays within 5 points of chance on unseen inputs.
- S4 `latent` variants leave base knowledge unchanged (< 1 point); `finetune_replay` loses less than 5 points per skill.

**What would count against the idea.** S1 failing means that weights-side inference has no demonstrated advantage here even on its best case.
Test-time optimisation of a latent or prompt vector is established (prompt tuning, CAVIA, LEO). No novelty is claimed for it.

**Protocol.** Step sizes chosen on skill seed 100 with model 0. Reported on skill seeds 0-4 x 3 models, 12 skills per type and seed, K in {1, 2, 4}.
