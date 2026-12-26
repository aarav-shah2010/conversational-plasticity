# Can practice teach a new family of skills? Written before the first run

**Why.** Learning from examples worked only for a family met in training (`plus`). For `reflect` (c - x mod 10) every method was at or below guessing.
Here the network practises `reflect` skills one block at a time and may change its weights. The question is whether, afterwards, a *new* skill
of that family can be learned from one, two or four examples.

**Method.** Blocks of 10 new skills arrive, each with its 10 solved examples. Every skill has one memory value. Values and the network's upper layers
are trained together by gradient descent. The lower layers and the encoders of keys and values are frozen, so everything already stored in the table stays valid.
Rehearsal: base-world questions, earlier practised skills, and freshly generated lessons of the original kinds. After practice the weights are fixed, and
each test skill is learned only by searching for its memory value from K examples.

**Controls.** `permute` practice (random functions, no family to learn), and `reflect` practice without rehearsal of the original lesson kinds.
Constants c = 3 and c = 7 never appear in practice, which separates learning the rule from learning a list of eight functions.

**Known limit.** One example fits both a `plus` and a `reflect` rule, so with K = 1 about half is the most to expect.

**Predictions**, after 300 practised skills, on new names and inputs not shown:
- F1 `reflect` with practised constants, K = 2: at least 80%.
- F2 `reflect` with the two held-out constants, K = 2: at most 40%. The network then holds a longer list of functions, not the rule.
- F3 `permute` practice leaves `reflect` at 20% or less.
- F4 With rehearsal, base knowledge, facts and stated rules each stay within 2 points. Without it, at least one falls by more than 10.

If F1 fails, this route does not teach new skills here, and that will be reported.

**Protocol.** Learning rate chosen on model 0, practice seed 100, by K = 2 accuracy on practised constants. Reported on 3 models x practice seeds 0-2.
This is meta-learning with learned task codes (as in CAVIA, LEO, auto-decoders) run as a stream. No novelty is claimed.

**Chosen on development seed 100 (model 0):** learning rate 1e-3 (K = 2 accuracy after 300 skills: 0.93 at 1e-4, 0.99 at 3e-4, 1.00 at 1e-3).
