# Hypotheses (written before any experiment was run)

Scores 1-5 (5 = best). "Prior art" is what our searches on 2026-12-25 found; absence of a hit is not proof of novelty.

| # | Mechanism | Closest prior art found | Novelty | Cost | Scales | Testable here |
|---|---|---|---|---|---|---|
| H1 | Closed-form associative write into a fixed-size weight matrix, keys/values meta-learned | FAAST 2605.04651, HeCo 2612.16354 | 1 | 5 | 4 | 5 |
| H2 | Posterior-covariance (Kalman/RLS) write gain: protect what is well evidenced | KDN 2609.07816, KLA 2602.10743, RLSEdit (IJCAI 2026) | 1 | 4 | 3 | 5 |
| H3 | Surprise-gated updates | LSCP 2604.01951, WASP 2611.30134; shown to absorb lies by 2610.39840 | 1 | 5 | 5 | 5 |
| H4 | **Provenance in the weights**: a second associative map, written with the same gain, stores the author of each belief; conflicts assign blame between new and stored author and update per-source trust | No direct hit. Ingredients known: Dawid-Skene truth discovery, BlenderBot 3 user-level trust, robust Kalman filtering | 3-4 | 4 | 4 | 5 |
| H5 | Key-local re-opening: on accepted contradiction inflate covariance only along the contradicted key | Directional forgetting in RLS (SIFt-RLS 2404.10844) | 2-3 | 5 | 4 | 5 |
| H6 | Exact retraction of one earlier write by RLS downdate when delayed feedback says it was wrong | Exact-deletion work 2607.27539; ridge downdates 2603.12977 | 2 | 3 | 3 | 5 |
| H7 | Hypernetwork predicts LoRA delta from an utterance | Doc-to-LoRA 2602.15902, Internalizer 2610.11715 | 1 | 2 | 4 | 2 (5 days on 8 H200s for one 2B model) |
| H8 | Meta-learn an initialisation for which one gradient step internalises an utterance | TTT-E2E 2512.23675, MAML | 1 | 2 | 3 | 3 |
| H9 | Sparse slot updates selected by usage statistics | Sparse memory finetuning 2510.15103, 2604.05248 | 1 | 4 | 5 | 3 |
| H10 | Two-timescale: fast matrix, periodic distillation into slow weights ("sleep") | 2605.26099, complementary learning systems | 2 | 3 | 4 | 4 |
| H11 | Allocate a small module per new skill, route by key | Microfitting 2611.20258, WISE 2405.14768 | 1 | 3 | 3 | 3 |
| H12 | Learn only from the user's next-turn reaction (implicit correction) | SDPO, 2612.15433 | 2 | 3 | 3 | 2 |
| H13 | Store rules as *parameters of a computation* so one statement generalises to all inputs | function vectors, HeCo operator memory | 2 | 4 | 3 | 4 |
| H14 | Use posterior variance at read time to abstain ("I was never told") | Bayesian linear regression | 2 | 5 | 4 | 5 |

Selected: **H4 + H5** as the candidate contribution, on an H1/H2 substrate (not claimed as new). H6, H13 and H14 are measured as properties.
