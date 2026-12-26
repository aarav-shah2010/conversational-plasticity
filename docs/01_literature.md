# Literature review: learning in weights from ordinary interaction

Searched 2026-12-25. Every arXiv ID below was checked against the arXiv API for existence, title and first author.
"Read" = we read the abstract plus the specific sections cited; "metadata" = existence verified, cited for well-known background only.
This is a targeted review, not a systematic one. Reference implementations were **not** downloaded or run.

## What already exists

**One-pass context-to-weights.** Doc-to-LoRA (Charakorn et al., 2602.15902, read) maps a document to a LoRA adapter in one forward pass; its own
limitations section reports about 5 days on 8 H200 GPUs to meta-train for one 2B model. Internalizer (Devine et al., 2610.11715, read) ports this to a 284B model.
WASP (Xie et al., 2611.30134, read) maintains a recurrent user state decoded to LoRA, with a surprise trigger. Microfitting (Ryan et al., 2611.20258, read)
caches one adapter per document and isolates parameters. **Implication: "predict the weight change directly" is established work.**

**Learning at test time by gradient.** Titans (2501.00663, read), Nested Learning/Hope (2512.24695, read), TTT-E2E (Tandon et al., 2512.23675, read:
meta-learned initialisation, next-token loss at test time). These target long context *within* a sequence; persistence across resets is not their main evaluation.

**Closed-form and Hebbian writes.** FAAST (2605.04651, read), HeCo (2612.16354, read; frozen Gemma 4 with fast/slow Hebbian banks),
learned local plasticity with RLS (2609.29281, read), analytic routing with RLS (2503.13575, metadata).

**Uncertainty-aware writes.** Kalman Delta Networks (Bui et al., 2609.07816; read via a detailed third-party summary) and Kalman Linear Attention
(Shaj et al., 2602.10743, abstract read) already put Kalman gains into fast-weight sequence layers. **Kalman gating is therefore not ours to claim.**

**Model editing.** MEND (2110.11309), ROME (2202.05262), MEMIT (2210.07229), WISE (2405.14768), AlphaEdit (2410.02355) (metadata).
Norm growth is linked to collapse under long edit sequences (2602.02543, read).

**Sparse/modular updates.** Sparse memory finetuning (Lin et al., 2510.15103, read): NaturalQuestions F1 falls 89% with full finetuning, 71% with LoRA, 11% with sparse updates.

**Learning from feedback, and its abuse.** BlenderBot 3 (2208.03188) filtered feedback by user-level trustworthiness.
LLM Hypnosis (2507.02850): one user's thumbs-up/down can implant facts for everyone. Layer of Truth (2510.26829): poisoning during continual pre-training shifts beliefs.

## Evidence that challenges this project

1. **Retrieval may simply be better.** Ren et al. (2606.00570, read) report that a simple retrieval baseline outperformed every parameter-editing method they tested, and that edits damaged core capabilities.
2. **Learning by surprise absorbs lies.** Metales et al. (2610.39840, read): a planted falsehood is surprising by construction. The model's prior separates lies from new facts (AUC 0.78-0.83) but **not lies from legitimate updates (AUC 0.53)**. This is the gap we target.
3. **In-context learning often generalises better than fine-tuning** on the same facts (Lampinen et al., 2505.00661, metadata + search summary).
4. **Sparse updates forget less but may learn less.** A replication on Qwen-2.5-0.5B (Gupta et al., 2605.03229, read) confirms low forgetting with a smaller learning gain than LoRA.
5. **Titans is not uniformly better.** A reimplementation (Di Nepi et al., 2510.09551, read) finds it does not always beat baselines because of chunking, though its memory helps over attention alone.
6. **Data format can matter more than the update rule.** Autolearn/LSCP (2604.01951, read) attributes its anti-memorisation effect mainly to Q&A-formatted data, not to its gating.
7. Update placement trades generic drift for weaker acquisition (Wu, 2610.14921, read).

We found no published failed replication of Hope/Nested Learning. A community reimplementation exists; it does not verify the paper's benchmark numbers.

## What appears open
Our searches found no work in which a *parametric* memory stores the author of each belief and uses conflicts between authors to learn per-source trust.
Close neighbours: user-level filtering outside the model (BlenderBot 3), residual-based source weighting in control theory (2608.00342, seen in search only), and classical truth discovery (Dawid & Skene, 1979).
Not finding it in a day's search is weak evidence of novelty.
