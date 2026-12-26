# Can a language model learn while you talk to it?

Small, controlled experiments on updating a network's weights (or a trainable memory beside them) from single lessons, compared with simply storing them.
Everything runs on synthetic data about invented people and words. Heavy runs used one free Kaggle T4 session at a time or two.

## Where to read

| | |
|---|---|
| **Report (draft)** | `docs/12_report.md` |
| Literature, with checked arXiv IDs | `docs/01_literature.md` |
| Fourteen hypotheses and why most were dropped | `docs/02_hypotheses.md` |
| Predictions written before running | `docs/03`, `docs/07`, `docs/10`, and the end of `docs/08` and `docs/11` |
| Mathematics of the memory rules | `docs/04_formulation.md` |
| Development log, including dead ends and a fault in the first models | `docs/05_lab_log.md` |
| Small models, first study (partly invalidated, kept for the record) | `docs/06_results_small.md` |
| Small models, corrected study, and skills from examples | `docs/09_results_small_corrected.md` |
| Teaching a new family of skills | `docs/11_results_new_family.md` |
| Qwen2.5-0.5B-Instruct | `docs/08_results_qwen.md` |

## Run it

Tested with Python 3.14 and PyTorch 2.10 on a Mac, and on Kaggle. The Qwen scripts also need `transformers` and download the model from Hugging Face.

```bash
python -m pytest -q tests/test_core.py
```

```bash
python demo/server.py
```

The demo opens on http://127.0.0.1:8765. It only accepts local connections, and learning is off until you switch it on.

| Study | Command (from an empty working folder) | Time on Kaggle, 2 x T4 |
|---|---|---|
| Corrected small-model study, trains the models | `python src/run_small2.py` | 50 min |
| Skills from examples | `python src/run_skill.py` | 10 min |
| New skill family, and its replication (`REPLICATE=1`) | `python src/run_family.py` | 25 and 11 min |
| Qwen memories | `RICH=0 python src/qwen_exp.py SEED` | about 40 min per seed |
| Qwen online fine-tuning and keyword search | `python src/qwen_ft.py 0 METHOD` | 2 h 40 min for all |
| Qwen damage checks, safeguards, trained reader | `python src/qwen_ft2.py 0 VARIANT` | about 40 to 130 min each |

`SMOKE=1` runs a one-minute path check of any of them. `run_skill.py` and `run_family.py` expect trained models in `results/ckpt/` of the working folder.
`kaggle/build.py` packs a study into one private Kaggle script; set `KUSER` to your own account name.

## Layout

`src/env.py` is the synthetic world, `src/model.py` the network, `src/memory.py` every memory rule, `src/exp_*.py` one experiment each, `src/analyze*.py` the tables.
`results/` holds the raw JSON behind every number quoted in `docs/`.
