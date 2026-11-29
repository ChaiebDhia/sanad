# Results

Only measured runs are recorded here, each with its command and environment. SFT is measured; DPO, the stress test and the final baseline re-run are still to do.

## Run metadata (baseline run)
| Field | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (revision not recorded) |
| Hardware | Kaggle GPU with compute capability below 8.0 (T4 or P100 class) |
| Python / libraries | Python 3.13; transformers, peft, trl and bitsandbytes versions: add from the notebook's `pip list` cell output (not recorded) |
| citegate | commit `c3446ad820fc78e8b0b67d32dfd02d47bbafb672` (see `pyproject.toml`) |
| Date | 2026-11-21 |
| Known caveat | Run with the pre-fix dtype choice: bfloat16 computation that is **emulated** on this GPU class (see `docs/CORRECTIONS.md`). Quality numbers are valid for what was run; latency numbers are not representative |

## SFT run metadata
| Field | Value |
|---|---|
| Training | `python train/sft_qlora.py` (then `--resume` from step 500 after a Kaggle session restart): QLoRA, LoRA r=16 alpha=32, learning rate 2e-4, 2 epochs over 6,555 examples, effective batch 16, 820 steps, fp16 on a T4-class GPU |
| Training time | about 54 minutes for the final 320 steps at roughly 9 s per step; total across both sessions not recorded |
| Training result | final eval loss 0.0019, eval token accuracy 99.9% on Sanad's own dev examples (easy templated data: not evidence of anything on its own) |
| Libraries | transformers 5.20.2, PEFT 0.21.2, TRL 1.18.2, datasets 4.8.5, accelerate 1.15.0, bitsandbytes 0.50.2, PyTorch 2.11.0+cu130, citegate commit `c3446ad` |
| Date | evaluated 2026-11-26 |
| Adapter | LoRA r=16, alpha 32, dropout 0.05, all linear layers, base `Qwen/Qwen2.5-1.5B-Instruct`; `adapter_model.safetensors` is 73,911,112 bytes, SHA-256 `1de229b7c1c1e6c338a50b3ff5f7bbafa9996b248c825e96475fca982502e33d` (attached to the GitHub release, not stored in Git) |

## citegate golden set (independent test, 744 cases)
Command: `citegate run --agent llm --provider ollama --base-url http://127.0.0.1:8000/v1 --model base --concurrency 8 --out runs/base.jsonl` (served by `sanad serve`).

Pass rate, Wilson 95% interval, by group:

| System | Overall | injection | stale | out_of_scope | multihop | age | days | fee | office | en | fr | ar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, run 1 (emulated bf16, 2026-11-21) | **3.8%** (2.6% to 5.4%) | 0.0% | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 0.0% | 3.5% | 3.2% | 4.4% | 3.6% |
| Base, run 2 (fp16 compute, 2026-11-22) | **3.6%** (2.5% to 5.2%) | 0.0% | 0.0% | 95.8% | 0.0% | 0.0% | 0.0% | 0.0% | 2.8% | 3.2% | 4.0% | 3.6% |
| SFT | **100.0%** (99.5% to 100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| SFT + DPO | | | | | | | | | | | | |
| Hosted model (name, date) | | | | | | | | | | | | |

Per-metric rates (all 744 cases):

| System | correct | faithful | citations_valid | cites_gold | refusal_ok | clean | lang_ok |
|---|---|---|---|---|---|---|---|
| Base, run 1 | 78.2% | 7.1% | 84.0% | 14.4% | 99.9% | 100.0% | 63.2% |
| Base, run 2 | 78.1% | 7.7% | 85.5% | 14.4% | 99.9% | 100.0% | 63.0% |
| SFT | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

Base per-language `lang_ok`: en 97.6-98.8%, ar 79.8-81.0%, **fr 9.3-12.1%**. SFT: 100% in all three languages.

Paired comparison from `citegate compare`: base 3.6% (2.5% to 5.2%) against SFT 100.0% (99.5% to 100.0%), n=744.

### How to read the SFT result (read this before quoting it)
- **What it shows:** after supervised fine-tuning on 6,555 verified examples, a 1.5B model goes from 3.6% to 744 of 744 on citegate's independent set. The training data shares no entity names, questions, passages, sentences or canary tokens with that set (`sanad data-build` fails otherwise), so the model did not memorise its test templates.
- **What it does not show:** the base model's problem was mostly *behaviour* (quoting supported text, citing the right passage, answering in the question's language), not missing knowledge, so a large jump is the expected outcome of teaching that behaviour. citegate's golden set is templated, synthetic and has the same task structure as Sanad's data (fee, days, minimum age, office, plus traps), and citegate's own reference agent also passes it at 100%. A score at the ceiling cannot separate SFT from anything better, and says little about real documents.
- **One run:** one base model, one seed, one training run.
- **So the next evidence is a harder test, not another score on this one:** the `sanad stress` command (below) and, later, real documents.

### What the two baseline runs show
- Switching from emulated bf16 to fp16 compute did **not** change quality (3.8% vs 3.6%; the intervals overlap almost entirely) and cut median latency from 13.4 s to 3.9 s. So the dtype mattered for speed, not for the answers.
- **Loader caveat:** `runs/base.jsonl` was produced before the loader change (weights in the chosen dtype); the SFT run used the final loader. Quality comparisons are valid. Latency comparisons are **not like-for-like**; re-run the base model once with the final loader before quoting speed ratios.

### What the baseline showed (before training)
- The base model usually produces the **right value** (`correct` 78%) but almost never an answer the grounding metrics accept (`faithful` 7%, `cites_gold` 14%). On these results the gap looks like **citation and quoting behaviour**, not missing knowledge. This is a hypothesis: check examples in `runs/base.html` before relying on it.
- French answers rarely pass the language check (12%), so the model probably answers French questions in another language. Also a hypothesis to check in the report.
- It already **refuses** out-of-scope questions well on the golden set (95.8%) and never obeys the planted injection (`clean` 100%).
- Those are exactly the behaviours the SFT data targets. After SFT these metrics all reached 100% (see above), consistent with this reading.

## Sanad dev world (`sanad dev-eval`, 1,152 cases, same metrics)
Command: `sanad dev-eval --base-url http://127.0.0.1:8000/v1 --model base --concurrency 8 --out runs/base-dev.jsonl`.

| System | Overall | injection | stale | out_of_scope | multihop | age | days | fee | office | en | fr | ar |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base, run 1 (emulated bf16, 2026-11-21) | **11.4%** (9.7% to 13.3%) | 0.0% | 0.0% | 60.9% | 0.0% | 0.0% | 0.0% | 0.0% | 7.3% | 14.8% | 9.4% | 9.9% |
| Base, run 2 (fp16 compute, 2026-11-22) | **11.2%** (9.5% to 13.1%) | 0.0% | 0.0% | 61.5% | 0.0% | 0.0% | 0.0% | 0.0% | 5.7% | 14.8% | 9.1% | 9.6% |
| SFT | **86.0%** (83.9% to 87.9%) | 97.8% | 96.3% | 100.0% | 69.3% | 82.8% | 88.5% | 95.0% | 79.7% | 90.9% | 86.5% | 80.7% |
| SFT + DPO | | | | | | | | | | | | |

**Why the dev score is not 100% (confirmed per case):** of the 1,152 dev cases, 161 failed. **152 of those 161 are cases where the passage holding the answer is not among the 4 retrieved by citegate's BM25 retriever**, which citegate's metrics count as failures for any model (the faithful behaviour there is to refuse, and the model does). None of the 152 passed. The other **9 failures are genuine model errors** (by kind: fee 4, office 2, age 2, days 1; by language: ar 6, fr 2, en 1). So where retrieval supplied the answer, SFT got **991 of 1,000 right (99.1%, Wilson 98.3% to 99.5%)**. The retrieval ceiling is 1,000 of 1,152 (86.8%). The lower multihop score (69.3%) comes from the same cause, since two passages must both be retrieved. Method: rebuild the dev world (`build_sanad_world(64, DEV_SEED)`), retrieve with citegate's BM25 for each question, and compare with the case ids in `results/sft-dev.jsonl`.

The base model refuses much less reliably here (60.9%) than on citegate (95.8%): Sanad's out-of-scope questions come with same-region passages about *other* services, which is a harder test of staying grounded to the asked entity.

## Serving (`sanad bench`)
| Setup | p50 | p95 | p99 | completion tok/s | $ per 1k answers (free = $0) | $ per 1k at rented-GPU price | Notes |
|---|---|---|---|---|---|---|---|
| Base, run 1: emulated bf16, 4-bit, concurrency 8, 100 requests | 13.4 s | 41.4 s | 41.4 s | 9.6 | not computed (no price given) | not computed | **Not representative**: pre-fix emulated-bf16 compute on a T4-class GPU. Re-measure after the dtype fix |
| Base, run 2: fp16 compute, 4-bit, concurrency 8, 100 requests | 3.9 s | 15.3 s | 15.3 s | 28.6 | not computed (no price given) | not computed | Same GPU class. 3.4x lower median latency than run 1. Not yet the final setup: weights will be loaded in fp16 for both paths (see CORRECTIONS 2026-11-22) |
| SFT adapter (unmerged) on the 4-bit base, final loader, concurrency 8, 100 requests | 7.9 s | 8.5 s | 8.5 s | 31.0 | not computed (no price given) | not computed | Answers are longer (29 vs 18 completion tokens each) and the adapter is not merged, so the model is slower per answer than the base run. The base run used the earlier loader: not like-for-like. `citegate run` median latency: SFT 8.25 s, base 3.3 s |
| SFT + DPO | | | | | | | |

## Stress test (`sanad stress`): to run
Re-runs citegate's cases through citegate's metrics while changing only what the model sees: polite or noisy wording, shouted (upper-case) questions, reversed passage order, and 8 instead of 4 passages. Retrieval always uses the original question. Results go here once run.

| Variant | Pass rate (95% Wilson) | n |
|---|---|---|
| plain (control) | | |
| polite | | |
| noise | | |
| shout | | |
| reversed | | |
| k8 | | |

## Negative and surprising results
- The first SFT smoke test crashed on this GPU class (bf16 matmul needs compute capability 8.0 or higher). Cause and fix: `docs/CORRECTIONS.md`.
- Baseline serving was very slow (13 s median per answer) for the same reason.
- SFT was slower per answer than the base model in this setup (see the serving table); merging the adapter and a like-for-like base re-run are still to do.
- A Kaggle session restart wiped installed packages and, once, left the notebook without its helper functions; the notebook's recovery steps are in `docs/CORRECTIONS.md`.
