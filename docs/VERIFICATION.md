# What has and has not been verified

Last updated: 2026-11-26 (v0.3.1, unreleased).

## Verified by running it
- First Windows run (Python 3.14, PowerShell): `mypy` clean and 24 of 25 tests passed; the one failure (a UTF-8 decoding bug in a test) is fixed and the suite is now 26 tests.
- First Kaggle run (T4-class GPU, Python 3.13): `HFBackend` / `sanad serve` served the **base model**; `citegate run`, `sanad dev-eval` and `sanad bench` completed against it (results in `docs/RESULTS.md` and `results/`; the dev-world failure analysis was confirmed case by case). The first SFT smoke test crashed (bf16 on a GPU without native bf16). After the dtype fix a second smoke test ran past TRL's kernel and failed in the gradient scaler (bf16 trainable weights). Both are fixed in code and unit-tested; the smoke test has not yet passed on a GPU. Baseline serving in fp16 compute ran twice with consistent quality.
- **End-to-end pipeline on a tiny random model (CPU, offline)**, with transformers 5.24.0, TRL 1.18.2, PEFT 0.22.0, datasets 5.2.0, accelerate 1.16.0 and PyTorch 2.14.1: data build -> SFT -> SFT `--resume` -> merge -> DPO -> `sanad serve` (real `HFBackend`, real batching) -> `citegate run`, `sanad dev-eval` and `sanad bench`. It runs as `pytest -m e2e` (about 40 s) and as the weekly `pipeline-smoke` workflow against the newest library versions. It also passed with the exact library versions of a Kaggle T4 notebook (transformers 5.20.2, PEFT 0.21.2, TRL 1.18.2, datasets 4.8.5, accelerate 1.15.0; `constraints/kaggle-2026-11.txt`), with PyTorch 2.14 CPU instead of Kaggle's 2.11 CUDA build. It proves the code paths and library calls work; it does not prove GPU behaviour (4-bit quantisation, fp16 numerics, memory, speed).
- Kaggle T4 (2026-11-22 to 26): SFT trained for 820 steps without NaN; the tuned adapter was served by `sanad serve` and evaluated by `citegate run`, `sanad dev-eval` and `sanad bench` (results in `docs/RESULTS.md`). `train/sft_qlora.py --resume` worked after a session restart (resumed from step 500).
- `pytest`: 38 tests (plus the e2e test) (one needs the `citegate` executable on PATH and is skipped if absent); line coverage floor 85% with GPU-only code excluded.
- `ruff check`, `ruff format --check`, strict `mypy`: clean.
- Prompt and answer parsing are identical to citegate's `LLMAgent` on real cases.
- Every chosen training completion passes, and every rejected completion fails, citegate's `score_case`.
- Leakage check against citegate's default and a larger world: no exact overlap; 4-gram overlap about 0.04%. The check demonstrably fires on citegate's own data and on a shared canary.
- Data builds are deterministic.
- End to end with citegate itself: Sanad data -> `sanad serve` machinery -> citegate's `LLMAgent` + `run_cases` -> metrics (fake oracle model, so 100% by design). Dynamic batching observed (batch size > 1). Backend errors return HTTP 500, not a hang.
- The real `citegate run --agent llm --provider ollama --base-url <server>` command line runs against the server.
- `sanad bench` percentiles, token counts and cost arithmetic.
- The Kaggle notebook is valid JSON.

## NOT verified (do these before claiming anything)
- [ ] `HFBackend` serving a **merged** model (the base model and an unmerged LoRA adapter have run).
- [ ] `train/dpo.py` and `train/merge_adapter.py` on a GPU.
- [ ] `sanad stress` on a GPU (tested only against a fake server and the tiny model).
- [ ] The base model loads, tokenises Arabic efficiently, and its licence fits your use.
- [ ] `notebooks/sanad_kaggle.ipynb` sections 4 to 6 (sections 0 to 3 have run).
- [ ] `deploy/serve_vllm.sh`, `deploy/serve_llamacpp.sh` against current tools.
- [ ] The GitHub Actions workflows on GitHub (written and mirrored locally, not run there).
- [ ] DPO results, stress-test results, a real-document test.
