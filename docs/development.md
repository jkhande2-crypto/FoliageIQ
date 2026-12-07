# Development setup

## Environment

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproducing the trained checkpoints

`artifacts/models/*.pt` is gitignored (CLAUDE.md §13: large checkpoints stay
out of git). The API and the Streamlit app both load
`artifacts/models/efficientnet_b0_best.pt` at startup
(`src/plantcare/api/app.py`, `app/streamlit_app.py`); without it they fail to
start. To generate it on a fresh checkout:

1. Download and audit the datasets (Phases 1-3): see `docs/dataset_card.md`
   and `docs/audit_report.md` for the expected `data/raw/` layout.
2. Build the split manifest (`data/splits/plantvillage_color_split.csv`) -
   produced by the Phase 4 split script per `docs/audit_report.md`.
3. Train:

   ```bash
   .venv/bin/python scripts/train_transfer.py
   ```

   This writes `artifacts/models/efficientnet_b0_best.pt` and
   `artifacts/reports/efficientnet_b0_training_log.json`. The custom CNN
   baseline (`artifacts/models/custom_cnn_best.pt`, used by
   `docs/model_comparison.md`) comes from `scripts/train.py` the same way.

Add `--smoke` to either script for a fast CPU-only sanity run (2 classes, a
small subset, 1 epoch) that round-trips train -> checkpoint -> reload without
needing the full dataset - this is what `tests/integration/` and local
pipeline checks use instead of the real checkpoint.

## Running tests

```bash
.venv/bin/python -m pytest tests/ -v
```

Unit tests build their own tiny in-memory fixture models/checkpoints and
never touch `artifacts/models/`. The one integration test
(`tests/integration/test_streamlit_app.py`) does the same via a fixture
checkpoint in a temp directory (set through the `PLANTCARE_CHECKPOINT` env
var, which the deployed app never sets) - so the full suite runs
deterministically on any machine, with or without the real trained model.

## Lint

```bash
.venv/bin/ruff check src app scripts tests
.venv/bin/ruff format --check src app scripts tests
```

## Integration test verification (2026-12-07)

Re-verified `tests/integration/test_streamlit_app.py` after the fixture-checkpoint
rework:

- **Exercises the real pipeline, not a stub.** The test builds a real
  `build_efficientnet_b0` model, saves it with the real `save_checkpoint`,
  and runs the real Streamlit app (`AppTest.from_file`) through the real
  `InferenceService` - same code path production uses, only the checkpoint
  file is a tiny fixture.
- **Asserts preprocessing, output shape, class mapping, top-3:** the test
  checks `preprocessing_ms`/`inference_ms` are real measured values,
  `top_k` has exactly 3 entries in descending confidence order, and every
  predicted class name resolves through the fixture's own `class_to_idx`
  (`a`/`b`/`c`) rather than the real model's 38 PlantVillage classes.
- **`PLANTCARE_CHECKPOINT` cannot leak into normal execution.** Repo-wide
  search found exactly two references: the fallback read in
  `app/streamlit_app.py` (defaults to the real checkpoint path when unset)
  and `monkeypatch.setenv(...)` in the test itself, which pytest reverts
  automatically when the test ends. No `.env`, launch config, or shell
  profile in this repo sets it. The FastAPI app (`src/plantcare/api/app.py`)
  has its own separate `CHECKPOINT` constant and never reads this variable.
- **Passes in a clean environment.** Verified by moving
  `artifacts/models/` aside entirely and rerunning the test - it still
  passed, confirming no dependency on any local trained artifact. The
  directory was then restored and all four checkpoints
  (`custom_cnn_best.pt`, `efficientnet_b0_best.pt`, `smoke_cnn.pt`,
  `smoke_efficientnet_b0.pt`) were confirmed byte-identical to their
  original MD5 checksums afterward.
- **Full suite**: 47/47 pass. `ruff check`: clean. Protected files
  (`CLAUDE.md`, `README.md`, `SKILLS.md`, `CLAUDE_MASTER_PROMPT.md`)
  confirmed byte-identical throughout.
