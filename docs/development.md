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
