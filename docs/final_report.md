# Final Report — PlantCare AI

Status as of 2026-12-07, through Phase 16 (final). Everything below is drawn from
the artifacts, logs, and test results referenced inline - nothing is a
placeholder or an unrun-experiment claim (CLAUDE.md §14).

## What this project is

A plant-disease classification prototype (CLAUDE.md §1): a custom CNN and
an EfficientNet-B0 transfer-learning model, fairly compared, with the
better model served through a FastAPI API and a Streamlit UI
("FoliageIQ"), both built on one shared inference service. See
[architecture.md](architecture.md) for the system design.

## Implemented and tested

- **Dataset acquisition and audit** (Phases 1-3): real PlantVillage
  (54,305 images, 38 classes, 0 corrupt) and PlantDoc (2,572 images, 28
  train classes) downloads, audited for counts/dimensions/duplicates.
  [dataset_card.md](dataset_card.md), [audit_report.md](audit_report.md).
- **Leakage-safe split** (seed 42, 70/15/15): `tests/unit/test_splits.py`
  (4 tests) verify every item is assigned exactly once, duplicate groups
  never cross a split, and the split is deterministic given the seed.
- **Custom CNN and EfficientNet-B0 transfer learning**, fairly compared on
  the same validation split/device/one-pass protocol: EfficientNet-B0 won
  on every accuracy metric (macro F1 0.982 vs 0.863).
  [model_comparison.md](model_comparison.md),
  `tests/unit/test_custom_cnn.py`, `tests/unit/test_transfer_learning.py`,
  `tests/unit/test_engine.py`.
- **Held-out test evaluation** (used once, 99.04% accuracy) and
  **PlantDoc cross-dataset evaluation** (16.5% accuracy - an honestly
  documented domain gap, not hidden). [final_evaluation.md](final_evaluation.md),
  `tests/unit/test_evaluation_metrics.py`.
- **Grad-CAM explainability**, with its non-causal limitation stated
  directly in the demo output and the UI. [explainability.md](explainability.md),
  `tests/unit/test_gradcam.py`.
- **Shared `InferenceService`** used identically by the API and the UI -
  verified by reading both call sites, not assumed.
  `tests/unit/test_inference_service.py`.
- **FastAPI**: `/health`, `/classes`, `/predict`, `/explain`, with upload
  validation (content-type, size, decode errors → structured 400s, never
  a 500). `tests/unit/test_api.py` (6 tests).
- **Streamlit UI**: 4 pages, curated guidance for all 38 classes verified
  against `configs/class_mapping.yaml` with zero gaps, Grad-CAM toggle,
  real benchmark numbers with an honest "unavailable" fallback.
  `tests/unit/test_disease_guidance.py`,
  `tests/integration/test_streamlit_app.py` (real app, real
  `InferenceService`, deterministic fixture checkpoint).
- **Docker**: one image, two services, both built and run successfully
  against a fixture checkpoint with Docker Desktop, healthchecks verified.
  [docker.md](docker.md).
- **Lint**: `ruff check` clean across `src/`, `app/`, `scripts/`, `tests/`.
- **Final integration and delivery audit** (Phase 16): full repo scan for
  dead code, duplicate implementations, secrets, and hard-coded paths -
  found and fixed one (`app/assets/samples/manifest.json` carried a
  local-machine absolute path in dead metadata, made repo-relative).
  Live smoke test against the real trained checkpoint (not a fixture)
  confirmed `/health`, `/classes` (38), `/predict` (correct top
  prediction) and the Streamlit UI loading with no exception.

Full test suite: **47/47 passing** (`.venv/bin/python -m pytest tests/ -v`).

## Explicitly not verified / not done

- **No field evaluation with real farmers or real field photos beyond
  PlantDoc** - the PlantDoc result is the only real-world-photo evidence
  available, and it shows a large domain gap. Do not claim field
  readiness.
- **PlantVillage's license is unresolved** (no license file found upstream
  - [dataset_card.md](dataset_card.md)): this project's use is
  internal/educational; redistribution rights were not established.
- **10 of 38 classes have no reviewed PlantDoc mapping** and were excluded
  from cross-dataset evaluation, not silently averaged in.
- **No hyperparameter sweep, no cloud-GPU run, no mixed precision** -
  recorded as deliberately not pursued, not forgotten
  ([experiments.md](experiments.md)).
- **`ruff format` was not applied repo-wide** - `ruff format --check`
  reports pre-existing cosmetic formatting differences in several files;
  left as a non-destructive gate rather than force-reformatting unrelated
  code (per explicit instruction during Phase 13 review).
- **No mypy/static type-checking infrastructure was added** - existing
  function signatures were reviewed and the ones missing type hints were
  fixed, but no CI type-check gate exists.

## Known issues

- Loading the inference service downloads ImageNet-pretrained weights
  before the checkpoint's own weights overwrite them
  (`build_efficientnet_b0`'s `pretrained=True` default) - harmless
  (overwritten immediately) but costs a few seconds and needs network
  access on a machine with no `~/.cache/torch` entry (e.g. a fresh
  container). Documented in [docker.md](docker.md), not fixed - out of
  scope for the phases run so far.
- Weakest served-model class: `Corn_(maize)___Cercospora_leaf_spot
  Gray_leaf_spot` (test F1 0.882) - see [final_evaluation.md](final_evaluation.md).

## Responsible-use disclaimer

PlantCare AI / FoliageIQ is a prototype decision-support tool, not a
certified diagnostic system. It does not prescribe pesticides, products,
or dosages, and its guidance content explicitly states when to consult a
local agronomist. Predictions and Grad-CAM heatmaps should not be treated
as proof of disease or of correct model reasoning (CLAUDE.md §§7-8).

## How to run the whole project

1. **Setup**: [development.md](development.md) (environment, how to
   reproduce the checkpoints).
2. **Train**: [experiments.md](experiments.md) (exact commands, real
   logged results).
3. **Serve natively**:
   `uvicorn plantcare.api.app:app --app-dir src` and/or
   `streamlit run app/streamlit_app.py`.
4. **Serve in Docker**: [docker.md](docker.md) (`docker compose up`).
5. **Test**: `.venv/bin/python -m pytest tests/ -v`,
   `.venv/bin/ruff check src app scripts tests`.
