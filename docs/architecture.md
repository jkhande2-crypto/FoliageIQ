# Architecture

## Module boundaries (CLAUDE.md §9)

```
src/plantcare/
  data/          datasets, transforms, splits, class mapping, audit
  models/        CustomCNN, EfficientNet-B0 factory, model factory
  training/      train/eval loop, checkpoint save/load, metrics
  evaluation/    confusion matrix, per-class/macro metrics (single-pass)
  explainability/  Grad-CAM
  inference/     InferenceService - the ONE place preprocessing + model
                 loading happens for serving (CLAUDE.md §8)
  guidance/      curated per-class agronomic guidance (FoliageIQ UI)
  api/           FastAPI routes
  utils/         device selection, seeds

app/             Streamlit UI (FoliageIQ)
scripts/         CLI entry points (audit, splits, train, evaluate, compare)
configs/         class_mapping.yaml
tests/           unit/ (fixtures only, no real artifacts) + integration/
```

No database, API, or UI concern lives inside `models/`. `api/` and `app/`
both call into `inference/` only - neither duplicates preprocessing or
model-loading (verified in code: both construct an `InferenceService` and
nothing else touches `torch.load` or builds a transform for serving).

## Data flow

**Training** (`scripts/train.py`, `scripts/train_transfer.py`):
`data/raw/` → audit (`scripts/audit_dataset.py`) → split manifest
(`scripts/make_splits.py`, leakage-safe via duplicate-group union-find) →
`SplitImageDataset` + `train_transform`/`eval_transform` → `training/engine.fit`
→ `training/checkpoints.save_checkpoint` (bundles model weights with
`class_to_idx`, `image_size`, `normalize_mean/std` - CLAUDE.md §5's
requirement that preprocessing metadata travels with the checkpoint).

**Serving** (API and UI, identical path):
uploaded/selected image → `InferenceService.predict()` (loads the
checkpoint's own transform, not a possibly-drifted config; one forward
pass) → top-k class + confidence + latency + model metadata. Grad-CAM
(`InferenceService.explain()`) is the same service, same loaded model -
no second model instance.

```
                 ┌─────────────────────┐
  image  ──────▶ │  InferenceService    │ ──▶ prediction / explanation
                 │  (one model, one     │
                 │   transform, loaded  │
                 │   once)              │
                 └─────────▲───────────┘
                            │
            ┌───────────────┴────────────────┐
     FastAPI /predict, /explain      Streamlit Diagnostic Scanner
       (src/plantcare/api/app.py)        (app/streamlit_app.py)
```

## API (`src/plantcare/api/app.py`)

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Liveness check, no model load required |
| `/classes` | GET | List the served model's class names |
| `/predict` | POST (multipart `file`) | Top-k prediction + latency + metadata |
| `/explain` | POST (multipart `file`) | Grad-CAM heatmap (base64 PNG) + disclaimer |

Validates content-type (`image/jpeg`/`image/png` only), size (10MB cap),
and decode errors - all return `400` with a message, never a stack trace.

Example:

```bash
curl -F "file=@leaf.jpg;type=image/jpeg" http://localhost:8000/predict
```

```json
{
  "top_prediction": {"class": "Tomato___Early_blight", "confidence": 0.998},
  "top_k": [
    {"class": "Tomato___Early_blight", "confidence": 0.998},
    {"class": "Tomato___Septoria_leaf_spot", "confidence": 0.001},
    {"class": "Tomato___Late_blight", "confidence": 0.0005}
  ],
  "preprocessing_ms": 16.2,
  "inference_ms": 4.5,
  "model_metadata": {
    "architecture": "efficientnet_b0",
    "pretrained_weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
    "image_size": 224,
    "device": "mps"
  }
}
```

(Shape confirmed by `tests/unit/test_api.py`; exact confidence values above
are illustrative, not a literal captured response - see
`docs/final_evaluation.md` for real measured accuracy.)

## Streamlit UI ("FoliageIQ", `app/streamlit_app.py`)

Four pages, navigated via the sidebar:

- **Diagnostic Scanner** - upload or pick a sample leaf photo, optional
  Grad-CAM toggle, shows top-3 confidence and curated field guidance
  (`src/plantcare/guidance/disease_guidance.py`, covers all 38 classes).
- **Supported Crops & Diseases** - the full class list grouped by crop.
- **How Our Vision Engine Works** - plain-language explanation of the
  preprocessing/model/dataset pipeline (only describes implemented
  functionality).
- **Model Benchmarks** - real numbers read from
  `artifacts/reports/model_comparison.json` and
  `artifacts/reports/final_test_evaluation.json`; shows an explicit
  "unavailable" state rather than a fabricated number if those files are
  missing.

Run locally: `streamlit run app/streamlit_app.py` (needs
`artifacts/models/efficientnet_b0_best.pt` - see
[development.md](development.md)). Containerized: see
[docker.md](docker.md).

## Responsible-use framing (CLAUDE.md §8)

Every surface that shows a prediction (API, UI) treats the model as a
decision-support prototype, not a certified diagnostic system: no
pesticide/dosage is ever generated by the model or invented in the UI's
guidance content (`tests/unit/test_disease_guidance.py` enforces this),
and the UI states that expert confirmation may be required.
