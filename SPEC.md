# SPEC — Phases 1–11 complete (see git history, docs/, artifacts/reports/)

---

# SPEC — Phase 12: Streamlit UI (FoliageIQ, Tier B — user-selected)

Source of truth: `CLAUDE.md` §8 (Streamlit requirements), master execution directive Part B (FoliageIQ commercial UI spec, user-approved in full).

## Objective
A Streamlit app consuming Phase 10's `InferenceService` directly (`@st.cache_resource`, one load) - never reimplemented. Branded FoliageIQ per the master directive, built on real backend data throughout - no fabricated metrics, predictions, or guidance.

## Structure
- `.streamlit/config.toml`: the exact theme given in the master directive.
- `app/streamlit_app.py`: entry point (`streamlit run app/streamlit_app.py`), per README §9's intended top-level `app/` location.
- `app/components.py`: custom HTML/CSS status-card helpers (healthy/disease badges, KPI cards) replacing default `st.success`/`st.error`/etc.
- `app/charts.py`: matplotlib figures built from real `artifacts/reports/*.json` (training curves, confusion matrix, per-class precision) - these are gitignored generated artifacts, so the app must show an honest "unavailable" state if a file is missing, not a crash or a fake number.
- `app/assets/samples/`: 3 real PlantVillage images (healthy, early blight, leaf spot) with a small manifest recording their true labels - committed, since the deployed app needs them without the raw dataset present.
- `src/plantcare/guidance/disease_guidance.py`: curated, per-class agronomic guidance (symptoms, immediate actions, prevention, field hygiene, when to consult an expert). Framework-agnostic domain content, not UI - lives in `src/plantcare`, reusable by the API later. No invented pesticide products/dosages: treatment-specific advice defers to "consult a local agronomist," per CLAUDE.md §8's responsible-use constraint. Source attribution is general (e.g. "general extension-service guidance for <crop> <disease>") since no specific external document is being quoted - never a fabricated citation/URL.

## Pages
1. **Diagnostic Scanner** (home): hero section; two-column workspace (upload + 3 sample buttons + Analyze button | diagnostic report: status badge, latency, top-3 confidences, curated guidance, Grad-CAM toggle with the non-causal disclaimer shown in the UI).
2. **Supported Crops & Diseases**: dynamically listed from `class_mapping.yaml` (38 classes, grouped by crop) - never advertises unsupported classes.
3. **How Our Vision Engine Works**: 3 cards describing only implemented functionality (preprocessing pipeline, EfficientNet-B0 backbone, PlantVillage dataset/audit) - no unsupported claims.
4. **Model Benchmarks**: 4 KPI cards (validation accuracy, macro F1, measured inference latency, class count - all from Phase 7/10 artifacts, explicitly labeled "validation" not test) + training-curve and confusion-matrix/per-class-precision charts from real logs.

Sidebar: brand + leaf icon, nav, a live system status card (device, input resolution, class count - all read from the running `InferenceService`, not hardcoded).

## Scope (out)
Docker (Phase 14), auth, any paid/external services, rate limiting.

## Acceptance criteria
1. Model loads once (`@st.cache_resource`), not per rerun or per prediction.
2. Upload or sample selection -> real prediction -> real top-3 confidences and latency displayed (no fabricated numbers).
3. Grad-CAM toggle shows a real heatmap with the non-causal disclaimer visible in the UI itself, not just docs.
4. Benchmarks page renders from real artifact files; shows an honest unavailable state if one is missing - never a placeholder number presented as real.
5. Supported-crops list and class count match `class_mapping.yaml` / the checkpoint exactly.
6. Manually launched and exercised in a browser before being called done.
7. Protected files unchanged.

---

# SPEC — Phase 11: FastAPI

Source of truth: `CLAUDE.md` §8 ("FastAPI", planned endpoints, validation, structured results, safe errors).

## Objective
A thin FastAPI app that calls Phase 10's `InferenceService` - no preprocessing or model-loading logic duplicated here.

## Scope (in)
- `src/plantcare/api/app.py`: `GET /health`, `GET /classes`, `POST /predict` (multipart file upload), `POST /explain` (multipart file upload).
  - Service is loaded once via a FastAPI dependency (`Depends`), overridable in tests - not reloaded per request.
  - Upload validation: content-type must be `image/jpeg` or `image/png`; size capped at 10MB; undecodable files return `400` with a clear message - never a raw stack trace.
  - `/predict` returns `InferenceService.predict()`'s structured result (top prediction, top-k, latency, metadata) unchanged.
  - `/explain` returns predicted class/confidence plus the Grad-CAM heatmap as a base64 PNG (JSON-safe), with the CLAUDE.md §7 non-causal disclaimer in the response body itself, not just docs.
- `requirements.txt`: add `fastapi`, `uvicorn`, `python-multipart` (upload parsing), `httpx` (test client transport).

## Scope (out)
Streamlit UI (Phase 12), auth, rate limiting, deployment config (Docker is Phase 14).

## Acceptance criteria
1. All 4 endpoints work against the real `efficientnet_b0_best.pt` checkpoint via a manual smoke test (not just unit tests against a fixture).
2. Invalid uploads (wrong type, corrupt bytes, oversized) return `400` with a message, not a 500 or stack trace.
3. The service is loaded once per test/app run, verified via dependency override in tests (no real checkpoint needed for unit tests).
4. `/explain` response includes the non-causal disclaimer text.
5. Protected files unchanged.

---

# SPEC — Phase 10: Shared Inference Service

Source of truth: `CLAUDE.md` §8 ("API and UI must use the same inference service. Do not duplicate preprocessing or model loading."), §9 (`inference`: reusable prediction and explainability).

## Objective
One framework-agnostic service, loading the model once, that the Phase 11 FastAPI app and Phase 12 Streamlit app will both call — not reimplement.

## Scope (in)
- `src/plantcare/data/transforms.py`: add optional `mean`/`std` params to `eval_transform` (default unchanged) so inference can use the exact normalization stats recorded in a checkpoint, not re-derive them from a config file that could drift.
- `src/plantcare/inference/service.py`: `InferenceService(checkpoint_path, architecture="efficientnet_b0")`. On construction: loads the checkpoint once, builds the model, loads weights, selects device, builds the eval transform from the checkpoint's own recorded `image_size`/`normalize_mean`/`normalize_std` (CLAUDE.md §6: "training and inference preprocessing must match exactly").
  - `predict(image: PIL.Image, top_k=3) -> dict`: preprocess, forward pass, returns top prediction, top-k class/confidence list, measured preprocessing/inference latency (separately, in ms), and model metadata (architecture, pretrained weights id, image size, device).
  - `explain(image: PIL.Image) -> dict`: Grad-CAM heatmap + predicted class/confidence, reusing Phase 9's `GradCAM`. Documented as EfficientNet-B0-only (the served architecture) — not a generic multi-architecture explainer.
  - `class_names` property (ordered list from the checkpoint's `class_to_idx`).
- No training happens here, and no model load happens on every call — one load per `InferenceService` instance.

## Scope (out)
FastAPI endpoints (Phase 11), Streamlit UI (Phase 12), `@st.cache_resource`/caching decisions (framework-specific, done where the service is actually instantiated).

## Acceptance criteria
1. Model and checkpoint load exactly once per `InferenceService` instance, not per `predict()`/`explain()` call.
2. Preprocessing transform matches the checkpoint's own recorded stats, not a possibly-drifted config.
3. `predict()` returns real measured latency, not a hardcoded number.
4. Tests cover: correct top-k ordering, metadata presence, and that `explain()` returns a heatmap of the expected shape.
5. Protected files unchanged.

---

# SPEC — Phase 9: Grad-CAM Explainability

Source of truth: `CLAUDE.md` §7 ("Grad-CAM ... does not prove biological causation or correctness"), `README.md` §10 Phase 4.

## Compatibility check
`torchvision.models.efficientnet_b0`'s `model.features` is a plain `nn.Sequential` of conv blocks ending in a standard Conv2d+BatchNorm+SiLU block (`features[-1]`, 1280 channels, 7x7 spatial for 224x224 input) feeding the classifier. This is architecturally compatible with standard Grad-CAM (forward-hook activations + backward-hook gradients on that layer) — implementing normally, no fallback needed.

## Scope (in)
- `src/plantcare/explainability/gradcam.py`: `GradCAM(model, target_layer)` registers a forward hook (saves activations) and a full backward hook (saves gradients) on `model.features[-1]`. `generate(image_tensor, target_class=None)` runs a forward+backward pass (target_class defaults to the model's own top prediction), computes the channel-weighted ReLU'd activation map, upsamples to the input's spatial size, normalizes to [0, 1]. Returns `(heatmap, predicted_class_idx, confidence)`.
- `scripts/gradcam_demo.py`: runs Grad-CAM on a handful of real PlantVillage test-split images (one per a few classes), saves the original image + heatmap overlay as PNGs to `artifacts/reports/gradcam/`, and prints predicted class/confidence per image.
- Overlay images and any UI/doc text must state Grad-CAM shows influential image regions, not proof of disease or biological causation (CLAUDE.md §7 verbatim requirement).

## Scope (out)
Wiring Grad-CAM into an API/UI (Phase 10+ `/explain` endpoint, Streamlit toggle) — this phase only builds and demonstrates the underlying capability.

## Acceptance criteria
1. Heatmaps are computed from real forward/backward passes on the actual trained checkpoint, not fabricated.
2. Heatmap spatial size matches the input image after upsampling (visually checkable in saved overlays).
3. At least one small test verifies the hook captures non-None activations/gradients and the output heatmap has valid shape/range.
4. Documentation explicitly states the non-causal limitation.
5. Protected files unchanged.

---

# SPEC — Phase 8: Final Evaluation (Held-Out Test + PlantDoc Cross-Dataset)

Source of truth: `CLAUDE.md` §4 ("never report PlantDoc metrics without documenting mapped classes and exclusions"), §7, `README.md` §10 Phase 4.

## Objective
First and only use of the PlantVillage **test** split (8,138 images, untouched since Phase 4) to evaluate the Phase 7-selected model (EfficientNet-B0). Then a separate, explicitly-scoped cross-dataset evaluation on PlantDoc, restricted to the 28 classes with a reviewed mapping in `configs/class_mapping.yaml`.

## Scope (in)
- `scripts/evaluate_final.py`, part A: run `efficientnet_b0_best.pt` on the PlantVillage test split via `evaluation/metrics.py` (single pass). Write full per-class precision/recall/F1 + confusion matrix + a sample of misclassified examples (path, true class, predicted class, confidence) to `artifacts/reports/final_test_evaluation.json`.
- `src/plantcare/data/plantdoc_dataset.py`: dataset over `data/raw/plantdoc/test/<PlantDoc class>/*` restricted to directories that are mapping targets in `pv_to_plantdoc`; label = PlantDoc class name string (not an index — this is a separate label space from PlantVillage).
- `scripts/evaluate_final.py`, part B: for each image, get model's PlantVillage-class prediction, map it through `pv_to_plantdoc_class()` to a predicted PlantDoc class name (if the predicted PV class has no PlantDoc mapping, record the prediction as `"unmapped_prediction"` — a miss, not silently dropped). Compare against ground-truth PlantDoc folder name. Compute accuracy, per-class metrics, and confusion matrix over the 28 compatible classes (+ the unmapped-prediction bucket). Write to `artifacts/reports/plantdoc_cross_eval.json`.
- `docs/final_evaluation.md`: both results, explicitly stating which classes were excluded from the PlantDoc comparison and why, and that PlantDoc labels carry lower confidence per the mapping's own `confidence` field (documented in Phase 4).

## Scope (out)
Grad-CAM (Phase 9), inference service/API/UI (Phase 10+). PlantDoc is not used for any training or model selection — this is the first and last time it's touched.

## Acceptance criteria
1. PlantVillage test split used exactly once, for reporting only (no further tuning based on it).
2. PlantDoc evaluation explicitly lists the 28 compatible classes and the 10 excluded PlantVillage classes; no result is reported as if taxonomies were equivalent.
3. Both reports generated from real inference, not fabricated numbers.
4. Misclassified examples sampled from actual predictions.
5. Protected files unchanged.

---

# SPEC — Phase 7: Fair Model Comparison

Source of truth: `CLAUDE.md` §5 "Fair comparison", `README.md` §10 Phase 4 ("Compare models fairly").

## Objective
Compare `custom_cnn_best.pt` and `efficientnet_b0_best.pt` on identical footing and select a final model with documented rationale — not accuracy alone.

## Scope (in)
- `src/plantcare/evaluation/metrics.py`: run a model over a `DataLoader` once, return predictions/labels/probabilities; derive accuracy, macro precision/recall/F1, per-class precision/recall/F1, confusion matrix from that single pass (no redundant forward passes).
- `scripts/compare_models.py`: loads both checkpoints, evaluates both on the **validation** split (test is reserved for Phase 8 final evaluation — not used here for selection), measures:
  - the metrics above,
  - checkpoint file size on disk,
  - single-image inference latency (mean over N real timed forward passes, batch size 1, on the same device).
  Writes `artifacts/reports/model_comparison.json` (raw numbers) and a short `docs/model_comparison.md` (readable table + selection rationale).
- Selection rationale is a short written judgment (accuracy/F1 vs. size vs. latency trade-off), not just "pick the higher number."

## Scope (out)
Test-set evaluation (Phase 8), PlantDoc cross-dataset evaluation (Phase 8), Grad-CAM (Phase 9), any API/UI work.

## Acceptance criteria
1. Both models evaluated with the same val split, same batch size, same device, in one forward pass per model (predictions reused for all metrics).
2. Metrics are real numbers from actual execution — no fabricated figures.
3. Confusion matrix and per-class metrics saved as artifacts, not just aggregate accuracy.
4. Final model choice is documented with reasoning, referencing the measured trade-offs.
5. Protected files unchanged.

---

# SPEC — Phase 6: Transfer Learning (EfficientNet-B0)

Source of truth: `CLAUDE.md` §5/§12, `README.md` §4/§10 Phase 3, `SKILLS.md` §6.

## Objective
EfficientNet-B0 transfer learning, reusing the Phase 5 engine/checkpoint/dataset code unchanged. Two-stage training: frozen-backbone head training, then fine-tune. Same data split as the custom CNN for a fair Phase 7 comparison.

## Scope (in)
- `src/plantcare/models/transfer_learning.py`: `build_efficientnet_b0(num_classes, pretrained=True)` using `torchvision.models.efficientnet_b0` with `EfficientNet_B0_Weights.IMAGENET1K_V1`, classifier head replaced for 38 classes. `freeze_backbone`/`unfreeze_all` helpers. **If pretrained weight download fails, raise clearly — never silently fall back to random init while claiming "pretrained."**
- Register `"efficientnet_b0"` in `src/plantcare/models/factory.py`.
- Extend `engine.fit()` with an optional `initial_best_val_loss` (so stage 2 doesn't reset the "best" tracker and overwrite a better stage-1 checkpoint with a worse early stage-2 epoch) and an optional `extra_metadata` dict passed through to the checkpoint (records which weights were used, which layers were frozen/unfrozen per stage).
- `scripts/train_transfer.py`: `--smoke` mode + normal two-stage mode (reuses the same `SplitImageDataset`/manifest as Phase 5).
- Smoke test: frozen-head forward/backward on a tiny CPU subset, checkpoint round-trip.
- Real two-stage pilot run on the full split (same as Phase 5's custom CNN pilot, timed first before committing to epoch counts).

## Scope (out)
Model comparison/experiment tracking (Phase 7), final evaluation (Phase 8), Grad-CAM (Phase 9), API/UI.

## Acceptance criteria
1. Pretrained weights load from `torchvision`; failure path raises, doesn't silently train from random init.
2. Checkpoint records `pretrained_weights` identifier and which stage/layers were frozen.
3. Stage 2 checkpoint is only overwritten when it's actually better than stage 1's best (not reset per stage).
4. Real pilot metrics recorded, not fabricated.
5. Protected files unchanged.
