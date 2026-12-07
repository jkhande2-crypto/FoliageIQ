# Grad-CAM — Phase 9

Implemented in `src/plantcare/explainability/gradcam.py`, targeting `model.features[-1]` (EfficientNet-B0's final 1280-channel conv block, 7x7 spatial for 224x224 input) — a standard, architecturally-compatible Grad-CAM target. Demo: `scripts/gradcam_demo.py`, overlays written to `artifacts/reports/gradcam/` (not committed — generated artifact, same as training logs).

## What it shows

A heatmap over the input image highlighting which regions most influenced the model's prediction for a given class. Run on 6 real PlantVillage test-split images (one per class, first 6 classes), all correctly classified with ≥0.9998 confidence in this run.

## Limitation (CLAUDE.md §7)

**Grad-CAM shows influence on the model's output — it does not prove biological causation, confirm the presence of disease, or validate that the model is reasoning correctly.** A model can produce a confident, visually plausible heatmap while still being wrong, or right for the wrong reason (e.g. keying on background texture rather than the lesion itself). This is stated directly in the demo's output and must carry through unchanged to any future UI integration (Phase 10+ `/explain` endpoint, Streamlit toggle) — never present a heatmap as a diagnosis.
