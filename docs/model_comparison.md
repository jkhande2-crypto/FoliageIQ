# Model Comparison — Phase 7

Evaluated on the **validation** split of `data/splits/plantvillage_color_split.csv` (test split untouched, reserved for Phase 8 final evaluation). Same manifest, same `class_mapping.yaml`, same device (`mps`), one forward pass per model. Raw numbers: `artifacts/reports/model_comparison.json`.

| Metric | custom_cnn | efficientnet_b0 |
|---|---|---|
| Accuracy | 0.8932 | 0.9876 |
| Macro precision/recall/F1 | — / — / 0.8626 | — / — / 0.9820 |
| Checkpoint size | 1.61 MB | 16.52 MB |
| Single-image inference latency (mean of 30, `mps`) | 0.48 ms | 4.51 ms |

Per-class precision/recall/F1 and the full 38×38 confusion matrix for each model are in the JSON artifact (too large to inline here).

## Selection: EfficientNet-B0

EfficientNet-B0 wins on every accuracy-related metric by a wide margin (macro F1 0.982 vs 0.863 — the custom CNN is meaningfully weaker on several classes, not just lower on average). It is ~10x larger on disk and ~9x slower per image, but both are still far below any practical threshold for a single-image classification API (4.5ms vs a target of tens-to-hundreds of ms for a web request). Model size (16.5MB) is trivial to serve.

Given this project classifies crop disease for decision support, the accuracy/robustness gap is the deciding factor — the latency and size costs are not large enough to justify giving up ~12 points of macro F1. **EfficientNet-B0 (`artifacts/models/efficientnet_b0_best.pt`) is selected as the model the API/UI (Phase 10+) will serve.**

Caveat: this is a pilot comparison (1+1 epochs for EfficientNet-B0, 3 epochs for the custom CNN — see Phase 5/6 training logs). The gap may narrow with longer custom-CNN training, but is unlikely to close given EfficientNet-B0's ImageNet pretraining head start. Final confirmation happens against the held-out test set in Phase 8, which was not used here.
