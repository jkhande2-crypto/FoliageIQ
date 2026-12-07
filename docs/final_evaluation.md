# Final Evaluation — Phase 8

Model: EfficientNet-B0 (`artifacts/models/efficientnet_b0_best.pt`), the Phase 7-selected model. Raw numbers: `artifacts/reports/final_test_evaluation.json`, `artifacts/reports/plantdoc_cross_eval.json`.

## A. PlantVillage held-out test split (first and only use)

8,138 images, untouched since the Phase 4 split was created. Used here once, for reporting — not for any further tuning or model selection.

- **Accuracy: 99.04%** | **Macro F1: 0.9859**
- Weakest class: `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (F1 0.882, precision 0.806) — the model over-predicts this class for some other corn diseases, consistent with it being a visually subtle leaf-spot pattern.
- 25 misclassified examples sampled with path/true/predicted/confidence in the JSON artifact for manual error review.
- Full 38×38 confusion matrix and all 38 per-class precision/recall/F1 values are in the JSON artifact.

## B. PlantDoc cross-dataset evaluation (28 compatible classes only)

**Accuracy: 16.5%** (236 images, 28 classes).

This is expected, not a bug: PlantVillage images are lab-controlled (uniform background, single leaf, consistent lighting), while PlantDoc images are real-world photos (cluttered backgrounds, multiple leaves, variable lighting/angle) — a substantial domain shift that a model trained only on PlantVillage is not equipped to generalize across. This gap is exactly why CLAUDE.md requires PlantDoc as an *independent* evaluation set rather than additional training data: it exposes a real limitation rather than hiding it.

**Excluded from this comparison** (10 of the 38 PlantVillage classes, no reviewed PlantDoc equivalent — see `configs/class_mapping.yaml`):
`Apple___Black_rot`, `Cherry_(including_sour)___Powdery_mildew`, `Corn_(maize)___healthy`, `Grape___Esca_(Black_Measles)`, `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`, `Orange___Haunglongbing_(Citrus_greening)`, `Peach___Bacterial_spot`, `Potato___healthy`, `Strawberry___Leaf_scorch`, `Tomato___Target_Spot`.

Predictions that land on an excluded (unmapped) PlantVillage class are scored as incorrect under an explicit `unmapped_prediction` bucket in the confusion matrix — never dropped or silently excluded from the denominator.

Per CLAUDE.md §4, several of the 28 class mappings used here carry only `medium` or `low-medium` confidence (documented per-class in `configs/class_mapping.yaml`, e.g. every "healthy" mapping is a pattern inference, not a confirmed label equivalence) — this further limits how much weight the 16.5% figure alone should carry; see the per-class confusion matrix in the JSON artifact before drawing conclusions about any single disease class.

## Implication for the product

The model is highly reliable within the PlantVillage domain (lab-style photos) but should **not** be presented as reliable on arbitrary real-world field photos without further work (e.g. fine-tuning on PlantDoc-style images, data augmentation closer to field conditions, or explicit user guidance on photo-taking conditions). This is documented here rather than discovered later, consistent with CLAUDE.md §8's "prototype, not certified diagnostic system" framing.
