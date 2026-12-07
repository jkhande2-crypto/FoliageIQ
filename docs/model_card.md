# Model Card — `efficientnet_b0_best.pt`

This is the model served by both the API and the Streamlit UI. The custom
CNN baseline is documented for comparison but not served
(see [model_comparison.md](model_comparison.md) for why).

## Intended use

Decision-support screening for 38 PlantVillage crop-health categories from
a single RGB leaf photo. **Prototype, not a certified diagnostic tool**
(CLAUDE.md §8): intended to help a user form a hypothesis, not to replace
an agronomist's confirmation, and never to recommend a specific pesticide,
product, or dosage.

## Architecture

EfficientNet-B0, ImageNet-pretrained (`EfficientNet_B0_Weights.IMAGENET1K_V1`),
classifier head replaced for 38 classes (~4.06M trainable/total parameters
after replacement). Trained in two stages:

1. **Head-only**: backbone frozen, only the replaced classifier trained, `lr=1e-3`.
2. **Fine-tune**: backbone unfrozen, trained end-to-end at `lr=1e-4`, continuing from stage 1's weights (not from scratch).

See [experiments.md](experiments.md) for the exact run and
`artifacts/reports/efficientnet_b0_training_log.json` for per-epoch
loss/accuracy.

## Training data

PlantVillage `color` variant only (54,305 images, 38 classes, 14 crop
species - see [dataset_card.md](dataset_card.md) and
[audit_report.md](audit_report.md) for full provenance/audit). Split
70/15/15 train/val/test, leakage-safe (duplicate-image groups never cross a
split boundary), seed 42 (`src/plantcare/data/splits.py`). Preprocessing:
`RandomResizedCrop(224, scale=(0.8,1.0))`, `RandomRotation(15)`,
`RandomHorizontalFlip`, restrained `ColorJitter`, ImageNet
normalization - deterministic `Resize`+`CenterCrop` for val/test
(`src/plantcare/data/transforms.py`).

## Evaluation

- **Validation split** (model-selection comparison against the custom
  CNN): accuracy 98.76%, macro F1 0.982 - see
  [model_comparison.md](model_comparison.md).
- **Held-out test split, used once** (8,138 images): accuracy 99.04%,
  macro F1 0.986. Weakest class:
  `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` (F1 0.882).
- **PlantDoc cross-dataset evaluation** (real-world photos, 28 compatible
  classes, 236 images): accuracy **16.5%** - a large, expected domain gap
  (lab photos vs. field photos), documented rather than hidden.
- Full confusion matrices and per-class metrics:
  [final_evaluation.md](final_evaluation.md) and the underlying JSON in
  `artifacts/reports/`.

## Limitations

- **Domain gap**: reliable on PlantVillage-style lab photos; not validated
  for real-world field photos (uncontrolled background, lighting, multiple
  leaves) - the PlantDoc result above is the direct evidence.
- **Grad-CAM is not causal evidence** (CLAUDE.md §7,
  [explainability.md](explainability.md)): it shows which image regions
  influenced the model's output, not that the model's reasoning or the
  presence of disease is correct.
- **License**: PlantVillage's upstream repository has no license file
  (see [dataset_card.md](dataset_card.md)) - this model is for this
  project's internal/educational use; do not assume redistribution rights.
- **10 of 38 classes have no reviewed PlantDoc mapping** and were excluded
  from the cross-dataset evaluation entirely (listed in
  [final_evaluation.md](final_evaluation.md)).
- Not evaluated on crops/diseases outside these 38 categories, multi-leaf
  images, or non-leaf plant parts.

## Responsible use

Never presents or infers a specific pesticide, product, or dosage
(`tests/unit/test_disease_guidance.py` checks for this across all 38
guidance entries). The UI states that expert confirmation may be needed
and that this is a prototype. No farmer-readiness claim is made without
field evaluation, which has not been performed.
