# SPEC — Phases 1–3 complete (see git history, docs/dataset_card.md, docs/audit_report.md)

---

# SPEC — Phase 4: Label Taxonomy, Class Mapping, Leakage-Safe Splits

Source of truth: `CLAUDE.md` §4/§12, `README.md` §5/§10 Phase 2, `SKILLS.md` §4.

## Objective
Deterministic PlantVillage class→index mapping; an explicit, reviewed PlantVillage↔PlantDoc class mapping; leakage-safe, reproducible PlantVillage train/val/test splits; train vs. deterministic eval transforms. No model code.

## Scope (in)
1. `src/plantcare/data/class_mapping.py` + `configs/class_mapping.yaml`: deterministic PV class→index (sorted class dir names, 38 classes); explicit PV↔PlantDoc compatible-class mapping with a documented confidence/rationale per entry — **see proposal below, pending your review.**
2. `src/plantcare/data/splits.py`: group-aware stratified split for PlantVillage `color` only (per the dataset card's note — grayscale/segmented are the same source images, never used as independent samples). Groups: the 21 exact-duplicate + 24 near-duplicate groups found in Phase 3 must not cross split boundaries (treated as one unit each). 70/15/15 train/val/test, seed recorded, manifest saved to `data/splits/`.
3. `src/plantcare/data/transforms.py`: `torchvision.transforms` train pipeline (rotation, random resized crop, h-flip, restrained color jitter) vs. deterministic val/test pipeline (resize + normalize only). Vertical flip omitted — a leaf's top/bottom orientation is visually meaningful in most of these photos (unlike e.g. satellite imagery), so it's not included by default; can be added if you disagree.
4. PlantDoc is **not split** — per policy it is only ever used as an external evaluation set, never trained on, so train/test within it don't need separating by our pipeline; both existing splits will be evaluated as one combined pool (noted explicitly so this isn't a silent assumption).
5. Tests: label mapping determinism, split leakage (no duplicate-group member crosses splits), transform output shape/determinism.

## Scope (out)
Model/training code, API/UI.

## Proposed PV↔PlantDoc class mapping — NEEDS YOUR REVIEW

38 PlantVillage classes, 28 PlantDoc classes (union of its train+test). Proposed mapping below; **10 PlantVillage classes have no compatible PlantDoc class and are left unmapped** (excluded from cross-dataset eval, not forced into a wrong bucket).

| PlantVillage | → PlantDoc | Confidence / rationale |
|---|---|---|
| Apple___Apple_scab | Apple Scab Leaf | high — exact symptom match |
| Apple___Cedar_apple_rust | Apple rust leaf | medium — cedar-apple rust is *a* cause of apple leaf rust; PlantDoc's label doesn't specify cause |
| Apple___healthy | Apple leaf | medium — inferred from PlantDoc's naming pattern (`<plant> leaf` = healthy, since diseased classes carry an explicit symptom suffix); not explicitly labeled "healthy" by PlantDoc |
| Blueberry___healthy | Blueberry leaf | medium — same healthy-pattern inference |
| Cherry___healthy | Cherry leaf | medium — same healthy-pattern inference |
| Corn___Cercospora_leaf_spot Gray_leaf_spot | Corn Gray leaf spot | high |
| Corn___Common_rust_ | Corn rust leaf | high |
| Corn___Northern_Leaf_Blight | Corn leaf blight | medium — "Northern" specificity lost; PlantDoc doesn't distinguish blight subtypes |
| Grape___Black_rot | grape leaf black rot | high |
| Grape___healthy | grape leaf | medium — healthy-pattern inference |
| Peach___healthy | Peach leaf | medium — healthy-pattern inference |
| Pepper,_bell___Bacterial_spot | Bell_pepper leaf spot | low-medium — "leaf spot" is a generic symptom name, not confirmed bacterial-spot-specific |
| Pepper,_bell___healthy | Bell_pepper leaf | medium — healthy-pattern inference |
| Potato___Early_blight | Potato leaf early blight | high |
| Potato___Late_blight | Potato leaf late blight | high |
| Raspberry___healthy | Raspberry leaf | medium — healthy-pattern inference |
| Soybean___healthy | Soyabean leaf | medium — healthy-pattern inference (note PlantDoc's spelling "Soyabean") |
| Squash___Powdery_mildew | Squash Powdery mildew leaf | high |
| Strawberry___healthy | Strawberry leaf | medium — healthy-pattern inference |
| Tomato___Bacterial_spot | Tomato leaf bacterial spot | high |
| Tomato___Early_blight | Tomato Early blight leaf | high |
| Tomato___Late_blight | Tomato leaf late blight | high |
| Tomato___Leaf_Mold | Tomato mold leaf | high |
| Tomato___Septoria_leaf_spot | Tomato Septoria leaf spot | high |
| Tomato___Spider_mites Two-spotted_spider_mite | Tomato two spotted spider mites leaf | high |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | Tomato leaf yellow virus | high |
| Tomato___Tomato_mosaic_virus | Tomato leaf mosaic virus | high |
| Tomato___healthy | Tomato leaf | medium — healthy-pattern inference |

**Unmapped PlantVillage classes (no PlantDoc equivalent exists):** `Apple___Black_rot`, `Cherry___Powdery_mildew`, `Corn___healthy`, `Grape___Esca_(Black_Measles)`, `Grape___Leaf_blight_(Isariopsis_Leaf_Spot)`, `Orange___Haunglongbing_(Citrus_greening)`, `Peach___Bacterial_spot`, `Potato___healthy`, `Strawberry___Leaf_scorch`, `Tomato___Target_Spot`.

**Risk flagged:** 15 of 28 mappings rest on the "healthy-pattern" or "generic-symptom" inference rather than an exact PlantDoc label match. These are reasonable but not certain — e.g. `Bell_pepper leaf spot` could in principle cover a different pathogen than bacterial spot. If you want any of these demoted to "unmapped" instead, say which.

**Known data-quality caveats carried over from Phase 3 audit, affecting this mapping:** PlantDoc's exact-duplicate pair spans `Potato leaf early blight`/`Potato leaf late blight` — one image is mislabeled in one of those two classes; not resolved here, flagged for anyone using those two classes downstream.

## Acceptance criteria
1. Class mapping YAML is deterministic, reviewed (per above), and saved with rationale.
2. Split manifest shows no duplicate-group member split across train/val/test.
3. Split respects 70/15/15 approximately (duplicate grouping may shift exact ratios slightly — documented, not hidden).
4. Transforms are unit-tested for correct train/eval behavior split.
5. Protected files unchanged.
