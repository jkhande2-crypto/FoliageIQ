# SPEC — Phases 1 & 2 complete (see git history and docs/dataset_card.md)

---

# SPEC — Phase 3: Dataset Audit

Source of truth: `CLAUDE.md` §4/§12, `README.md` §5/§10 Phase 2, `SKILLS.md` §4.

## Objective
Produce a reusable audit pipeline and actual, rerunnable reports (CSV + plots) of the downloaded data: counts, corrupt files, dimensions/modes, exact and near duplicates. No class mapping, splits, or model code.

## Preliminary recon (done, informs design)
- PlantVillage `raw/color`: 38 class dirs, 54,305 images total (matches the commonly-cited figure — verified against actual files, not assumed).
- PlantVillage `raw/grayscale` and `raw/segmented`: also 38 class dirs each; filenames share the same UUID stem as `color` (segmented adds a `_final_masked` suffix) — confirms the dataset card's note that the three variants are the same source images, not independent samples.
- PlantDoc: `train/` 28 class dirs / 2336 images, `test/` 27 class dirs / 236 images. Class set mismatch identified: `Tomato two spotted spider mites leaf` exists only in `train` (2 images).

## Scope (in)
- `src/plantcare/data/audit.py`: reusable scan/inspect functions (one image → record: path, class, width, height, mode, format, corrupt flag, sha256, optional dHash), plus aggregation (per-class counts, corrupt list, dimension stats, exact-duplicate groups by sha256, near-duplicate groups by dHash).
- `scripts/audit_dataset.py`: thin CLI invoking the above for both datasets, writing CSV reports + plots to `artifacts/reports/` (git-ignored).
- Full corrupt/dimension/count audit for all three PlantVillage variants (color, grayscale, segmented) and both PlantDoc splits.
- Exact (sha256) + near-duplicate (dHash, 8x8) detection computed on PlantVillage `color` only and on PlantDoc (both splits combined) — these are the sets that matter for leakage (color is the primary training variant; grayscale/segmented correspondence is already established by filename, not by re-hashing).
- Cross-variant correspondence check for PlantVillage: compare filename stems across color/grayscale/segmented per class (fast, no hashing needed) to confirm/quantify the 1:1 overlap.
- Sample image grid plot per dataset (few classes × few images) for visual inspection.
- Class distribution bar plot per dataset/variant.

## Scope (out)
- Any class mapping between PlantVillage and PlantDoc (Phase 4).
- Any splitting, preprocessing, or model code (Phase 4+).
- Perceptual near-dup hashing across *all three* PlantVillage variants (redundant given deterministic filenames — documented as a shortcut).

## Shortcut taken
`shortcut: dHash near-dup check only run on PlantVillage color + PlantDoc, not grayscale/segmented — their correspondence to color is established by filename stem instead; upgrade if filenames ever prove unreliable.`

## Acceptance criteria
1. CSV reports exist under `artifacts/reports/` with real per-image and per-class data for both datasets.
2. Corrupt/unreadable files are listed explicitly (even if the list is empty — state that, don't omit it).
3. Exact-duplicate and near-duplicate groups are reported with actual counts, not assumed to be zero.
4. Sample grid and class-distribution plots are generated as real PNG files.
5. Protected files unchanged.
6. Script is rerunnable (deterministic given the same data).
