# Dataset Card — Phase 2 Acquisition

Raw data lives in `data/raw/` (git-ignored, not committed). This records what was actually downloaded, not published summary figures.

## PlantVillage

- Source: https://github.com/spMohanty/PlantVillage-Dataset
- Clone method: `git clone --depth 1` (shallow — commit history not needed; license/attribution content unaffected)
- Commit SHA: `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`
- Retrieval date: 2026-12-07
- Checked-out size: **4.7 GB** (GitHub API reported repo size as ~2.1 GB; that figure undercounts the actual working tree)
- Contents: `raw/color/`, `raw/grayscale/`, `raw/segmented/` (three parallel copies of the same images), plus `generated_for_paper/`, `leaf_grouping/`, `data_distribution_for_SVM/`, `scripts/`
- Git LFS: none detected (no `.gitattributes`; sample image verified as real JPEG via file-magic/Exif inspection, not an LFS pointer)
- **License: none found.** No `LICENSE*` file in the repository, no license section in `README.md` or `README_HF.md`, and the GitHub API reports `license: null`. This is the actual finding — do not assume permissive terms. Flag before any redistribution of this data or derived artifacts beyond this project's internal use.
- Attribution: repository authored by spMohanty (Sharada Mohanty et al.); cite the original PlantVillage dataset paper if publishing results.
- Actual class/image counts: not yet audited — deferred to Phase 3 (dataset audit).
- **Note on the three variants:** `raw/color/`, `raw/grayscale/`, and `raw/segmented/` must be treated as representations of potentially overlapping source images. Do not combine them as independent samples in training or evaluation. Investigate image-level duplication and potential leakage during Phase 3.

## PlantDoc

- Source: https://github.com/pratikkayal/PlantDoc-Dataset
- Clone method: `git clone --depth 1`
- Commit SHA: `5467f6012d78d1c446145d5f582da6096f852ae8`
- Retrieval date: 2026-12-07
- Checked-out size: 1.9 GB (GitHub API reported ~0.93 GB — same undercount pattern as PlantVillage)
- Contents: `train/`, `test/`, split into per-class subdirectories
- Git LFS: none detected (same verification method as above); sample leaf image (`test/grape leaf black rot/03gb.jpg`) confirmed as real JPEG
- **License: CC-BY-4.0**, confirmed two ways: GitHub API `license.spdx_id = "CC-BY-4.0"`, and an actual `LICENSE.txt` file present in the repo containing the full CC BY 4.0 legal text. Attribution to the PlantDoc authors (Singh et al., "PlantDoc: A Dataset for Visual Plant Disease Detection") is required under this license.
- Class directory counts observed: 28 class directories under `train/`, 27 under `test/` — **not identical sets**; reconciling this is deferred to Phase 3/4 (audit and class mapping), not assumed here.
- Actual image counts: not yet audited — deferred to Phase 3.

## Disk usage note
Combined checked-out size: 6.6 GB (vs. the ~3 GB estimated from GitHub's API before cloning — that API field is unreliable for repos with multiple image copies/variants). Disk free after both clones: 14 GB.

## Explicitly not done in this phase
No audit (counts, corrupt files, dimensions, duplicates), no class mapping, no splits, no preprocessing, no model code.
