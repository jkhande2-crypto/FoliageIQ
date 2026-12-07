# SPEC — Phase 1: Environment & Project Foundation (complete, see git history)

See `docs/dataset_card.md` for Phase 2 provenance details.

---

# SPEC — Phase 2: Dataset Acquisition

Source of truth: `CLAUDE.md` §4/§12, `README.md` §2/§10.

## Objective
Acquire PlantVillage and PlantDoc into `data/raw/`, record provenance. No audit, no preprocessing, no model code.

## Scope (in)
- Shallow `git clone --depth 1` of both repos (no Git LFS in either — verified via `.gitattributes` absence and file-magic check on a sample image; depth-1 clone does not affect license/attribution content).
- Disk space re-checked immediately before and after each clone, not assumed from GitHub's API `size` field (that field proved unreliable — see Findings below).
- Record provenance in `docs/dataset_card.md`: source URL, exact commit SHA, retrieval date, license evidence actually found in the repo (file presence/absence, text found), attribution.
- `data/raw/` is already excluded via `.gitignore` (`data/raw/` line, confirmed present from Phase 1) — verified with `git check-ignore` before any clone.
- On download failure or insufficient disk space: stop immediately, leave any partial clone directory in place (do not delete), do not substitute another source, and report the exact state to the user.

## Scope (out)
- Dataset audit script (counts, corrupt files, dimensions, duplicates) — next milestone.
- Any class mapping, splits, preprocessing, or model/training code.

## Findings so far (PlantVillage — already cloned; see note on timing below)
- Commit: `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a`, retrieved 2026-12-07.
- No Git LFS; sample JPEG verified as real image data (file-magic + Exif header), not an LFS pointer.
- **GitHub API `size` field is unreliable**: reported ~2.1 GB, actual checked-out tree is 4.7 GB (repo contains `raw/color`, `raw/grayscale`, `raw/segmented` as three parallel full copies, plus extra generated/paper assets). Disk-space checks for PlantDoc will not rely on the API figure.
- **No license found**: no `LICENSE*` file in the repo, no license section in `README.md`/`README_HF.md`, and GitHub API reports `license: null`. This is recorded as the actual finding — "no explicit license identified" — not assumed-permissive.
- Disk free after this clone: 16 GB (was 22 GB before Phase 2, 20 GB mid-clone).

## Timing note
The PlantVillage clone was already running in the background when the user's review/approval-gate message arrived (it had been started under the original, less strict instruction). It completed on its own; no new action was taken on it after the stricter review request. **PlantDoc has not been cloned** — holding for explicit approval per the user's request, now that this spec reflects the actual findings above.

## Acceptance criteria
1. `data/raw/plantvillage/` (done) and `data/raw/plantdoc/` (pending approval) contain cloned content; both confirmed git-ignored.
2. `docs/dataset_card.md` records source, commit SHA, retrieval date, and actual license evidence for each dataset.
3. No credentials used; no cost incurred.
4. Protected files unchanged (byte-count verified).
5. Any failure stops safely without deleting existing data.
