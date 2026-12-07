# SPEC — Phase 1: Environment & Project Foundation

Source of truth for requirements: `CLAUDE.md` §12, `README.md` §9–10. This spec only scopes the first milestone.

## Objective
Stand up a working, reproducible Python environment and base repo structure. No dataset download, no audit, no model code — those are later milestones.

## Scope (in)
- `git init` the repo (currently not a git repo).
- Project-local virtualenv (`.venv`), not global.
- Install PyTorch + Torchvision (CPU/MPS build for Apple Silicon) + core deps: numpy, pillow, pyyaml.
- Smoke test: import torch/torchvision, confirm version, confirm `torch.backends.mps.is_available()`, run one tiny tensor op on MPS (with CPU fallback path if unsupported) and on CPU.
- Create directories per README §9 that don't already exist: `configs/`, `data/raw/{plantvillage,plantdoc}`, `data/processed/`, `data/splits/`, `scripts/`, `src/plantcare/{data,models,training,inference,utils}`, `api/`, `app/`, `tests/`, `artifacts/{models,reports}`, `docs/`.
- `.gitignore` (venv, data, checkpoints, caches, `.env`).
- `requirements.txt` (loose) + `requirements-lock.txt` (pinned, generated via `pip freeze` after install).
- Minimal `configs/base.yaml` with device-selection and path settings (no dataset-specific values yet — those come in the data-audit milestone).
- `src/plantcare/__init__.py` and `src/plantcare/utils/device.py` with the device-selection smoke-test logic (cuda → mps → cpu), so the smoke test exercises real reusable code, not throwaway script logic.

## Scope (out — future milestones)
- Downloading PlantVillage/PlantDoc.
- Dataset audit script.
- Any CNN/model code.
- API/UI code.

## Decision to flag: Python version
CLAUDE.md/README specify Python 3.11 as the initial baseline "unless verified compatibility requires an explicitly discussed change." This machine has only Python 3.13.7 (no pyenv, no `python@3.11` via Homebrew — not installed). Current stable PyTorch (2.5+) supports 3.13. Proposed decision: **use Python 3.13.7 for the venv**, record this deviation explicitly in `docs/development.md` later, rather than installing a second Python via Homebrew for a 1-minor-version difference. This is a reversible, low-risk engineering choice — flagging per CLAUDE.md §11 rather than silently deciding.

## Acceptance criteria
1. `git log` shows an initial commit (only after user confirms — see below).
2. `.venv` exists, `pip list` shows torch/torchvision installed.
3. Running `python scripts/smoke_test.py` (or equivalent) prints: Python version, torch version, torchvision version, MPS availability, and the result of a tensor op on the selected device — exits 0.
4. Directory tree matches the structure above.
5. `CLAUDE.md`, `README.md`, `SKILLS.md`, `CLAUDE_MASTER_PROMPT.md` are byte-identical to before (verified by hash comparison).

## Out of approval scope (no cost/destructive actions here)
No paid services, no large downloads, no destructive git operations. Git init + first commit will be proposed to the user before running, per git-safety rules.
