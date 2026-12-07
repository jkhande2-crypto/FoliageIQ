# SPEC — Phases 1–4 complete (see git history, docs/, configs/class_mapping.yaml)

---

# SPEC — Phase 5: Custom CNN + Training Engine

Source of truth: `CLAUDE.md` §5/§12, `README.md` §4/§10 Phase 3, `SKILLS.md` §6.

## Objective
Implement a custom CNN, a reusable training engine (shared with the Phase 6 transfer-learning model), checkpointing with full metadata, and run a smoke test + a short recorded pilot experiment on local MPS hardware.

## Scope (in)
- `src/plantcare/data/datasets.py`: `Dataset` reading `data/splits/plantvillage_color_split.csv`, applying train/eval transforms by split.
- `src/plantcare/models/custom_cnn.py`: conv blocks 32→64→128→256, batchnorm, ReLU, pooling, dropout, global-average-pool head, configurable `num_classes`.
- `src/plantcare/models/factory.py`: name→model registry (`"custom_cnn"` now; `"efficientnet_b0"` added in Phase 6 — this is the architecture point already required by CLAUDE.md's repo layout, not speculative).
- `src/plantcare/training/engine.py`: `train_one_epoch`, `evaluate`, `fit` (early stopping, best-checkpoint selection), using `plantcare.utils.device.select_device`.
- `src/plantcare/training/metrics.py`: loss/accuracy tracking per epoch.
- `src/plantcare/training/checkpoints.py`: save/load with architecture id, class mapping, image size, normalization stats, epoch, optimizer state.
- `scripts/train.py`: thin CLI with a `--smoke` flag (tiny subset, 1 epoch, CPU-safe) and a normal mode (full split, configurable epochs).
- Smoke test proving the full pipeline round-trips (train → checkpoint → reload → predict).
- One short, honestly-reported pilot run on the real split (few epochs, conservative batch size) — a baseline experiment, not the final tuned model (that's Phase 7/8).

## Scope (out)
Transfer learning (Phase 6), final evaluation/Grad-CAM (Phase 8/9), API/UI.

## Hardware note
8 GB M3, local MPS. Per CLAUDE.md §13/§7: smoke test first, then a time-boxed pilot; if a full multi-epoch run proves too slow locally, a Colab/Kaggle entry point is prepared instead of forcing it through on the Mac.

## Acceptance criteria
1. Smoke test passes: tiny subset trains 1 epoch, checkpoint saves and reloads, reloaded model's prediction matches pre-save prediction on the same input.
2. Pilot run produces real per-epoch loss/accuracy (train+val), saved checkpoint, and a recorded experiment log — no fabricated numbers.
3. Checkpoint contains class mapping + preprocessing metadata sufficient to run inference without the training script.
4. Tests pass for model output shape, checkpoint round-trip, and one engine epoch on synthetic data.
5. Protected files unchanged.
