# SPEC — Phases 1–5 complete (see git history, docs/, artifacts/reports/custom_cnn_training_log.json)

---

# SPEC — Phase 6: Transfer Learning (EfficientNet-B0)

Source of truth: `CLAUDE.md` §5/§12, `README.md` §4/§10 Phase 3, `SKILLS.md` §6.

## Objective
EfficientNet-B0 transfer learning, reusing the Phase 5 engine/checkpoint/dataset code unchanged. Two-stage training: frozen-backbone head training, then fine-tune. Same data split as the custom CNN for a fair Phase 7 comparison.

## Scope (in)
- `src/plantcare/models/transfer_learning.py`: `build_efficientnet_b0(num_classes, pretrained=True)` using `torchvision.models.efficientnet_b0` with `EfficientNet_B0_Weights.IMAGENET1K_V1`, classifier head replaced for 38 classes. `freeze_backbone`/`unfreeze_all` helpers. **If pretrained weight download fails, raise clearly — never silently fall back to random init while claiming "pretrained."**
- Register `"efficientnet_b0"` in `src/plantcare/models/factory.py`.
- Extend `engine.fit()` with an optional `initial_best_val_loss` (so stage 2 doesn't reset the "best" tracker and overwrite a better stage-1 checkpoint with a worse early stage-2 epoch) and an optional `extra_metadata` dict passed through to the checkpoint (records which weights were used, which layers were frozen/unfrozen per stage).
- `scripts/train_transfer.py`: `--smoke` mode + normal two-stage mode (reuses the same `SplitImageDataset`/manifest as Phase 5).
- Smoke test: frozen-head forward/backward on a tiny CPU subset, checkpoint round-trip.
- Real two-stage pilot run on the full split (same as Phase 5's custom CNN pilot, timed first before committing to epoch counts).

## Scope (out)
Model comparison/experiment tracking (Phase 7), final evaluation (Phase 8), Grad-CAM (Phase 9), API/UI.

## Acceptance criteria
1. Pretrained weights load from `torchvision`; failure path raises, doesn't silently train from random init.
2. Checkpoint records `pretrained_weights` identifier and which stage/layers were frozen.
3. Stage 2 checkpoint is only overwritten when it's actually better than stage 1's best (not reset per stage).
4. Real pilot metrics recorded, not fabricated.
5. Protected files unchanged.
