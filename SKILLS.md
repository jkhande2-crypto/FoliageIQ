# SKILLS.md — PlantCare AI Engineering Standards

This file defines project-specific engineering standards. It is a reference for contributors and coding agents. `CLAUDE.md` is the authoritative agent instruction file.

## 1. Non-negotiable project principles

1. Preserve the approved project scope and architecture unless a documented change is approved by the user.
2. Prefer correct, testable, maintainable code over the shortest possible implementation.
3. Do not add abstractions, dependencies, services, or infrastructure without a demonstrated need.
4. Do not fabricate dataset counts, class labels, metrics, test results, or completed work.
5. Do not train or evaluate on data that leaks across splits.
6. Do not make medical/agricultural treatment claims from model predictions.
7. Keep model preprocessing consistent between training and inference.
8. Make experiments reproducible and record their configuration.
9. Verify each change with relevant tests or smoke tests.
10. Keep user data, datasets, model weights, secrets, and generated artifacts out of Git unless explicitly approved.

## 2. Language and code style

- Use Python 3.11 as the initial compatibility target unless verified dependency constraints require another version.
- Add type hints to public functions and non-trivial interfaces.
- Use clear names and small functions with one responsibility.
- Add docstrings to public modules/classes/functions where they clarify contracts or non-obvious behavior.
- Avoid giant scripts, deeply nested conditionals, hidden global state, and duplicated preprocessing.
- Use `pathlib.Path` for filesystem paths.
- Use `logging` rather than scattered debug `print()` calls in application code. Simple CLI summaries may print.
- Handle exceptions narrowly; do not silently swallow errors.
- Validate external inputs at boundaries.
- Keep configuration out of hard-coded source constants where it is expected to vary.
- Do not use mutable default arguments.
- Avoid premature abstractions and speculative extensibility.

## 3. PyTorch and computer vision standards

- Use `torch.utils.data.Dataset` and `DataLoader` for reusable data loading.
- Keep dataset metadata and label mappings deterministic.
- Keep training, validation, and test transforms separate.
- Apply stochastic augmentation only to training data.
- Convert input images consistently to RGB.
- Ensure input tensor layout and dtype are explicit.
- Use `model.train()` during training and `model.eval()` for evaluation/inference.
- Use `torch.no_grad()` or `torch.inference_mode()` for ordinary inference.
- Use gradients only where required, such as Grad-CAM.
- Move model and tensors to the selected device consistently.
- Save enough metadata to reconstruct inference: architecture ID, class mapping, image size, normalization, and checkpoint version.
- Do not assume all operators work on MPS. Test actual operations and document fallbacks.
- Use conservative batch sizes and worker counts on the 8 GB M3.
- Use pretrained weights and their documented preprocessing conventions correctly.
- Do not apply pretrained normalization to a custom model without a deliberate, documented choice.

## 4. Data quality, splitting, and leakage

- Audit the real downloaded dataset rather than trusting online summary numbers.
- Record source URL, version/revision, retrieval date, license, and attribution.
- Inspect the actual directory layout before writing paths into code.
- Count images by class and identify corrupt/unreadable files.
- Inspect dimensions, modes, and RGB conversion.
- Detect exact duplicates and near duplicates where practical.
- Split data deterministically with a recorded seed.
- Use stratification when appropriate and possible.
- Group related samples when necessary to prevent related images crossing splits.
- Never use test data for fitting, model selection, early stopping, or hyperparameter tuning.
- Preserve official splits if they are reliable and suitable; document any alternative.
- Keep PlantDoc independent for cross-dataset evaluation unless the protocol is explicitly changed and disclosed.
- Create a reviewed class mapping between PlantVillage and PlantDoc. Never assume label equivalence from similar text alone.
- Report cross-dataset metrics only for the compatible mapped classes and clearly state exclusions.

## 5. Augmentation standards

Required initial augmentations:
- Rotation.
- Zoom/random resized crop.
- Horizontal flip.
- Vertical flip only if it is reasonable for the target image task.
- Restrained brightness/contrast/color changes where justified.

Avoid aggressive color jitter or transformations that erase disease-relevant visual signals. Visualize augmented examples before long training runs. Never augment validation or test data except deterministic resize/crop/normalization required for model input.

## 6. Model and training standards

- Implement a custom CNN baseline.
- Implement at least one pretrained transfer-learning baseline; EfficientNet-B0 is the preferred initial candidate.
- ResNet18 or MobileNetV3 may be added if there is a clear comparison benefit.
- Use the same split and evaluation protocol for fair comparisons.
- Record all hyperparameters and architecture changes.
- Save best checkpoints based on a documented validation criterion.
- Use early stopping and learning-rate scheduling only with clear, tested behavior.
- Make device selection configurable and robust across MPS, CUDA, and CPU.
- Provide a small smoke-training mode for quick verification.
- Do not commit large model checkpoints by default.
- Do not claim one architecture is superior until measured.

## 7. Evaluation and reporting

Required:
- Accuracy.
- Per-class precision, recall, and F1.
- Macro precision, recall, and F1.
- Confusion matrix.
- Training/validation curves.
- Error analysis with examples.
- Class support.
- Model comparison table.

Use the untouched internal test split for final internal evaluation. Clearly distinguish training, validation, internal test, and cross-dataset evaluation. Report the checkpoint and configuration that produced each result. Do not fabricate or manually edit metrics.

## 8. API and UI standards

- FastAPI is the planned REST API.
- Streamlit is the planned UI.
- API and UI must share one inference service.
- Load the model once per process where appropriate, not on every request.
- Validate upload type, size, and image readability.
- Convert to RGB and apply the model's exact preprocessing.
- Return structured output including predicted class, top-k probabilities, and model metadata.
- Handle invalid input and missing model artifacts with clear errors.
- Never expose secrets, local filesystem paths, or stack traces.
- Display uncertainty and the prototype's limitations.
- Do not provide pesticide or treatment prescriptions based solely on model output.

## 9. Testing standards

- Add unit tests for data transforms, label mapping, model output shape, prediction service, and API input validation.
- Add tests for corrupted/unsupported images.
- Add smoke tests for CPU and the available accelerator.
- Keep tests small and deterministic.
- Mock heavyweight model inference in API unit tests where appropriate.
- Run relevant tests after every implementation step.
- Run the full test suite before declaring a milestone complete.
- A passing import is not sufficient evidence that a training or inference path works.

## 10. Dependency and environment standards

- Use a project-local virtual environment.
- Keep PyTorch and Torchvision versions compatible.
- Avoid installing packages globally.
- Verify dependency compatibility before adding or upgrading packages.
- Pin or lock actual verified versions for reproducibility.
- Do not upgrade all packages indiscriminately.
- Keep cloud and local environments aligned through the same dependency specification.
- Do not assume internet access or GPU availability in every runtime.

## 11. Security and repository hygiene

- Never hard-code API keys, tokens, passwords, or personal paths.
- Use environment variables for secrets if required.
- Ignore virtual environments, raw data, processed datasets, checkpoints, logs, and local environment files in Git by default.
- Do not download or execute unknown scripts without inspecting their source and provenance.
- Avoid unsafe deserialization of untrusted model files.
- Validate file uploads and restrict file sizes.
- Do not overwrite user data or delete files without explicit approval.

## 12. Refactoring and simplification

- Remove dead code only after confirming it is unused.
- Consolidate duplicate logic when behavior is genuinely identical.
- Preserve public interfaces unless an approved change requires otherwise.
- Do not simplify away validation, logging, reproducibility, error handling, tests, or documentation.
- Avoid clever one-liners that reduce readability.
- Run tests before and after refactoring.
- Report meaningful code deletions and behavior-preservation evidence.

## 13. Definition of done

A task is complete only when:
1. Its acceptance criteria are met.
2. The implementation is integrated into the agreed architecture.
3. Relevant tests pass.
4. Failure cases have been considered.
5. Documentation/configuration is updated where needed.
6. No unrelated files or protected instruction files were changed.
7. The final response states what changed, what was tested, test outcomes, and any remaining limitations.
