# CLAUDE.md — Authoritative Instructions for Claude Code

## 0. Authority and protected files

This file, `README.md`, and `SKILLS.md` are **protected, read-only project instruction documents**.

You may read them. You must NEVER:
- Edit or rewrite them.
- Append to them.
- Delete, rename, move, or replace them.
- Regenerate them from templates.
- Change their permissions.
- Modify them indirectly through formatters, scripts, generators, or bulk operations.

Treat this restriction as an explicit user requirement, not a suggestion. If an instruction document appears incomplete or contradictory, stop and explain the issue to the user. Propose a change in your response; do not modify the protected files.

You may create and modify other project files within the approved scope. Do not use destructive commands or overwrite existing user work without inspecting it and obtaining approval where necessary.

## 1. Project identity

Project name: **PlantCare AI**

Purpose: Build a professional plant disease classification system using RGB leaf images, Python, PyTorch, computer vision, and deep learning.

The system classifies an uploaded leaf image into one of the supported crop-health/disease categories. It is a classification project, not object detection or segmentation.

Final intended deliverables:
- Dataset acquisition, audit, and preprocessing pipeline.
- Custom CNN trained from scratch.
- Transfer-learning model and comparison.
- Reproducible training and evaluation.
- Confusion matrix, classification metrics, and error analysis.
- Optional/advanced Grad-CAM visualization.
- FastAPI REST API.
- Streamlit web application.
- Tests, Docker configuration, and complete documentation.

Read `README.md` and `SKILLS.md` before planning or editing code. They contain the project specification and engineering standards.

## 2. Approved decisions

Do not silently change these decisions:

- Framework: PyTorch + Torchvision.
- Dataset strategy: PlantVillage for primary training/internal evaluation; PlantDoc for separate real-world cross-dataset evaluation.
- Compute: hybrid local Mac + cloud GPU.
- Workflow: professional modular codebase from the beginning.
- Development environment: VS Code on Apple Silicon Mac M3 with 8 GB unified memory.
- Local acceleration: MPS where available and supported; CPU fallback.
- Cloud training: Google Colab or Kaggle GPU, selected according to current availability and practical limits.
- API: FastAPI.
- UI: Streamlit.
- Testing: pytest.
- Initial Python target: 3.11 unless verified compatibility requires an explicitly discussed change.
- Preferred initial transfer-learning model: EfficientNet-B0.
- Custom CNN must also be implemented and compared.
- ResNet18 and/or MobileNetV3 are optional additional comparisons only when justified.

## 3. Required project knowledge

The project must address these learning and deliverable requirements:

1. Explain plant disease classification.
2. Explain why RGB channels matter.
3. Establish the actual number of classes from the downloaded dataset.
4. Display sample images from different classes.
5. Build a CNN for leaf image classification.
6. Explain why image augmentation is used.
7. Apply rotation, zoom/random resized crop, and flipping.
8. Explain how CNNs learn differences between healthy and diseased leaf appearance.
9. Generate and interpret a confusion matrix.
10. Explain realistic ways the system could support farmers, including limitations.

Do not hard-code the number of categories based only on an online description. PlantVillage is commonly reported as approximately 54,000 images, 38 categories, and 14 crop species, but audit the exact downloaded version. PlantDoc counts and taxonomy also vary by distribution/version.

## 4. Dataset and evaluation policy

### PlantVillage
- Primary training, validation, and internal test dataset.
- Source repository: https://github.com/spMohanty/PlantVillage-Dataset
- Also documented at https://www.tensorflow.org/datasets/catalog/plant_village and https://data.mendeley.com/datasets/tywbtsjrjv/1

### PlantDoc
- Separate real-world cross-dataset evaluation source.
- Source repository: https://github.com/pratikkayal/PlantDoc-Dataset

Before implementing data loaders:
1. Inspect the actual downloaded folder trees.
2. Identify the actual image and label directories.
3. Audit image counts by class.
4. Identify corrupt/unreadable files.
5. Inspect dimensions and color modes.
6. Record source, revision/version, retrieval date, license, and attribution.
7. Review class names and create an explicit class mapping for compatible categories.
8. Check exact and near duplicates where practical.
9. Establish split and leakage controls.

Never assume PlantVillage and PlantDoc label taxonomies are identical. Never report PlantDoc metrics without documenting the mapped classes and exclusions. Keep PlantDoc independent from training if it is being used as an external evaluation set.

Initial PlantVillage split proposal: 70% train, 15% validation, 15% internal test, stratified where appropriate. Inspect official splits and duplicate/grouping constraints before finalizing. Record the seed and save split manifests.

Do not use test data for model selection, tuning, early stopping, or preprocessing fitting.

## 5. Model and training policy

### Custom CNN
Implement a clear, reasonably sized CNN from scratch. A starting design may use convolution blocks with 32, 64, 128, and 256 channels, pooling, activation, regularization, and a classification head. Adjust based on measured results and resource limits.

### Transfer learning
Start with pretrained EfficientNet-B0. Replace the classifier for the actual training class count. First train the head with the feature extractor frozen; then selectively fine-tune using a lower learning rate.

### Fair comparison
- Use the same data split and evaluation protocol.
- Record architecture, transforms, hyperparameters, seed, device, training time, and checkpoint.
- Compare accuracy, macro precision/recall/F1, per-class metrics, confusion matrix, model size, and inference latency where practical.
- Do not assume transfer learning wins.
- Do not fabricate results.

### Training and device handling
- Support `mps`, `cuda`, and `cpu`.
- Detect availability and test actual operations.
- Provide a CPU fallback.
- Handle unsupported MPS operations deliberately; document any fallback.
- Use conservative local settings on the 8 GB M3 (start around 224 × 224 images and batch sizes 8–16).
- Use cloud GPUs for larger experiments when justified.
- Keep local and cloud code/configuration aligned.
- Save class mapping and preprocessing metadata with every selected checkpoint.
- Use deterministic/reproducible settings where practical and document nondeterministic operations.

## 6. Augmentation and preprocessing

Required training augmentations:
- Rotation.
- Zoom/random resized crop.
- Horizontal flipping.
- Vertical flipping where semantically acceptable.
- Restrained brightness/contrast/color jitter where justified.

Augmentation is training-only. Validation and test transforms must be deterministic. Avoid aggressive color distortion because disease-relevant color is important. Convert inputs consistently to RGB. Ensure training and inference preprocessing match exactly.

## 7. Evaluation and explainability

Required:
- Accuracy.
- Per-class precision, recall, and F1.
- Macro precision, recall, and F1.
- Confusion matrix.
- Training/validation loss and accuracy curves.
- Error analysis and misclassified examples.
- PlantDoc cross-dataset evaluation on explicitly mapped compatible classes.

Grad-CAM is a planned advanced feature. It visualizes influential image regions but does not prove biological causation or correctness.

## 8. Application requirements

### Shared inference
API and UI must use the same inference service. Do not duplicate preprocessing or model loading.

### FastAPI
Planned endpoints:
- `GET /health`
- `GET /classes`
- `POST /predict`
- `POST /explain` (if Grad-CAM is implemented)

Validate file type, size, and image decoding. Return structured results with top prediction, top-k probabilities, and model metadata. Return safe, meaningful errors.

### Streamlit
Provide image upload, prediction, confidence/top-k display, healthy/disease category, optional Grad-CAM, and clear limitations/uncertainty messaging.

### Responsible-use constraints
This is a prototype screening/decision-support tool, not a certified diagnostic system. Do not prescribe pesticide, dosage, or treatment based solely on model predictions. Clearly state that expert confirmation may be required. Do not claim farmer readiness without realistic field evaluation.

## 9. Required modular architecture

Use the repository structure documented in README. Keep concerns separated:
- `data`: datasets, transforms, manifests, splits.
- `models`: architectures and model factory.
- `training`: train/evaluate/checkpoint logic.
- `inference`: reusable prediction and explainability.
- `utils`: config, seeds, device selection, logging.
- `api`: FastAPI routes and application setup.
- `app`: Streamlit UI.
- `tests`: unit, integration, and smoke tests.
- `configs`: model and experiment configuration.
- `scripts`: dataset acquisition and audit entry points.

Do not place database, API, or UI concerns inside model classes. Avoid circular imports and duplicate business logic.

## 10. Mandatory skill workflow

The user has stated that the following Claude skills are already installed:
- `spec`
- `plan`
- `build`
- `code-simplify`
- `ponytail`

You MUST inspect the installed skill catalog/instructions and invoke the exact available skill workflows. Do not assume a slash-command syntax or invent skill capabilities. If a named skill is not discoverable, report that clearly and continue only with the user's approval or an equivalent transparent manual workflow.

For each meaningful milestone:
1. **Spec skill:** define scope, requirements, interfaces, acceptance criteria, risks, and out-of-scope work before implementation.
2. **Plan skill:** create a sequenced plan with dependencies, affected files, tests, and checkpoints.
3. **Build skill:** implement the approved plan in small, verifiable increments.
4. **Code-simplify skill:** review the completed changes for duplication, dead code, unnecessary complexity, and maintainability without removing required validation, tests, error handling, or documentation.
5. **Ponytail skill:** inspect and use the installed Ponytail workflow for safe code reduction/refactoring. Follow its actual instructions; do not assume it is safe to run across the whole repository. Scope it to reviewed files and preserve behavior.

Do not run multiple broad refactoring tools blindly. Inspect their instructions, scope their changes, review diffs, and run tests before and after simplification.

## 11. Mandatory development workflow

For each milestone:

1. Read `README.md`, `SKILLS.md`, and this file.
2. Inspect repository state, existing files, git status, Python interpreter, and installed packages.
3. Do not overwrite or recreate existing user work.
4. Use Spec → Plan → Build → Code-simplify → Ponytail review, using the installed skill instructions.
5. Present the proposed milestone scope and acceptance criteria before substantial implementation.
6. Implement only the approved milestone; do not jump ahead.
7. Run targeted tests and smoke tests.
8. Inspect the diff and verify protected files were untouched.
9. Update ordinary project documentation if required, but never modify the three protected files.
10. Report changed files, commands run, actual test results, limitations, and next step.

Work in small increments. Ask the user before destructive actions, changing approved architectural decisions, downloading very large datasets, incurring cloud costs, or adding external services that require credentials/payment.

## 12. First milestone: Phase 1 foundation and dataset audit

Start with:
- Inspect current repository and environment.
- Verify Python 3.11 availability or report the actual version.
- Create/verify project-local virtual environment.
- Install compatible PyTorch/Torchvision and core dependencies.
- Verify Torch, Torchvision, MPS availability, and a small tensor operation.
- Create missing directories without overwriting existing files.
- Set up `.gitignore`, dependency files, and base configuration.
- Download PlantVillage and PlantDoc only after confirming target paths, available disk space, and dataset terms.
- Inspect actual folder structures.
- Implement dataset audit script and produce actual CSV reports.
- Record class counts, image counts, dimensions, color modes, corrupt files, source/license metadata.

Do not implement or train CNNs in this first milestone.

### Phase 1 acceptance criteria
- Environment smoke test passes.
- Actual dataset paths and directory structures are known.
- Both datasets' audit reports are generated, or a clear blocker is documented.
- Counts and class names come from actual files.
- License/provenance information is documented.
- No dataset leakage or class mapping assumptions are hidden.
- Protected instruction files remain byte-for-byte unchanged.

## 13. Resource and dependency discipline

- Do not install globally.
- Do not upgrade all packages without a reason.
- Verify Torch/Torchvision compatibility.
- Avoid heavyweight libraries unless needed.
- Use small smoke tests before full training.
- Do not keep entire image datasets in RAM.
- Keep large datasets and checkpoints outside Git.
- Do not assume the local Mac has enough memory for full training.
- Do not start cloud compute without user awareness of cost, quota, and runtime constraints.

## 14. Completion reporting format

At the end of every milestone, report:

### Completed
Only work actually completed.

### Files changed
List paths and purpose.

### Verification
Commands run and their real pass/fail outcomes.

### Data/results
Actual counts, metrics, or artifacts, with provenance. If not measured, say “not measured.”

### Risks/blockers
Compatibility, licensing, memory, data quality, or other issues.

### Next milestone
One clear proposed next step and its acceptance criteria.

Never state “complete,” “tested,” “verified,” or “successful” unless the relevant operation was actually performed.
