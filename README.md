# PlantCare AI

**Plant Disease Classification using PyTorch, Computer Vision, and Deep Learning**

PlantCare AI is a research-oriented, image-based plant leaf classification project. Given an RGB photograph of a leaf, the system predicts one of the supported crop-health/disease categories. The project compares a custom convolutional neural network (CNN) trained from scratch with a pretrained CNN using transfer learning, evaluates generalization on a separate real-world dataset, and exposes the selected model through a REST API and a web interface.

> **Project status:** Planning / initial setup. No dataset audit, training run, model metric, or deployment result should be represented as completed until it has actually been executed and verified.

## 1. Objectives

1. Explain plant disease classification and the role of RGB image channels.
2. Acquire and audit PlantVillage and PlantDoc datasets.
3. Inspect and visualize examples from the available classes.
4. Build a custom CNN from scratch.
5. Build and fine-tune a pretrained CNN using transfer learning.
6. Apply training-time augmentation, including rotation, zoom/crop, and flipping.
7. Evaluate both approaches using accuracy, precision, recall, F1-score, and a confusion matrix.
8. Analyze errors, class-level performance, and cross-dataset generalization.
9. Add Grad-CAM visualization as an explainability feature where supported.
10. Serve predictions through FastAPI and a Streamlit user interface.
11. Document limitations, reproducibility, setup, usage, and potential agricultural value.

## 2. Initial scope and dataset strategy

### Primary training dataset: PlantVillage

PlantVillage is the planned primary dataset because it provides labeled leaf images across multiple crop and disease/healthy categories. Commonly reported distributions include approximately 54,000 images, 38 categories, and 14 crop species, but these figures are reference values only.

**The implementation must inspect the downloaded copy and report the actual counts.** Dataset versions, distributions, directory layouts, and licensing conditions can differ.

Sources:
- Original repository: https://github.com/spMohanty/PlantVillage-Dataset
- TensorFlow Datasets description: https://www.tensorflow.org/datasets/catalog/plant_village
- Mendeley Data: https://data.mendeley.com/datasets/tywbtsjrjv/1

### Secondary dataset: PlantDoc

PlantDoc is planned as a real-world generalization/evaluation dataset because it includes more varied photographic conditions and backgrounds than controlled-background leaf datasets.

Source:
- Repository: https://github.com/pratikkayal/PlantDoc-Dataset

The exact number of images and categories must be established from the downloaded version and documented in the dataset audit. Do not hard-code unverified counts.

### Evaluation protocol

Initial protocol:

- Use PlantVillage for training, validation, and an internal held-out test set.
- Keep PlantDoc separate for cross-dataset evaluation on compatible classes.
- Build an explicit, reviewed class mapping between datasets.
- Do not assume similarly named labels are equivalent without inspection.
- Do not merge PlantDoc test/evaluation images into training and then describe the result as independent evaluation.
- Record dataset source, version/revision, download date, license, class mapping, split seed, and checksums where practical.
- Detect exact and near duplicates before splitting where feasible. Prevent related/duplicate images from crossing splits.
- If the dataset provides an official split, inspect it before deciding whether to use it.

PlantVillage and PlantDoc taxonomies may not match. Cross-dataset metrics must clearly state which compatible classes and images were included and excluded.

## 3. Technical decisions

| Area | Decision |
|---|---|
| Language | Python |
| Python baseline | Python 3.11 recommended for a conservative compatibility baseline |
| Deep learning | PyTorch |
| Vision models | Torchvision |
| Image processing | Pillow and OpenCV |
| Data analysis | NumPy and Pandas |
| Visualization | Matplotlib and Seaborn |
| Evaluation | scikit-learn |
| Explainability | Grad-CAM implementation compatible with selected architecture |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Testing | pytest |
| Configuration | YAML |
| Experiment tracking | Optional MLflow, only if it provides clear value |
| Development | VS Code on Apple Silicon Mac M3, 8 GB unified memory |
| Local acceleration | PyTorch MPS when available and supported |
| Cloud training | Google Colab or Kaggle GPU; select based on availability and current limits |
| Workflow | Professional modular codebase from the beginning |

### Hybrid compute strategy

Use the local Mac for:
- Repository development and code review.
- Dataset inspection and lightweight preprocessing.
- Unit tests and small smoke tests.
- API and Streamlit development.
- Small-batch inference and MPS-compatible experiments.

Use a cloud GPU for:
- Larger training runs.
- Transfer-learning fine-tuning when local memory is constrained.
- Repeatable experiments and comparisons.
- Training jobs that exceed local memory or time budgets.

The same project modules and configuration should run locally and in the cloud. Device selection must be automatic/configurable (`mps`, `cuda`, or `cpu`) and must include a safe fallback. Do not assume every PyTorch operation is supported on MPS. Handle unsupported operations deliberately and document any fallback.

The Mac has 8 GB unified memory. Begin with conservative image sizes (e.g. 224 × 224), small batch sizes (e.g. 8–16), and controlled data-loader worker counts. Treat these as starting values, not immutable requirements. Monitor memory and adjust empirically.

## 4. Model experiments

### Experiment A: custom CNN

Build a readable CNN from scratch. A reasonable initial baseline may use convolution blocks with increasing channel counts (for example 32, 64, 128, 256), normalization/activation, pooling, dropout, and a classification head. Consider global average pooling to limit parameter count.

This is an initial design, not a requirement to preserve a poor architecture. Record all architecture and hyperparameter changes.

### Experiment B: transfer learning

Compare at least one pretrained image classifier. EfficientNet-B0 is the preferred initial candidate; ResNet18 and/or MobileNetV3 may be considered if compute budget and experiment value justify them.

Suggested workflow:
1. Load a supported ImageNet-pretrained model.
2. Replace the classification head with the number of training classes.
3. Initially freeze the feature extractor and train the head.
4. Unfreeze selected layers and fine-tune with a lower learning rate.
5. Compare with the custom CNN using the same data splits and evaluation protocol.

Do not claim a model is best before measuring it. Report model size, inference latency, training time, and performance where practical.

## 5. Image and data pipeline

- Verify image files and report corrupted/unreadable files.
- Inspect class counts and class imbalance.
- Inspect image dimensions, color modes, and channel behavior.
- Convert images consistently to RGB.
- Define deterministic label-to-index mappings and save them with the model.
- Keep preprocessing identical between training and inference.
- Resize/crop consistently with the selected model.
- Apply augmentation only to training data.
- Include rotation, horizontal/vertical flipping where semantically acceptable, random resized crop/zoom, and restrained color jitter.
- Avoid aggressive color changes because color can be disease-relevant.
- Use pretrained-model normalization when required by the pretrained weights. For a custom model, document the chosen normalization statistics.
- Use stratified train/validation/test splitting where appropriate, with a fixed seed and leakage checks.
- Never fit preprocessing/statistical transformations using test data.

Suggested initial split for PlantVillage: 70% train, 15% validation, 15% internal test, stratified by class. This is a starting proposal; adapt if official splits or duplicate/grouping constraints require a different strategy.

## 6. Evaluation requirements

Report, at minimum:
- Overall accuracy.
- Per-class precision, recall, and F1-score.
- Macro-averaged precision, recall, and F1-score.
- Weighted metrics where useful.
- Confusion matrix with readable class labels.
- Training and validation loss curves.
- Training and validation accuracy curves.
- Misclassified examples and error analysis.
- Class support/counts.
- Model checkpoint/configuration and reproducibility metadata.

Do not rely on accuracy alone, especially if classes are imbalanced. Do not fabricate results or use validation metrics as test metrics. The final test set should be evaluated only after model selection and tuning are complete.

For PlantDoc evaluation, report only compatible mapped classes and clearly document exclusions and mapping assumptions. Compare the PlantVillage internal test result with PlantDoc cross-dataset performance without implying they are directly equivalent tests.

## 7. Explainability and responsible use

Grad-CAM is a planned optional/advanced feature. Visualize regions that influenced the model's prediction, but do not describe a heatmap as proof of biological causation or model correctness.

The application is a screening/decision-support prototype, not a certified diagnostic system. It must:
- Display uncertainty and avoid overconfident language.
- Support an “uncertain / seek expert review” outcome using a validated threshold or calibration strategy, not an arbitrary confidence claim.
- Explain that image predictions can be wrong.
- Avoid prescribing pesticides, dosages, or treatments based only on model output.
- Encourage confirmation by an agricultural expert or extension service.
- Be tested on realistic field images before any claim of farmer readiness.

## 8. Application architecture

The API and UI must call the same reusable inference service. Do not duplicate preprocessing or model-loading logic in the API and UI.

Planned flow:

1. User uploads a JPG/JPEG/PNG image.
2. Validate file type, size, and image readability.
3. Decode and convert to RGB.
4. Apply the exact inference transform used by the selected model.
5. Load the model once at application startup where appropriate.
6. Run inference in evaluation/inference mode with gradients disabled unless Grad-CAM is requested.
7. Return top prediction, top-k probabilities, class name, and model/version metadata.
8. Optionally generate a Grad-CAM overlay.
9. Display results and limitations in Streamlit.

Suggested FastAPI endpoints:
- `GET /health` — service and model health.
- `GET /classes` — supported class names and IDs.
- `POST /predict` — image classification.
- `POST /explain` — Grad-CAM result, if implemented.

The API must return meaningful HTTP errors for invalid files and unavailable models. Do not expose filesystem paths, stack traces, or secrets to clients.

## 9. Proposed repository structure

```text
plantcare-ai/
├── configs/
│   ├── base.yaml
│   └── model.yaml
├── data/
│   ├── raw/
│   │   ├── plantvillage/
│   │   └── plantdoc/
│   ├── processed/
│   └── splits/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_visual_analysis.ipynb
├── scripts/
│   ├── download_data.py
│   └── audit_dataset.py
├── src/
│   └── plantcare/
│       ├── __init__.py
│       ├── data/
│       ├── models/
│       ├── training/
│       ├── inference/
│       └── utils/
├── api/
│   └── main.py
├── app/
│   └── streamlit_app.py
├── tests/
├── artifacts/
│   ├── models/
│   └── reports/
├── docs/
├── README.md
├── SKILLS.md
├── CLAUDE.md
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── Dockerfile
```

The exact structure may evolve if there is a clear engineering reason. Keep imports, package boundaries, and documentation consistent when changing it.

## 10. Development phases and acceptance criteria

### Phase 1 — Environment and project foundation
- Create repository and virtual environment.
- Install compatible Python/PyTorch dependencies.
- Verify Python, Torch, Torchvision, and MPS/CUDA/CPU device selection.
- Establish project structure and configuration.
- Document data sources and licenses.
- Download and inspect both datasets.
- Generate audit reports.

**Acceptance:** environment smoke test passes; actual dataset paths, counts, classes, modes, dimensions, and corrupt files are documented; no fabricated dataset facts.

### Phase 2 — Data engineering and EDA
- Implement reusable dataset abstractions and data loaders.
- Generate class distribution and sample image grids.
- Inspect RGB channels and dimensions.
- Detect duplicates/near duplicates.
- Define label mappings.
- Create reproducible splits and manifests.
- Implement transforms and augmentation.

**Acceptance:** data pipeline tests pass; no known split leakage; labels are deterministic; train/validation/test transforms are separated; a small batch can be loaded on CPU and the available accelerator.

### Phase 3 — Model development
- Implement custom CNN.
- Implement transfer-learning model.
- Add configurable training loop, loss, optimizer, scheduler, checkpointing, and early stopping.
- Support CPU/MPS/CUDA selection.
- Log training/validation metrics.

**Acceptance:** both models complete a small smoke-training run; checkpoints can be reloaded; training configuration and class mapping are saved.

### Phase 4 — Evaluation and explainability
- Evaluate on untouched internal test data.
- Produce classification reports and confusion matrices.
- Compare models fairly.
- Analyze errors and class-level weaknesses.
- Evaluate compatible PlantDoc classes separately.
- Implement Grad-CAM if architecture permits.

**Acceptance:** reports are generated from actual runs and include data split, class mapping, checkpoint, and configuration metadata.

### Phase 5 — API and UI
- Implement shared inference module.
- Build FastAPI endpoints.
- Build Streamlit interface.
- Add validation, errors, top-k output, and uncertainty messaging.
- Add optional Grad-CAM visualization.

**Acceptance:** API and UI make consistent predictions on the same test images; tests cover valid and invalid uploads.

### Phase 6 — Hardening and delivery
- Add tests, lint/format checks where appropriate, Docker support, and setup instructions.
- Verify clean environment installation.
- Document model limitations, dataset licenses, and reproducibility.
- Prepare final report and demonstration.

**Acceptance:** a new developer can follow the README to reproduce setup, run tests, launch the application, and understand the model's limitations.

## 11. Reproducibility

Every experiment should record:
- Random seed.
- Dataset source/version and manifest.
- Split manifest and class mapping.
- Model architecture and pretrained weights identifier.
- Image transforms.
- Hyperparameters.
- Python and package versions.
- Compute device.
- Epoch-level metrics.
- Best checkpoint selection criterion.
- Final evaluation metrics.

Save the model weights separately from metadata. A checkpoint should include or be accompanied by class names/index mapping, architecture identifier, preprocessing configuration, and training configuration.

## 12. Documentation and final deliverables

Expected final deliverables:
1. Complete modular Python source code.
2. Dataset acquisition and audit scripts.
3. Reproducible preprocessing and data split pipeline.
4. Custom CNN implementation.
5. Transfer-learning implementation.
6. Training and evaluation scripts.
7. Actual metrics, confusion matrix, and visual reports.
8. Model checkpoints and metadata (not necessarily committed to Git).
9. Grad-CAM visualization if supported.
10. FastAPI service.
11. Streamlit application.
12. Automated tests.
13. Docker configuration.
14. README and technical documentation.
15. Final project report and demonstration.

## 13. Limitations

- Controlled datasets may not represent field conditions.
- Dataset label noise and class imbalance may affect results.
- Different datasets may use different class definitions.
- A leaf image may not contain enough information to identify a disease reliably.
- Similar symptoms can occur across diseases or nutrient deficiencies.
- A high internal test score does not establish real-world agricultural reliability.
- Predictions are not a substitute for expert diagnosis.

## 14. First implementation milestone

Begin with environment verification and dataset acquisition/auditing. Do not begin model training until the dataset structure, labels, licenses, data quality, and evaluation protocol have been inspected and documented.

Useful references:
- PyTorch installation: https://pytorch.org/get-started/locally/
- PyTorch data loading: https://docs.pytorch.org/docs/stable/data.html
- Apple Silicon MPS: https://developer.apple.com/metal/pytorch/
- KaggleHub: https://github.com/Kaggle/kagglehub
