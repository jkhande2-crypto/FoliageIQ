# Docker

One image (`Dockerfile`), two services (`docker-compose.yml`): `api` (FastAPI,
port 8000) and `ui` (Streamlit, port 8501). Both run the same shared
`InferenceService` as native execution (CLAUDE.md §8) - only the entrypoint
command differs.

## Native Mac execution vs. container execution

- **Native (Mac, `.venv`)**: `select_device()` picks `mps` on Apple Silicon,
  falling back to `cpu`. This is what training and local smoke tests use.
- **Container (`python:3.11-slim`, Linux)**: there is no Apple MPS inside a
  standard Linux container, so `select_device()` falls back to `cpu`.
  Predictions are numerically identical (same weights, same preprocessing);
  only latency differs (CPU is slower than MPS for the same model).
- The Dockerfile installs the CPU-only PyTorch/Torchvision wheels
  (`--index-url https://download.pytorch.org/whl/cpu`) rather than the
  default PyPI build, since no GPU is available in the container and the
  CUDA build would otherwise be pulled in and add well over a gigabyte for
  nothing.

## Build and run

```bash
docker compose build
docker compose up
```

- `api` → http://localhost:8000 (`/health`, `/classes`, `/predict`, `/explain`)
- `ui` → http://localhost:8501

`artifacts/` (the trained checkpoints and reports - gitignored, see
CLAUDE.md §13) is mounted read-only from the host at `/app/artifacts`, not
baked into the image: build the checkpoint first per
[docs/development.md](development.md) if it doesn't exist yet.

Copy `.env.example` to `.env` to override `PLANTCARE_CHECKPOINT` (e.g. to
test with a fixture checkpoint); neither service needs a `.env` file to run
with the real trained model.

## Health checks

Both compose services define a `healthcheck` (`curl` against `/health` /
`/_stcore/health`) so `docker compose ps` and orchestrators can see
container readiness, not just that the process is running.

## Verification performed (2026-12-07)

With Docker Desktop running locally:

- `docker build -t plantcare-ai:test .` - succeeded, image size 2.14GB.
- Ran the `api` image standalone with a small fixture checkpoint (not the
  real trained model - see [development.md](development.md) for why tests
  use a fixture) mounted read-only: `GET /health` → `{"status":"ok"}`,
  `GET /classes` → the fixture's 3 classes, `POST /predict` with a real
  JPEG → a valid top-3 response with real measured latency
  (`"device":"cpu"`, confirming the Linux-container CPU fallback above).
- Ran the `ui` image the same way: `GET /_stcore/health` → 200, homepage →
  200.
- Removed the test containers and the test image afterward; did not touch
  the real trained checkpoint or any other model artifact, and did not
  affect any other container already running on the host.

**Known inefficiency** (pre-existing, not introduced by Docker): building
the EfficientNet-B0 architecture before loading a checkpoint's weights
defaults to downloading ImageNet-pretrained weights first
(`transfer_learning.build_efficientnet_b0`'s `pretrained=True` default),
even though they're immediately overwritten by the checkpoint's own
`model_state`. On the host this is normally invisible because the weights
are already cached in `~/.cache/torch`; a fresh container has no such
cache, so the first load downloads them over the network. Harmless (the
checkpoint's weights still win) but adds a few seconds and requires
internet access on first container start. Not fixed here - it's an
inference-service behavior from Phase 10/11, out of scope for the Docker
milestone.
