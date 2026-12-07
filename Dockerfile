# Single image for both services (CLAUDE.md §9's module boundaries are
# unaffected - this just packages the already-separate api/ and app/
# entrypoints together; docker-compose.yml picks which one each container
# runs). CPU-only: no Apple MPS inside a standard Linux container, see
# docs/docker.md.
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY configs/ configs/

ENV PYTHONPATH=/app/src

EXPOSE 8000 8501

CMD ["uvicorn", "plantcare.api.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
