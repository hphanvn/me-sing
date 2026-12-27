# Stage 1: Build React + TypeScript PWA
FROM mirror.gcr.io/library/node:22-slim AS frontend-builder
WORKDIR /src/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI + Audio DSP runtime (48 kHz Karaoke Studio & 44.1 kHz Solo/Duet)
FROM mirror.gcr.io/library/python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    libsndfile1 \
    libgomp1 \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY run.py ./
COPY --from=frontend-builder /src/frontend/dist /app/frontend/dist

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
  && mkdir -p /app/data /tmp/numba_cache /tmp/matplotlib \
  && chown -R appuser:appuser /app/data /tmp/numba_cache /tmp/matplotlib

ENV HOST=0.0.0.0 \
    PORT=8000 \
    MOCK_AI=true \
    DATA_DIR=/app/data \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

USER appuser

# Pre-warm Python DSP & ONNX imports so cold-starts answer /api/health rapidly.
RUN python -c "import swift_f0, librosa, soxr, soundfile, pyloudnorm, noisereduce, backend.main"

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
