# ---------------------------------------------------------------------------
# Stage 1: builder — install Python dependencies
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools required by some Python packages (e.g. faiss-cpu)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---------------------------------------------------------------------------
# Stage 2: runtime — lean production image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Security: run as a non-root user
RUN groupadd --gid 1000 appgroup \
    && useradd --uid 1000 --gid appgroup --no-create-home appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source files
COPY app.py config.py logging_config.py metrics.py middleware.py ./
COPY templates/ ./templates/

# Copy the pre-built FAISS index (baked into the image at build time)
COPY faiss_index/ ./faiss_index/

# Set FAISS path to the absolute container path
ENV FAISS_INDEX_PATH=/app/faiss_index \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

USER appuser

# Single worker: FAISS in-memory index is not safe to share across forked processes.
# Scale by adding more pods (Kubernetes HPA) rather than more in-process workers.
CMD ["uvicorn", "app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--loop", "uvloop", \
     "--log-level", "warning"]
