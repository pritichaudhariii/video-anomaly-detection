FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY vad ./vad
COPY knowledge ./knowledge
RUN pip install ".[agent,qdrant,api]"
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
# mount a trained checkpoint, e.g. -v $PWD/runs:/app/runs -e CHECKPOINT=/app/runs/r3d18/best.pt
CMD ["uvicorn", "vad.api:app", "--host", "0.0.0.0", "--port", "8000"]
