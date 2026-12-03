"""FastAPI service: upload a video, get a classification and (for anomalies) an incident report.

    CHECKPOINT=runs/r3d18/best.pt uvicorn vad.api:app --port 8000
"""
from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .agent.graph import IncidentAgent
from .agent.llm import llm_from_env
from .agent.retriever import InMemoryRetriever, QdrantRetriever

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}

app = FastAPI(title="Video Anomaly Detection", version="0.1.0")


@lru_cache(maxsize=1)
def get_agent() -> IncidentAgent:
    from .classifier import CNNClassifier

    ckpt = os.environ.get("CHECKPOINT")
    if not ckpt:
        raise RuntimeError("set CHECKPOINT to a trained model (see README)")
    retriever = QdrantRetriever() if os.environ.get("QDRANT_URL") else InMemoryRetriever()
    return IncidentAgent(CNNClassifier(ckpt), retriever, llm_from_env())


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(video: UploadFile = File(...), camera_id: str = Form("unknown")) -> dict:
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(status_code=415, detail=f"unsupported file type {suffix!r}")
    data = await video.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="video too large")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    try:
        state = get_agent().run(path, camera_id)
    except OSError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        os.unlink(path)
    pred, report = state["prediction"], state.get("report")
    return {
        "label": pred.label,
        "confidence": pred.confidence,
        "segments": [s.__dict__ for s in pred.segments],
        "report": report.to_dict() if report else None,
        "report_markdown": report.to_markdown() if report else None,
        "validation_problems": state.get("problems", []),
    }
