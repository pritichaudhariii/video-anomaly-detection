"""Procedure / policy retrieval for the report agent.

Documents are markdown with front matter (`class`, `type`). Chunks are
filtered to the predicted class plus class-agnostic policies (`class: "*"`)
inside the store query. The in-memory backend uses feature hashing so it runs
offline; `QdrantRetriever` stores the same payloads in Qdrant for larger
document sets (see `scripts/ingest_docs.py`).
"""
from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"
_FRONT = re.compile(r"^---\n(.*?)\n---\n", re.S)


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    cls: str
    type: str


def load_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(directory.rglob("*.md")):
        raw = path.read_text()
        m = _FRONT.match(raw)
        meta = {}
        if m:
            for line in m.group(1).splitlines():
                k, _, v = line.partition(":")
                meta[k.strip()] = v.strip().strip('"')
            raw = raw[m.end():]
        for sec in re.split(r"\n(?=## )", raw):
            sec = sec.strip()
            if not sec.startswith("## "):
                continue
            heading = sec.splitlines()[0][3:].strip()
            doc_id = f"{path.parent.name}/{path.stem}"
            chunks.append(Chunk(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}#{heading}")), doc_id, meta.get("title", path.stem),
                                heading, sec, meta.get("class", "*"), meta.get("type", "doc")))
    return chunks


class _Embedder:
    def __init__(self, dim: int = 1024):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = dim
        self.vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), alternate_sign=False, norm="l2")

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.vec.transform(texts).toarray().astype(np.float32)


class InMemoryRetriever:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.embed = _Embedder()
        self.matrix = self.embed([f"{c.title} {c.section} {c.text}" for c in self.chunks])

    def search(self, query: str, cls: str, k: int = 4) -> list[tuple[Chunk, float]]:
        mask = np.array([c.cls in (cls, "*") for c in self.chunks])
        scores = np.where(mask, self.matrix @ self.embed([query])[0], -np.inf)
        order = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if np.isfinite(scores[i])]


class QdrantRetriever:
    def __init__(self, collection: str = "incident_docs", url: str | None = None, chunks: list[Chunk] | None = None):
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        self.qm = qm
        self.client = QdrantClient(url=url or os.environ.get("QDRANT_URL", "http://localhost:6333"))
        self.collection = collection
        self.embed = _Embedder()
        if not self.client.collection_exists(collection):
            self.client.create_collection(collection, vectors_config=qm.VectorParams(size=self.embed.dim, distance=qm.Distance.COSINE))
            self.client.create_payload_index(collection, "cls", qm.PayloadSchemaType.KEYWORD)
        if chunks:
            self.add(chunks)

    def add(self, chunks: list[Chunk], batch: int = 256) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            vecs = self.embed([f"{c.title} {c.section} {c.text}" for c in part])
            self.client.upsert(self.collection, points=[
                self.qm.PointStruct(id=c.id, vector=v.tolist(), payload=c.__dict__) for c, v in zip(part, vecs, strict=False)])

    def search(self, query: str, cls: str, k: int = 4) -> list[tuple[Chunk, float]]:
        qm = self.qm
        flt = qm.Filter(must=[qm.FieldCondition(key="cls", match=qm.MatchAny(any=[cls, "*"]))])
        pts = self.client.query_points(self.collection, query=self.embed([query])[0].tolist(), query_filter=flt,
                                       limit=k, with_payload=True).points
        return [(Chunk(**p.payload), float(p.score)) for p in pts]
