"""Bulk-load procedure/policy markdown (or exported incident reports) into Qdrant.

    QDRANT_URL=http://localhost:6333 python scripts/ingest_docs.py knowledge/ path/to/more/docs
"""
import sys
from pathlib import Path

from vad.agent.retriever import QdrantRetriever, load_chunks

if __name__ == "__main__":
    dirs = [Path(p) for p in sys.argv[1:]] or [Path("knowledge")]
    chunks = [c for d in dirs for c in load_chunks(d)]
    QdrantRetriever().add(chunks)
    print(f"indexed {len(chunks)} chunks from {len({c.doc_id for c in chunks})} documents")
