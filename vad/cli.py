"""CLI: classify a video and generate an incident report.

    vad report path/to/video.mp4 --checkpoint runs/r3d18/best.pt --camera lobby-02 -o report.md
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vad")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="classify a video and draft an incident report")
    r.add_argument("video")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--camera", default="unknown")
    r.add_argument("--qdrant", action="store_true", help="retrieve from Qdrant (QDRANT_URL) instead of in-memory")
    r.add_argument("--json", action="store_true")
    r.add_argument("-o", "--output")
    args = ap.parse_args(argv)

    from .agent.graph import IncidentAgent
    from .agent.llm import llm_from_env
    from .agent.retriever import InMemoryRetriever, QdrantRetriever
    from .classifier import CNNClassifier

    retriever = QdrantRetriever() if args.qdrant else InMemoryRetriever()
    agent = IncidentAgent(CNNClassifier(args.checkpoint), retriever, llm_from_env())
    state = agent.run(args.video, args.camera)
    pred, report = state["prediction"], state.get("report")
    if report is None:
        text = json.dumps({"label": pred.label, "confidence": pred.confidence}) if args.json else \
            f"No incident: classified as Normal (confidence {pred.confidence:.2f})."
    else:
        text = json.dumps(report.to_dict(), indent=2) if args.json else report.to_markdown()
    if args.output:
        open(args.output, "w").write(text)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
