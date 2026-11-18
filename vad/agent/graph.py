"""Incident-report agent as a LangGraph state machine.

    classify ──normal──> END (no report)
        │
     anomaly
        v
    retrieve ──> draft ──> validate ──ok──> END
                   ^           │
                   └─retry─────┘ (max 2 drafts, then publish flagged for review)

`draft` uses an LLM when one is configured (any OpenAI-compatible endpoint)
and a deterministic template otherwise. `validate` enforces the report
contract: required sections, every action cites a retrieved source, no
personal data. If LangGraph is not installed the same nodes run in a plain
Python loop, so behaviour is identical in tests.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any, Optional, TypedDict

from ..classifier import Classifier, Prediction
from ..labels import SEVERITY
from .report import IncidentReport, redact, validate
from .retriever import Chunk, InMemoryRetriever

MAX_DRAFTS = 2
REVIEW_THRESHOLD = float(os.environ.get("REVIEW_THRESHOLD", "0.6"))


class AgentState(TypedDict, total=False):
    video: str
    camera_id: str
    prediction: Prediction
    docs: list[Chunk]
    report: Optional[IncidentReport]
    problems: list[str]
    drafts: int
    llm_tokens: int


class IncidentAgent:
    def __init__(self, classifier: Classifier, retriever=None, llm=None):
        self.classifier = classifier
        self.retriever = retriever or InMemoryRetriever()
        self.llm = llm
        self._graph = None

    # ------------------------------------------------------------------ nodes
    def classify(self, state: AgentState) -> AgentState:
        return {"prediction": self.classifier.predict(state["video"]), "drafts": 0, "llm_tokens": 0, "report": None}

    @staticmethod
    def route_after_classify(state: AgentState) -> str:
        return "retrieve" if state["prediction"].is_anomaly else "end"

    def retrieve(self, state: AgentState) -> AgentState:
        p = state["prediction"]
        query = f"{p.label} incident response immediate actions report requirements escalation evidence"
        hits = self.retriever.search(query, p.label, k=5)
        return {"docs": [c for c, _ in hits]}

    def draft(self, state: AgentState) -> AgentState:
        p, docs = state["prediction"], state["docs"]
        if self.llm is not None:
            report, tokens = self._llm_draft(state, p, docs)
        else:
            report, tokens = self._template_draft(state, p, docs), 0
        return {"report": report, "drafts": state.get("drafts", 0) + 1, "llm_tokens": state.get("llm_tokens", 0) + tokens}

    def validate(self, state: AgentState) -> AgentState:
        report = state["report"]
        problems = validate(report)
        if problems and state["drafts"] >= MAX_DRAFTS:
            report.needs_review = True  # publish, but force a human to look at it
        return {"problems": problems, "report": report}

    @staticmethod
    def route_after_validate(state: AgentState) -> str:
        return "draft" if state["problems"] and state["drafts"] < MAX_DRAFTS else "end"

    # ---------------------------------------------------------------- drafting
    @staticmethod
    def _base(state: AgentState, p: Prediction, docs: list[Chunk]) -> dict[str, Any]:
        priority = SEVERITY.get(p.label, "P3")
        return dict(
            incident_id=f"INC-{uuid.uuid4().hex[:8].upper()}",
            camera_id=state.get("camera_id", "unknown"),
            video=os.path.basename(state["video"]),
            category=p.label,
            priority=priority,
            confidence=p.confidence,
            needs_review=p.confidence < REVIEW_THRESHOLD or priority in ("P1", "P2"),
            sources=sorted({d.doc_id for d in docs}),
            probabilities=dict(sorted(p.probabilities.items(), key=lambda kv: -kv[1])[:3]),
        )

    def _timeline(self, p: Prediction) -> list[str]:
        out = []
        for s in p.segments:
            if s.label == p.label:
                out.append(f"{s.start_s:.1f}s - {s.end_s:.1f}s: {s.label} (confidence {s.confidence:.2f})")
        return out or [f"0.0s - {p.duration_s:.1f}s: {p.label} (video-level)"]

    def _template_draft(self, state: AgentState, p: Prediction, docs: list[Chunk]) -> IncidentReport:
        peak = p.peak_segment
        when = f" between {peak.start_s:.1f}s and {peak.end_s:.1f}s" if peak else ""
        runner_up = [c for c in p.probabilities if c != p.label]
        alt = max(runner_up, key=lambda c: p.probabilities[c]) if runner_up else None
        summary = (f"The classifier detected a likely {p.label} event{when} with confidence {p.confidence:.2f}"
                   + (f" (next most likely: {alt}, {p.probabilities[alt]:.2f})" if alt else "") + ". "
                   "This report was generated automatically and must be confirmed by an operator before escalation.")
        actions = []
        for d in docs:
            if d.section.lower().startswith(("immediate actions", "priorities", "human review")):
                for line in d.text.splitlines():
                    m = re.match(r"^\s*(?:\d+\.|-)\s+(.*)", line)
                    # the escalation matrix lists every class; keep only the line for this one
                    if m and d.section.lower().startswith("priorities") and p.label not in line:
                        continue
                    if m:
                        actions.append(f"{m.group(1).strip()} [{d.doc_id}]")
        return IncidentReport(summary=summary, timeline=self._timeline(p), actions=actions[:8], **self._base(state, p, docs))

    def _llm_draft(self, state: AgentState, p: Prediction, docs: list[Chunk]) -> tuple[IncidentReport, int]:
        excerpts = "\n\n".join(f"[{d.doc_id}] {d.title} / {d.section}\n{redact(d.text)}" for d in docs)
        feedback = "\n".join(state.get("problems") or [])
        prompt = (
            f"Detection: {json.dumps({'label': p.label, 'confidence': p.confidence, 'top_probabilities': p.probabilities})}\n"
            f"Timeline: {self._timeline(p)}\n\nProcedures:\n{excerpts}\n\n"
            + (f"Your previous draft was rejected: {feedback}\n" if feedback else "")
            + 'Return JSON {"summary": str, "actions": [str]} where every action ends with the [doc_id] it comes from.'
        )
        res = self.llm.complete("You write concise, factual security incident reports. Use only the procedures given.", prompt)
        try:
            data = json.loads(res.text)
            summary, actions = redact(str(data.get("summary", ""))), [redact(str(a)) for a in data.get("actions", [])]
        except json.JSONDecodeError:
            summary, actions = "", []
        report = IncidentReport(summary=summary, timeline=self._timeline(p), actions=actions, **self._base(state, p, docs))
        return report, res.input_tokens + res.output_tokens

    # ------------------------------------------------------------------- run
    def build_graph(self):
        from langgraph.graph import END, StateGraph

        g = StateGraph(AgentState)
        g.add_node("classify", self.classify)
        g.add_node("retrieve", self.retrieve)
        g.add_node("draft", self.draft)
        g.add_node("validate", self.validate)
        g.set_entry_point("classify")
        g.add_conditional_edges("classify", self.route_after_classify, {"retrieve": "retrieve", "end": END})
        g.add_edge("retrieve", "draft")
        g.add_edge("draft", "validate")
        g.add_conditional_edges("validate", self.route_after_validate, {"draft": "draft", "end": END})
        return g.compile()

    def _run_plain(self, state: AgentState) -> AgentState:
        state.update(self.classify(state))
        if self.route_after_classify(state) == "end":
            return state
        state.update(self.retrieve(state))
        while True:
            state.update(self.draft(state))
            state.update(self.validate(state))
            if self.route_after_validate(state) == "end":
                return state

    def run(self, video: str, camera_id: str = "unknown", use_langgraph: bool | None = None) -> AgentState:
        state: AgentState = {"video": video, "camera_id": camera_id}
        if use_langgraph is None:
            try:
                import langgraph  # noqa: F401
                use_langgraph = True
            except ImportError:
                use_langgraph = False
        if use_langgraph:
            self._graph = self._graph or self.build_graph()
            return self._graph.invoke(state)
        return self._run_plain(state)
