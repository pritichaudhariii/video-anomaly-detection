"""Incident report model, PII redaction, rendering and validation."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_PII = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")),
    ("PLATE", re.compile(r"\bplate\s*(?:number|no\.?|#)?\s*[:\-]?\s*[A-Z0-9]{2,4}[- ]?[A-Z0-9]{2,4}\b", re.I)),
]


def redact(text: str) -> str:
    for label, pat in _PII:
        text = pat.sub(f"[REDACTED_{label}]", text)
    return text


@dataclass
class IncidentReport:
    incident_id: str
    camera_id: str
    video: str
    category: str
    priority: str
    confidence: float
    needs_review: bool
    summary: str
    timeline: list[str]
    actions: list[str]
    sources: list[str]
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_markdown(self) -> str:
        review = "**Needs human review** (low confidence or P1/P2)" if self.needs_review else "Auto-triaged"
        lines = [
            f"# Incident {self.incident_id}: {self.category} ({self.priority})",
            "",
            f"- Camera: `{self.camera_id}`  ",
            f"- Video: `{self.video}`  ",
            f"- Classifier confidence: {self.confidence:.2f}  ",
            f"- Status: {review}",
            "",
            "## Summary",
            self.summary,
            "",
            "## Timeline",
            *[f"- {t}" for t in self.timeline],
            "",
            "## Recommended actions",
            *[f"{i}. {a}" for i, a in enumerate(self.actions, 1)],
            "",
            "## Sources",
            *[f"- {s}" for s in self.sources],
        ]
        return "\n".join(lines) + "\n"


REQUIRED = ("summary", "timeline", "actions", "sources")
_CITATION = re.compile(r"\[([\w/\-]+)\]")


def citations(text: str) -> list[str]:
    """`[doc_id]` references in an action; redaction markers such as [REDACTED_EMAIL] do not count."""
    return [m for m in _CITATION.findall(text) if not m.startswith("REDACTED_")]


def validate(report: IncidentReport) -> list[str]:
    """Return a list of problems; empty means the report can be published."""
    problems = []
    for name in REQUIRED:
        if not getattr(report, name):
            problems.append(f"missing {name}")
    uncited = [a for a in report.actions if not citations(a)]
    if uncited:
        problems.append(f"{len(uncited)} action(s) without a [source] citation")
    cited = {m for a in report.actions for m in citations(a)}
    unknown = cited - set(report.sources)
    if unknown:
        problems.append(f"citations not in sources: {sorted(unknown)}")
    text = report.summary + " ".join(report.actions) + " ".join(report.timeline)
    if redact(text) != text:
        problems.append("contains personal data")
    return problems
