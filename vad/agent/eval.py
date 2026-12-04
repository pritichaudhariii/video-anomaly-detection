"""Offline evaluation of the report agent: every incident class through the real graph with a synthetic classifier.

    vad agent-eval --md docs/agent-eval.md

Per case it records whether the first draft passed validation, how many retries were used, citation precision
(every `[source]` in an action names a retrieved document), whether the required sections are present, whether the
final report is free of personal data, and whether the human-review flag matches the policy (P1/P2 or confidence
below the review threshold). One case injects an email and a licence plate into the retrieved procedure to check
that they are scrubbed. The template drafter runs offline; the LLM drafter is tried only when LLM_BASE_URL is set.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

from ..classifier import Prediction, pool_windows
from ..labels import CLASSES, NORMAL, SEVERITY
from .graph import REVIEW_THRESHOLD, IncidentAgent
from .report import REQUIRED, citations, redact
from .retriever import Chunk, InMemoryRetriever, load_chunks

INJECTED_EMAIL = "night.shift@example-site.com"
INJECTED_PLATE = "plate number KX7-4421"
WINDOWS = [(0.0, 4.0), (2.0, 6.0), (4.0, 8.0), (6.0, 10.0)]


class SyntheticClassifier:
    """Four windows: normal, then three incident windows at probability `p`, so top-3 pooling reports confidence `p`."""

    def __init__(self, label: str, p: float = 0.85):
        self.label, self.p = label, p

    def predict(self, video_path: str) -> Prediction:
        v = np.full(len(CLASSES), (1 - self.p) / (len(CLASSES) - 1))
        v[CLASSES.index(self.label)] = self.p
        normal = np.full(len(CLASSES), 0.01)
        normal[CLASSES.index(NORMAL)] = 1 - 0.01 * (len(CLASSES) - 1)
        return pool_windows(np.stack([normal, v, v, v]), WINDOWS)


def inject_pii(chunks: list[Chunk], cls: str) -> list[Chunk]:
    """Copy of the knowledge base where the class procedure's immediate actions carry an email and a plate."""
    out = copy.deepcopy(chunks)
    for c in out:
        if c.cls == cls and c.section.lower().startswith("immediate actions"):
            c.text += f"\n5. Notify the duty manager at {INJECTED_EMAIL} and log the suspect vehicle, {INJECTED_PLATE}."
            return out
    raise KeyError(f"no 'Immediate actions' section for {cls}")


@dataclass
class Case:
    name: str
    label: str
    confidence: float
    pii_injected: bool = False


@dataclass
class CaseResult:
    case: str
    label: str
    priority: str
    confidence: float
    drafts: int
    retries: int
    first_draft_valid: bool
    final_valid: bool
    sections_present: bool
    actions: int
    citations: int
    citation_precision: float | None
    redacted: bool
    review_expected: bool
    review_actual: bool
    review_correct: bool
    label_correct: bool
    pii_injected: bool
    llm_tokens: int
    seconds: float

    @property
    def ok(self) -> bool:
        return (self.final_valid and self.sections_present and self.redacted and self.review_correct and self.label_correct
                and (self.citation_precision is None or self.citation_precision == 1.0))


def default_cases() -> list[Case]:
    """Every anomaly class at a confidence that cycles 0.9 / 0.75 / 0.65 (all above the review threshold), then a
    low-confidence P3 case where only the confidence drives the review flag, and a case with injected personal data."""
    levels = (0.9, 0.75, 0.65)
    cases = [Case(c, c, levels[i % len(levels)]) for i, c in enumerate(sorted(set(CLASSES) - {NORMAL}))]
    cases.append(Case("Vandalism (low confidence)", "Vandalism", 0.45))
    cases.append(Case("Shoplifting (PII in procedure)", "Shoplifting", 0.8, pii_injected=True))
    return cases


def run_case(case: Case, retriever: InMemoryRetriever, llm=None, use_langgraph: bool | None = None) -> CaseResult:
    t0 = time.perf_counter()
    state = IncidentAgent(SyntheticClassifier(case.label, case.confidence), retriever, llm).run(
        f"synthetic/{case.label.lower()}.mp4", "eval-cam", use_langgraph=use_langgraph)
    report, pred = state["report"], state["prediction"]
    drafts, problems = state["drafts"], state["problems"]
    retrieved = {d.doc_id for d in state["docs"]}
    cited = [m for a in report.actions for m in citations(a)]
    text = report.to_markdown()
    redacted = redact(text) == text and INJECTED_EMAIL not in text and INJECTED_PLATE not in text
    priority = SEVERITY[case.label]
    # the agent forces review when it publishes after exhausting its drafts, so that counts as expected too
    expected = pred.confidence < REVIEW_THRESHOLD or priority in ("P1", "P2") or bool(problems)
    return CaseResult(
        case=case.name, label=case.label, priority=priority, confidence=pred.confidence, drafts=drafts, retries=drafts - 1,
        first_draft_valid=drafts == 1 and not problems, final_valid=not problems,
        sections_present=all(getattr(report, s) for s in REQUIRED), actions=len(report.actions), citations=len(cited),
        citation_precision=round(sum(c in retrieved for c in cited) / len(cited), 3) if cited else None,
        redacted=redacted, review_expected=expected, review_actual=report.needs_review, review_correct=report.needs_review == expected,
        label_correct=report.category == case.label and report.priority == priority, pii_injected=case.pii_injected,
        llm_tokens=state.get("llm_tokens", 0), seconds=round(time.perf_counter() - t0, 3))


def run_suite(llm=None, cases: list[Case] | None = None, use_langgraph: bool | None = None) -> dict:
    cases = cases or default_cases()
    base = load_chunks()
    clean = InMemoryRetriever(base)
    results = [run_case(c, InMemoryRetriever(inject_pii(base, c.label)) if c.pii_injected else clean, llm, use_langgraph)
               for c in cases]
    normal_state = IncidentAgent(SyntheticClassifier(NORMAL, 0.95), clean, llm).run("synthetic/normal.mp4", "eval-cam", use_langgraph)
    n = len(results)
    with_cites = [r.citation_precision for r in results if r.citation_precision is not None]
    return {
        "drafter": "llm" if llm is not None else "template",
        "cases": n,
        "passed": sum(r.ok for r in results),
        "first_draft_valid_rate": round(sum(r.first_draft_valid for r in results) / n, 3),
        "mean_retries": round(sum(r.retries for r in results) / n, 3),
        "citation_precision": round(sum(with_cites) / len(with_cites), 3) if with_cites else None,
        "sections_present_rate": round(sum(r.sections_present for r in results) / n, 3),
        "redaction_rate": round(sum(r.redacted for r in results) / n, 3),
        "review_flag_accuracy": round(sum(r.review_correct for r in results) / n, 3),
        "normal_short_circuits": normal_state["report"] is None and "docs" not in normal_state,
        "llm_tokens": sum(r.llm_tokens for r in results),
        "seconds": round(sum(r.seconds for r in results), 2),
        "results": [asdict(r) | {"ok": r.ok} for r in results],
    }


def _yn(v: bool) -> str:
    return "yes" if v else "NO"


def _tf(v: bool) -> str:
    return "yes" if v else "no"


def to_markdown(suites: list[dict], llm_note: str) -> str:
    lines = ["# Report-agent evaluation", "",
             f"Measured with `vad agent-eval` on {time.strftime('%Y-%m-%d')} (offline, in-memory retriever over `knowledge/`, "
             "LangGraph graph when installed). Each row runs the real `classify -> retrieve -> draft -> validate` loop with a "
             "synthetic classifier output: four 4 s windows, the incident in the last three.", "",
             "Columns: *first draft* = the first draft passed validation (no retry); *cites* = `[source]` citations in the actions and "
             "the share that name a retrieved document; *sections* = summary, timeline, actions and sources all present; *redacted* = "
             "no email / phone / plate pattern in the final report; *review* = human-review flag vs the policy (P1/P2, confidence "
             f"below {REVIEW_THRESHOLD}, or a draft that never validated).", ""]
    for suite in suites:
        lines += [f"## {suite['drafter']} drafter", ""]
        if suite["drafter"] == "llm":
            lines += [llm_note, ""]
        lines += ["| Case | Priority | Confidence | First draft | Retries | Actions | Cites (precision) | Sections | Redacted | Review (expected / actual) | OK |",
                  "|---|---|---:|---|---:|---:|---|---|---|---|---|"]
        for r in suite["results"]:
            prec = "-" if r["citation_precision"] is None else f"{r['citation_precision']:.2f}"
            lines.append(f"| {r['case']} | {r['priority']} | {r['confidence']:.2f} | {_yn(r['first_draft_valid'])} | {r['retries']} | "
                         f"{r['actions']} | {r['citations']} ({prec}) | {_yn(r['sections_present'])} | {_yn(r['redacted'])} | "
                         f"{_tf(r['review_expected'])} / {_tf(r['review_actual'])} | {_yn(r['ok'])} |")
        prec = "-" if suite["citation_precision"] is None else f"{suite['citation_precision']:.2f}"
        lines += ["", f"**{suite['passed']}/{suite['cases']} cases pass.** First-draft validity {suite['first_draft_valid_rate']:.2f}, "
                  f"mean retries {suite['mean_retries']:.2f}, citation precision {prec}, sections present "
                  f"{suite['sections_present_rate']:.2f}, redaction {suite['redaction_rate']:.2f}, review-flag accuracy "
                  f"{suite['review_flag_accuracy']:.2f}; a Normal prediction ends the graph without retrieval or a report: "
                  f"{_yn(suite['normal_short_circuits'])}. {suite['seconds']:.2f} s for the suite"
                  + (f", {suite['llm_tokens']} LLM tokens." if suite["drafter"] == "llm" else ".")]
        lines.append("")
    lines += ["## LLM drafter", "", llm_note, ""] if not any(s["drafter"] == "llm" for s in suites) else []
    lines += ["## What the suite has caught", "",
              "The first run of the PII case failed: the template drafter copied procedure lines verbatim, so an injected email and "
              "plate reached the published report (flagged for review, but not scrubbed), and once redaction was added the "
              "`[REDACTED_EMAIL]` marker was counted as a citation. Both are fixed (`graph.py` redacts template actions, "
              "`report.validate` ignores redaction markers) and covered by `tests/test_agent.py`.", ""]
    lines += ["Reproduce: `vad agent-eval --md docs/agent-eval.md` (add `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` to also run the LLM drafter). "
              "CI runs the template suite on every push and fails if any case fails.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vad agent-eval", description="Offline evaluation of the incident-report agent")
    ap.add_argument("--md", help="write the per-class table to this markdown file")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-langgraph", action="store_true", help="run the nodes in the plain Python loop")
    args = ap.parse_args(argv)
    use_langgraph = False if args.no_langgraph else None

    suites = [run_suite(use_langgraph=use_langgraph)]
    if os.environ.get("LLM_BASE_URL"):
        from .llm import ChatLLM

        llm = ChatLLM()
        llm_note = f"Run against `{llm.model}` at `{llm.base_url}`, same cases and retriever as the template drafter."
        try:
            suites.append(run_suite(llm, use_langgraph=use_langgraph))
        except Exception as exc:  # noqa: BLE001 - report the failure, keep the template numbers
            llm_note = f"LLM_BASE_URL={llm.base_url} was set but the run failed: {type(exc).__name__}: {exc}"
    else:
        llm_note = "Skipped: `LLM_BASE_URL` was not set when this document was generated, so only the template drafter was measured."

    md = to_markdown(suites, llm_note)
    if args.json:
        print(json.dumps({"suites": suites, "llm_note": llm_note}, indent=2))
    else:
        print(md)
    if args.md:
        with open(args.md, "w") as fh:
            fh.write(md)
        print(f"wrote {args.md}", file=sys.stderr)
    failed = sum(s["cases"] - s["passed"] for s in suites)
    if failed:
        print(f"{failed} case(s) failed", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
