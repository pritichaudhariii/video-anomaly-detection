import json

import numpy as np
import pytest

from vad.agent.graph import IncidentAgent
from vad.agent.llm import LLMResult
from vad.agent.report import IncidentReport, redact, validate
from vad.agent.retriever import InMemoryRetriever, load_chunks
from vad.classifier import pool_windows
from vad.labels import CLASSES


class FakeClassifier:
    def __init__(self, label, p=0.85):
        self.label, self.p = label, p

    def predict(self, video_path):
        v = np.full(len(CLASSES), (1 - self.p) / (len(CLASSES) - 1))
        v[CLASSES.index(self.label)] = self.p
        normal = np.full(len(CLASSES), 0.01)
        normal[CLASSES.index("Normal")] = 1 - 0.01 * (len(CLASSES) - 1)
        probs = np.stack([normal, v, v, normal])
        return pool_windows(probs, [(0, 4), (2, 6), (4, 8), (6, 10)])


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user, max_tokens=700):
        self.prompts.append(user)
        return LLMResult(self.replies.pop(0), 500, 100)


@pytest.fixture(scope="module")
def retriever():
    return InMemoryRetriever()


def test_knowledge_loads_every_class():
    chunks = load_chunks()
    classes = {c.cls for c in chunks}
    assert set(CLASSES) - {"Normal"} <= classes and "*" in classes


def test_retrieval_is_filtered_to_class(retriever):
    hits = retriever.search("immediate actions", "Arson", k=10)
    assert hits and all(c.cls in ("Arson", "*") for c, _ in hits)
    assert hits[0][0].doc_id == "procedures/arson"


@pytest.mark.parametrize("use_langgraph", [False, True])
def test_anomaly_produces_valid_cited_report(retriever, use_langgraph):
    if use_langgraph:
        pytest.importorskip("langgraph")
    state = IncidentAgent(FakeClassifier("Arson"), retriever).run("cam/lobby.mp4", "lobby-02", use_langgraph=use_langgraph)
    r = state["report"]
    assert r.category == "Arson" and r.priority == "P1" and r.needs_review
    assert state["problems"] == [] and state["drafts"] == 1
    assert "procedures/arson" in r.sources
    assert any("fire department" in a for a in r.actions)
    assert any("[policies/escalation_matrix]" in a and "P1" in a for a in r.actions)
    assert r.timeline[0].startswith("2.0s - 6.0s: Arson")
    md = r.to_markdown()
    assert "## Recommended actions" in md and "lobby-02" in md


def test_normal_video_short_circuits(retriever):
    state = IncidentAgent(FakeClassifier("Normal", 0.95), retriever).run("v.mp4", use_langgraph=False)
    assert state["report"] is None and "docs" not in state


def test_low_priority_high_confidence_is_auto_triaged(retriever):
    r = IncidentAgent(FakeClassifier("Vandalism", 0.9), retriever).run("v.mp4", use_langgraph=False)["report"]
    assert r.priority == "P3" and not r.needs_review


def test_llm_draft_retries_after_validation_failure(retriever):
    bad = json.dumps({"summary": "Fire seen. Call ops at ops@example.com", "actions": ["Evacuate"]})
    good = json.dumps({"summary": "Likely arson near the entrance.",
                       "actions": ["Call the fire department immediately. [procedures/arson]"]})
    llm = FakeLLM([bad, good])
    state = IncidentAgent(FakeClassifier("Arson"), retriever, llm).run("v.mp4", use_langgraph=False)
    assert state["drafts"] == 2 and state["problems"] == []
    assert "without a [source] citation" in llm.prompts[1]
    assert state["llm_tokens"] == 1200


def test_llm_gives_up_after_max_drafts_and_flags_review(retriever):
    llm = FakeLLM(["not json", "still not json"])
    state = IncidentAgent(FakeClassifier("Vandalism", 0.95), retriever, llm).run("v.mp4", use_langgraph=False)
    assert state["drafts"] == 2 and state["problems"] and state["report"].needs_review


def test_validate_and_redact():
    r = IncidentReport("INC-1", "c", "v", "Arson", "P1", 0.9, True, "s", ["t"], ["do x [doc/a]", "do y"], ["doc/a"])
    assert validate(r) == ["1 action(s) without a [source] citation"]
    r.actions = ["do x [doc/b]"]
    assert "citations not in sources" in validate(r)[0]
    assert redact("call +1 206-555-0142 or a@b.com, plate number ABC-1234") == \
        "call [REDACTED_PHONE] or [REDACTED_EMAIL], [REDACTED_PLATE]"


def test_template_draft_redacts_personal_data_from_procedures(retriever):
    chunks = [c for c in load_chunks()]
    for c in chunks:
        if c.cls == "Arson" and c.section == "Immediate actions":
            c.text += "\n5. Call the fire marshal on 206-555-0199 or fire.marshal@example.org."
    state = IncidentAgent(FakeClassifier("Arson"), InMemoryRetriever(chunks)).run("v.mp4", use_langgraph=False)
    assert state["problems"] == [] and state["drafts"] == 1
    joined = " ".join(state["report"].actions)
    assert "206-555-0199" not in joined and "example.org" not in joined and "[REDACTED_PHONE]" in joined


def test_redaction_marker_is_not_a_citation():
    r = IncidentReport("INC-1", "c", "v", "Arson", "P1", 0.9, True, "s", ["t"], ["call [REDACTED_EMAIL]"], ["doc/a"])
    assert validate(r) == ["1 action(s) without a [source] citation"]
    r.actions = ["call [REDACTED_EMAIL] [doc/a]"]
    assert validate(r) == []
