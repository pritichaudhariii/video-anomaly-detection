import json

import pytest

from vad.agent.eval import INJECTED_EMAIL, INJECTED_PLATE, Case, SyntheticClassifier, default_cases, inject_pii, main, run_suite
from vad.agent.graph import REVIEW_THRESHOLD, IncidentAgent
from vad.agent.retriever import InMemoryRetriever, load_chunks
from vad.labels import CLASSES, NORMAL


def test_synthetic_classifier_reports_nominal_confidence():
    pred = SyntheticClassifier("Arson", 0.75).predict("x.mp4")
    assert pred.label == "Arson" and pred.confidence == 0.75 and pred.peak_extent == (2.0, 10.0)


def test_default_cases_cover_every_incident_class():
    cases = default_cases()
    assert {c.label for c in cases} == set(CLASSES) - {NORMAL}
    assert any(c.confidence < REVIEW_THRESHOLD for c in cases) and any(c.pii_injected for c in cases)


def test_template_suite_passes_every_case():
    suite = run_suite(use_langgraph=False)
    assert suite["passed"] == suite["cases"] == len(default_cases())
    assert suite["citation_precision"] == 1.0 and suite["redaction_rate"] == 1.0 and suite["review_flag_accuracy"] == 1.0
    assert suite["normal_short_circuits"]
    by_case = {r["case"]: r for r in suite["results"]}
    assert by_case["Vandalism (low confidence)"]["review_actual"] and not by_case["Vandalism"]["review_actual"]
    assert all(r["review_actual"] for r in suite["results"] if r["priority"] in ("P1", "P2"))


def test_injected_pii_is_scrubbed_from_the_published_report():
    chunks = inject_pii(load_chunks(), "Shoplifting")
    state = IncidentAgent(SyntheticClassifier("Shoplifting", 0.8), InMemoryRetriever(chunks)).run("v.mp4", use_langgraph=False)
    md = state["report"].to_markdown()
    assert state["problems"] == [] and state["drafts"] == 1
    assert INJECTED_EMAIL not in md and INJECTED_PLATE not in md
    assert "[REDACTED_EMAIL]" in md and "[REDACTED_PLATE]" in md
    # the untouched knowledge base is not modified by the injection
    assert INJECTED_EMAIL not in " ".join(c.text for c in load_chunks())


@pytest.mark.parametrize("use_langgraph", [False, True])
def test_single_case_through_both_runners(use_langgraph):
    if use_langgraph:
        pytest.importorskip("langgraph")
    suite = run_suite(cases=[Case("Arson", "Arson", 0.9)], use_langgraph=use_langgraph)
    r = suite["results"][0]
    assert r["ok"] and r["retries"] == 0 and r["citations"] >= 4 and r["priority"] == "P1"


def test_cli_writes_markdown_and_exits_zero(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    out = tmp_path / "agent-eval.md"
    assert main(["--md", str(out), "--json", "--no-langgraph"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["suites"][0]["drafter"] == "template" and "Skipped" in data["llm_note"]
    text = out.read_text()
    assert "| Shoplifting (PII in procedure) |" in text and "cases pass" in text
