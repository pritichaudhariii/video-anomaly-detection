# Report-agent evaluation

Measured with `vad agent-eval` on 2026-12-04 (offline, in-memory retriever over `knowledge/`, LangGraph graph when installed). Each row runs the real `classify -> retrieve -> draft -> validate` loop with a synthetic classifier output: four 4 s windows, the incident in the last three.

Columns: *first draft* = the first draft passed validation (no retry); *cites* = `[source]` citations in the actions and the share that name a retrieved document; *sections* = summary, timeline, actions and sources all present; *redacted* = no email / phone / plate pattern in the final report; *review* = human-review flag vs the policy (P1/P2, confidence below 0.6, or a draft that never validated).

## template drafter

| Case | Priority | Confidence | First draft | Retries | Actions | Cites (precision) | Sections | Redacted | Review (expected / actual) | OK |
|---|---|---:|---|---:|---:|---|---|---|---|---|
| Abuse | P1 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Arrest | P2 | 0.75 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Arson | P1 | 0.65 | yes | 0 | 5 | 5 (1.00) | yes | yes | yes / yes | yes |
| Assault | P1 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Burglary | P2 | 0.75 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Explosion | P1 | 0.65 | yes | 0 | 5 | 5 (1.00) | yes | yes | yes / yes | yes |
| Fighting | P2 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| RoadAccidents | P2 | 0.75 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Robbery | P1 | 0.65 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Shooting | P1 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Shoplifting | P3 | 0.75 | yes | 0 | 3 | 3 (1.00) | yes | yes | no / no | yes |
| Stealing | P3 | 0.65 | yes | 0 | 4 | 4 (1.00) | yes | yes | no / no | yes |
| Vandalism | P3 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | no / no | yes |
| Vandalism (low confidence) | P3 | 0.45 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Shoplifting (PII in procedure) | P3 | 0.80 | yes | 0 | 4 | 4 (1.00) | yes | yes | no / no | yes |

**15/15 cases pass.** First-draft validity 1.00, mean retries 0.00, citation precision 1.00, sections present 1.00, redaction 1.00, review-flag accuracy 1.00; a Normal prediction ends the graph without retrieval or a report: yes. 0.50 s for the suite.

## llm drafter

Run against `gemini-3.5-flash-lite` at `https://generativelanguage.googleapis.com/v1beta/openai`, same cases and retriever as the template drafter.

| Case | Priority | Confidence | First draft | Retries | Actions | Cites (precision) | Sections | Redacted | Review (expected / actual) | OK |
|---|---|---:|---|---:|---:|---|---|---|---|---|
| Abuse | P1 | 0.90 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Arrest | P2 | 0.75 | yes | 0 | 3 | 3 (1.00) | yes | yes | yes / yes | yes |
| Arson | P1 | 0.65 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Assault | P1 | 0.90 | yes | 0 | 3 | 3 (1.00) | yes | yes | yes / yes | yes |
| Burglary | P2 | 0.75 | yes | 0 | 3 | 3 (1.00) | yes | yes | yes / yes | yes |
| Explosion | P1 | 0.65 | yes | 0 | 4 | 4 (1.00) | yes | yes | yes / yes | yes |
| Fighting | P2 | 0.90 | yes | 0 | 5 | 5 (1.00) | yes | yes | yes / yes | yes |
| RoadAccidents | P2 | 0.75 | yes | 0 | 6 | 6 (1.00) | yes | yes | yes / yes | yes |
| Robbery | P1 | 0.65 | yes | 0 | 5 | 5 (1.00) | yes | yes | yes / yes | yes |
| Shooting | P1 | 0.90 | yes | 0 | 3 | 3 (1.00) | yes | yes | yes / yes | yes |
| Shoplifting | P3 | 0.75 | yes | 0 | 3 | 3 (1.00) | yes | yes | no / no | yes |
| Stealing | P3 | 0.65 | yes | 0 | 5 | 5 (1.00) | yes | yes | no / no | yes |
| Vandalism | P3 | 0.90 | yes | 0 | 3 | 3 (1.00) | yes | yes | no / no | yes |
| Vandalism (low confidence) | P3 | 0.45 | yes | 0 | 3 | 3 (1.00) | yes | yes | yes / yes | yes |
| Shoplifting (PII in procedure) | P3 | 0.80 | yes | 0 | 4 | 4 (1.00) | yes | yes | no / no | yes |

**15/15 cases pass.** First-draft validity 1.00, mean retries 0.00, citation precision 1.00, sections present 1.00, redaction 1.00, review-flag accuracy 1.00; a Normal prediction ends the graph without retrieval or a report: yes. 41.80 s for the suite, 11305 LLM tokens.

## What the suite has caught

The first run of the PII case failed: the template drafter copied procedure lines verbatim, so an injected email and plate reached the published report (flagged for review, but not scrubbed), and once redaction was added the `[REDACTED_EMAIL]` marker was counted as a citation. Both are fixed (`graph.py` redacts template actions, `report.validate` ignores redaction markers) and covered by `tests/test_agent.py`.

Reproduce: `vad agent-eval --md docs/agent-eval.md` (add `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` to also run the LLM drafter). CI runs the template suite on every push and fails if any case fails.
