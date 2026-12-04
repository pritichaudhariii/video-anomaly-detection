# Cloud-Based Video Anomaly Detection

[![CI](https://github.com/pritichaudhariii/video-anomaly-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/video-anomaly-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-3D%20CNN-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Classifies surveillance video into incident types (abuse, arrest, arson, assault, burglary, explosion, fighting, road
accident, robbery, shooting, shoplifting, stealing, vandalism, or normal) with a **3D CNN**. For every detected
incident, a **LangGraph agent** retrieves the matching response procedures from **Qdrant** and drafts a cited incident
report for an operator to review.

```mermaid
flowchart LR
    V[Video upload] --> W[Sliding windows<br/>16 frames x 112px<br/>OpenCV]
    W --> M["3D CNN<br/>R3D-18 / R(2+1)D-18<br/>Kinetics-400 pretrained"]
    M --> P[Top-k window pooling<br/>video label + peak segment]
    P -->|Normal| E((done))
    P -->|Incident| G
    subgraph G[LangGraph report agent]
        R[retrieve<br/>Qdrant, filtered by class] --> D[draft<br/>LLM or template]
        D --> C{validate<br/>sections, citations,<br/>no personal data}
        C -->|problems, retry| D
    end
    C -->|ok| O[Incident report<br/>priority, timeline,<br/>cited actions, review flag]
```

## Measured

Everything below was produced on this machine (Apple M2 laptop, CPU only, no dataset) by commands in the repo, so it
is reproducible but says nothing about accuracy on UCF-Crime: **no trained weights or dataset numbers are committed**
(see [Results](#results)). What *is* measured: how fast the backbones run, whether the ONNX export is faithful, and
whether the report agent keeps its contract on every incident class.

**Inference speed** ([docs/benchmark.md](docs/benchmark.md), `vad bench`): one 16-frame 112px window, Kinetics-400
weights, PyTorch 2.15 vs ONNX Runtime 1.32 (opset 17), 4 threads, median of 20 windows. Batch 1 excerpt; batch 4 and
p95 are in the full table.

| Architecture | Params (M) | Size (MB) | Backend | Median ms / window | Windows / s |
|---|---:|---:|---|---:|---:|
| r3d_18 | 33.17 | 126.6 | torch | 376.3 | 2.56 |
| r3d_18 | 33.17 | 126.5 | onnxruntime | 307.6 | 3.29 |
| r2plus1d_18 | 31.31 | 119.5 | torch | 217.1 | 4.45 |
| r2plus1d_18 | 31.31 | 119.4 | onnxruntime | 254.7 | 3.88 |
| mc3_18 | 11.50 | 43.9 | torch | 350.1 | 2.76 |
| mc3_18 | 11.50 | 43.9 | onnxruntime | 276.0 | 3.52 |

ONNX Runtime logits match PyTorch to ~1e-6, so the export can stand in for the PyTorch model. At 3-4 windows/s a
laptop CPU keeps up with roughly 6-8 s of video per second at the default 2 s stride. Two back-to-back runs of the same
command differed by up to ~25% per cell on the PyTorch side (r3d_18 batch 1: 296 vs 376 ms median) and much less for
ONNX Runtime (258 vs 308 ms at batch 1, 263 vs 265 ms at batch 4), so read the table as a range, not a ranking: ONNX
Runtime is consistently the steadier backend, batching does not help on this CPU, and the three backbones land within
the same ~250-400 ms per window despite mc3_18 having a third of the parameters.

**Report agent** ([docs/agent-eval.md](docs/agent-eval.md), `vad agent-eval`, also a CI gate): the LangGraph
`classify -> retrieve -> draft -> validate` loop over all 13 incident classes plus a low-confidence case and a case
with an email and licence plate injected into the retrieved procedure, template drafter, offline. **15/15 cases pass**:
first-draft validity 1.00, 0 retries, citation precision 1.00 (every `[source]` names a retrieved document), all
sections present, redaction 1.00, review-flag accuracy 1.00 (P1/P2 and confidence < 0.6 always flagged), Normal
short-circuits without a report; 0.5 s for the suite. The same 15 cases with an **LLM drafter** (Gemini 3.5 Flash-Lite
through its OpenAI-compatible endpoint, 2026-12-04) also pass **15/15** with no retries: citation precision 1.00,
redaction 1.00, review flags 1.00, 3-6 actions per report, 11.3K tokens and 42 s for the suite, so the validate step
and the retry loop never had to catch anything on this run, and the free-form drafter kept to the retrieved
procedures as strictly as the template. The first run of this suite caught that the template drafter did not scrub
personal data copied from procedures; fixed and tested.

**Temporal localisation** (`vad/metrics.py`, `vad eval-segments`): temporal IoU of the predicted incident extent,
detection at IoU >= 0.5 with the right label, window-level ROC AUC and the false-alarm rate on Normal videos, computed
from a `segments.json` next to the dataset (format under [Dataset](#dataset)). `vad.train` adds them to
`metrics.json` for the test split when the file exists. Only unit-tested on synthetic window scores here, for want of
the labelled videos.

```bash
pip install -e ".[bench]"                     # onnx + onnxruntime
vad bench --arch r3d_18 r2plus1d_18 mc3_18 --batch 1 4 --clips 20 --onnx --md docs/benchmark.md
vad agent-eval --md docs/agent-eval.md        # exit code 1 if any case fails
vad eval-segments --checkpoint runs/r3d18/best.pt --segments data/UCF-Crime/segments.json
```

## What's inside

| Part | Details |
|---|---|
| **Video pipeline** (`vad/video.py`) | OpenCV decoding with sequential `grab()` (no costly seeks), resize + center crop, uniform/jittered clip sampling for training, overlapping sliding windows for inference. |
| **Model** (`vad/model.py`) | torchvision `r3d_18`, `r2plus1d_18` or `mc3_18` pretrained on Kinetics-400; new dropout + linear head; early blocks frozen by default (`--freeze-until layer3`) for small labelled datasets. |
| **Training** (`vad/train.py`) | Stratified per-video splits, inverse-frequency class weights (UCF-Crime is dominated by Normal), label smoothing, AdamW with warmup + cosine, mixed precision on GPU, gradient clipping, best checkpoint by validation **macro-F1**, test report with per-class precision/recall/F1 and confusion matrix. |
| **Inference** (`vad/classifier.py`) | Window-level softmax with **top-k anomaly pooling**, so a 4-second fight inside a 5-minute normal video is not averaged away. Returns per-window anomaly scores and the peak segment (grown over neighbouring same-label windows) for the report timeline and the localisation metrics. |
| **Measurement** (`vad/bench.py`, `vad/eval_segments.py`, `vad/agent/eval.py`) | CPU latency / throughput benchmark with ONNX export and a PyTorch-vs-ONNX Runtime check; temporal IoU / detection / window AUC against labelled segments; an offline evaluation of the report agent over every class (validation, retries, citation precision, redaction, review flag). Outputs in `docs/`. |
| **Report agent** (`vad/agent/`) | LangGraph `StateGraph`: `classify -> retrieve -> draft -> validate`, with a conditional retry loop. Retrieval is filtered to the predicted class plus general policies. Validation enforces required sections, a `[source]` citation on every action, citations that exist in the retrieved set, and no personal data. After two failed drafts the report is published but **forced to human review**. P1/P2 incidents and low-confidence predictions are always flagged for review. |
| **Knowledge base** (`knowledge/`) | One response procedure per incident class plus evidence handling, escalation matrix and model-limitation policies. `scripts/ingest_docs.py` bulk-loads any folder of markdown (for example exported past incident reports) into Qdrant. |
| **Serving** | FastAPI `POST /analyze` (file type and size limits, temp files always deleted), CLI `vad report`, Docker image with CPU PyTorch, docker compose with Qdrant. |

## Dataset

The project is built for **UCF-Crime** (Sultani et al., CVPR 2018: 1,900 untrimmed surveillance videos, 13 anomaly
classes plus normal). The videos are not redistributed here; download them from the authors' page and arrange them as:

```
data/UCF-Crime/
  Abuse/Abuse001_x264.mp4 ...
  Arrest/ ...
  Normal_Videos_event/ ...
```

Folder names are normalised automatically (`Normal_Videos_event` -> `Normal`, `Road_Accidents` -> `RoadAccidents`).
Any dataset with one folder per class works the same way.

Optional `data/UCF-Crime/segments.json` with one labelled anomaly segment per video (seconds, paths relative to the
dataset root; Normal videos use `[0, 0, "Normal"]`) turns on the localisation metrics in `vad.train` (test split only)
and `vad eval-segments`:

```json
{
  "Arson/Arson001_x264.mp4": [12.0, 30.5, "Arson"],
  "Normal_Videos_event/Normal_Videos003_x264.mp4": [0, 0, "Normal"]
}
```

The UCF-Crime temporal annotations ship as a text file with up to two segments per test video in frames; convert the
first segment with `frames / fps` to produce this file.

## Quick start

```bash
git clone https://github.com/pritichaudhariii/video-anomaly-detection && cd video-anomaly-detection
python -m venv .venv && source .venv/bin/activate
make install                      # CPU PyTorch + project extras

# train (a GPU is strongly recommended; ~15 epochs of R3D-18 at 112px)
python -m vad.train --data data/UCF-Crime --arch r3d_18 --epochs 15 --batch 16 --out runs/r3d18
cat runs/r3d18/metrics.json       # accuracy, macro-F1, per-class scores, confusion matrix

# classify a video and draft a report
vad report samples/cam07.mp4 --checkpoint runs/r3d18/best.pt --camera parking-07 -o report.md
```

Optional LLM drafting through any OpenAI-compatible endpoint (hosted or local):

```bash
export LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=... LLM_MODEL=gpt-4o-mini
# or: export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=llama3.1
```

Without it, the agent uses a deterministic template drafter that pulls the immediate actions straight from the
retrieved procedures, so it works offline and in tests.

### API

```bash
docker compose up --build         # Qdrant + API; expects runs/r3d18/best.pt
QDRANT_URL=http://localhost:6333 python scripts/ingest_docs.py knowledge/

curl -F video=@samples/cam07.mp4 -F camera_id=parking-07 localhost:8000/analyze | jq '.label, .report.priority'
```

Example report (template drafter):

```markdown
# Incident INC-7F7B2F65: Arson (P1)

- Camera: `lobby-02`
- Video: `lobby.mp4`
- Classifier confidence: 0.57
- Status: **Needs human review** (low confidence or P1/P2)

## Summary
The classifier detected a likely Arson event between 2.0s and 6.0s with confidence 0.57 (next most likely: Normal, 0.30).
This report was generated automatically and must be confirmed by an operator before escalation.

## Timeline
- 2.0s - 6.0s: Arson (confidence 0.85)
- 4.0s - 8.0s: Arson (confidence 0.85)

## Recommended actions
1. Trigger the fire alarm and call the fire department immediately. [procedures/arson]
2. Evacuate the affected zone using the nearest safe exits. [procedures/arson]
3. Preserve footage from 30 minutes before ignition for investigators. [procedures/arson]
4. Do not re-enter the area until cleared by the fire department. [procedures/arson]
5. **P1** (Shooting, Explosion, Arson, Assault, Abuse, Robbery): emergency services immediately, security lead and site manager within 5 minutes. [policies/escalation_matrix]

## Sources
- policies/escalation_matrix
- policies/evidence_handling
- procedures/arson
```

(Video-level confidence is pooled over the most anomalous windows, so it is lower than the peak window's 0.85.)

## Testing

```bash
make test
```

CI installs CPU PyTorch, runs `ruff check .`, the test suite and then `vad agent-eval` as a gate (any failing case
fails the build). The 44 tests include a **one-epoch training smoke test** on synthetic videos with a `segments.json`
(checkpoint -> `CNNClassifier` round trip plus the localisation report), the LangGraph agent with a fake classifier and
fake LLM (retry on invalid drafts, redaction of personal data copied from procedures, forced review), the agent
evaluation suite through both the LangGraph and plain-Python runners, the segment metrics on synthetic window scores
(IoU, window labels, rank-based AUC with ties, aggregation), a tiny benchmark run with an ONNX export that must match
PyTorch, video decoding and sliding windows on generated clips, split/weighting logic, and the pooling behaviour on
short incidents inside long normal videos.

## Results

No trained weights or dataset numbers are committed; the figures under [Measured](#measured) are speed and agent-contract
checks, not accuracy. Train on your copy of the dataset and the run writes its own `metrics.json` (accuracy, macro-F1,
per-class scores, confusion matrix, and the localisation block when `segments.json` exists). When reporting results,
quote **macro-F1** next to accuracy: because most UCF-Crime footage is Normal, accuracy alone can look high while rare
classes are poorly recognised; for localisation quote detection@0.5 together with the false-alarm rate on Normal videos.

## Responsible use

- Model output is advisory. The agent marks every P1/P2 incident and every low-confidence prediction for human review,
  and the escalation policy requires operator confirmation before anything leaves the security team.
- Visually similar classes (fighting, assault, abuse; stealing, shoplifting, burglary) are commonly confused. See
  `knowledge/policies/model_limitations.md`.
- Reports are scrubbed of emails, phone numbers and licence plates; footage handling follows
  `knowledge/policies/evidence_handling.md`.
- Check the dataset licence (UCF-Crime is for research use) and local privacy law before deploying on real cameras.

## Project layout

```
vad/
  labels.py        classes, priorities, folder-name normalisation
  video.py         decoding, clip sampling, sliding windows
  data.py          dataset index, stratified splits, class weights
  model.py         3D CNN backbones and tensor conversion
  train.py         training / evaluation loop
  metrics.py       accuracy, macro-F1, per-class report, confusion matrix; temporal IoU, window labels, ROC AUC
  classifier.py    windowed inference, top-k pooling, peak extent and localisation against a labelled segment
  eval_segments.py segments.json loader and per-video / aggregate localisation report (vad eval-segments)
  bench.py         CPU benchmark, ONNX export and ONNX Runtime comparison (vad bench)
  agent/           retriever (in-memory | Qdrant), report model + validation, LangGraph agent, LLM client,
                   eval.py: offline evaluation over every class (vad agent-eval)
  cli.py, api.py
knowledge/         procedures (one per class) and policies
docs/              benchmark.md and agent-eval.md, written by the commands above
scripts/           ingest_docs.py
tests/
```

## License

MIT (code). Datasets keep their own licences.
