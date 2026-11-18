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
    W --> M[3D CNN<br/>R3D-18 / R(2+1)D-18<br/>Kinetics-400 pretrained]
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

## What's inside

| Part | Details |
|---|---|
| **Video pipeline** (`vad/video.py`) | OpenCV decoding with sequential `grab()` (no costly seeks), resize + center crop, uniform/jittered clip sampling for training, overlapping sliding windows for inference. |
| **Model** (`vad/model.py`) | torchvision `r3d_18`, `r2plus1d_18` or `mc3_18` pretrained on Kinetics-400; new dropout + linear head; early blocks frozen by default (`--freeze-until layer3`) for small labelled datasets. |
| **Training** (`vad/train.py`) | Stratified per-video splits, inverse-frequency class weights (UCF-Crime is dominated by Normal), label smoothing, AdamW with warmup + cosine, mixed precision on GPU, gradient clipping, best checkpoint by validation **macro-F1**, test report with per-class precision/recall/F1 and confusion matrix. |
| **Inference** (`vad/classifier.py`) | Window-level softmax with **top-k anomaly pooling**, so a 4-second fight inside a 5-minute normal video is not averaged away. Returns the peak segment timestamps for the report timeline. |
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

CI installs CPU PyTorch and runs everything, including a **one-epoch training smoke test** on synthetic videos and a
checkpoint -> `CNNClassifier` round trip, the LangGraph agent with a fake classifier and fake LLM (retry on invalid drafts,
redaction, forced review), video decoding and sliding windows on generated clips, split/weighting logic, and the pooling
behaviour on short incidents inside long normal videos.

## Results

No trained weights or benchmark numbers are committed. Train on your copy of the dataset and the run writes its own
`metrics.json` (accuracy, macro-F1, per-class scores, confusion matrix). When reporting results, quote **macro-F1** next
to accuracy: because most UCF-Crime footage is Normal, accuracy alone can look high while rare classes are poorly
recognised.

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
  metrics.py       accuracy, macro-F1, per-class report, confusion matrix
  classifier.py    windowed inference and top-k pooling
  agent/           retriever (in-memory | Qdrant), report model + validation, LangGraph agent, LLM client
  cli.py, api.py
knowledge/         procedures (one per class) and policies
scripts/           ingest_docs.py
tests/
```

## License

MIT (code). Datasets keep their own licences.
