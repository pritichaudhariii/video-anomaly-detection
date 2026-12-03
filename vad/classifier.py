"""Video-level inference with temporal localisation.

The video is split into overlapping windows; each window is classified, and
the video label is taken from the mean probability over the windows that are
most confident about *some* anomaly (top-k pooling). This keeps a short
incident inside a long, mostly-normal video from being averaged away.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .labels import CLASSES, NORMAL


@dataclass
class Segment:
    start_s: float
    end_s: float
    label: str
    confidence: float
    anomaly_score: float = 0.0  # 1 - P(Normal) for this window, used for localisation metrics


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    segments: list[Segment] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def is_anomaly(self) -> bool:
        return self.label != NORMAL

    @property
    def peak_segment(self) -> Segment | None:
        if not self.is_anomaly:
            return None
        anomalous = [s for s in self.segments if s.label == self.label]
        return max(anomalous, key=lambda s: s.confidence) if anomalous else None

    @property
    def peak_extent(self) -> tuple[float, float] | None:
        """The peak window grown over neighbouring windows with the same label: the span the report timeline lists."""
        peak = self.peak_segment
        if peak is None:
            return None
        idx = next(i for i, s in enumerate(self.segments) if s is peak)
        lo = hi = idx
        while lo > 0 and self.segments[lo - 1].label == self.label:
            lo -= 1
        while hi + 1 < len(self.segments) and self.segments[hi + 1].label == self.label:
            hi += 1
        return (self.segments[lo].start_s, self.segments[hi].end_s)

    @property
    def windows(self) -> list[tuple[float, float]]:
        return [(s.start_s, s.end_s) for s in self.segments]

    @property
    def anomaly_scores(self) -> np.ndarray:
        return np.array([s.anomaly_score for s in self.segments], dtype=float)

    def localisation(self, segment: tuple[float, float], iou_threshold: float = 0.5) -> dict:
        """Temporal IoU / detection / window AUC against a labelled anomaly segment (see `vad.metrics.segment_metrics`)."""
        from .metrics import segment_metrics

        return segment_metrics(self.windows, self.anomaly_scores, self.peak_extent, segment, iou_threshold)


class Classifier(Protocol):
    def predict(self, video_path: str) -> Prediction: ...


def pool_windows(window_probs: np.ndarray, windows: list[tuple[float, float]], classes: list[str] = CLASSES,
                 top_k: int = 3, normal_threshold: float = 0.5) -> Prediction:
    """Combine per-window class probabilities (W x C) into a video-level prediction."""
    normal_idx = classes.index(NORMAL)
    anomaly_score = 1.0 - window_probs[:, normal_idx]
    k = min(top_k, len(window_probs))
    top = np.argsort(-anomaly_score)[:k]
    pooled = window_probs[top].mean(axis=0)
    if anomaly_score[top].mean() < normal_threshold:
        label_idx = normal_idx
    else:
        masked = pooled.copy()
        masked[normal_idx] = -1
        label_idx = int(masked.argmax())
    segments = []
    for (s, e), probs, a in zip(windows, window_probs, anomaly_score, strict=False):
        i = int(probs.argmax())
        segments.append(Segment(round(s, 2), round(e, 2), classes[i], round(float(probs[i]), 3), round(float(a), 4)))
    return Prediction(
        label=classes[label_idx],
        confidence=round(float(pooled[label_idx]), 3),
        probabilities={c: round(float(p), 4) for c, p in zip(classes, pooled, strict=False)},
        segments=segments,
        duration_s=windows[-1][1] if windows else 0.0,
    )


class CNNClassifier:
    """Loads a checkpoint written by `vad.train` and classifies whole videos."""

    def __init__(self, checkpoint: str, device: str | None = None, batch: int = 8):
        import torch

        from .model import build_model

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location=self.device)
        self.classes = ckpt["classes"]
        self.frames, self.size = ckpt["frames"], ckpt["size"]
        self.model = build_model(len(self.classes), ckpt["arch"], pretrained=False, freeze_until=None)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.batch = batch

    def predict(self, video_path: str) -> Prediction:
        from .model import to_tensor
        from .video import sliding_windows

        wins = sliding_windows(video_path, self.frames, size=self.size)
        probs = []
        with self.torch.no_grad():
            for i in range(0, len(wins), self.batch):
                x = self.torch.stack([to_tensor(w.frames) for w in wins[i:i + self.batch]]).to(self.device)
                probs.append(self.torch.softmax(self.model(x), dim=1).cpu().numpy())
        return pool_windows(np.concatenate(probs), [(w.start_s, w.end_s) for w in wins], self.classes)
