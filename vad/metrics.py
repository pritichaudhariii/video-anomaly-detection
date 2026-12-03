"""Classification metrics in plain numpy (no sklearn dependency at inference time)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=False):
        cm[t, p] += 1
    return cm


def report(y_true, y_pred, classes: list[str]) -> dict:
    cm = confusion_matrix(y_true, y_pred, len(classes))
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    support = cm.sum(1)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            c: {"precision": round(float(precision[i]), 3), "recall": round(float(recall[i]), 3),
                "f1": round(float(f1[i]), 3), "support": int(support[i])}
            for i, c in enumerate(classes) if support[i]
        },
        "confusion_matrix": cm.tolist(),
    }


# --------------------------------------------------------------------------- temporal localisation
# UCF-Crime style evaluation: one labelled anomaly segment per video (start_s, end_s) and a score per sliding
# window. Nothing here needs sklearn, so it also works inside the inference image.

Interval = tuple[float, float]


def temporal_iou(a: Interval, b: Interval) -> float:
    """Intersection over union of two [start, end] intervals in seconds."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def window_labels(windows: list[Interval], segment: Interval, min_overlap: float = 0.5) -> np.ndarray:
    """Binary label per window: 1 when more than `min_overlap` of the shorter of (window, segment) lies inside the segment.

    Using the shorter of the two keeps a 2 s incident inside 4 s windows from being labelled all-negative; the strict
    comparison keeps a window that merely touches half of the segment edge negative.
    """
    seg_len = max(1e-9, segment[1] - segment[0])
    out = np.zeros(len(windows), dtype=np.int64)
    for i, (s, e) in enumerate(windows):
        inter = max(0.0, min(e, segment[1]) - max(s, segment[0]))
        out[i] = int(inter > min_overlap * min(max(1e-9, e - s), seg_len))
    return out


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve from ranks (Mann-Whitney U), ties get the average rank. NaN if one class is missing."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1  # 1-based average rank of the tie group
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def segment_metrics(windows: list[Interval], scores, peak: Interval | None, segment: Interval,
                    iou_threshold: float = 0.5) -> dict:
    """Localisation quality of one video against its labelled anomaly segment.

    windows: (start_s, end_s) per sliding window; scores: anomaly score per window (1 - P(Normal));
    peak: the predicted incident extent (peak window grown over its same-label neighbours), or None for Normal.
    """
    iou = temporal_iou(peak, segment) if peak is not None else 0.0
    labels = window_labels(windows, segment)
    return {
        "peak_iou": round(iou, 4),
        "detected": bool(peak is not None and iou >= iou_threshold),
        "window_auc": round(roc_auc(scores, labels), 4),
        "n_windows": len(windows),
        "n_positive_windows": int(labels.sum()),
    }
