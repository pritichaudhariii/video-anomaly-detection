import numpy as np

from vad.classifier import pool_windows
from vad.labels import CLASSES
from vad.metrics import report

N = CLASSES.index("Normal")
A = CLASSES.index("Arson")
F = CLASSES.index("Fighting")


def onehot(i, p=0.9):
    v = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    v[i] = p
    return v


def test_report_metrics():
    r = report([0, 0, 1, 1, 2], [0, 1, 1, 1, 2], ["a", "b", "c"])
    assert r["accuracy"] == 0.8
    assert r["per_class"]["a"] == {"precision": 1.0, "recall": 0.5, "f1": 0.667, "support": 2}
    assert r["confusion_matrix"][0] == [1, 1, 0]


def test_short_incident_in_long_normal_video_is_not_averaged_away():
    probs = np.stack([onehot(N)] * 20 + [onehot(A, 0.8)] * 2 + [onehot(N)] * 10)
    wins = [(i * 2.0, i * 2.0 + 4.0) for i in range(len(probs))]
    pred = pool_windows(probs, wins)
    assert pred.label == "Arson" and pred.is_anomaly
    assert pred.peak_segment.start_s == 40.0
    assert len(pred.segments) == 32


def test_all_normal_video():
    probs = np.stack([onehot(N, 0.95)] * 10)
    pred = pool_windows(probs, [(i, i + 1) for i in range(10)])
    assert pred.label == "Normal" and not pred.is_anomaly and pred.peak_segment is None


def test_label_excludes_normal_when_anomalous():
    v = onehot(N, 0.4)
    v[F] = 0.35
    pred = pool_windows(np.stack([v] * 3), [(0, 1), (1, 2), (2, 3)], normal_threshold=0.5)
    assert pred.label == "Fighting"
