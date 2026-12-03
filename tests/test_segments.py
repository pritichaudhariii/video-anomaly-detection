import json
import math

import numpy as np
import pytest

from vad.classifier import Prediction, Segment, pool_windows
from vad.eval_segments import evaluate_segments, load_segments
from vad.labels import CLASSES
from vad.metrics import roc_auc, segment_metrics, temporal_iou, window_labels

N = CLASSES.index("Normal")
A = CLASSES.index("Arson")
WINDOWS = [(i * 2.0, i * 2.0 + 4.0) for i in range(10)]  # 0-4, 2-6, ..., 18-22


def onehot(i, p=0.9):
    v = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    v[i] = p
    return v


def test_temporal_iou():
    assert temporal_iou((2, 6), (2, 6)) == 1.0
    assert temporal_iou((2, 6), (4, 8)) == pytest.approx(1 / 3)
    assert temporal_iou((0, 1), (5, 6)) == 0.0
    assert temporal_iou((0, 0), (0, 0)) == 0.0


def test_window_labels_short_incident_still_positive():
    # a 2 s incident inside 4 s windows: the windows that cover it are positive, their neighbours are not
    labels = window_labels(WINDOWS, (9.0, 11.0))
    assert labels.tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    # a long segment: windows need more than half their own length inside it
    assert window_labels(WINDOWS, (6.0, 16.0)).tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]


def test_roc_auc_rank_based_with_ties():
    assert roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
    assert roc_auc([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1]) == 1.0
    assert roc_auc([1.0, 1.0, 0.0, 0.0], [0, 0, 1, 1]) == 0.0
    assert roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert math.isnan(roc_auc([0.1, 0.2], [1, 1]))


def test_segment_metrics_perfect_and_shifted():
    scores = [0.05] * 10
    scores[4] = 0.95  # window 8-12
    perfect = segment_metrics(WINDOWS, scores, (8.0, 12.0), (8.0, 12.0))
    assert perfect == {"peak_iou": 1.0, "detected": True, "window_auc": 1.0, "n_windows": 10, "n_positive_windows": 1}
    late = segment_metrics(WINDOWS, scores, (10.0, 14.0), (8.0, 12.0))
    assert late["peak_iou"] == pytest.approx(1 / 3, abs=1e-3) and not late["detected"]
    missed = segment_metrics(WINDOWS, scores, None, (8.0, 12.0))
    assert missed["peak_iou"] == 0.0 and not missed["detected"] and missed["window_auc"] == 1.0


def test_pool_windows_carries_anomaly_scores_and_localisation():
    probs = np.stack([onehot(N)] * 4 + [onehot(A, 0.8)] * 2 + [onehot(N)] * 4)
    pred = pool_windows(probs, WINDOWS)
    assert pred.label == "Arson"
    assert pred.anomaly_scores.argmax() in (4, 5)
    assert pred.segments[0].anomaly_score == pytest.approx(0.1, abs=1e-3)
    assert pred.segments[4].anomaly_score == pytest.approx(1 - 0.2 / 13, abs=1e-3)
    assert pred.peak_segment.start_s == 8.0 and pred.peak_extent == (8.0, 14.0)  # two adjacent Arson windows
    loc = pred.localisation((8.0, 14.0))
    assert loc == {"peak_iou": 1.0, "detected": True, "window_auc": 1.0, "n_windows": 10, "n_positive_windows": 2}
    assert pred.localisation((8.0, 12.0))["peak_iou"] == pytest.approx(2 / 3, abs=1e-3)
    assert pred.localisation((16.0, 22.0))["detected"] is False
    assert pool_windows(np.stack([onehot(N, 0.95)] * 3), WINDOWS[:3]).peak_extent is None


class FakeClassifier:
    """Peaks at the segment given per video name; Normal videos get a flat normal prediction."""

    def __init__(self, truth):
        self.truth = truth

    def predict(self, path):
        start, end, label = self.truth[path]
        if label == "Normal":
            return pool_windows(np.stack([onehot(N, 0.95)] * 10), WINDOWS)
        probs = np.stack([onehot(CLASSES.index(label), 0.8) if s >= start and e <= end else onehot(N) for s, e in WINDOWS])
        return pool_windows(probs, WINDOWS)


def test_evaluate_segments_aggregates(tmp_path):
    # two or more anomalous windows per incident: top-3 pooling treats a single window out of ten as Normal
    truth = {"Arson/a1.mp4": [8.0, 14.0, "Arson"], "Fighting/f1.mp4": [2.0, 10.0, "Fighting"],
             "Normal_Videos_event/n1.mp4": [0, 0, "Normal"]}
    seg_file = tmp_path / "segments.json"
    seg_file.write_text(json.dumps(truth))
    segments = load_segments(seg_file)
    clf = FakeClassifier({str(tmp_path / k): tuple(v) for k, v in truth.items()})
    result = evaluate_segments(clf, segments, tmp_path)
    assert result["n_videos"] == 3 and result["n_anomaly"] == 2 and result["n_normal"] == 1
    assert result["mean_peak_iou"] == 1.0 and result["detection_rate"] == 1.0 and result["label_accuracy"] == 1.0
    assert result["mean_window_auc"] == 1.0 and result["false_alarm_rate"] == 0.0
    rows = {r["video"]: r for r in result["videos"]}
    assert rows["Normal_Videos_event/n1.mp4"]["false_alarm"] is False
    assert rows["Fighting/f1.mp4"]["n_positive_windows"] == 3

    only = evaluate_segments(clf, segments, tmp_path, only={str(tmp_path / "Arson/a1.mp4")})
    assert only["n_videos"] == 1 and only["false_alarm_rate"] is None


def test_detection_requires_the_right_label():
    pred = Prediction("Fighting", 0.8, {"Fighting": 0.8}, [Segment(8.0, 12.0, "Fighting", 0.8, 0.9)], 12.0)

    class Clf:
        def predict(self, path):
            return pred

    result = evaluate_segments(Clf(), {"v.mp4": (8.0, 12.0, "Arson")})
    row = result["videos"][0]
    assert row["peak_iou"] == 1.0 and row["label_correct"] is False and row["detected"] is False


def test_load_segments_rejects_bad_interval(tmp_path):
    f = tmp_path / "segments.json"
    f.write_text(json.dumps({"x.mp4": [5, 5, "Arson"]}))
    with pytest.raises(ValueError):
        load_segments(f)
