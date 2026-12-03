"""Temporal localisation evaluation against a `segments.json` next to the dataset.

Format (one labelled anomaly segment per video, seconds; Normal videos use [0, 0, "Normal"]):

    {
      "Arson/Arson001_x264.mp4": [12.0, 30.5, "Arson"],
      "Normal_Videos_event/Normal_Videos003_x264.mp4": [0, 0, "Normal"]
    }

Paths are relative to the dataset root (absolute paths also work). `vad.train` picks the file up automatically and
scores the test-split videos it lists; `vad eval-segments` runs it on any checkpoint.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .classifier import Classifier
from .labels import NORMAL


def load_segments(path: str | Path) -> dict[str, tuple[float, float, str]]:
    data = json.loads(Path(path).read_text())
    out = {}
    for video, (start, end, label) in data.items():
        if label != NORMAL and end <= start:
            raise ValueError(f"{video}: segment end must be after start, got [{start}, {end}]")
        out[video] = (float(start), float(end), str(label))
    return out


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None and not math.isnan(v)]
    return round(sum(values) / len(values), 4) if values else None


def evaluate_segments(classifier: Classifier, segments: dict[str, tuple[float, float, str]], root: str | Path | None = None,
                      only: set[str] | None = None, iou_threshold: float = 0.5) -> dict:
    """Score every listed video (optionally restricted to `only`, e.g. the test split) and aggregate.

    Returns per-video rows plus: mean peak IoU and detection rate (IoU >= threshold with the right label) over anomaly
    videos, mean window-level AUC, and the false-alarm rate on Normal videos.
    """
    root = Path(root) if root else None
    rows = []
    for video, (start, end, label) in sorted(segments.items()):
        path = Path(video) if Path(video).is_absolute() or root is None else root / video
        if only is not None and str(path) not in only and video not in only:
            continue
        pred = classifier.predict(str(path))
        row = {"video": video, "label": label, "predicted": pred.label, "confidence": pred.confidence}
        if label == NORMAL:
            row["false_alarm"] = pred.is_anomaly
        else:
            row.update(pred.localisation((start, end), iou_threshold))
            row["label_correct"] = pred.label == label
            row["detected"] = bool(row["detected"] and row["label_correct"])
        rows.append(row)

    anomalies = [r for r in rows if r["label"] != NORMAL]
    normals = [r for r in rows if r["label"] == NORMAL]
    return {
        "iou_threshold": iou_threshold,
        "n_videos": len(rows),
        "n_anomaly": len(anomalies),
        "n_normal": len(normals),
        "mean_peak_iou": _mean([r["peak_iou"] for r in anomalies]),
        "detection_rate": _mean([float(r["detected"]) for r in anomalies]),
        "label_accuracy": _mean([float(r["label_correct"]) for r in anomalies]),
        "mean_window_auc": _mean([r["window_auc"] for r in anomalies]),
        "false_alarm_rate": _mean([float(r["false_alarm"]) for r in normals]),
        "videos": rows,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Temporal localisation metrics against segments.json")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--segments", required=True, help="segments.json (video -> [start_s, end_s, label])")
    ap.add_argument("--root", help="dataset root for relative video paths (default: the folder of segments.json)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    from .classifier import CNNClassifier

    root = args.root or Path(args.segments).parent
    result = evaluate_segments(CNNClassifier(args.checkpoint), load_segments(args.segments), root, iou_threshold=args.iou)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"videos={result['n_videos']} anomaly={result['n_anomaly']} normal={result['n_normal']}")
        print(f"mean peak IoU={result['mean_peak_iou']}  detection@{args.iou}={result['detection_rate']}  "
              f"label acc={result['label_accuracy']}  window AUC={result['mean_window_auc']}  "
              f"false alarms={result['false_alarm_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
