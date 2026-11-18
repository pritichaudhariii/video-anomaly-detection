"""Dataset indexing for UCF-Crime style folders.

Expected layout (the public UCF-Crime release, or any folder of the same shape):

    data/
      Abuse/Abuse001_x264.mp4
      Arrest/...
      Normal_Videos_event/...

Splits are stratified by class and grouped by *video* so clips from one video
never appear in both train and test.
"""
from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .labels import CLASS_TO_IDX, normalise

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov"}


@dataclass(frozen=True)
class Sample:
    path: str
    label: str

    @property
    def label_idx(self) -> int:
        return CLASS_TO_IDX[self.label]


def index_folder(root: str | Path) -> list[Sample]:
    root = Path(root)
    samples = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            label = normalise(class_dir.name)
        except KeyError:
            continue
        for f in sorted(class_dir.rglob("*")):
            if f.suffix.lower() in VIDEO_EXT:
                samples.append(Sample(str(f), label))
    return samples


def stratified_split(samples: list[Sample], val: float = 0.15, test: float = 0.15, seed: int = 42):
    by_class: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_class[s.label].append(s)
    rng = random.Random(seed)
    train, val_s, test_s = [], [], []
    for label in sorted(by_class):
        items = by_class[label][:]
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, round(n * test)) if n >= 3 else 0
        n_val = max(1, round(n * val)) if n >= 3 else 0
        test_s += items[:n_test]
        val_s += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    return train, val_s, test_s


def class_weights(samples: list[Sample], num_classes: int) -> list[float]:
    """Inverse-frequency weights for the loss (UCF-Crime is heavily imbalanced towards Normal)."""
    counts = Counter(s.label_idx for s in samples)
    total = sum(counts.values())
    return [total / (num_classes * counts[i]) if counts.get(i) else 0.0 for i in range(num_classes)]


def write_split(path: str | Path, samples: list[Sample]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label"])
        for s in samples:
            w.writerow([s.path, s.label])


def read_split(path: str | Path) -> list[Sample]:
    with open(path, newline="") as fh:
        return [Sample(r["path"], r["label"]) for r in csv.DictReader(fh)]
