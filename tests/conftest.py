import json

import cv2
import numpy as np
import pytest


def write_video(path, frames=90, fps=30, size=(160, 120)):
    """Synthetic clip: a square moving left to right; frame index encoded in the red channel."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert vw.isOpened()
    for i in range(frames):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :, 2] = min(255, i * 2)  # BGR: red channel
        x = int(i / frames * (size[0] - 20))
        img[50:70, x:x + 20] = (255, 255, 255)
        vw.write(img)
    vw.release()
    return path


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "clip.avi")


@pytest.fixture
def dataset_dir(tmp_path):
    segments = {}
    for folder, n in (("Arson", 4), ("Fighting", 4), ("Normal_Videos_event", 6), ("README_not_a_class", 1)):
        d = tmp_path / "data" / folder
        d.mkdir(parents=True)
        for i in range(n):
            write_video(d / f"{folder}{i:03d}.avi", frames=20)
            if folder != "README_not_a_class":
                label = "Normal" if folder.startswith("Normal") else folder
                segments[f"{folder}/{folder}{i:03d}.avi"] = [0, 0, "Normal"] if label == "Normal" else [0.0, 0.5, label]
    (tmp_path / "data" / "segments.json").write_text(json.dumps(segments))
    return tmp_path / "data"
