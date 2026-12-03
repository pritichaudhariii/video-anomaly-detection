"""Video decoding and clip sampling with OpenCV.

A 3D CNN consumes fixed-size clips (T x H x W x 3). For training we sample one
clip uniformly across the video; for inference we slide a window over the
whole video so the anomaly can be localised in time.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    frames: int
    fps: float
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    info = VideoInfo(str(path), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0,
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def _resize_center_crop(frame: np.ndarray, size: int, short_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = short_side / min(h, w)
    frame = cv2.resize(frame, (max(size, round(w * scale)), max(size, round(h * scale))), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    return frame[top:top + size, left:left + size]


def read_frames(path: str | Path, indices: list[int], size: int = 112, short_side: int = 128) -> np.ndarray:
    """Decode the given frame indices (sorted, may repeat) -> uint8 RGB array (T, size, size, 3)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    wanted = sorted(set(indices))
    got: dict[int, np.ndarray] = {}
    pos, last = 0, None
    for idx in wanted:
        # sequential grab() is much faster than seeking for nearby frames
        while pos <= idx:
            ok = cap.grab()
            if not ok:
                break
            if pos == idx:
                ok, frame = cap.retrieve()
                if ok:
                    last = _resize_center_crop(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size, short_side)
            pos += 1
        if last is not None:
            got[idx] = last
    cap.release()
    if not got:
        raise OSError(f"no frames decoded from {path}")
    fallback = got[max(got)]
    return np.stack([got.get(i, fallback) for i in indices])


def uniform_indices(total: int, num: int, jitter: bool = False, rng: np.random.Generator | None = None) -> list[int]:
    if total <= 0:
        return [0] * num
    edges = np.linspace(0, total, num + 1)
    if jitter:
        rng = rng or np.random.default_rng()
        idx = [int(rng.uniform(a, max(a, b - 1))) for a, b in zip(edges[:-1], edges[1:], strict=False)]
    else:
        idx = [int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:], strict=False)]
    return [min(i, total - 1) for i in idx]


def sample_clip(path: str | Path, num_frames: int = 16, size: int = 112, train: bool = False, rng=None) -> np.ndarray:
    info = probe(path)
    return read_frames(path, uniform_indices(info.frames, num_frames, jitter=train, rng=rng), size)


@dataclass
class Window:
    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    frames: np.ndarray


def sliding_windows(path: str | Path, num_frames: int = 16, window_s: float = 4.0, stride_s: float = 2.0,
                    size: int = 112, max_windows: int = 64) -> list[Window]:
    """Split a video into overlapping windows; each window is sampled down to `num_frames` frames."""
    info = probe(path)
    win = max(1, int(window_s * info.fps))
    stride = max(1, int(stride_s * info.fps))
    starts = list(range(0, max(1, info.frames - win + 1), stride)) or [0]
    if len(starts) > max_windows:  # long videos: spread windows evenly
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).astype(int)]
    out = []
    for s in starts:
        e = min(info.frames, s + win)
        idx = [s + i for i in uniform_indices(e - s, num_frames)]
        out.append(Window(s, e, s / info.fps, e / info.fps, read_frames(path, idx, size)))
    return out
