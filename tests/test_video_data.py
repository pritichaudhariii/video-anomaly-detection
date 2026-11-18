import numpy as np
import pytest

from vad.data import class_weights, index_folder, read_split, stratified_split, write_split
from vad.labels import CLASSES, normalise
from vad.video import probe, read_frames, sample_clip, sliding_windows, uniform_indices


def test_probe_and_sample_clip(video):
    info = probe(video)
    assert info.frames == 90 and info.fps == pytest.approx(30, abs=1)
    clip = sample_clip(video, num_frames=16, size=112)
    assert clip.shape == (16, 112, 112, 3) and clip.dtype == np.uint8
    red = clip[:, :, :, 0].mean(axis=(1, 2))
    assert np.all(np.diff(red) > 0), "frames must be in temporal order"


def test_read_frames_handles_repeats_and_out_of_range(video):
    clip = read_frames(video, [0, 0, 5, 500], size=64)
    assert clip.shape == (4, 64, 64, 3)
    assert np.array_equal(clip[0], clip[1])


def test_uniform_indices():
    assert uniform_indices(160, 16) == list(range(5, 160, 10))
    assert uniform_indices(4, 8) == sorted(uniform_indices(4, 8)) and max(uniform_indices(4, 8)) <= 3
    rng = np.random.default_rng(0)
    j = uniform_indices(160, 16, jitter=True, rng=rng)
    assert all(10 * i <= v < 10 * (i + 1) for i, v in enumerate(j))


def test_sliding_windows(video):
    wins = sliding_windows(video, num_frames=8, window_s=1.0, stride_s=0.5, size=64)
    assert len(wins) == 5
    assert wins[0].start_s == 0 and wins[-1].end_s == pytest.approx(3.0, abs=0.1)
    assert all(w.frames.shape == (8, 64, 64, 3) for w in wins)


def test_bad_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(IOError):
        probe(bad)


def test_label_normalisation():
    assert normalise("Normal_Videos_event") == "Normal"
    assert normalise("Road_Accidents") == "RoadAccidents"
    assert normalise("Shoplifting") == "Shoplifting"
    with pytest.raises(KeyError):
        normalise("Cats")


def test_index_split_and_weights(dataset_dir, tmp_path):
    samples = index_folder(dataset_dir)
    assert {s.label for s in samples} == {"Arson", "Fighting", "Normal"}
    tr, va, te = stratified_split(samples, seed=1)
    assert len(tr) + len(va) + len(te) == len(samples)
    assert not {s.path for s in tr} & {s.path for s in te}
    assert {s.label for s in te} == {"Arson", "Fighting", "Normal"}
    w = class_weights(tr, len(CLASSES))
    assert w[CLASSES.index("Normal")] < w[CLASSES.index("Arson")]
    assert w[CLASSES.index("Shooting")] == 0.0
    write_split(tmp_path / "s.csv", te)
    assert read_split(tmp_path / "s.csv") == te
