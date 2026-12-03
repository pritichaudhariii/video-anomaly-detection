import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from vad.labels import CLASSES  # noqa: E402
from vad.model import build_model, count_parameters, to_tensor  # noqa: E402


def test_to_tensor_shape_and_normalisation():
    x = to_tensor(np.zeros((16, 112, 112, 3), np.uint8))
    assert x.shape == (3, 16, 112, 112)
    assert torch.all(x < 0)


@pytest.mark.parametrize("arch", ["r3d_18", "r2plus1d_18"])
def test_forward_and_freezing(arch):
    model = build_model(len(CLASSES), arch, pretrained=False, freeze_until="layer4").eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 8, 112, 112))
    assert out.shape == (2, len(CLASSES))
    total, trainable = count_parameters(model)
    assert 0 < trainable < total
    assert not any(p.requires_grad for p in model.stem.parameters())
    assert all(p.requires_grad for p in model.fc.parameters())


def test_train_one_epoch_and_classify(dataset_dir, tmp_path, video):
    from vad.classifier import CNNClassifier
    from vad.data import read_split
    from vad.train import parse_args, train

    out = tmp_path / "run"
    result = train(parse_args(["--data", str(dataset_dir), "--out", str(out), "--epochs", "1", "--batch", "2",
                               "--frames", "8", "--size", "64", "--no-pretrained", "--workers", "0", "--freeze-until", "layer4"]))
    assert (out / "best.pt").exists() and "accuracy" in result["test"]
    seg = result["segments"]  # dataset_dir ships a segments.json, scored on the test split only
    assert seg["n_videos"] == len(read_split(out / "splits" / "test.csv")) > 0
    assert seg["n_anomaly"] + seg["n_normal"] == seg["n_videos"] and all("predicted" in v for v in seg["videos"])
    pred = CNNClassifier(str(out / "best.pt"), device="cpu").predict(str(video))
    assert pred.label in CLASSES and abs(sum(pred.probabilities.values()) - 1) < 1e-2
