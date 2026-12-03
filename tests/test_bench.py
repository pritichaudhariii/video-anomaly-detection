import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from vad import bench  # noqa: E402


def test_torch_bench_small_model_reports_latency():
    results = bench.run(["r3d_18"], [1, 2], clips=2, onnx=False, pretrained=False, frames=4, size=32, warmup=1)
    assert [r.batch for r in results] == [1, 2] and all(r.backend == "torch" for r in results)
    r = results[0]
    assert r.median_ms > 0 and r.p95_ms >= r.median_ms and r.windows_per_s > 0
    assert 30 < r.params_m < 35 and r.size_mb > 100 and r.weights == "random"
    md = bench.to_markdown(results, bench.environment(), frames=4, size=32, warmup=1)
    assert "| r3d_18 |" in md and "random" in md


def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    results = bench.run(["mc3_18"], [1], clips=2, onnx=True, pretrained=False, frames=4, size=32, warmup=1, onnx_dir=tmp_path)
    backends = {r.backend for r in results}
    assert backends == {"torch", "onnxruntime"}
    ort = next(r for r in results if r.backend == "onnxruntime")
    assert (tmp_path / "mc3_18.onnx").exists() and ort.max_abs_diff is not None and ort.max_abs_diff < 1e-3
    assert ort.size_mb > 10


def test_cli_json(capsys):
    assert bench.main(["--arch", "r3d_18", "--batch", "1", "--clips", "1", "--warmup", "0", "--frames", "4", "--size", "32",
                       "--no-pretrained", "--json"]) == 0
    out = capsys.readouterr().out
    assert '"results"' in out and '"cpu"' in out
