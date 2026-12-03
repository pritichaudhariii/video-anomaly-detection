"""CPU inference benchmark for the 3D CNN backbones, in PyTorch and optionally ONNX Runtime.

    vad bench --arch r3d_18 r2plus1d_18 mc3_18 --batch 1 4 --clips 20 --onnx --md docs/benchmark.md

Times one 16-frame 112px window (the unit `vad.classifier` feeds the model) on synthetic clips: a warm-up, then the
median and p95 latency per window and the throughput in windows per second. Weights do not change timing, so the run
uses the Kinetics-400 weights when torchvision can download them and random init otherwise, and says which.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .labels import CLASSES
from .model import ARCHS, build_model, count_parameters, to_tensor


@dataclass
class BenchResult:
    arch: str
    backend: str  # "torch" or "onnxruntime"
    batch: int
    clips: int
    median_ms: float  # per window
    p95_ms: float  # per window
    windows_per_s: float
    params_m: float
    size_mb: float
    weights: str  # "kinetics400" or "random"
    max_abs_diff: float | None = None  # ONNX logits vs PyTorch, same inputs


def synthetic_clips(n: int, frames: int = 16, size: int = 112, seed: int = 0) -> torch.Tensor:
    """n random uint8 clips pushed through the same normalisation as real frames -> (n, 3, T, H, W)."""
    rng = np.random.default_rng(seed)
    clips = rng.integers(0, 256, size=(n, frames, size, size, 3), dtype=np.uint8)
    return torch.stack([to_tensor(c) for c in clips])


def model_size_mb(model: torch.nn.Module) -> float:
    n = sum(p.numel() * p.element_size() for p in model.parameters())
    n += sum(b.numel() * b.element_size() for b in model.buffers())
    return n / 2**20


def load_model(arch: str, pretrained: bool = True) -> tuple[torch.nn.Module, str]:
    """Build the classifier; fall back to random init when the weights cannot be fetched (offline, SSL...)."""
    if pretrained:
        try:
            return build_model(len(CLASSES), arch, pretrained=True, freeze_until=None).eval(), "kinetics400"
        except Exception as exc:  # noqa: BLE001 - any download failure means "benchmark without weights"
            print(f"[bench] {arch}: pretrained weights unavailable ({type(exc).__name__}), using random init")
    return build_model(len(CLASSES), arch, pretrained=False, freeze_until=None).eval(), "random"


def _time_batches(run, x: torch.Tensor | np.ndarray, batch: int, clips: int, warmup: int) -> list[float]:
    """Call run(batch_input) over the clips; returns seconds per timed batch."""
    n_batches = max(1, clips // batch)
    for i in range(warmup):
        run(x[(i % n_batches) * batch:(i % n_batches) * batch + batch])
    times = []
    for i in range(n_batches):
        xb = x[i * batch:(i + 1) * batch]
        t0 = time.perf_counter()
        run(xb)
        times.append(time.perf_counter() - t0)
    return times


def _summarise(times: list[float], batch: int) -> tuple[float, float, float]:
    per_window = sorted(t / batch for t in times)
    median = statistics.median(per_window)
    p95 = per_window[min(len(per_window) - 1, int(round(0.95 * (len(per_window) - 1))))]
    return median * 1000, p95 * 1000, batch / statistics.mean(times)


def bench_torch(model: torch.nn.Module, x: torch.Tensor, batch: int, clips: int, warmup: int) -> tuple[float, float, float]:
    with torch.inference_mode():
        times = _time_batches(lambda xb: model(xb), x, batch, clips, warmup)
    return _summarise(times, batch)


def export_onnx(model: torch.nn.Module, path: str | Path, frames: int = 16, size: int = 112, opset: int = 17) -> Path:
    """Export with a dynamic batch axis (TorchScript exporter; the dynamo one does not target opset 17)."""
    example = torch.zeros(1, 3, frames, size, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # the TorchScript exporter is deprecated but still the opset-17 path
        torch.onnx.export(model, example, str(path), opset_version=opset, input_names=["clip"], output_names=["logits"],
                          dynamic_axes={"clip": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    return Path(path)


def bench_onnx(onnx_path: Path, x: np.ndarray, batch: int, clips: int, warmup: int, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    times = _time_batches(lambda xb: session.run(None, {"clip": xb}), x, batch, clips, warmup)
    return _summarise(times, batch), session


def run(archs: list[str], batches: list[int], clips: int = 20, onnx: bool = False, pretrained: bool = True,
        frames: int = 16, size: int = 112, warmup: int = 3, threads: int | None = None,
        onnx_dir: str | Path | None = None) -> list[BenchResult]:
    threads = threads or torch.get_num_threads()
    torch.set_num_threads(threads)
    n = max(clips, max(batches))
    x = synthetic_clips(n, frames, size)
    results: list[BenchResult] = []
    for arch in archs:
        model, weights = load_model(arch, pretrained)
        params_m = count_parameters(model)[0] / 1e6
        size_mb = model_size_mb(model)
        for batch in batches:
            med, p95, wps = bench_torch(model, x, batch, clips, warmup)
            results.append(BenchResult(arch, "torch", batch, clips, round(med, 1), round(p95, 1), round(wps, 2),
                                       round(params_m, 2), round(size_mb, 1), weights))
            print(f"[bench] {arch:12s} torch       batch={batch} median={med:7.1f} ms/window  p95={p95:7.1f}  {wps:5.2f} windows/s")
        if onnx:
            try:
                import onnxruntime  # noqa: F401
            except ImportError:
                print("[bench] onnxruntime not installed: pip install -e '.[bench]'")
                continue
            out_dir = Path(onnx_dir) if onnx_dir else Path(tempfile.mkdtemp(prefix="vad-bench-"))
            path = export_onnx(model, out_dir / f"{arch}.onnx", frames, size)
            onnx_mb = path.stat().st_size / 2**20
            x_np = x.numpy()
            with torch.inference_mode():
                ref = model(x[:1]).numpy()
            for batch in batches:
                (med, p95, wps), session = bench_onnx(path, x_np, batch, clips, warmup, threads)
                diff = float(np.abs(session.run(None, {"clip": x_np[:1]})[0] - ref).max())
                results.append(BenchResult(arch, "onnxruntime", batch, clips, round(med, 1), round(p95, 1), round(wps, 2),
                                           round(params_m, 2), round(onnx_mb, 1), weights, round(diff, 7)))
                print(f"[bench] {arch:12s} onnxruntime batch={batch} median={med:7.1f} ms/window  p95={p95:7.1f}  {wps:5.2f} windows/s"
                      f"  max|dlogit|={diff:.1e}")
            if onnx_dir is None:
                path.unlink(missing_ok=True)
    return results


def environment() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    env = {"cpu": cpu, "cores": str(os.cpu_count()), "torch_threads": str(torch.get_num_threads()),
           "torch": torch.__version__, "python": platform.python_version()}
    try:
        import onnxruntime

        env["onnxruntime"] = onnxruntime.__version__
    except ImportError:
        env["onnxruntime"] = "not installed"
    return env


def to_markdown(results: list[BenchResult], env: dict[str, str], frames: int = 16, size: int = 112, warmup: int = 3) -> str:
    weights = sorted({r.weights for r in results})
    lines = [
        "# Inference benchmark (CPU)",
        "",
        f"Measured with `vad bench` on {time.strftime('%Y-%m-%d')}: {env['cpu']}, {env['cores']} cores, "
        f"{env['torch_threads']} PyTorch threads (ONNX Runtime intra-op threads set to the same), "
        f"Python {env['python']}, PyTorch {env['torch']}, ONNX Runtime {env['onnxruntime']}, opset 17, CPU execution provider.",
        "",
        f"One *window* is one {frames}-frame clip at {size}x{size}, the unit `vad.classifier` feeds the model (a 4 s window every "
        f"2 s of video). Inputs are random pixels through the normal preprocessing; weights: {', '.join(weights)}. "
        f"Latency is per window (batch time / batch size) after {warmup} warm-up batches; "
        f"{results[0].clips} windows timed per cell. Numbers move with thermal state and background load, "
        "so treat them as one laptop run, not a spec sheet.",
        "",
        "| Architecture | Params (M) | Size (MB) | Backend | Batch | Median ms / window | p95 ms / window | Windows / s |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(f"| {r.arch} | {r.params_m:.2f} | {r.size_mb:.1f} | {r.backend} | {r.batch} | {r.median_ms:.1f} | "
                     f"{r.p95_ms:.1f} | {r.windows_per_s:.2f} |")
    diffs = [r for r in results if r.max_abs_diff is not None]
    if diffs:
        worst = max(r.max_abs_diff for r in diffs)
        lines += ["", f"ONNX Runtime logits match PyTorch on the same inputs to within {worst:.1e} (max abs difference across models)."]
    lines += [
        "",
        "Size is the fp32 state (parameters + buffers) for PyTorch and the exported `.onnx` file for ONNX Runtime; the 14-class "
        "head replaces the 400-class Kinetics head, so parameter counts are slightly below torchvision's published figures.",
        "",
        "Reproduce: `pip install -e '.[bench]'` then `vad bench --arch r3d_18 r2plus1d_18 mc3_18 --batch 1 4 --clips 20 --onnx --md docs/benchmark.md`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vad bench", description="CPU inference benchmark for the 3D CNN backbones")
    ap.add_argument("--arch", nargs="+", default=["r3d_18"], choices=sorted(ARCHS))
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--clips", type=int, default=20, help="windows timed per (arch, backend, batch) cell")
    ap.add_argument("--warmup", type=int, default=3, help="untimed batches before measuring")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--threads", type=int, help="CPU threads for both backends (default: torch.get_num_threads())")
    ap.add_argument("--onnx", action="store_true", help="also export to ONNX (opset 17) and time onnxruntime")
    ap.add_argument("--onnx-dir", help="keep the exported .onnx files here instead of a temp folder")
    ap.add_argument("--no-pretrained", action="store_true", help="random init, no download attempt")
    ap.add_argument("--md", help="write a markdown table to this path")
    ap.add_argument("--json", action="store_true", help="print results as JSON")
    args = ap.parse_args(argv)

    results = run(args.arch, args.batch, args.clips, args.onnx, not args.no_pretrained, args.frames, args.size,
                  args.warmup, args.threads, args.onnx_dir)
    env = environment()
    if args.json:
        print(json.dumps({"environment": env, "results": [asdict(r) for r in results]}, indent=2))
    else:
        print()
        print(to_markdown(results, env, args.frames, args.size, args.warmup))
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(to_markdown(results, env, args.frames, args.size, args.warmup))
        print(f"wrote {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
