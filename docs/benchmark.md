# Inference benchmark (CPU)

Measured with `vad bench` on 2026-12-03: Apple M2, 8 cores, 4 PyTorch threads (ONNX Runtime intra-op threads set to the same), Python 3.12.7, PyTorch 2.15.0, ONNX Runtime 1.32.0, opset 17, CPU execution provider.

One *window* is one 16-frame clip at 112x112, the unit `vad.classifier` feeds the model (a 4 s window every 2 s of video). Inputs are random pixels through the normal preprocessing; weights: kinetics400. Latency is per window (batch time / batch size) after 3 warm-up batches; 20 windows timed per cell. Numbers move with thermal state and background load, so treat them as one laptop run, not a spec sheet.

| Architecture | Params (M) | Size (MB) | Backend | Batch | Median ms / window | p95 ms / window | Windows / s |
|---|---:|---:|---|---:|---:|---:|---:|
| r3d_18 | 33.17 | 126.6 | torch | 1 | 376.3 | 471.3 | 2.56 |
| r3d_18 | 33.17 | 126.6 | torch | 4 | 523.2 | 909.2 | 1.60 |
| r3d_18 | 33.17 | 126.5 | onnxruntime | 1 | 307.6 | 334.8 | 3.29 |
| r3d_18 | 33.17 | 126.5 | onnxruntime | 4 | 265.1 | 275.2 | 3.75 |
| r2plus1d_18 | 31.31 | 119.5 | torch | 1 | 217.1 | 266.4 | 4.45 |
| r2plus1d_18 | 31.31 | 119.5 | torch | 4 | 274.0 | 327.5 | 3.59 |
| r2plus1d_18 | 31.31 | 119.4 | onnxruntime | 1 | 254.7 | 268.6 | 3.88 |
| r2plus1d_18 | 31.31 | 119.4 | onnxruntime | 4 | 272.4 | 332.5 | 3.45 |
| mc3_18 | 11.50 | 43.9 | torch | 1 | 350.1 | 422.0 | 2.76 |
| mc3_18 | 11.50 | 43.9 | torch | 4 | 403.2 | 682.9 | 2.09 |
| mc3_18 | 11.50 | 43.9 | onnxruntime | 1 | 276.0 | 328.0 | 3.52 |
| mc3_18 | 11.50 | 43.9 | onnxruntime | 4 | 309.3 | 386.7 | 3.09 |

ONNX Runtime logits match PyTorch on the same inputs to within 1.6e-06 (max abs difference across models).

Size is the fp32 state (parameters + buffers) for PyTorch and the exported `.onnx` file for ONNX Runtime; the 14-class head replaces the 400-class Kinetics head, so parameter counts are slightly below torchvision's published figures.

Reproduce: `pip install -e '.[bench]'` then `vad bench --arch r3d_18 r2plus1d_18 mc3_18 --batch 1 4 --clips 20 --onnx --md docs/benchmark.md`.
