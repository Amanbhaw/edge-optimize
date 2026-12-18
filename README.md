# edge-optimize-onnx
One command to make a model edge-ready: **audit + INT8/FP16/fuse + a real accuracy gate that refuses to ship a blind model**.

Naive full-model INT8 silently destroys detector heads (YOLO mAP -> 0) while size/speed look great. This tool keeps the detection head in full precision, calibrates against outliers, and **measures accuracy on your own footage — then refuses to pass a collapsed model.**

```bash
pip install edge-optimize-onnx

# one command — input shape auto-detected. A YOLOv8/9/11 .pt is auto-exported to ONNX first.
edge-optimize yolov8n.pt
edge-optimize model.onnx

# real accuracy: a folder of .npy samples from YOUR footage (calibration + the gate)
edge-optimize yolo.onnx --calib ./calib_samples

# detector tuning: keep the whole DFL head FP32, clip glare/outliers
edge-optimize yolo.onnx --calib ./calib --head-hops 6 --calib-method percentile

# pick the optimization: int8 (default) | fuse (graph optimization) | fp16
edge-optimize model.onnx --mode fuse
```
Each run writes `*_report.json` and `*_report.md` (size, latency, top-1 agreement, correlation) — a ready client deliverable.

Or from Python:

```python
from edge_optimize import optimize

# MLP / transformer (Gemm/MatMul) -> dynamic INT8
optimize("mlp.onnx", input_shape=(1,784))

# CNN (Conv) -> static INT8, QDQ, per-channel. Pass real images as calibration:
calib = [img.astype("float32") for img in my_images[:32]]   # each shape (1,C,H,W)
optimize("yolo.onnx", input_shape=(1,3,640,640), calib=calib)
# no calib? pass input_shape alone -> random calibration (smoke-test only, not real accuracy)
# [audit] params/ops/cnn  [result] % smaller | speedup | top1 % | corr  [output] model_int8.onnx
```
- **MLP/transformer** (Gemm/MatMul) -> dynamic INT8 (no calibration needed).
- **CNN/Conv** (ResNet, YOLO, MobileNet, video models) -> static INT8 QDQ per-channel with calibration.
- **Modes**: `int8` (default), `fuse` (portable operator fusion + const-fold, zero accuracy change), `fp16` (needs `pip install onnxconverter-common`). Input shape auto-detected; multi-input models handled.
- **Accuracy gate** — `--gate` (default 0.90) uses a top-1% signal-correlation on real inputs; a model whose detection signal collapsed FAILS and is flagged "do NOT ship". Full-tensor correlation alone hides detector collapse, so the gate watches the signal that matters.
- **Mixed precision** — `--head-hops` keeps the output-adjacent layers (detection/regression head) in full precision. YOLO DFL heads need ~6. `--quant-head` to force the head into INT8 (smaller, risky).
- **Calibration** — `--calib-method percentile` (default, 99.99) clips outliers like water glare so the real 99% of the signal is not crushed into a few INT8 levels; `entropy` and `minmax` also available.
- **.pt input** — a YOLOv8/9/11 PyTorch `.pt` is auto-exported to ONNX (needs `ultralytics`); YOLOv7/custom `.pt` export via that repo, then pass the `.onnx`.
- **Jetson/GPU** — INT8 QDQ accelerates CPU/ARM; on CUDA, compile the mixed-precision ONNX with TensorRT (`trtexec --int8 --fp16`) so the QDQ nodes run on Tensor Cores.
- **Measured, not claimed** — reports real size, top-1 agreement, output correlation, signal correlation, and speed before vs after.
- Honest scope: INT8 speedup shows on large models and edge accelerators (Jetson/ARM); on tiny models or desktop x86 the quant overhead can make it slower — the tool measures and tells you. Validate accuracy on your own data; random calibration is a smoke-test only.
- Accuracy metric: top-1 agreement is meaningful for classifiers. For detection/segmentation (e.g. YOLO) the output is boxes, so use the output correlation as the proxy and validate task metrics (mAP) on your own set. Single-input models.

Dual-licensed: AGPL-3.0 (free) OR commercial (paid, for closed/proprietary use). See LICENSE. Commercial: https://github.com/Amanbhaw · https://fiverr.com/amanbhawsar198 · edge-AI optimization (Jetson/CPU)
