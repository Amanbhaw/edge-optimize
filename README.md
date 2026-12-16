# edge-optimize-onnx
One command to make an ONNX model edge-ready: **audit + INT8 quantize + measured before/after**.

```bash
pip install edge-optimize-onnx

# one command — input shape is auto-detected from the model
edge-optimize model.onnx

# CNN: a folder of .npy calibration samples gives real accuracy
edge-optimize yolo.onnx --calib ./calib_samples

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
- **Measured, not claimed** — reports real size, top-1 agreement, output correlation, and speed before vs after.
- Honest scope: INT8 speedup shows on large models and edge accelerators (Jetson/ARM); on tiny models or desktop x86 the quant overhead can make it slower — the tool measures and tells you. Validate accuracy on your own data; random calibration is a smoke-test only.
- Accuracy metric: top-1 agreement is meaningful for classifiers. For detection/segmentation (e.g. YOLO) the output is boxes, so use the output correlation as the proxy and validate task metrics (mAP) on your own set. Single-input models.

Dual-licensed: AGPL-3.0 (free) OR commercial (paid, for closed/proprietary use). See LICENSE. Commercial: https://github.com/Amanbhaw · https://fiverr.com/amanbhawsar198 · edge-AI optimization (Jetson/CPU)
