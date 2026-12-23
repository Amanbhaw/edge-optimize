# edge-optimize-onnx
One command to make a model edge-ready: **audit + INT8/FP16/fuse + an honest FP32-fidelity gate that refuses to ship a collapsed model**.

Naive full-model INT8 silently destroys detector heads (YOLO mAP -> 0) while size/speed look great. This tool keeps the detection head in full precision, calibrates against outliers, and **measures how faithfully the optimized model reproduces the FP32 model's outputs on your own footage — then refuses to pass a collapsed model.**

> **Honest scope.** The gate measures *fidelity to the FP32 model* (output + top-1% signal correlation), i.e. whether quantization changed the outputs — it is **not** a ground-truth mAP/top-1 check against labels. Validate task accuracy on your own labelled set. Latency is timed on the best available ONNX Runtime provider; a **CPU number does not predict a TensorRT/Jetson GPU** target (INT8 often runs *slower* on x86 CPU). `fuse` is ONNX Runtime graph optimization (operator fusion + const-fold), **not** custom kernels; there is no INT4/pruning here.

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

## Measured on real YOLO11n (COCO, 128-image val)

| precision | size | mAP50 | mAP50-95 | CPU p50 | GPU p50 (CUDA, GTX 1650) |
|-----------|------|-------|----------|---------|--------------------------|
| FP32 | 10.70 MB | 0.676 | 0.508 | 55 ms | 9.3 ms |
| FP16 | 5.41 MB | 0.677 | 0.507 | 50 ms | 21.7 ms |
| INT8 | 3.34 MB | 0.564 | 0.415 | 30 ms | 18.1 ms |

Takeaways (measured, not claimed): **FP16 is lossless at half the size.** **INT8** is smallest and fastest *on CPU* but costs ~17% mAP here — a post-training-quantization floor on a compact 2.6M-param model (calibration method, mixed precision, bias-correction and outlier-clipping were all tried and none recover it; only QAT does). And the quant **speedup is hardware-dependent**: on a GTX 1650 (no tensor cores) via ONNX Runtime, FP32 is actually fastest and FP16/INT8 are slower — the INT8 GPU win needs TensorRT (`trtexec --int8`, DP4A/Tensor Cores). Always measure on your own target.

> **Recovering the INT8 accuracy (QAT).** This package does post-training quantization only. The ~17% INT8 mAP loss is recoverable with quantization-aware training — a separate workflow that needs PyTorch, a GPU, and representative (unlabeled) images. Measured here with label-free FP32-teacher distillation (held-out COCO split): the INT8 mAP50-95 gap vs FP32 shrinks to **-2.1% (YOLO11n), -0.6% (YOLO11s), -0.2% (YOLO11m)**, i.e. essentially FP32-level, with the result exported to a validated deployable QDQ ONNX. QAT is not bundled here (keeps this tool dependency-light); it is available as a separate workflow/service.

> **Jetson / TensorRT (`--tensorrt`).** The default INT8 graph uses asymmetric UINT8 activations (native to x86/ARM CPUs, whose VNNI MAC is `u8 x s8`) and an INT32 bias — ONNX Runtime runs it fine, but **TensorRT 10.x rejects it**: the GPU INT8 path (DP4A/IMMA) is `s8 x s8`, so it needs symmetric INT8 (zero-point 0), and it folds the bias itself so a quantized bias breaks the engine build. Pass `--tensorrt` to emit a TensorRT-buildable QDQ: symmetric INT8 activations + FP32 bias. Costs a little activation accuracy vs the default (measured here: percentile calibration recovers most of it; the rest is a QAT job). Portability: the output is standard **QDQ-format** ONNX (not CPU-specific QOperator), so one file runs on ORT-CPU, ORT-ARM and TensorRT-GPU. Note that bit-identical output across those backends is not possible (different kernels and accumulation) — task accuracy stays consistent within measurement noise; verify the engine build and mAP on your actual Jetson with `trtexec --onnx=model_int8.onnx --int8`.

> **Any format in (`load_any`).** Point the tool at almost any model and it converts to ONNX first, then runs the same pipeline: `.onnx` (passthrough), YOLOv8/9/11 `.pt` (ultralytics), a generic PyTorch `nn.Module` `.pt` (needs `--shape`), or TensorFlow — SavedModel dir, `.h5`/`.keras` (Keras), `.tflite` (via `tf2onnx`, `pip install edge-optimize-onnx[tf]`). ONNX is the portable layer, so one optimized file then runs on CPU / ARM / Jetson / Windows. This is standard conversion (ONNX, tf2onnx), not a new format — honest limits: a weights-only `state_dict` `.pt` (no architecture) and a frozen `.pb` (no node names) can't be auto-converted; export those to ONNX yourself first.

> **Transformer / ReID models (ViT, CLIP, BERT).** Naive static INT8 collapses a transformer embedding model (measured: CLIP ViT-B/16 image embeddings dropped to ~0.40 cosine vs FP32) because one per-tensor scale cannot cover the post-GELU and post-softmax outliers. `quantize_transformer()` auto-handles it: qkv / out_proj / fc1 go to dynamic per-token INT8, and the MLP down-projection (fc2, whose GELU-output activation carries the outliers) keeps its activation in float and compresses only its weight (weight-only n-bit). Measured on CLIP ViT-B/16 image embeddings (cosine vs FP32): `fc2_bits=8` -> 0.994 @ 3.72x, `fc2_bits=4` -> 0.989 @ 4.39x. Standard ONNX (runs on ORT / TensorRT), no custom kernels. SmoothQuant is available but off by default (measured: it did not help this model). Validate real ReID Rank-1 on your own gallery; the cosine figures are on the CLIP backbone as an architecture proxy.

> **Hardware routing policy (measured — `optimization_route()` / `mixed_precision_budget()`).** Which recipe actually holds up depends on the model family *and* the runtime target. Measured on CLIP ViT-B/16 (embedding cosine vs FP32) and YOLO11n (COCO):
>
> | model | runtime | recipe | result |
> |---|---|---|---|
> | Transformer / ViT / ReID | **ONNX Runtime** (CPU/CUDA-EP) | `quantize_transformer` (dynamic per-token INT8 + fc2 weight-only) | **0.994 @ 3.72x** — passes 0.985 gate ✅ |
> | Transformer / ViT / ReID | **TensorRT** (Jetson) | **FP16 engine** (`trtexec --fp16`) | near-lossless (FP16 expected); static INT8 PTQ collapses (measured 0.08–0.64), label-free QAT reached 0.927 (measured, below gate) |
> | CNN / YOLO / detector | **TensorRT** | static symmetric INT8 (`--tensorrt`) | FP16 lossless; INT8 ~−17% mAP PTQ (QAT recovers) |
> | CNN / YOLO / detector | **ONNX Runtime** | static INT8 QDQ | ~3.2x smaller, fidelity ~0.96 |
>
> **Why single-scale INT8 fails on a TensorRT transformer (and what to do).** A single static per-tensor INT8 scale collapses a ViT: measured per-block error on ViT-B/16 is spread across the middle blocks (block 5 worst d=0.075, block 8 best d=0.011), and by the additive quadrature budget (cosine ≈ 1 − Σ d_i of INT8 blocks) passing ≥0.985 leaves only ~1–2 of 12 blocks single-INT8 — no benefit (`mixed_precision_budget(measured_d_i)` computes this). Two sound options: **(a) full FP16** (simplest, equivalent on FP16-capable Jetson), or **(b) dual-residual INT8** (next note) — FP16-level accuracy at 2× smaller weights, the win on INT8-only / memory-bound edge hardware.

> **TensorRT INT8 for transformers via dual-residual (`dual_residual_quantize` / `trt_dual_reference`).** TensorRT's INT8 path needs a *static, per-tensor, symmetric* scale — no dynamic per-token tricks — and a single 8-bit grid (255 levels) collapses a ViT (measured: CLIP ViT-B/16 static symmetric INT8 embedding cosine = **0.08** MinMax / **0.76** static-MAX). Fix without FP16 or retraining: split each activation into a **coarse int8 q1 + a fine residue int8/int4 q2** (scale2 = scale1/127 or /15). The residue is bounded by construction (`±scale1/2`), so there is no calibration drift. Stacking `[q1;q2]` on the **batch axis** runs it as **one standard INT8 GEMM against a single 1×-INT8 weight** (2× smaller than FP16), which builds a TensorRT engine natively (verified: the fused MatMul compiles to a 2.4 MB INT8 engine). Measured end-to-end CLIP ViT-B/16 embedding cosine vs FP32 (static MAX×1.15 calibration): **8+8 → 0.99969, 8+4 → 0.99932** — i.e. FP16-level accuracy at **2× smaller weights** than FP16, on INT8-only tensor cores. Best fit: memory-/bandwidth-bound edge inference and INT8-only NPUs; on FP16-capable Jetson, plain FP16 is simpler and equivalent. For ReID/retrieval, `verify_reid_drift(fp32_emb, quant_emb, gallery_margin)` reports the exact worst-case chord drift (`2√(2(1−cos))`) and whether Rank-1 is geometrically guaranteed safe. (Standard residual/stacked quantization; cosine is on the CLIP backbone as a proxy — validate real ReID Rank-1 on your gallery. Full end-to-end multi-layer ViT→engine export on a real Jetson is not yet verified here.)

> **Verifiable optimization certificate.** Every run writes a tamper-evident certificate next to the output model (`<model>.cert.json` + a human-readable `.cert.txt`): SHA256 of the input model, the output model and the calibration set, the measured fidelity, the exact environment, and an integrity digest over the whole body. Anyone can re-check it with `edge-optimize --verify-cert model_int8.onnx.cert.json` — edit any number or swap the model and the hash no longer matches. It lets a client **verify** the before/after was not faked, instead of trusting a vendor's "same accuracy" claim. (This is a trust/reproducibility layer, not new math.)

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
