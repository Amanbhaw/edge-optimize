# runtime — zero-dependency batched preprocessing + ONNX Runtime / TensorRT wrapper

Deployment layer for running ANY ONNX vision model fast on small hardware (Jetson Orin,
CPU) at the **same accuracy** as its native (cv2 / PIL / ultralytics) preprocessing.

This complements the rest of `edge-optimize`:

- **optimize** (`edge_optimize/`) — quantize / fuse the model + prove accuracy + certificate.
- **runtime** (this folder) — bit-exact C preprocess + batch N crops into one `session.run`
  + select the execution provider / TensorRT engine + a fidelity gate. **Inference stays in
  ONNX Runtime / TensorRT** (a pure-C inference rewrite was measured slower — ORT/TRT are
  already optimized C++/CUDA).
- **cruntime** (`cruntime/`) — zero-dep C INT8 kernels for MCU / bare-metal targets that
  cannot run ORT/TRT at all. Different niche; not for Jetson.

## What it does

`EdgeModel(onnx, reference="auto"|cv2|pil|letterbox|exact, dst_hw=, crop_pct=, use_trt=)`:
- probes the input, auto-picks the training-resize reference (yolo→letterbox, osnet/reid→cv2,
  else→pil imagenet),
- preprocesses N crops in C (`libedge_prep.so`) straight into one NCHW batch — no numpy/cv2
  temporaries, allocation-free per call, `dst<=2048`,
- runs one `session.run`, selects TensorRT / CUDA / CPU,
- `fidelity_gate()` compares C-fast preprocess vs the model's true reference through the model
  and auto-falls-back to exact mode if cosine < 0.9995 or top-1/rank-1 disagree.

## Build

```sh
gcc -O3 -std=c11 -march=native -fPIC -shared \
    runtime/csrc/edge_prep_unified.c -lm -o runtime/libedge_prep.so
```

On Jetson (aarch64) the same source compiles with NEON; the vertical reduction is selected
per-arch (`#if __aarch64__`), with both the mainline NEON (`>>18`) and Tegra Carotene
(`>>22`) reductions available — pick whichever reports `max_uint8_diff==0` on the device.

## Measured (with provenance — only what was actually run)

- **Preprocess bit-exactness, x86 AVX2 (independently verified):** `prep_one_cv2_stretch` vs
  `cv2.resize(INTER_LINEAR)` and `prep_one_pil_exact` vs `PIL.resize(BILINEAR)` both give
  **max 0 LSB, 0.000% mismatch** (cosine 0.9999999) on a 480×640 frame → 256×128 and 224×224.
- **Jetson AGX Orin (JetPack R36.4.3, TensorRT 10.3), measured on-device:** C-preprocess vs
  cv2-preprocess OSNet embeddings through the same FP16 engine — mean cosine 0.999998, min
  0.999997, rank-1 8/8 → gate PASS (the ≤1-LSB preprocess diff does not change the embedding).
  Batch-1 latency 2.23 ms (448 fps); dynamic-batch FP16 2.8× lossless (batched vs per-crop
  embeddings cosine 1.0000000). C preprocess 0.48 ms/crop.
- **INT8 does NOT help OSNet** (measured): CUDA EP INT8 ~2.7× slower than FP32; TensorRT INT8
  embedding collapses (cosine 0.67). OSNet/ReID ships FP16. CNN classifiers can use TRT INT8
  behind an accuracy gate; ViT needs QAT.
- **Direct-TensorRT engine path, x86 GTX 1650 Ti (independently measured):** resnet18 FP16
  engine built + cached in 63.5 s (28 MB); batch-1 977 crops/s (1.02 ms), batch-32 2314 crops/s
  (0.43 ms/crop, 2.37× batch); 3.7× faster than ORT-CUDA FP32. Fidelity vs the FP32 ONNX
  reference: cosine 0.999999, top-1 100% → gate PASS. These are the engine's own numbers via
  the `tensorrt` bindings; `trt_backend.py`'s per-call Python wrapper adds a small fixed
  overhead that amortizes with batch.

## The ORT-TensorRT crash, and why this uses the `tensorrt` bindings

onnxruntime's `TensorrtExecutionProvider` **core-dumped (SIGSEGV)** here: onnxruntime 1.23.2's
TRT-EP bridge is ABI-mismatched against the installed `tensorrt 10.0.0b6` beta (it expects a
different TRT; struct offsets drift → bad-pointer deref). The GPU and TensorRT themselves are
fine — a direct `tensorrt` engine build + run works (numbers above). So `trt_backend.py` drives
TensorRT through the **Python `tensorrt` bindings** (same libnvinfer, same zero-copy
`set_tensor_address` + `execute_async_v3`, ~4× faster than ORT-CUDA) instead of the fragile ORT
bridge. `safe_probe_ort_trt()` still lets a caller test the ORT-TRT EP, but in a **child process**
so an ABI SIGSEGV cannot kill the main process. A C++ bridge would do the identical work (the
heavy lifting is inside libnvinfer either way) and buys no speed — it only matters for a pure
C++/no-Python deployment, and it needs the TensorRT dev headers (`NvInfer.h`), which a runtime-
only install does not ship.

## NOT independently confirmed here

The package also carries x86 RTX PRO 6000 inference numbers (batch-scaling to 14.7×) and a
GPU-fused CUDA preprocess path (OrtIoBinding / Jetson unified memory) that are **code-ready
but not re-measured in this repo** — treat them as pending until re-run on that hardware. The
Jetson AGX Orin TensorRT numbers above were measured by the author on-device; the GTX 1650 Ti
TensorRT numbers were measured in this repo.

## Honest framing

Not a breakthrough — ORT / TensorRT / TVM / OpenVINO already solve "any model, same accuracy."
What this is: a clean zero-dep wrapper (lossless preprocess + batching + EP/engine select)
with measured on-device proof. The real wins are batching, FP16, and a C preprocessor matched
to the model's TRUE resize. Every lossy shortcut tested (INT8, mulhrs, sutra tricks) failed
under measurement.

## License

AGPL-3.0-or-later OR a commercial license from the author (same as `edge-optimize`).
