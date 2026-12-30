# cruntime — experimental zero-dependency C11 INT8 edge micro-runtime

A pure-C11, zero-dependency INT8 / dual-residual-INT8 inference micro-runtime for
targets where ONNX Runtime / TensorRT are too heavy (microcontrollers, tiny edge,
bare CPU). It is **separate from** the pure-Python `edge-optimize` pip package and is
**not shipped in the wheel** (a C extension would break pip/Jetson portability — see
`../DEEP_PROBLEMS.md`).

## Status: EXPERIMENTAL (CPU-measured)

What is verified, on an x86-64 CPU, by the self-tests and measurement scripts:

- `pramana_core.c` — bit-exact fixed-point requant + int8 GEMM. Golden self-test PASS;
  output bit-identical across `gcc -O0` and `gcc -O2` (determinism).
- `quantize.c` — from-scratch INT8 creation (symmetric / affine / per-channel) +
  min-max / percentile calibration.
- `dual_int8.c` — dual-residual INT8 (~14-bit effective at 2 bytes/value) + 4-way
  cross-term GEMM. Measured on an outlier-heavy layer: single-INT8 cosine 0.9995 →
  **dual-INT8 cosine 1.00000** vs FP32.
- `pramana_runtime.c` — zero-im2col sliding-window conv2d (single- and dual-INT8),
  fused requant+activation, max/avg pool, add, concat, a bump arena allocator (zero
  malloc in the hot path), and a tiny graph executor. Runtime self-test PASS. A real
  3×3 conv (8×8×16 → 8×8×32) measured **cosine 0.99971** (single-INT8) vs an FP32
  reference. On the same conv with injected activation outliers (spikes +9/-11/+8),
  single-INT8 drops to cosine 0.99856 (MSE 2.6e-3) while the **dual-INT8 conv path
  recovers to cosine 1.00000 (MSE 1.1e-7)** — ~23,000× lower error at 2 bytes/value,
  using 2048 bytes of scratch.

What is **NOT** yet done (honest):

- No validation on a full real model end-to-end (only a golden graph + single layers).
- No GPU / Jetson / TensorRT numbers (this runtime targets CPU/MCU, not big GPUs).
- On a tensor-core GPU this is **not** a TensorRT replacement — a hand-C GEMM measured
  ~3.6× slower than MLAS/BLAS on the same CPU; raw speed is not the goal here.
  The goals are: determinism, low peak RAM, and running where ORT/TRT cannot.

## Build

```sh
gcc -O2 -std=c11 -fPIC -shared -fno-fast-math -fwrapv \
    pramana_core.c quantize.c dual_int8.c pramana_runtime.c -lm -o libruntime.so
```

Standalone core self-test:

```sh
gcc -O2 -std=c11 -DPRAMANA_STANDALONE_MAIN \
    pramana_core.c quantize.c dual_int8.c -lm -o pcore_test && ./pcore_test
```

## Notes

- Sanskrit names in the source are **branding**; the math is standard integer
  quantization (fixed-point requant per gemmlowp/TFLite, residual quantization,
  per-channel scales, percentile calibration).
- Dual-INT8 costs ~2 bytes/value and ~4× the MACs of single-INT8 (still half of FP32
  memory) — use it only on accuracy-sensitive layers.

## License

AGPL-3.0-or-later OR a commercial license from the author (same as `edge-optimize`).
