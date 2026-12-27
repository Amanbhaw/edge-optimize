# edge-optimize — Evaluation harness (measured, not claimed)

Every file here is a self-contained test. The rule throughout: **test and measure on real data
before calling any idea right or wrong.** Nothing below is asserted from memory; each number is the
output of running the file next to it. Scratch experiments, not part of the shipped package.

Build/run:
- C:    `gcc -O3 file.c -o /tmp/x && /tmp/x`  (some need `-lm`)
- C++:  `g++ -O3 file.cpp -o /tmp/x && /tmp/x`
- Py:   `python3 file.py`

## Context

These tests arose from evaluating a series of proposed "Vedic-math" C/C++ kernels claimed to beat
ONNX Runtime / TensorRT, and then from studying what TensorRT/trtexec and INT4 LLM quantizers
(GPTQ/AWQ) actually do at the math and bit level. Sanskrit names (Kuttaka, Nikhilam, Katapayadi,
Urdhva-Tiryagbhyam, ...) were found to be labels on standard techniques; they add no math.

## Results

| File | What it measures | Verdict (measured) |
|------|------------------|--------------------|
| `gemm.c` | naive INT8 GEMM speed + dyadic (M>>n) scale | 2.61 GOP/s; dyadic reconstruction bit-exact |
| `ref.py` | BLAS matmul baseline, same size | 268 GOP/s → naive hand kernel is **103× slower** |
| `hist.py` | streaming-histogram percentile | order-dependent bug: **834%** scale error (max_val moves during binning) |
| `fixtest.c` | "25.5→26" rounding nudge vs base | **0 improvement** over 78,867 pairs, 1 case worse; base already 0 bias |
| `relu6.c` | branchless FP16 ReLU6 (sign-bit + 0x4600) | **correct** (the 1023 diffs were the test's own subnormal flush) |
| `klcal.cpp` | 16 KB zero-heap KL calibrator | works; entropy guard separates real (5.2b) vs uniform noise (11.0b) |
| `round2.c` | banker's rounding; "Katapayadi" fingerprint | rounding **100% identical** to existing; fingerprint = **collisions** (keeps only mod-10) |
| `kutt.cpp` | Kuttaka continued-fraction; madhava log2 | rational exact but needs division (unusable); log2 error cherry-picked |
| `magic.cpp` | Granlund–Montgomery magic division | claimed "exact for all uint32" but **939M mismatches** over full 4.29B (uint64 overflow) |
| `log2b.cpp` | log2 expanded to u^11 | full-range worst **1.5e-7** (correct now; irrelevant — numpy log2 is machine-precision) |
| `modinv.cpp` | Montgomery modular inverse exact-div | **0 mismatches over full 4.29B** — the one claim that held; but a non-problem for this tool |
| `swarpop.cpp` | SWAR nonzero (sparsity) counter | correct; redundant with `np.count_nonzero` |
| `bits.py` | FP16/INT8 bit patterns, dyadic, KL | all verified (0x3800, 0x4200, M=0x7AE147AE, KL=0.0059) |
| `trt_math.py` | Conv+BN folding; Winograd F(2,3) | BN fold matches to **5.7e-6**; Winograd exact to **2.2e-16**, 6→4 MULs |
| `bnfold.c` | Conv+BN fold in C | W'=3.00, b'=-3.90, y=2.10 ✓ |
| `wino.c` | Winograd F(2,3) in C | y0=13, y1=19 ✓ |
| `arena.c` | static memory arena planner | 12.5 MB → 6.25 MB (2-buffer ping-pong) ✓ |
| `ent.py` | calib entropy: real vs noise | real coco128 **7.6 bits** (5.8–7.9), gaussian 9.8, uniform 11.0 → guard threshold **9.0** |
| `int4.py` | INT4 LLM quant mechanism | AWQ salient-scale **26% lower RMSE** (real); a naive GPTQ shortcut regressed (real GPTQ needs H⁻¹) |
| `e2e.py` | edge-optimize 0.16.3 end-to-end | real calib → PASS; uniform-noise calib (0.989 corr) → correctly **UNVERIFIED** |

## What this produced in the package (v0.16.3)

Only three things survived as real, non-redundant value and were added to `edge_optimize`:

1. **cuDNN pre-flight hint** (`_cudnn_hint`) — on a GPU-EP load failure, prints the exact
   `LD_LIBRARY_PATH` fix when a bundled cuDNN exists off the loader path.
2. **Two-pass calibration entropy guard** (`_calib_looks_real`) — flags noise/degenerate calibration
   (threshold 9.0 bits, measured) as UNVERIFIED even when frames were passed. `e2e.py` shows it turns a
   would-be false PASS (noise at 0.989 corr) into an honest UNVERIFIED.
3. **`--emit-trt`** (`emit_trt`) — compiles the ONNX to a `.engine` on the target GPU via
   `trtexec --best`, or prints the exact command if trtexec is absent. This is where real deployment
   speed lives (ORT-CUDA node-by-node vs TensorRT fused+autotuned).

Two more pure-NumPy helpers (no C/C++ build dependency) were added to `edge_optimize`:

4. **`weight_sparsity(model_path)`** — fraction of (near-)zero weights across an ONNX model's
   initializers, for the report ("X% zero weights"). Measured: yolo11n = 0.01% (dense).
5. **`quantize_int4_awq(W, act_abs_mean, group_size, alpha)`** — AWQ salient-channel INT4 group
   quantizer. Reference/analysis (returns dequantized weights to MEASURE the win; for deployable INT4
   use `quantize_transformer` / MatMulNBits). Measured: 26% lower output RMSE vs naive group INT4.

The verified, bug-free C/C++ of the five algorithms that passed 100% lives in `evals/verified_ref.cpp`
(reference only; build: `g++ -O3 verified_ref.cpp -o /tmp/vref && /tmp/vref`). It is a record of the
math, not a runtime.

Everything else was either standard and already done by ORT/TensorRT/numpy, or measured broken.
A from-scratch C/CUDA inference kernel is a measured dead-end here (`gemm.c` vs `ref.py`: 103× slower);
ORT's MLAS and TensorRT's autotuned tensor-core kernels already do this faster.

---

## Round 8 — QuaRot / GPTQ (the one real win): measured, adopted

Published SOTA that sits ON TOP of ORT/TensorRT (feed them better weights/graphs; do NOT replace the
silicon kernels). Honest attribution: Hadamard = Sylvester (1867); QuaRot = Ashkboos et al. (2024);
GPTQ = Frantar et al. (2022). No Sanskrit sticker.

| Technique | Measured | Verdict |
|-----------|----------|---------|
| Hadamard/QuaRot adjacent-layer fold | FP32 preserved cosine **1.0000**; static-INT8 full cosine 0.9787 → **0.9998** end-to-end through this package's own `quantize()` + ORT | ✅ ADOPTED → `hadamard_rotate_pair()` |
| QuaRot on full INT8 (acts+wts) | **62% lower RMSE** (`quarot_fold.py`) | ✅ real; value is in a full-INT8 transformer path |
| QuaRot on weight-only INT4 | **2% lower RMSE** | marginal — skip for the current weight-only path |
| CORRECT GPTQ (inverse-Hessian H⁻¹ Cholesky / OBS) | **39% lower RMSE** (`gptq_correct.py`) | ✅ real; `obc_compensate` already GPTQ-style |
| Pasted "true GPTQ" C++ (Cholesky of H, not H⁻¹) | **−2521% (26× WORSE)** | ❌ broken — wrong matrix; rejected |

**What this produced in the package:** `hadamard_rotate_pair(W1, W2)` — QuaRot adjacent-layer rotation
for two consecutive linear ops with no non-linearity between (e.g. attention V_proj → Out_proj). Folds
an orthonormal Hadamard rotation into the two weight matrices so FP32 output is bit-for-bit unchanged
(cosine 1.0) with ZERO extra runtime op, while the intermediate activation's outlier channels are
spread evenly → much lower INT8/INT4 error. Measured end-to-end in `evals/quarot_e2e.py`.

**Honest scope / caveat:** the headline win needs a *full-INT8 transformer path* (activations
quantized) and must be validated on a REAL ViT/CLIP/ReID model on the real task metric (Rank-1 /
accuracy), not a synthetic proxy. Auto-detecting adjacent-linear pairs in an arbitrary transformer
ONNX graph is a separate, model-specific step. `hadamard_rotate_pair` is the verified building block;
shipping a fully auto-rotated model is future work pending real-model validation.

**Scripts:** `evals/quarot_e2e.py` (real ONNX+ORT pipeline), `evals/quarot_fold.py` (INT8/INT4 fold),
`evals/quarot_gptq_measure.py`, `evals/gptq_correct.py` (correct H⁻¹ GPTQ).
