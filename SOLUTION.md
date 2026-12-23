# SOLUTION.md — Edge INT8/FP16 quantization: the problems, the math, and the measured fixes

Every number here was **measured** (CLIP ViT-B/16 image embeddings, YOLO11n/COCO, TensorRT 10 engine
builds on a GTX 1650 Ti) — not claimed. Where something is an expectation rather than a measurement, it
says so. Examples are runnable with the `edge_optimize` package.

---

## 0. The binary root — where INT8 touches the CPU/RAM

INT8 = 1 signed byte, two's complement, symmetric range `[-127, +127]` (zero-point 0, required by
TensorRT DP4A/IMMA tensor cores).

```
quantize:   q = clip(round(x / S), -127, 127)       # x=0.072, S=0.05 -> round(1.44)=1 -> 0000 0001
dequant:    x_hat = q * S
MAC:        acc(int32) += q_a(int8) * q_w(int8)      # VPDPBUSD (VNNI) / VPMADDUBSW (AVX2) / SDOT (ARM)
```

- **Accumulation is INT32 = bit-exact.** No rounding error during the dot product. (So Kahan summation is
  a no-op here — there is nothing to compensate.)
- **Speed comes from memory, not compute.** 1 byte vs 4 (FP32): a 64-byte cache line holds 64 int8 vs 16
  fp32; a 256-bit AVX2 register holds 32 int8 lanes vs 8 fp32. Inference is memory-bound, so 4× less
  traffic ≈ the speedup.
- **Integer-only requantization** (int32 → int8 for the next layer) avoids float: `M = S_x·S_w/S_out`
  written as `M0·2^-n` (int32), then `q_out = (acc·M0 + round_off) >> (31+n)`.

> **Requant rounding bug to avoid.** Arithmetic `>>` floors toward −∞, so you must add `+round_off` for
> **both** signs. Subtracting it for negatives over-rounds by one (measured: acc=−104, M=0.01 → correct
> −1, buggy −2; the bias hits *every* negative accumulator).

**The one accuracy wall:** all loss lives in `round(x/S)` — 8 bits = 255 uniform codes. A transformer's
non-uniform (post-GELU, post-softmax) activations do not fit a uniform grid. This is a **math limit**, not
a code/kernel limit; no binary trick (Hadamard, power-of-2, Kahan) removes it.

---

## 1. The problem: transformer static INT8 collapse

Naive static symmetric per-tensor INT8 on CLIP ViT-B/16 (embedding cosine vs FP32):

| setup | cosine |
|---|---|
| MinMax static INT8 | **0.08** (collapse) |
| + percentile (99.9) calibration | 0.597 |
| + top-2 blocks kept FP16 | 0.639 |

**Why.** Post-GELU range ≈ `[-0.17, +20]`. Symmetric scale `S = 20/127 ≈ 0.157` → the whole negative half
(126 of 127 codes) is wasted, and `0..2` (95% of values) gets ~12 levels. Three compounding killers:
(1) symmetric wastes half the codes on one-sided data, (2) a static scale inherits another image's
outlier, (3) 12 layers of QDQ round-trip noise add in quadrature.

---

## 2. Fixes that helped partially (measured)

### 2a. ONNX Runtime — `quantize_transformer` (shipped, the ORT answer)
ORT allows *dynamic per-token* INT8 (each token its own scale), which kills the static-scale problem.
qkv/out_proj/fc1 → dynamic per-token INT8; fc2 (post-GELU outlier carrier) → weight-only MatMulNBits
(activation stays float).

```python
from edge_optimize import quantize_transformer
quantize_transformer("vit.onnx", "vit_int8.onnx", fc2_bits=8)   # measured: 0.994 @ 3.72x
quantize_transformer("vit.onnx", "vit_int4.onnx", fc2_bits=4)   # measured: 0.989 @ 4.39x
```

### 2b. Label-free QAT (for the TensorRT static case)
LSQ learnable scale (`g = 1/√(N·Qp)`) + straight-through estimator + cosine distillation from the FP32
teacher (no labels) + strong augmentation. Measured trajectory on a GTX 1650 Ti:

| step | cosine |
|---|---|
| percentile start | 0.597 |
| QAT 300 steps (plain STE) | 0.667 (unstable) |
| QAT 600 steps (LSQ, stable) | 0.852 |
| QAT 1200 steps (LSQ + aug + top-2 FP16) | **0.927** |

Stuck below 0.985 because of (1) the generalization gap — train-cosine 0.997 vs eval 0.927 from only 100
images, (2) the static per-tensor ceiling, (3) STE gradient bias. Conclusion: reaching ≥0.985 needs the
client's real large dataset — a training engagement, not a sandbox PTQ.

### 2c. Mixed precision (quadrature budget)
Per-block error measured by quantizing one block at a time (`d_i = 1 − cos`):

```
worst: block5 d=0.0745, block1 0.0399, block2 0.0355 ...  best: block8 0.0110
sum(d_i) = 0.353  ->  predicted all-INT8 cos ≈ 1 − 0.353 = 0.647  (measured 0.639 — validates the model)
```

With per-block θ ≈ 0.12 rad and cos ≥ 0.985 ⇒ θ_total ≤ √(2·0.015) = 0.1732 ⇒
`N_int8 ≤ (0.1732/0.12)² = 2.08`. Only ~2 of 12 blocks can stay single-INT8 → no benefit.

```python
from edge_optimize import mixed_precision_budget
d = {0:0.0238,1:0.0399,2:0.0355,3:0.0212,4:0.0192,5:0.0745,6:0.0332,7:0.0284,8:0.0110,9:0.0135,10:0.0209,11:0.0319}
print(mixed_precision_budget(d))
# -> int8_blocks:[8], predicted_cosine:0.989, int8_fraction:0.083, economically_worth_int8:False
#    recommendation: "use FULL FP16 engine -- too few blocks fit the budget, INT8 benefit lost"
```

### 2d. Techniques that were measured NOT to help here
- **Hadamard / QuaRot rotation** — reduced the outlier ratio 143.6 → 29.0 (5×, as advertised) but per-tensor
  INT8 cosine went 0.9746 → 0.9723 (slightly worse): percentile calibration already handled the outliers,
  so they are redundant. (It helps for MinMax + INT4, not percentile + INT8.)
- **MX-INT8** (`__builtin_clz` power-of-2 shared exponent) — real (OCP MX), but a power-of-2 scale is
  coarser than a float per-block scale → slightly more error than what ships.
- **Power-of-2 / shift-add "multiplier-free"** — theater on x86/GPU/Jetson: integer multiply is a 1-cycle
  free instruction and VNNI/IMMA/MatMulNBits are uniform-only, so PoT forces a slow custom kernel. Only
  helps bare MCU/FPGA without a hardware multiplier.
- **SmoothQuant** (this model), **Kahan summation** (int32 MAC already exact) — no gain.

---

## 3. The fix that cracks the TensorRT wall: dual-residual INT8

Split each activation into a **coarse** int8 `q1` (scale `S1`) plus a **fine residue** int8/int4 `q2`
(scale `S2 = S1/127` or `S1/15`):

```
q1 = clip(round(x / S1), -127, 127)
E  = x - q1*S1                      # bounded by construction: |E| ≤ S1/2  (input-independent!)
q2 = clip(round(E / S2), -lim, lim) # lim = 127 (8-bit) or 7 (4-bit)
x ≈ q1*S1 + q2*S2                   # effective 127×127 = 16129 levels (~14-bit) on INT8 cores
```

Because the GEMM is linear, `Y = x·W` runs as **one standard INT8 GEMM against a single 1×-INT8 weight**
by stacking `[q1;q2]` on the **batch** axis (weight stored once — 2× smaller than FP16):

```
A = [[q1];[q2]]  (2B×K)  ;  Y = A·W = [[Y1];[Y2]]  (2B×N)  ;  Y_final = Y1·(S1·Sw) + Y2·(S2·Sw)
```

**Measured, end-to-end CLIP ViT-B/16 embedding cosine vs FP32 (static MAX×1.15 calibration):**

| mode | cosine | notes |
|---|---|---|
| single static INT8 | 0.761 | collapses |
| **dual 8+8** | **0.99969** | TRT engine builds (2.4 MB INT8, 1s) |
| dual 8+4 | 0.99932 | activation bandwidth 2×→1.5× (needs custom unpack; experimental) |

```python
import numpy as np
from edge_optimize import dual_residual_quantize, trt_dual_reference, verify_reid_drift

x = np.random.randn(197, 512).astype("float32") * 0.1; x[:, 0] = 18.0     # heavy-tailed activation
W = np.clip(np.round(np.random.randn(512, 256) * 20), -127, 127).astype("int8"); sw = 0.02
S1 = abs(x).max() * 1.15 / 127

y_ref  = x @ (W.astype("float32") * sw)
y_dual = trt_dual_reference(x, W, S1, sw, bits2=8)        # one INT8 GEMM, 1× weight
cos = lambda a, b: float(a.ravel() @ b.ravel() / (np.linalg.norm(a) * np.linalg.norm(b)))
print("dual 8+8 cosine:", round(cos(y_ref, y_dual), 6))   # ~1.0

# ReID Rank-1 safety: ||Δe|| = √(2(1-cos)); safe if 2·||Δe|| < gallery top1-top2 margin
print(verify_reid_drift(np.array([1.,0,0]), np.array([0.99969, (1-0.99969**2)**.5, 0]), 0.08))
# -> {'cosine':0.99969,'worst_case_drift':0.0498,'gallery_margin':0.08,'rank1_safe':True}
```

**Attention QKᵀ** (both operands dynamic — no weight) uses the 3-term bilinear expansion and drops the
`S2²` term (≈1/127² ≈ 6e-5): `QKᵀ = Q1K1ᵀ·S1² + (Q1K2ᵀ+Q2K1ᵀ)·S1S2` — measured 0.74% rel-error on a toy
dot, vs a 4× cost if done naively.

---

## 4. Honest economics — dual-residual vs FP16

| metric | dual-residual INT8 (batch-stacked) | FP16 |
|---|---|---|
| accuracy | 0.99969 (measured) | ~0.999 (expected) |
| weight memory | **1× INT8 (2× smaller)** | 1× FP16 |
| weight bandwidth | **half** (memory-bound win) | 2× bytes |
| GEMM | 1 clean `[2B,K]×[K,N]` (builds) | 1 FP16 GEMM |
| activation | 2× INT8 (= FP16) | 1× FP16 |
| compute | 2× INT8 GEMM ≈ FP16 (INT8 ~2× throughput) | 1 FP16 GEMM |

**Verdict:** on an FP16-capable Jetson, plain FP16 is simpler and equivalent. On **INT8-only NPUs/DSPs** or
**weight-memory/bandwidth-bound edge** inference, dual-residual gives FP16-level accuracy at 2× smaller
weights and half the weight bandwidth. That is its niche.

---

## 5. Routing policy (use `optimization_route`)

| model | runtime | recipe | measured |
|---|---|---|---|
| Transformer/ViT/ReID | ONNX Runtime | `quantize_transformer` (dynamic per-token + fc2 weight-only) | 0.994 @ 3.72x |
| Transformer/ViT/ReID | TensorRT (FP16-capable) | FP16 engine | near-lossless, 43s build |
| Transformer/ViT/ReID | TensorRT (INT8-only / mem-bound) | dual-residual INT8 | 0.99969, 2× smaller weights |
| CNN/YOLO | TensorRT | static symmetric INT8 (`--tensorrt`) | FP16 lossless; INT8 −17% mAP PTQ (QAT recovers) |
| CNN/YOLO | ONNX Runtime | static INT8 QDQ | ~3.2x smaller, fidelity ~0.96 |

---

## 6. Honest caveats
- All transformer cosines are on the CLIP backbone as an **architecture proxy** — validate real ReID
  Rank-1 on your own gallery (`verify_reid_drift` gives the geometric safety bound).
- The dual-residual **MatMul** engine build is verified (2.4 MB); a full multi-layer ViT→engine export on a
  real Jetson is **not yet verified** here.
- "Sanskrit"/branded names for these methods are labels on standard techniques (residual/stacked
  quantization, CSD/Booth, block quantization, fixed-point requant). The math is standard; the value is in
  measuring it honestly and shipping the trust layer (certificate + ReID drift bound).
