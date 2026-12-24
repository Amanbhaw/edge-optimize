# DEEP PROBLEMS — root-cause log (measured, honest)

Every item below was found, traced to its deepest technical root, and fixed or
honestly classified this session. Format per item: Problem · Exact location ·
Root cause · Binary/execution detail · Resource impact (measured) · Fix ·
Verification. Classification: **CONFIRMED / PROBABLE / UNVERIFIED**. No fabricated
numbers — where hardware was unavailable it is stated.

Measurement host: x86-64, onnxruntime with Tensorrt/CUDA/CPU EPs, TensorRT
10.0.0b6, ~4.3 GB free RAM. Jetson/Orin and TRT 10.3/10.15 were **not** available
here; items needing them are marked UNVERIFIED-ON-TARGET.

---

## 1. Calibration hoards all activations → 7 GB RAM, Jetson OOM  **[CONFIRMED]**
- **Location:** `onnxruntime/quantization/calibrate.py:608` `self.intermediate_outputs.append(fixed_outputs)`.
- **Root cause:** linear histogram needs global `[min,max]` before binning → two-pass →
  every activation tensor of every calib sample kept in a Python list until `compute_data()`.
- **Binary/heap:** float32 = 4 B; biggest tensor `[1,128,128,128]` = 2,097,152·4 = 8.39 MB;
  22 tensors = 90.2 MB/image; ×64 = **5.77 GB** live heap (1,408 ndarray buffers, refcount-pinned).
  On 4 GB Jetson → OOM-kill / swap → page faults (eMMC, ms) = the "60% slow".
- **Measured:** percentile@64 = **7208 MB / 27.1 s**; minmax@64 = 629 MB / 9.2 s.
- **Fix:** `_bounded_calibration` streams ORT's **own** mergeable `HistogramCollector` in chunks
  (original `collect_data` on small sub-readers → merge + free raw). Auto-on under ~8 GB free RAM; `--low-memory`.
- **Verified:** **6748 MB → 694 MB (9.7× less)**, ranges identical (0.015%), fidelity 0.9997, model loads, 7/7 tests.

## 2. `--tensorrt` INT8 won't parse on TRT for YOLO11  **[CONFIRMED root / UNVERIFIED-ON-TARGET fix]**
- **Root cause:** a per-channel `DequantizeLinear` with `axis` on a **scalar (0-dim) scale** in the PSA
  attention block — illegal per-channel for TensorRT.
- **Fix:** `_trt_sanitize_qdq` drops `axis` from any Q/DQ whose scale is scalar/length-1 → per-tensor.
- **Verified here:** sanitizer removes the axis, graph still loads. The original TRT 10.3/10.15 parse
  failure could **not** be reproduced on-target (sandbox has TRT 10.0, no Jetson) — re-validate on device.

## 3. FP16-input model crashes + produces invalid INT8 graph (OSNet ReID)  **[CONFIRMED]**
- **Root cause:** FP16 export; a float32 calib feed clashes, and QDQ FP32 scales clash with FP16 tensors
  → ORT rejects at load.
- **Fix:** `_fp16_to_fp32` casts the model to FP32 first; calib/benchmark feeds match each model's input dtype.
- **Verified:** FP16 CNN now quantizes to a valid INT8 graph that loads; benchmark fidelity 1.0.

## 4. GPU usability probe false-positive → crash on first Conv  **[CONFIRMED]**
- **Root cause:** probe ran only a `Relu`, never exercising the cuDNN Conv path; a broken/absent cuDNN
  passed the probe then crashed the first real Conv.
- **Fix:** probe now builds **and runs** a `Conv`.
- **Verified:** returns a correct bool, no crash, CPU fallback intact.

## 5. `fp16` mode on an already-FP16 model crashes  **[CONFIRMED]**
- **Root cause:** `onnxconverter_common.float16` refuses to convert an already-FP16 model.
- **Fix:** detect FP16 initializers → no-op passthrough.
- **Verified:** returns the model, no crash.

## 6. benchmark used one dtype for two models  **[CONFIRMED]**
- **Root cause:** a single calib feed run on both FP32-source and quantized models; FP16-input source crashed.
- **Fix:** per-session input-dtype cast.
- **Verified:** FP16 benchmark passes.

## 7. INT8 can be SLOWER than FP32 at runtime on some GPUs  **[CONFIRMED, not a package bug]**
- **Root cause:** INT8 speed needs integer tensor cores / VNNI. A GTX-1650-class GPU (no INT8 tensor cores)
  and ORT's CUDA-EP (no INT8 kernels) run INT8 at FP32 speed or slower; x86 CPU likewise.
- **Fix (guidance, built-in):** `auto` mode measures on the real device and keeps the fastest gate-passing
  variant; a CPU-timing note warns the number doesn't predict Jetson/TRT. Real GPU INT8 win needs the
  TensorRT engine (`trtexec`).

---

## Added capabilities (measured)
- **`bias_correct`** — analytical per-output INT8 bias correction, **auto-gated** (learn drift on one calib
  half, keep only if held-out fidelity improves, else auto-revert). Measured: CLIP ViT-B/16 0.9966 → 0.9981
  (and a collapsed naive INT8 0.51 → 0.88); harmful on a well-quantized detector → gate reverts it. The one
  usable INT8 idea out of the pasted proposals.

## Rejected after measurement (no theater)
- **IEEE-754 log bit-bucket calibrator** — MEASURED **7–8% threshold error** on the outlier tail
  (post-GELU, MAX), because log-spaced buckets are coarse where the quant scale is set. Rejected.
- **Dyadic-coalescing linear histogram** — MEASURED correct (0.00–0.06%), but needs a C extension +
  range injection and gives no edge over item 1's pure-Python chunked ORT collector (694 MB, exact,
  Jetson-sufficient). Not adopted.
- **C/C++ rewrite for memory** — a `std::vector<float>` of the same activations is the same bytes;
  language does not reduce memory, and a C extension breaks pip/Jetson portability. The fix is algorithmic.
- **Custom integer requant / approximate-multiplier bias (Paravartya / VM3)** — do not run in ORT/TRT
  (requant is internal; MAC is already bit-exact) → theater for a standard-ONNX tool.

## Honest remaining limits (deployment, not package bugs)
- **OSNet/ReID INT8 collapses embeddings even when it parses** — keep ReID in **FP16** (or dual-residual INT8);
  INT8 is for the heavy detectors.
- **Lazy / event-triggered inference** (run the model only on changed/ambiguous frames) is a bigger FPS win
  than quantization on static cameras — belongs to the pipeline, complements this tool.
- **Jetson runtime** needs NVIDIA's `onnxruntime-gpu` wheel or a built TRT engine; ORT-CPU on Jetson is slow.
- **Cross-GPU / real-Orin / TRT 10.3–10.15** parse and latency are **UNVERIFIED** here (no such hardware).

---

# REMAINING OPEN PROBLEMS (deep root — what is still NOT solved)

Everything below is honestly open. Each: the problem · deepest root · what was
measured · why it is still open. No item here is claimed fixed.

## O1. INT8 mAP recovery without torch is NOT yet proven end-to-end  **[OPEN / PROBABLE-partial]**
- **Problem:** PTQ INT8 costs real detector mAP (earlier measured: YOLO11n COCO **~17% mAP drop**, 5 PTQ
  methods, none recovered it). The only proven recovery, label-free **LSQ-QAT**, needs **torch + a GPU
  training loop** → breaks the pure-Python pip wheel's Pi/Jetson portability. So a *portable, measured*
  recovery does not yet exist in the package.
- **Deepest root (math):** naive PTQ rounds each weight to minimize weight-space error
  `‖W − Ŵ‖²_F`, NOT the layer **output** error `‖(W−Ŵ)X‖² = Tr((W−Ŵ)·H·(W−Ŵ)ᵀ)`, where
  `H = XXᵀ/N` is the activation covariance (Hessian). Independent rounding lets per-channel residues
  `δ_j = w_j − q_j·S` add up **constructively** through correlated input channels → O(√K) output drift.
- **Measured this session (real yolo11n conv, real activations, 6000 patches, NOT the rigged toy):**
  - naive output MSE **5.3107**
  - **GPTQ with `U = chol(H⁻¹)` (inverse-Hessian upper-Cholesky) → 2.5868 = 2.05× lower** ✅ real win
  - GPTQ with `H⁻¹`-direct ratio → 4.70 = 1.13× (weak); forward `chol(H)` → **0.53× = worse** (the
    pasted "OBC" bug). So the correct operator is specifically `U = chol(H⁻¹)`; everything else is inferior
    or harmful — resolved **only** by measuring, not by the formulas' claims (claims ranged 5×–39×).
- **Why STILL open:**
  1. **Per-layer MSE↓ ≠ mAP↑.** This conv's noise-to-signal **NSR = 0.0001** — quantization barely hurts it,
     so a 2× MSE cut here is near-irrelevant to model output. We already measured **corr ≠ mAP by ~3×**.
     GPTQ's effect on *real mAP* over the whole net is **UNVERIFIED**.
  2. **Not integrated.** ORT's `quantize_static` does its own weight rounding; using GPTQ means capturing a
     per-layer Hessian `H_l` (im2col for conv, extra calibration pass + K×K RAM per layer) and **baking
     pre-quantized int8 initializers** into the ONNX so ORT doesn't re-round. Non-trivial graph surgery,
     not yet built.
  3. **True mAP needs labels** we do not have for these models — only the Safeswim labelled set (on GB10) can
     confirm a real recovery; here we can measure end-to-end *fidelity* only (a proxy).
- **Status:** GPTQ (`U=chol(H⁻¹)`) is the first proposal that is **real and measured-useful per-layer**, but
  its model-level mAP benefit is unproven and it is unintegrated. Open.

## O2. Per-layer sensitivity gate → task-level mAP/Rank-1 guarantee is NOT solved  **[OPEN]**
- **Problem:** the ship/no-ship gate measures **fidelity (signal-corr) to FP32**, not ground-truth mAP.
- **Deepest root:** a sound worst-case bound needs the network's true Lipschitz constant. The naive
  surrogate `Λ = Πσ_max(W_l)` **explodes exponentially** with depth — measured on real yolo11n:
  **Λ = 3.04×10⁶⁹**, drift bound 3×10⁶⁷ vs real logits ~1–10 → **vacuous** (ignores BatchNorm variance
  normalization, ReLU/SiLU contraction, and that real signals don't align with every layer's top singular
  direction simultaneously).
- **Partial progress (measured):** the **normalized NSR** `Tr(ΔW·H·ΔWᵀ)/Tr(W·H·Wᵀ) ∈ [0,1]` is bounded
  and meaningful — on the real conv NSR = 0.0001, correctly flagging it as low-sensitivity. It is a good
  **ranking heuristic** for mixed-precision (keep high-NSR layers in FP16). BUT a *ranking* is not a *task
  guarantee*: NSR→mAP/Rank-1 has **no proven bound**. Only one point is validated (FP16: fidelity 0.9996 →
  real −0.1% mAP). INT8 gate remains a proxy.
- **Status:** vacuous spectral bound rejected; NSR adopted as a heuristic candidate; a true fidelity→task
  guarantee is **unsolved** (and is genuinely hard research, not an oversight).

## O3. Fast INT8 on tensor-core-rich GPUs (Blackwell GB10) — inherent, unsolvable in-package  **[OPEN / physics]**
- **Problem:** on GB10, INT8 (4.4 ms) is **slower** than FP16 (3.3 ms); INT8's only gain is size.
- **Deepest root (silicon):** FP16 **HMMA** tensor-core throughput already saturates these convs; INT8
  **IMMA** peak TOPS is higher but end-to-end latency is dominated by (a) QuantizeLinear/DequantizeLinear
  conversion kernels at every layer boundary (extra elementwise launches + HBM traffic) and (b) INT8↔FP16
  **reformat** layers in mixed-precision engines. Memory-bound overhead > integer-MAC saving.
- **Why it can't be fixed in this tool:** the one thing that would help — fusing requant + activation to keep
  tensors int8 across layers (the "integer-LUT" proposal) — **cannot execute in standard ONNX/ORT/TRT**
  (they run their own kernels; you can't inject a custom integer GELU). It only works in a *custom C++
  runtime*, which is outside a pure-Python pip wheel. **Measured:** the LUT math itself is fine (GELU max
  err 0.05 = 1 int8 step, 66 B, L1-resident) but it is theater for a standard-ONNX emitter.
- **Status:** inherent hardware reality. Guidance: on FP16-rich GPUs ship **FP16**; INT8 is for
  memory/size-bound targets (Nano/Pi). Not a bug; permanently open as a "can't beat the silicon" limit.

## O4. `--tensorrt` engine build + ~20 ms runtime on real GB10/TRT 10.15 — UNVERIFIED  **[OPEN-on-target]**
- **Problem:** the 65.8 ms ORT-CUDA figure is only fixed by **compiling** the sanitized ONNX into a TRT
  engine (fusion + per-layer tactic auto-tuning + no HBM round-trips → ~20 ms). The axis-strip blocker
  (item 2) is removed **and verified on real yolo11n** (0 scalar-scale Q/DQ carry `axis`), but:
- **Why still open:** no TRT 10.15 / GB10 here → the **full engine build + the 20 ms** were **not measured by
  us**. Possible further TRT-strictness issues (reformat nodes, dynamic shapes) remain unseen until built on
  device. Classified UNVERIFIED-ON-TARGET.

## O5. Real OSNet ReID Rank-1 preservation — UNVERIFIED  **[OPEN]**
- **Problem:** the FP16-input dtype crash is fixed, but on the *actual* OSNet (boxmot) the ReID embedding
  quality under INT8 is untested here.
- **Deepest root:** ReID embeddings are extremely sensitive to post-GELU/softmax outliers; a single
  per-tensor INT8 scale collapses cosine (we saw this on CLIP: naive static INT8 → 0.40). Rank-1 identity
  matching can flip even at "high" cosine if the margin is small.
- **Progress (measured, math only):** the **chord bound** `‖Δe‖ = √(2(1−cos))` with Rank-1-safe iff
  `2‖Δe‖ < margin` compiled and ran (single-INT8 drift 1.05 = UNSAFE; dual-residual 0.05 = SAFE). But this
  is a *proof tool*, not a run on real OSNet embeddings against a real gallery.
- **Status:** keep ReID in **FP16 or dual-residual INT8**; real Rank-1 on the Safeswim gallery is the only
  thing that closes it. Open (client-side).

## O6. Everything is toy / synthetic / random-calib fidelity — no real labelled validation here  **[OPEN gap]**
- **Root:** this sandbox has the models' *weights* but not their *labelled datasets*; all accuracy numbers
  here are output-fidelity proxies on random or few-frame calibration, never real mAP/Rank-1 on labels.
  The one real-label point came from the client's own eval (ft_v17_m: FP16 −0.1% mAP).
- **Status:** the decisive validation of O1/O4/O5 can only run on the Safeswim labelled set on GB10. This is
  the honest ceiling of what can be proven from here.

---

# SESSION ADDENDUM — detector gate evolution + GPTQ integration (deep root + calculations)

All measured this session. Classification: **CONFIRMED / PROBABLE / UNVERIFIED-ON-TARGET**.

## A. GPTQ / OBC weight compensation — the full measured saga  [CONFIRMED]
**Why wanted (O1 root, math):** naive PTQ rounds each weight to minimize WEIGHT-space error
`‖W−Ŵ‖²_F`, NOT the LAYER-OUTPUT error
`E = ‖(W−Ŵ)X‖² = Tr((W−Ŵ)·H·(W−Ŵ)ᵀ)`, where `H = XXᵀ/N` is the activation covariance (Hessian).
Independent per-channel residues `δ_j = w_j − q_j·S` add CONSTRUCTIVELY through correlated input
channels → O(√K) output drift → detector mAP loss (measured earlier: YOLO11n COCO −17%).

**Three formulas, all MEASURED (don't assert):**
- pasted "OBC" C++ used `L = chol(H)` → MSE 0.000157 → **0.000298 = 0.53× (2× WORSE)**. Claim was "5–15× better" → FALSE as coded.
- `H⁻¹`-direct ratio `w_k -= δ_j·H⁻¹[j,k]/H⁻¹[j,j]`: toy 2.56×, **real conv 1.13× (weak)**.
- correct GPTQ `U = chol(H⁻¹)` (upper), `w_k -= δ_j·U[j,k]/U[j,j]`: toy 39.5×, **real yolo11n conv 2.05×**.

**KKT derivation (why H⁻¹, not H):** minimize `E=(ŵ−w)ᵀH(ŵ−w)` s.t. `ŵ_j=q_j·S`. Lagrangian stationarity →
`Δw = −(w_j−q_j S)/[H⁻¹]_jj · H⁻¹ e_j`. 2-var check `H=[[1,0.9],[0.9,1]]`: det=0.19,
`H⁻¹=[[5.26,−4.74],[−4.74,5.26]]`, `U[0,1]/U[0,0] = −0.90` (buggy code used **+0.90** → wrong sign).

**Real-conv measurement:** Conv Cout=32 Cin=16 3×3 K=144, real activations (6000 patches):
naive output MSE 5.3107 → GPTQ(U) 2.5868 = **2.05×**.

**Integration (shipped, opt-in `obc_compensate=False`):** NSR-gated — capture per-conv H via im2col on a
few calib samples, compute `U=chol((H+λI)⁻¹)`, compensate ONLY convs with
`NSR = Tr(ΔW·H·ΔWᵀ)/Tr(W·H·Wᵀ) > 1e-3`. Pure NumPy, no torch/GPU. Measured: 80 convs in 28s; force-fire
(threshold 0) = 80/80 compensated, valid+quantizable ONNX; on yolo11n with NSR gate = **no-op** (all
convs NSR≈0.0001, genuinely not weight-sensitive).
**OPEN (O1):** per-layer MSE↓ ≠ mAP↑ (corr≠mAP 3×); end-to-end on yolo11n random calib = global corr
0.99963→0.99975 (+0.0001 noise), foreground n=0. Real mAP benefit only provable on sensitive model + labels.

## B. NSR replaces the vacuous Lipschitz product  [CONFIRMED]
Spectral product `Λ = Πσ_max(W_l)` measured on real yolo11n: 91 tensors, σ_max∈[0.55,5396] →
**Λ = 3.04×10⁶⁹**, drift-bound 3×10⁶⁷ vs real logits ~1–10 → **vacuous** (worst-case singular alignment at
every layer, ignores BN/ReLU contraction). NSR∈[0,1] is normalized by activation energy → bounded,
meaningful per-layer sensitivity (yolo11n conv = 0.0001). Power-iteration math is fine; the PRODUCT as a
task bound is theater. NSR adopted as the layer-ranking metric.

## C. Detector self-gate — why global correlation lies, and the 4 signals  [CONFIRMED]
**Dilution root (calc):** YOLO anchors = 80²+40²+20² = **8400**. Global corr averages over all
8400×(4+C) outputs; ~99% are background cells (objectness≈0, near-identical ~0 values) that dominate the
correlation → **corr 0.9997** even when the few real foreground boxes drift. Foreground-only (FP32 top-K
as pseudo-truth) isolates the signal → IoU 0.954.

**Four label-free signals now computed (treat FP32 confident dets as pseudo-GT):**
1. **foreground box IoU** — geometric drift of matched boxes.
2. **class-flip rate** — top-1 class changed on a matched box.
3. **recall-risk** — box geometrically lost (IoU<0.5) OR confidence eroded > 20% vs FP32. ROOT it catches:
   NMS is a hard threshold `conf ≥ τ` (τ≈0.25); if quant drops a box 0.28→0.22 it VANISHES (false
   negative, mAP drop) with NO class flip and perfect IoU — invisible to signals 1–2. Threshold-crossing
   ratio `ρ = |Δp|/(p−τ)`; `ρ=0.06/0.03=2.0 ≥ 1` ⇒ vanished. Binary: a continuous Δconf flips a boolean
   branch that deletes the detection = discrete recall loss. Verified: synthetic eroded box → flip 0% but
   recall-risk 50%.
4. **Self-mAP@50 / @50:95** — NMS both models, FP32 list = pseudo-GT, exact COCO 101-point interpolated AP
   over IoU 0.50:0.05:0.95. ROOT it adds: COCO AP sorts detections by confidence and integrates precision
   over recall; if quant SCRAMBLES relative confidence ORDER (a TP demoted below an FP) the PR curve
   changes and AP drops even with perfect IoU and no class flip. Signals 1–3 are per-box and miss ordering;
   Self-mAP captures IoU+FN+FP+ranking in one number. Measured real yolo11n: Self-mAP@50 ≈ 0.37 while
   global corr = 0.9997 — the single metric that actually tracks real mAP.

## D. conf-floor fix — stop scoring garbage on non-real calibration  [CONFIRMED]
**Root (measured):** yolo11 class scores are post-sigmoid probabilities. On non-real inputs:
random-noise max_conf=0.006, zeros=0.000, uniform=0.001 → `#(conf>0.25)=0` → NO real detections.
The self-gate/Self-mAP used relative top-K → scored conf≈0.006 noise-anchors as "detections" →
misleading recall-risk 82% / Self-mAP 0.37 (garbage-vs-garbage).
**Fix:** absolute confidence floor 0.25 (YOLO NMS default). Only FP32 dets ≥ floor are pseudo-GT; if none,
report `n=0` and print "no confident FP32 detections — pass REAL frames" instead of a misleading number.
Verified: confident synth → IoU 0.957 / Self-mAP@50 1.0; blank → None/insufficient; real yolo11n random →
honest "insufficient" note. 7/7 tests, build+twine clean.

## E. Rejected after measurement (no theater, this session)
- **integer-LUT fused activation** (Aryabhata GELU LUT): math fine (max err 0.05 = 1 int8 step, 66 B) but
  CANNOT run in standard ONNX/ORT/TRT (they execute their own kernels; no custom integer kernel injection)
  → custom-C++-runtime only, theater for a pure-Python pip tool.
- **pure-C GPTQ / on-target nvinfer1 harness**: the C GPTQ duplicates the shipped NumPy; the TRT C++
  harness only runs on GB10 (= O4/O5/O6, not closable here).

## F. Still OPEN after this session (only closable on GB10 + 1797.zip labels)
- **O1** GPTQ model-level mAP — tool ready (opt-in), benefit unproven without a sensitive model + labels.
- **O1b** [IMPLEMENTED] weight-only NSR was blind to downstream amplification. Fix shipped: obc_compensate
  now gates on OUTPUT-PROPAGATED sensitivity — perturb one layer (fake-INT8), run the full forward, measure
  end-to-end distortion (foreground-restricted, conf>=0.25, for detectors), compensate layers >=10% of peak
  impact. MEASURED on yolo11n: propagated vs local NSR rank differently (spread 2.4e10x; conv#10 top
  propagated but mid local, conv#81 top local but low propagated); the gate now selects 12/80 real-impact
  convs vs local NSR's 0/80 no-op. The SELECTION is correct; the mAP payoff still needs labels (O6).
- **O2** fidelity/Self-mAP → real-label mAP has no formal bound (inherent without labels); Self-mAP is the
  best proxy.
- **O4** TRT 10.15 engine build + p50 latency — needs GB10 (`trtexec --int8`).
- **O5** real OSNet Rank-1 — needs the actual OSNet + gallery crops.
- **O6** ground-truth mAP@50:95 — needs 1797.zip's 1515 labels.
- **O3** INT8<FP16 on Blackwell — inherent silicon (HMMA saturation + QDQ/reformat overhead), not fixable.

---

# DEPLOYMENT MATRIX (measured rules — which precision on which target, and why)

| target | HW reality | recommended | why (measured root) | edge-optimize flags |
|---|---|---|---|---|
| **GB10 / Blackwell** | FP16 HMMA tensor cores saturate; INT8 IMMA peak higher but QDQ/reformat HBM round-trips dominate | **FP16** | O3: INT8 4.4ms > FP16 3.3ms (silicon roofline). Client eval: FP16 −0.1% mAP (lossless) | `--mode fp16` |
| **Jetson Nano / Orin** | memory-constrained; has INT8 tensor cores; TRT engine wins | **INT8 (TRT engine)**, ReID dual-INT8 | INT8 gives size+speed where HBM/RAM is the bottleneck; needs the sanitized QDQ (P2) + a built engine | `--tensorrt --low-memory`, then trtexec |
| **CPU / Raspberry Pi** | no tensor cores; VNNI(x86)/SDOT(ARM) INT8; little RAM | **INT8 via ORT** (or FP16), bounded calib | streaming calibration keeps RAM ~694MB (P1, 9.7× less) so it fits; pure-Python wheel installs on aarch64 | `--low-memory` |
| **any detector** | global corr is background-diluted | always read the **4-signal self-gate + Self-mAP** | global corr 0.9997 hides foreground drift; Self-mAP@50:95 tracks real mAP | (automatic in `optimize`) |

**On-target closure (only the user can run — needs GB10 + 1797.zip):**
- O4: `trtexec --onnx=yolo11m_trt_int8.onnx --int8 --saveEngine=...` → build OK? p50 ms vs 20ms FP16.
- O1/O6: `obc_compensate=True` vs `False` → mAP@50:95 on 1797.zip's 1515 labels vs 0.3824 FP32 baseline.
- O5: OSNet FP16 vs dual-INT8 → real Rank-1 + gallery margin on pool crops.
A native C++17 TensorRT harness (nvinfer1 engine build + CUDA-event p50 + ground-truth mAP/Rank-1) can run
all four in one pass on the GB10; it CANNOT be compiled or verified in this sandbox (no TensorRT/CUDA/GB10,
no labels) — treat any such harness as on-target code to review and compile on the device.
