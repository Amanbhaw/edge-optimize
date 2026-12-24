# examples/ — edge C++ deployment helpers

These are **optional C++ reference files for custom edge deployment**. They are **not** part of the
`edge-optimize-onnx` / `onnx-quant-anywhere` pip package (which is pure-Python and uses standard
ONNX Runtime / TensorRT kernels). Use them only if you are writing your own inference loop, a TensorRT
plugin, or an on-device tracker.

| file | what it is | status |
|---|---|---|
| `edge_math_kernels.hpp` | Zero-dependency C++17 primitives: fixed-point INT32→INT8 requant, dual-INT8 (14-bit) residual packing, ReID Rank-1 chord-bound check, lazy-ReID tracker gate | **VERIFIED in-sandbox** — compiles with `g++ -O3 -std=c++17`; all 4 primitives unit-checked (requant ±symmetric; dual-pack ~17794× lower recon MSE than single INT8; chord bound SAFE/UNSAFE at the documented cosines; lazy gate skip/run cases) |
| `gb10_verify.cpp` | On-target TensorRT 10.x native engine builder + CUDA-event p50/p99 latency benchmark (closes O4; slot for O1/O5/O6 ground-truth evaluators) | **UNVERIFIED-ON-TARGET** — NOT compiled here (needs TensorRT + CUDA + an NVIDIA GB10/Jetson). Review and compile on the device; see the build line in the file header |

The open items `gb10_verify.cpp` exists to close (engine build + real p50 ms, ground-truth mAP@50:95 on a
labelled set, OSNet Rank-1 on real gallery crops) and why they can only be closed on the target device are
documented in `../DEEP_PROBLEMS.md` (sections O1–O6 and the deployment matrix).
