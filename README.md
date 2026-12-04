# edge-optimize-onnx
One command to make an ONNX model edge-ready: **audit + INT8 quantize + measured before/after**.

```python
from edge_optimize import optimize
optimize("model.onnx", input_shape=(1,784))
# [audit] size/ops/projected savings  [result] -75% size, accuracy correlation, speedup  [output] model_int8.onnx
```
- MLP/transformer (Gemm/MatMul) → dynamic INT8. CNN/Conv → flagged for static quant (calibration).
- **Measured, not claimed** — reports real size/accuracy/speed before vs after.
- Honest scope: speedup is model- and hardware-dependent; validate accuracy on your data.

Dual-licensed: AGPL-3.0 (free) OR commercial (paid, for closed/proprietary use). See LICENSE. Commercial: https://github.com/Amanbhaw · https://fiverr.com/amanbhawsar198 · edge-AI optimization (Jetson/CPU)
