#!/usr/bin/env python3
"""
runtime/trt_backend.py — crash-proof TensorRT backend for edge-optimize.

Design (all measured on a real GPU, see runtime/README.md):
  - Uses the Python `tensorrt` bindings directly (NOT onnxruntime's TensorRT EP).
    Rationale: ORT's TRT EP bridge can core-dump when the ORT build and the installed
    TensorRT are ABI-mismatched (observed: onnxruntime 1.23 + tensorrt 10.0.0b6 -> SIGSEGV).
    The `tensorrt` bindings call the same libnvinfer with no fragile ORT bridge, give the
    same zero-copy enqueueV3 + setTensorAddress path, and are ~4x faster than ORT-CUDA here.
    (A C++ bridge would do the identical work — the heavy lifting is inside libnvinfer either
    way — so it buys no speed; it only matters for a pure-C++/no-Python deployment.)
  - Hardware-keyed engine cache (GPU name + TRT version + ONNX SHA256) so the one-time
    engine build (~60s) is paid once.
  - Fidelity gate: TRT output vs the FP32 ONNX reference (cosine >= threshold AND top-1/rank-1
    100%); on fail, step down FP16 -> FP32, then fall back to ORT-CUDA / ORT-CPU.
  - safe_probe_ort_trt(): if someone still wants the ORT-TRT EP, probe it in a child process
    first so an ABI SIGSEGV cannot kill the main process.

Requires: tensorrt, torch (for CUDA device buffers), onnxruntime, numpy. The TensorRT runtime
libs (libnvinfer.so) must be on the loader path (standard on a Jetson / TensorRT install).
"""
import hashlib
import multiprocessing as mp
import os

import numpy as np


# ---------------------------------------------------------------------------
# Crash-proof ORT-TRT probe (only needed if a caller insists on the ORT-TRT EP)
# ---------------------------------------------------------------------------
def _probe_ort_trt_worker(onnx_path, q):
    try:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = ort.InferenceSession(
            onnx_path, sess_options=opts,
            providers=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
        )
        q.put(("OK", sess.get_providers()))
    except Exception as e:  # pragma: no cover
        q.put(("ERR", str(e)))


def safe_probe_ort_trt(onnx_path, timeout_s=20.0):
    """True only if ORT's TensorrtExecutionProvider initializes without SIGSEGV/ABI mismatch."""
    import onnxruntime as ort
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        return False
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_probe_ort_trt_worker, args=(onnx_path, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.terminate(); p.join(); return False
    if p.exitcode != 0:       # e.g. -11 == SIGSEGV from an ABI mismatch
        return False
    if q.empty():
        return False
    status, payload = q.get()
    return status == "OK" and "TensorrtExecutionProvider" in payload


# ---------------------------------------------------------------------------
# Direct TensorRT runner (Python bindings; zero-copy enqueueV3)
# ---------------------------------------------------------------------------
class DirectTrtRunner:
    def __init__(self, onnx_path, input_shape=(1, 3, 224, 224), use_fp16=True,
                 min_batch=1, opt_batch=16, max_batch=32,
                 cache_dir=".trt_cache", workspace_mb=1024, fidelity_threshold=0.9995):
        import tensorrt as trt
        import torch
        self.trt, self.torch = trt, torch
        self.onnx_path = os.path.abspath(onnx_path)
        self.c, self.h, self.w = input_shape[1], input_shape[2], input_shape[3]
        self.use_fp16 = use_fp16
        self.fidelity_threshold = fidelity_threshold
        self.build_time_s = 0.0
        self._logger = trt.Logger(trt.Logger.ERROR)

        os.makedirs(cache_dir, exist_ok=True)
        self.engine_path = self._cache_key(cache_dir, use_fp16, min_batch, opt_batch, max_batch)

        if not os.path.exists(self.engine_path):
            import time
            t0 = time.perf_counter()
            self._build_engine(min_batch, opt_batch, max_batch, workspace_mb)
            self.build_time_s = time.perf_counter() - t0

        with open(self.engine_path, "rb") as f:
            plan = f.read()
        self.runtime = trt.Runtime(self._logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError(f"failed to deserialize engine {self.engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.in_name = next(self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT)
        self.out_name = next(self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)
                             if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT)

        import onnxruntime as ort
        self.ref_sess = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])
        self.ref_in = self.ref_sess.get_inputs()[0].name
        self.ref_out = self.ref_sess.get_outputs()[0].name

    def _build_engine(self, min_b, opt_b, max_b, workspace_mb):
        trt = self.trt
        b = trt.Builder(self._logger)
        net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(net, self._logger)
        if not parser.parse(open(self.onnx_path, "rb").read()):
            raise RuntimeError("ONNX parse failed: " +
                               "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        cfg = b.create_builder_config()
        cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
        if self.use_fp16 and b.platform_has_fast_fp16:
            cfg.set_flag(trt.BuilderFlag.FP16)
        nm = net.get_input(0).name
        prof = b.create_optimization_profile()
        prof.set_shape(nm, (min_b, self.c, self.h, self.w),
                       (opt_b, self.c, self.h, self.w), (max_b, self.c, self.h, self.w))
        cfg.add_optimization_profile(prof)
        plan = b.build_serialized_network(net, cfg)
        if plan is None:
            raise RuntimeError("engine build returned None")
        with open(self.engine_path, "wb") as f:
            f.write(plan)

    def _cache_key(self, cache_dir, use_fp16, min_b, opt_b, max_b):
        h = hashlib.sha256()
        with open(self.onnx_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        gpu = self.torch.cuda.get_device_name(0).replace(" ", "_")
        ver = self.trt.__version__
        prec = "fp16" if use_fp16 else "fp32"
        tag = (f"{os.path.basename(self.onnx_path)}_{gpu}_trt{ver}_{prec}"
               f"_b{min_b}-{opt_b}-{max_b}_{h.hexdigest()[:12]}.engine")
        return os.path.join(cache_dir, tag)

    def forward_cuda(self, x_cuda):
        """Zero-copy inference on a contiguous FP32 CUDA tensor [B,C,H,W]."""
        torch = self.torch
        assert x_cuda.is_cuda and x_cuda.dtype == torch.float32 and x_cuda.is_contiguous()
        b = x_cuda.shape[0]
        self.context.set_input_shape(self.in_name, tuple(x_cuda.shape))
        oshape = tuple(self.context.get_tensor_shape(self.out_name))
        out = torch.empty(oshape, device=x_cuda.device, dtype=torch.float32)
        self.context.set_tensor_address(self.in_name, x_cuda.data_ptr())
        self.context.set_tensor_address(self.out_name, out.data_ptr())
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("enqueueV3 failed")
        self.stream.synchronize()
        return out

    def verify_fidelity_gate(self, val_np):
        """Compare TRT output vs FP32 ONNX reference. Returns (passed, min_cos, top1_pct)."""
        torch = self.torch
        ref = self.ref_sess.run([self.ref_out], {self.ref_in: val_np})[0]
        trt_out = self.forward_cuda(torch.from_numpy(np.ascontiguousarray(val_np)).cuda()).cpu().numpy()
        n = len(val_np)
        cos = []
        for i in range(n):
            a, bb = ref[i].ravel(), trt_out[i].ravel()
            d = np.linalg.norm(a) * np.linalg.norm(bb)
            cos.append(float(a @ bb / d) if d > 0 else 0.0)
        min_cos = float(np.min(cos))
        top1 = float(np.mean(ref.reshape(n, -1).argmax(1) == trt_out.reshape(n, -1).argmax(1)) * 100.0)
        passed = (min_cos >= self.fidelity_threshold) and (top1 == 100.0)
        return passed, min_cos, top1


def create_robust_session(onnx_path, input_shape=(1, 3, 224, 224), use_trt=True, val_np=None):
    """
    Backend selector (most-optimized first, each guarded):
      1. Direct-TRT FP16 (+ fidelity gate)  2. Direct-TRT FP32  3. ORT-CUDA  4. ORT-CPU
    """
    import onnxruntime as ort
    try:
        import torch
        have_cuda = torch.cuda.is_available()
    except Exception:
        have_cuda = False

    if use_trt and have_cuda:
        try:
            import tensorrt  # noqa: F401
            for fp16 in (True, False):
                try:
                    r = DirectTrtRunner(onnx_path, input_shape=input_shape, use_fp16=fp16)
                    if val_np is not None:
                        ok, mc, t1 = r.verify_fidelity_gate(val_np)
                        if not ok:
                            print(f"[FIDELITY FAIL] fp16={fp16}: min_cos={mc:.6f} top1={t1:.1f}% -> step down")
                            r.close(); continue
                        print(f"[FIDELITY PASS] direct-TRT fp16={fp16}: min_cos={mc:.6f} top1={t1:.1f}%")
                    return ("direct_trt_fp16" if fp16 else "direct_trt_fp32"), r
                except Exception as e:
                    print(f"[WARN] direct-TRT fp16={fp16} init failed: {e}")
        except ImportError:
            pass

    if have_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        return "ort_cuda", ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    return "ort_cpu", ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])


# close() helper
def _close(self):
    eng = getattr(self, "engine", None)
    if eng is not None:
        self.context = None
        self.engine = None
DirectTrtRunner.close = _close
