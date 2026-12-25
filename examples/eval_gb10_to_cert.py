#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved. Dual-licensed: AGPL-3.0 OR commercial.
#
# eval_gb10_to_cert.py — run an FP32 vs quantized/QAT YOLO on a LABELLED set (e.g. 1797.zip in YOLO
# format), measure ground-truth mAP@50:95 + latency, and bind the real numbers into edge-optimize's
# tamper-evident certificate (SHA256 over model bytes + dataset + measured metrics). A client can then
# VERIFY the before/after was not faked (edge-optimize --verify-cert), rather than trusting a PDF.
#
# This is the on-target consulting-proof step. It needs the user's own hardware + labelled data; it is
# NOT run in CI. Ultralytics loads an ONNX directly for .val(), so it works on the quantized ONNX.
#
#   pip install edge-optimize-onnx[qat] pycocotools
#   python examples/eval_gb10_to_cert.py \
#       --fp32 yolo11m.onnx --quant yolo11m_qat_int8.onnx \
#       --data safeswim.yaml --imgsz 640 --out yolo11m_qat.cert.json
#
# On a GB10/Jetson, build the TensorRT engine first (examples/gb10_verify.cpp or trtexec) and pass the
# measured engine p50 via --p50-ms so it is bound into the certificate too.
import argparse, json, os, sys, time


def _model_imgsz(onnx_path):
    """read a static ONNX input's H/W so eval imgsz matches the export (mismatch = cryptic ORT error)."""
    import onnx
    try:
        d = onnx.load(onnx_path).graph.input[0].type.tensor_type.shape.dim
        h, w = d[2], d[3]
        if h.HasField("dim_value") and w.HasField("dim_value") and h.dim_value > 0:
            return int(h.dim_value), int(w.dim_value)
    except Exception:
        pass
    return None  # dynamic axes: caller's imgsz is fine


def _val_map(onnx_path, data_yaml, imgsz):
    """ground-truth mAP@50:95 and mAP@50 via Ultralytics .val() (loads ONNX directly)."""
    from ultralytics import YOLO
    m = YOLO(onnx_path)
    r = m.val(data=data_yaml, imgsz=imgsz, verbose=False)
    return float(r.box.map), float(r.box.map50)


def _latency_ms(onnx_path, imgsz, iters=200, warmup=50):
    """wall-clock p50/p99 ms via onnxruntime (use examples/gb10_verify.cpp for true TensorRT engine ms)."""
    import numpy as np, onnxruntime as ort
    s = ort.InferenceSession(onnx_path, providers=ort.get_available_providers())
    name = s.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype("float32")
    for _ in range(warmup):
        s.run(None, {name: x})
    t = []
    for _ in range(iters):
        a = time.perf_counter(); s.run(None, {name: x}); t.append((time.perf_counter() - a) * 1000.0)
    t.sort()
    return t[len(t) // 2], t[int(0.99 * (len(t) - 1))]


def main():
    ap = argparse.ArgumentParser(description="On-target GT mAP + latency -> tamper-evident certificate")
    ap.add_argument("--fp32", required=True, help="baseline FP32 ONNX")
    ap.add_argument("--quant", required=True, help="quantized / QAT-INT8 ONNX to certify")
    ap.add_argument("--data", help="Ultralytics data.yaml for the labelled eval set (e.g. 1797)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--p50-ms", type=float, default=None, help="measured TensorRT engine p50 ms (optional)")
    ap.add_argument("--rank1", type=float, default=None, help="measured OSNet ReID Rank-1 (optional)")
    ap.add_argument("--out", default="optimization.cert.json")
    ap.add_argument("--hmac-key", default=None, help="optional secret to HMAC-sign the certificate body")
    a = ap.parse_args()

    import edge_optimize as eo
    bench = {"on_real": True, "target": __import__("platform").platform()}

    ms = _model_imgsz(a.quant)
    if ms and tuple(ms) != (a.imgsz, a.imgsz):
        print(f"[eval] NOTE: {os.path.basename(a.quant)} has a static input {ms[0]}x{ms[1]}; "
              f"overriding --imgsz {a.imgsz} -> {ms[0]} to match the export (else ORT rejects the shape)")
        a.imgsz = ms[0]

    if a.data:
        print(f"[eval] FP32 mAP on {a.data} ...")
        fp_map, fp_map50 = _val_map(a.fp32, a.data, a.imgsz)
        print(f"[eval] QUANT mAP on {a.data} ...")
        q_map, q_map50 = _val_map(a.quant, a.data, a.imgsz)
        # canonical fixed-point (basis points) so the bound numbers are exact & host-independent
        bench.update(fp32_map50_95=round(fp_map, 6), map50_95=round(q_map, 6), map50=round(q_map50, 6))
        print(f"[eval] FP32 mAP@50:95={fp_map:.4f} | QUANT mAP@50:95={q_map:.4f} "
              f"(delta {100*(q_map-fp_map):+.2f} pts)")
    else:
        print("[eval] no --data: certifying model binding + latency only (no mAP)")

    try:
        p50, p99 = (a.p50_ms, None) if a.p50_ms is not None else _latency_ms(a.quant, a.imgsz)
        bench.update(p50_ms=round(p50, 3))
        if p99 is not None:
            bench.update(p99_ms=round(p99, 3))
        print(f"[eval] quant p50={bench['p50_ms']} ms" + (f" (TensorRT, supplied)" if a.p50_ms else " (ORT wall-clock)"))
    except Exception as e:
        print(f"[eval] latency skipped: {e}")
    if a.rank1 is not None:
        bench.update(rank1=round(a.rank1, 6))

    cert = eo.certificate(a.fp32, a.quant, bench=bench, dataset=a.data, hmac_key=a.hmac_key)
    with open(a.out, "w") as f:
        json.dump(cert, f, indent=2)
    chk = eo.verify_certificate(cert)
    print(f"[cert] written {a.out} | integrity_ok={chk['integrity_ok']} | "
          f"bound: model+dataset+metrics -> client verifies with:  edge-optimize --verify-cert {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
