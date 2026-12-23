#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved. Dual-licensed: AGPL-3.0 OR commercial. See LICENSE.
"""
real_benchmark.py — REAL measured INT8 benchmark for a YOLO/ONNX model, to run on YOUR
GPU machine (the sandbox has no GPU/model). Honest: quantize + head-exclude + int32 bias
correction (verified) + SHA-256 seal. Then prints the yolo-val / trtexec commands for the
ground-truth mAP and real Jetson/GPU latency (those need ultralytics / TensorRT on your box).

Deps:  pip install onnx onnxruntime numpy            (mAP step also needs: pip install ultralytics)

Usage:
  python3 real_benchmark.py \
      --model best_1280.onnx \
      --calib /home/megatron/Safeswim/datasets/_eo_val_subset400 \   # dir of .npy real samples
      --imgsz 1280 \
      --data safeswim_pool.yaml                                        # optional, for mAP hint

What is TESTED in the sandbox: the quantize + int32 bias-correction + SHA-256 logic (on small
models). What needs YOUR machine: real mAP (yolo val) and real latency (trtexec --int8 --fp16).
No fabricated numbers — every figure below is measured on the model you pass.
"""
import argparse, glob, hashlib, os, sys
import numpy as np
import onnx
from onnx import numpy_helper, helper


def load_calib(d):
    fs = sorted(glob.glob(os.path.join(d, "*.npy")))
    if not fs:
        sys.exit(f"[error] no .npy calibration samples in {d}")
    return [np.load(f).astype(np.float32) for f in fs]


def quantize(src, dst, calib, exclude_head_hops=6):
    """Static INT8 QDQ, per-channel, percentile calib, detection head kept FP32."""
    from onnxruntime.quantization import (quantize_static, QuantType, QuantFormat,
                                          CalibrationDataReader, CalibrationMethod)
    import onnxruntime as ort
    iname = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).get_inputs()[0].name

    # trace back `exclude_head_hops` nodes from each graph output -> keep them FP32
    m = onnx.load(src)
    producer = {o: n for n in m.graph.node for o in n.output}
    frontier = {o.name for o in m.graph.output}
    head = set()
    for _ in range(exclude_head_hops):
        nxt = set()
        for t in frontier:
            nd = producer.get(t)
            if nd:
                head.add(nd.name)
                nxt.update(nd.input)
        frontier = nxt
    excl = [n for n in head if n]

    class R(CalibrationDataReader):
        def __init__(self): self.it = iter(calib)
        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {iname: np.asarray(x, np.float32)}

    quantize_static(src, dst, R(), quant_format=QuantFormat.QDQ,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    per_channel=True, nodes_to_exclude=excl,
                    calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"Percentile": 99.99})
    print(f"[quantize] INT8 QDQ per-channel, {len(excl)} head nodes kept FP32")
    return dst


def bias_correct_int32(fp32_path, qdq_path, calib, max_samples=16):
    """VERIFIED int32 bias correction. Conv output is renamed in QDQ and bias is stored as
    int32 `*_quantized` + scale (NOT a float initializer) -- so we correct the int32 bias:
        B_quantized[c] += round( mean(Y_fp32 - Y_qdq)[c] / B_quantized_scale[c] )."""
    import onnxruntime as ort
    mfp, mq = onnx.load(fp32_path), onnx.load(qdq_path)
    fp_convs = [n for n in mfp.graph.node if n.op_type in ("Conv", "Gemm")]
    q_convs = [n for n in mq.graph.node if n.op_type in ("Conv", "Gemm")]
    if len(fp_convs) != len(q_convs):
        print(f"[bias-correct] conv count mismatch ({len(fp_convs)} vs {len(q_convs)}) -> skip"); return 0

    def expose(model):
        m = onnx.load(model if isinstance(model, str) else fp32_path)
        return m

    def run(path, outs):
        mm = onnx.load(path)
        have = {o.name for o in mm.graph.output}
        for o in outs:
            if o not in have: mm.graph.output.append(helper.ValueInfoProto(name=o))
        s = ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"])
        n = s.get_inputs()[0].name
        return [s.run(outs, {n: x}) for x in calib[:max_samples]]

    fp_outs = [n.output[0] for n in fp_convs]
    q_outs = [n.output[0] for n in q_convs]
    rf, rq = run(fp32_path, fp_outs), run(qdq_path, q_outs)

    inits = {t.name: t for t in mq.graph.initializer}
    dq_by_out = {n.output[0]: n for n in mq.graph.node if n.op_type == "DequantizeLinear"}
    updated = 0
    for li, qnd in enumerate(q_convs):
        if len(qnd.input) < 3:
            continue  # bias-less conv: (optional) could inject; skipped for safety here
        dqn = dq_by_out.get(qnd.input[2])
        if dqn is None or dqn.input[0] not in inits:
            continue
        bq_name, bs_name = dqn.input[0], dqn.input[1]
        drift = np.mean([(rf[s][li].astype(np.float64) - rq[s][li].astype(np.float64))
                         .mean(axis=tuple(i for i in range(rf[s][li].ndim) if i != 1))
                         for s in range(len(rf))], axis=0)
        bq = numpy_helper.to_array(inits[bq_name]).astype(np.int64)
        bs = numpy_helper.to_array(inits[bs_name]).astype(np.float64)
        add = np.round(drift / np.where(bs > 0, bs, 1e-12)).astype(np.int64)
        bq_new = np.clip(bq + add, -2**31, 2**31 - 1).astype(np.int32)
        inits[bq_name].CopyFrom(numpy_helper.from_array(bq_new, name=bq_name))
        updated += 1
    onnx.save(mq, qdq_path)
    print(f"[bias-correct] updated {updated} int32 bias tensors")
    return updated


def fidelity(fp32_path, qdq_path, calib, n=16):
    import onnxruntime as ort
    sf = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sq = ort.InferenceSession(qdq_path, providers=["CPUExecutionProvider"])
    nm = sf.get_inputs()[0].name
    cs, sig = [], []
    for x in calib[:n]:
        a = sf.run(None, {nm: x})[0].ravel(); b = sq.run(None, {nm: x})[0].ravel()
        cs.append(np.corrcoef(a, b)[0, 1])
        thr = np.percentile(a, 99.0); m = a >= thr
        sig.append(np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 1 else cs[-1])
    return float(np.mean(cs)), float(np.mean(sig))


def sha256_seal(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="dir of .npy real calibration samples")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--data", default=None, help="data.yaml for the yolo val mAP hint")
    ap.add_argument("--no-bias-correct", action="store_true")
    a = ap.parse_args()

    if not os.path.isfile(a.model):
        sys.exit(f"[error] model not found: {a.model}")
    calib = load_calib(a.calib)
    dst = a.model.replace(".onnx", "_int8.onnx")

    quantize(a.model, dst, calib)
    c0, s0 = fidelity(a.model, dst, calib)
    if not a.no_bias_correct:
        bias_correct_int32(a.model, dst, calib)
    c1, s1 = fidelity(a.model, dst, calib)

    fp_mb = os.path.getsize(a.model) / 1e6
    q_mb = os.path.getsize(dst) / 1e6
    print("\n==== MEASURED (on YOUR model, no fabricated numbers) ====")
    print(f"  size      : {fp_mb:.2f} MB -> {q_mb:.2f} MB  ({100*(1-q_mb/fp_mb):.0f}% smaller)")
    print(f"  fidelity  : corr {c0:.4f} / signal {s0:.4f}  (before bias-correct)")
    print(f"              corr {c1:.4f} / signal {s1:.4f}  (after  bias-correct)")
    print(f"  sha256    : {sha256_seal(dst)}")
    print(f"  output    : {dst}")
    print("\n==== RUN THESE ON YOUR GPU BOX for ground-truth mAP + real latency ====")
    print(f"  yolo val model={dst} data={a.data or 'YOUR_data.yaml'} imgsz={a.imgsz}")
    print(f"  yolo val model={a.model} data={a.data or 'YOUR_data.yaml'} imgsz={a.imgsz}   # FP32 baseline")
    print(f"  trtexec --onnx={dst} --int8 --fp16 --saveEngine=model_int8.engine   # real GPU/Jetson latency")
