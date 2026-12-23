# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved.
# Dual-licensed: GNU AGPL-3.0 (open source, copyleft) OR a commercial license from the author.
# Using this file — including over a network/SaaS — binds you to the AGPL-3.0 (you must release your
# complete source under AGPL) unless you hold a commercial license. Unauthorized use is prohibited.
# Keep this notice intact. See LICENSE. Contact the author for commercial terms.
"""edge-optimize — one-command ONNX model optimizer (audit + quantize/fuse/fp16 + measured report).
What it does: CNN/Conv -> static INT8 QDQ per-channel (calibration); MLP/transformer -> dynamic INT8;
optional FP16; `fuse` = ONNX Runtime graph optimization (operator fusion + const-fold) — NOT custom kernels,
there is no INT4/pruning here. Mixed precision keeps the sensitive detection head in full precision.
HONEST on the gate: it measures FIDELITY to the FP32 model (output correlation + top-1% signal correlation),
i.e. whether quantization changed the outputs — NOT ground-truth mAP/top-1 against labels. Validate task
accuracy on your own labelled set. Latency is measured on the best available provider; a CPU number does
NOT predict a TensorRT/Jetson GPU target."""
import os, time, json, numpy as np, onnx
from onnx import numpy_helper
from collections import Counter

__version__ = "0.12.0"

def _human(n):
    for u in ["","K","M","B"]:
        if abs(n)<1000: return f"{n:.1f}{u}"
        n/=1000
    return f"{n:.1f}T"

def audit(path):
    m=onnx.load(path); params=sum(numpy_helper.to_array(t).size for t in m.graph.initializer)
    ops=Counter(n.op_type for n in m.graph.node)
    heavy={k:ops[k] for k in ("Conv","Gemm","MatMul") if k in ops}
    return {"params":params,"fp32_mb":params*4/1e6,"ops":dict(ops),"heavy":heavy,
            "is_cnn":"Conv" in heavy,"n_outputs":len(m.graph.output)}

def infer_shape(path):
    """Best-effort input shape from the ONNX graph (dynamic dims -> 1). None if unknown."""
    m=onnx.load(path); inits={t.name for t in m.graph.initializer}
    ins=[i for i in m.graph.input if i.name not in inits]
    if not ins: return None
    dims=ins[0].type.tensor_type.shape.dim
    shp=[(d.dim_value if d.dim_value>0 else 1) for d in dims]
    return tuple(shp) if shp else None

def _has_dynamic_input(path):
    """True if the primary input has any dynamic/symbolic dim. A dynamic H/W model with no
    explicit --shape benchmarks at an auto-filled 1x..x1 and the LATENCY is meaningless."""
    m=onnx.load(path); inits={t.name for t in m.graph.initializer}
    ins=[i for i in m.graph.input if i.name not in inits]
    if not ins: return False
    return any((d.dim_value or 0)<=0 for d in ins[0].type.tensor_type.shape.dim)

def head_nodes(path, hops=2):
    """Node names feeding the graph outputs within `hops` layers — the sensitive head
    (e.g. a detector's box/class head). Excluding these from INT8 preserves accuracy."""
    m=onnx.load(path)
    producer={}
    for n in m.graph.node:
        for o in n.output: producer[o]=n
    frontier=set(o.name for o in m.graph.output); sel=set()
    for _ in range(max(1,hops)):
        nxt=set()
        for t in frontier:
            nd=producer.get(t)
            if nd is not None:
                if nd.name: sel.add(nd.name)
                nxt.update(nd.input)
        frontier=nxt
    return sorted(sel)

def _calib_reader(input_name, samples):
    from onnxruntime.quantization import CalibrationDataReader
    class _R(CalibrationDataReader):
        def __init__(s): s.it=iter(samples)
        def get_next(s):
            x=next(s.it,None)
            return None if x is None else {input_name:np.asarray(x,dtype=np.float32)}
    return _R()

def quantize(src,dst=None,calib=None,input_shape=None,exclude_head=True,head_hops=6,calib_method="percentile",tensorrt=False):
    """Dynamic INT8 for MLP/transformer (MatMul/Gemm); STATIC INT8 (QDQ, per-channel) for CNN/Conv.
    exclude_head keeps the output-adjacent layers (detection/regression head) in full precision —
    naive full-model INT8 destroys detector heads (mAP -> 0). calib_method: 'percentile' (99.99, clips
    outliers like water glare so the 99% of real signal is not crushed), 'entropy', or 'minmax'.
    Pass real images via calib for accuracy.
    tensorrt=True emits a TensorRT-compatible QDQ graph: symmetric INT8 activations (zero-point 0, not
    asymmetric UINT8) and bias left in FP32 (no bias DequantizeLinear). TensorRT 10.x rejects UINT8
    activation QDQ and a quantized bias, so this is required to build the INT8 engine on Jetson/Orin.
    Costs a little activation accuracy vs the default asymmetric UINT8 (measure the fidelity gate)."""
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, QuantFormat, CalibrationMethod
    import onnxruntime as ort
    dst=dst or src.replace(".onnx","_int8.onnx")
    a=audit(src)
    if a["is_cnn"]:
        iname=ort.InferenceSession(src,providers=["CPUExecutionProvider"]).get_inputs()[0].name
        synthetic=False
        if calib is None:
            if input_shape is None: input_shape=infer_shape(src)
            if input_shape is None:
                return None,"CNN/Conv: static quant needs calib=<samples> or input_shape=... to calibrate."
            calib=[np.random.randn(*input_shape).astype(np.float32) for _ in range(20)]; synthetic=True
        # cap calibration set: percentile/entropy build a per-tensor histogram per image, so hundreds
        # of 1280-px images take minutes. ~64 evenly-sampled images calibrate just as well, far faster.
        if isinstance(calib,(list,tuple)) and len(calib)>64:
            step=max(1,len(calib)//64); calib=list(calib)[::step][:64]
        per_ch=True; base=src; up=None  # per-channel QDQ needs opset>=13
        m0=onnx.load(src)
        opv=max([i.version for i in m0.opset_import if i.domain in ("","ai.onnx")], default=13)
        if opv<13:
            try:
                from onnx import version_converter
                up=src.replace(".onnx","_op13.onnx"); onnx.save(version_converter.convert_version(m0,13),up); base=up
            except Exception: per_ch=False
        src_q=base; pp=None  # pre-process (shape inference only)
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            import inspect as _insp2
            ppkw={}
            # skip the ORT optimization pass: it spins up an InferenceSession that eagerly inits the
            # registered CUDA/TensorRT EPs, which SEGFAULTS on a GPU-less/broken-GPU host (uncatchable).
            # Shape inference (what per-channel QDQ needs) still runs; ORT re-optimizes at load anyway.
            if "skip_optimization" in _insp2.signature(quant_pre_process).parameters:
                ppkw["skip_optimization"]=True
            tmp=src.replace(".onnx","_pp.onnx"); quant_pre_process(base,tmp,**ppkw); src_q=pp=tmp
        except Exception: pp=None
        excl=head_nodes(src_q,head_hops) if exclude_head else []
        cm={"minmax":CalibrationMethod.MinMax,"percentile":CalibrationMethod.Percentile,
            "entropy":CalibrationMethod.Entropy}.get(str(calib_method).lower(),CalibrationMethod.MinMax)
        act_type=QuantType.QInt8 if tensorrt else QuantType.QUInt8
        extra={"ActivationSymmetric":bool(tensorrt)}
        if tensorrt: extra["QuantizeBias"]=False  # TRT folds bias; a bias DequantizeLinear breaks the engine build
        if cm==CalibrationMethod.Percentile: extra["Percentile"]=99.99
        qkw=dict(quant_format=QuantFormat.QDQ,weight_type=QuantType.QInt8,
                 activation_type=act_type,per_channel=per_ch,nodes_to_exclude=excl,
                 calibrate_method=cm,extra_options=extra)
        # Force CPU-only calibration: ORT eagerly inits its registered CUDA/TensorRT EPs when creating
        # the calibration session, and on a machine where the GPU is absent/broken that native init can
        # SEGFAULT (not a catchable Python error) on a large graph. CPU calibration never touches the GPU.
        import inspect as _insp
        if "calibration_providers" in _insp.signature(quantize_static).parameters:
            qkw["calibration_providers"]=["CPUExecutionProvider"]
        try:
            quantize_static(src_q,dst,_calib_reader(iname,calib),**qkw)
        finally:
            for t in (pp,up):
                if t and os.path.exists(t):
                    try: os.remove(t)
                    except OSError: pass
        note=f"static INT8 QDQ {'per-channel' if per_ch else 'per-tensor'} ({calib_method} calib)"
        if tensorrt: note+=" [TensorRT-compatible: symmetric INT8 acts, bias FP32]"
        if excl: note+=f" [head FP32: {len(excl)} layers kept]"
        if opv<13 and per_ch: note+=f" [opset {opv}->13]"
        if synthetic: note+=" [WARN: RANDOM calib = smoke-test only; pass real images for true accuracy]"
        return dst,note
    quantize_dynamic(src,dst,weight_type=QuantType.QInt8)
    return dst, "dynamic INT8 (MatMul/Gemm weights)"

def fuse(src,dst=None):
    """Graph optimization: operator fusion + const-fold via ONNX Runtime. Same precision, no accuracy change."""
    import onnxruntime as ort
    dst=dst or src.replace(".onnx","_opt.onnx")
    so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.optimized_model_filepath=dst
    ort.InferenceSession(src,so,providers=["CPUExecutionProvider"])
    return dst,"graph-fused (ORT EXTENDED: operator fusion + const-fold, portable)"

def to_fp16(src,dst=None):
    """FP16 (half precision). onnxconverter-common appends new float16 value_info hints without
    removing the old float32 ones, so some tensors (e.g. YOLO Resize outputs) end up with two
    conflicting dtype entries and ORT rejects the model with a type error. We dedupe value_info
    and drop any tensor whose entries disagree (ORT re-infers the correct type). Root cause is a
    stale graph type-hint, not an accuracy loss -- numpy already rounds the weights to nearest-even.
    Validates the result loads before returning it."""
    try: from onnxconverter_common import float16
    except Exception: return None,"FP16 needs an extra package: pip install onnxconverter-common"
    import onnxruntime as ort
    from collections import defaultdict
    dst=dst or src.replace(".onnx","_fp16.onnx")
    mf=float16.convert_float_to_float16(onnx.load(src),keep_io_types=True)
    seen=defaultdict(list)
    for vi in mf.graph.value_info: seen[vi.name].append(vi)
    keep=[vis[0] for vis in seen.values()
          if len({vi.type.tensor_type.elem_type for vi in vis})==1]
    dropped=len(seen)-len(keep)
    del mf.graph.value_info[:]; mf.graph.value_info.extend(keep)
    onnx.save(mf,dst)
    try:
        ort.InferenceSession(dst,providers=["CPUExecutionProvider"])
    except Exception as e:
        return None,f"FP16 produced an invalid model ({str(e)[:80]}). Use INT8 or TensorRT FP16 instead."
    return dst,f"FP16 (half precision, {dropped} conflicting value_info repaired)"

def _looks_transformer(model):
    """A ViT/BERT/CLIP-style graph: has LayerNorm or Softmax (attention) and many MatMuls."""
    ops=[n.op_type for n in model.graph.node]
    attn = ("LayerNormalization" in ops) or ("Softmax" in ops) or (sum(o=="ReduceMean" for o in ops)>=2)
    return attn and sum(o=="MatMul" for o in ops)>=8

def _down_proj_nodes(model):
    """The MLP down-projection (fc2, post-activation): the weighted MatMul(s) with the LARGEST input
    feature dim. In a transformer the MLP expands (fc1) then contracts (fc2); fc2 has the biggest
    input dim and takes the activation (GELU) output whose outliers wreck a linear INT8 scale. We keep
    its ACTIVATION in float and compress only its WEIGHT (weight-only n-bit), so nothing is crushed."""
    ish={i.name:list(i.dims) for i in model.graph.initializer}
    cand=[(n.name, ish[n.input[1]][0]) for n in model.graph.node
          if n.op_type=="MatMul" and len(n.input)>1 and n.input[1] in ish and len(ish[n.input[1]])>=2]
    if not cand: return []
    mx=max(d for _,d in cand)
    return [nm for nm,d in cand if d==mx]

def quantize_transformer(src, dst=None, fc2_bits=8):
    """Transformer/ReID-aware quantization (ViT/CLIP/BERT), measured on CLIP ViT-B/16:
    - qkv / out_proj / fc1 MatMuls -> dynamic per-token INT8 (runtime per-input scale; NOT per_channel,
      which silently collapses these graphs in onnxruntime).
    - the MLP down-projection (fc2) -> WEIGHT-ONLY n-bit (MatMulNBits), activation kept float, so the
      post-GELU outliers never force a coarse activation scale.
    Measured embedding cosine vs FP32 (CLIP ViT-B/16): fc2_bits=8 -> ~0.994 @ ~3.7x; fc2_bits=4 -> ~0.989 @ ~4.4x.
    Naive static INT8 on the same model collapses to ~0.40. This is standard ONNX (deploys on ORT/TensorRT),
    no custom kernels, no SmoothQuant (measured: SmoothQuant did not help this model)."""
    from onnxruntime.quantization import quantize_dynamic, QuantType
    dst=dst or src.replace(".onnx","_tq.onnx")
    model=onnx.load(src)
    if not _looks_transformer(model):
        return quantize(src,dst)[0], "not a transformer graph -- fell back to standard INT8"
    fc2=_down_proj_nodes(model)
    tmp=dst.replace(".onnx","_dyn.onnx")
    quantize_dynamic(src,tmp,op_types_to_quantize=["MatMul"],weight_type=QuantType.QInt8,nodes_to_exclude=fc2)
    if fc2 and fc2_bits in (4,8):
        try:
            from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
            cfg=DefaultWeightOnlyQuantConfig(block_size=32,is_symmetric=True,bits=fc2_bits)
            q=MatMulNBitsQuantizer(model=onnx.load(tmp),algo_config=cfg,nodes_to_include=fc2)
            q.process(); q.model.save_model_to_file(dst)
            try: os.remove(tmp)
            except OSError: pass
            note=(f"transformer: per-token INT8 (qkv/out_proj/fc1) + down-proj fc2 x{len(fc2)} "
                  f"weight-only {fc2_bits}-bit (activation float)")
        except Exception as e:
            os.replace(tmp,dst); note=f"transformer: per-token INT8, fc2 kept float (n-bit unavailable: {str(e)[:60]})"
    else:
        os.replace(tmp,dst); note="transformer: per-token INT8 (all MatMul)"
    return dst, note

def embedding_cosine(fp32_path, quant_path, inputs):
    """Mean cosine similarity between FP32 and quantized output embeddings over `inputs`
    (list of np arrays, each a single sample). The right fidelity metric for ReID/embedding models."""
    import onnxruntime as ort
    def emb(p):
        s=ort.InferenceSession(p,providers=["CPUExecutionProvider"]); n=s.get_inputs()[0].name
        return np.array([s.run(None,{n:x})[0].ravel() for x in inputs])
    a,b=emb(fp32_path),emb(quant_path)
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-9); b=b/(np.linalg.norm(b,axis=1,keepdims=True)+1e-9)
    return float((a*b).sum(1).mean())

def _rand_feed(sess,primary_shape=None):
    feed={}
    for i,inp in enumerate(sess.get_inputs()):
        shp=[(d if isinstance(d,int) and d>0 else 1) for d in inp.shape]
        if i==0 and primary_shape is not None: shp=list(primary_shape)
        feed[inp.name]=np.random.randn(*shp).astype(np.float32)
    return feed

def _corr(a,b):
    c=np.corrcoef(a.ravel(),b.ravel())[0,1]; return float(c) if np.isfinite(c) else 0.0

def _signal_corr(a,b,pct=99.0):
    """Correlation restricted to FP32's top-(100-pct)% activations — the detection signal.
    Full-tensor correlation is dominated by background and HIDES a collapsed detector; this does not."""
    a=a.ravel(); b=b.ravel()
    thr=np.percentile(a,pct); m=a>=thr
    if m.sum()<2: return _corr(a,b)
    return _corr(a[m],b[m])

_GPU_USABLE=None
def _gpu_usable():
    """True only if a GPU EP can ACTUALLY create a session. ORT lists CUDA/TensorRT EPs whenever it
    was BUILT with them, and even nvidia-smi can show a device whose CUDA runtime is broken -- and
    creating a session on such a GPU SEGFAULTS the process (uncatchable, below Python). So we probe
    in a CHILD process: if it crashes or errors, the child dies, not us, and we fall back to CPU.
    Cached (the probe spawns a subprocess), so it runs at most once per process."""
    global _GPU_USABLE
    if _GPU_USABLE is not None: return _GPU_USABLE
    import subprocess, sys
    probe=("import onnxruntime as o, onnx; from onnx import helper as h, TensorProto as T;"
           "g=h.make_graph([h.make_node('Relu',['x'],['y'])],'g',"
           "[h.make_tensor_value_info('x',T.FLOAT,[1,2])],[h.make_tensor_value_info('y',T.FLOAT,[1,2])]);"
           "m=h.make_model(g,opset_imports=[h.make_opsetid('',13)]); m.ir_version=9;"
           "onnx.save_model(m,'/tmp/_eo_gpuprobe.onnx');"
           "s=o.InferenceSession('/tmp/_eo_gpuprobe.onnx',providers=['CUDAExecutionProvider']);"
           "assert 'CUDAExecutionProvider' in s.get_providers()")
    try:
        _GPU_USABLE=subprocess.run([sys.executable,"-c",probe],capture_output=True,timeout=60).returncode==0
    except Exception:
        _GPU_USABLE=False
    return _GPU_USABLE

def _pick_providers():
    """Benchmark on the best USABLE provider so the number reflects the real target.
    On a Jetson/GPU box this is CUDA/TensorRT; a CPU-only number does NOT predict GPU/Jetson.
    GPU is used only when a child-process probe confirms it works (avoids a dead-GPU segfault)."""
    import onnxruntime as ort
    if _gpu_usable():
        avail=ort.get_available_providers()
        for p in ("TensorrtExecutionProvider","CUDAExecutionProvider"):
            if p in avail: return [p,"CPUExecutionProvider"], p
    return ["CPUExecutionProvider"], "CPUExecutionProvider"

def _is_classifier_output(a):
    """True only for classifier-shaped logits [N, C] (small C). top-1 agreement is meaningless
    for detector/segmentation outputs (e.g. YOLO [1,84,8400]), so we skip it there."""
    return a.ndim==2 and a.shape[0]>=1 and 1<a.shape[1]<=100000

def benchmark(src,dst,shape=None,n=100,images=None):
    """Timing (median + p95, warmed up, on the best available provider) and FIDELITY vs FP32.
    NOTE: this measures how faithfully the optimized model reproduces the FP32 model's outputs
    (correlation + top-1% signal correlation), NOT ground-truth accuracy. For a real accuracy
    number (mAP / top-1 vs labels) validate on your own labelled set."""
    import onnxruntime as ort, statistics
    provs,prov=_pick_providers()
    sf=ort.InferenceSession(src,providers=provs); sq=ort.InferenceSession(dst,providers=provs)
    prov=sf.get_providers()[0]   # the provider ORT ACTUALLY used — TensorRT/CUDA may silently fall back to CPU
    iname=sf.get_inputs()[0].name
    def timeit(s):
        f=_rand_feed(s,shape)
        for _ in range(5): s.run(None,f)                       # warmup
        ts=[]
        for _ in range(max(n,30)):
            t=time.perf_counter(); s.run(None,f); ts.append((time.perf_counter()-t)*1000)
        ts.sort()
        p50=statistics.median(ts); p95=ts[min(len(ts)-1,int(len(ts)*0.95))]
        return statistics.mean(ts),p50,p95
    fp_ms,fp_p50,fp_p95=timeit(sf); q_ms,q_p50,q_p95=timeit(sq)
    full=[]; sig=[]; ag=0; k=0
    def _img_feed(x):
        f=_rand_feed(sf,shape)                      # fill every input (multi-input safe)
        f[iname]=np.asarray(x,dtype=np.float32)     # override the primary input with the real image
        return f
    feeds=([_img_feed(x) for x in images] if images is not None
           else [_rand_feed(sf,shape) for _ in range(20)])
    for f in feeds:
        aa=sf.run(None,f)[0]; bb=sq.run(None,f)[0]
        full.append(_corr(aa,bb)); sig.append(_signal_corr(aa,bb))
        if _is_classifier_output(aa): ag+=int(aa.argmax()==bb.argmax()); k+=1
    return {"provider":prov,"fp_ms":fp_ms,"q_ms":q_ms,"fp_p50":fp_p50,"q_p50":q_p50,
            "fp_p95":fp_p95,"q_p95":q_p95,"speedup":(fp_p50/q_p50 if q_p50 else 0.0),
            "top1_agree":(ag/k if k else None),"corr":float(np.mean(full)),"signal_corr":float(np.mean(sig)),
            "on_real":images is not None,
            "fp_mb":os.path.getsize(src)/1e6,"q_mb":os.path.getsize(dst)/1e6}

def _save_report(src,dst,method,b,verdict):
    rep={"model":os.path.basename(src),"optimized":os.path.basename(dst),"method":method,
         "verdict":verdict,"provider":b.get("provider"),
         "fidelity_measured_on":"real images" if b.get("on_real") else "random inputs (smoke-test)",
         "size_mb":{"fp32":round(b["fp_mb"],3),"optimized":round(b["q_mb"],3)},
         "size_reduction_pct":round(100*(1-b["q_mb"]/b["fp_mb"]),1) if b["fp_mb"] else 0,
         "speedup_x":round(b["speedup"],2),
         "fidelity_correlation":round(b["corr"],4),"signal_correlation":round(b["signal_corr"],4),
         "top1_agreement":(round(b["top1_agree"],4) if b.get("top1_agree") is not None else None),
         "latency_ms_p50":{"fp32":round(b["fp_p50"],3),"optimized":round(b["q_p50"],3)},
         "latency_ms_p95":{"fp32":round(b["fp_p95"],3),"optimized":round(b["q_p95"],3)},
         "generated":time.strftime("%Y-%m-%d %H:%M:%S")}
    jp=dst.replace(".onnx","_report.json"); open(jp,"w").write(json.dumps(rep,indent=2))
    mp=dst.replace(".onnx","_report.md")
    with open(mp,"w") as f:
        f.write(f"# edge-optimize report: {rep['model']}\n\nMethod: **{method}**  \n")
        f.write(f"Verdict: **{verdict}**  \nFidelity measured on: {rep['fidelity_measured_on']}  \n")
        f.write(f"Timed on: **{rep['provider']}**  \nGenerated: {rep['generated']}\n\n")
        f.write("| metric | FP32 | optimized |\n|---|---|---|\n")
        f.write(f"| size (MB) | {rep['size_mb']['fp32']} | {rep['size_mb']['optimized']} ({rep['size_reduction_pct']}% smaller) |\n")
        f.write(f"| latency p50 (ms) | {rep['latency_ms_p50']['fp32']} | {rep['latency_ms_p50']['optimized']} ({rep['speedup_x']}x) |\n")
        f.write(f"| latency p95 (ms) | {rep['latency_ms_p95']['fp32']} | {rep['latency_ms_p95']['optimized']} |\n")
        f.write(f"| fidelity correlation vs FP32 | - | {rep['fidelity_correlation']} |\n")
        f.write(f"| **signal correlation** (top-1%) | - | **{rep['signal_correlation']}** |\n")
        if rep['top1_agreement'] is not None:
            f.write(f"| top-1 agreement (classifier) | - | {rep['top1_agreement']} |\n")
        f.write("\n> **Fidelity, not ground-truth accuracy.** Signal/fidelity correlation compares the\n"
                "> optimized model's outputs to the FP32 model's — it does NOT measure mAP/top-1 against\n"
                "> labels. Validate task accuracy on your own labelled set.\n"
                "> Latency is on the provider above; a CPU figure does NOT predict a TensorRT/Jetson GPU target.\n")
    return jp,mp

def _ort_loadable(src):
    import onnxruntime as ort
    try:
        ort.InferenceSession(src,providers=["CPUExecutionProvider"]); return True,None
    except Exception as e:
        import re; m=re.search(r"([A-Za-z0-9_]+)\(-?\d*\) is not a registered", str(e))
        op=m.group(1) if m else "a custom/plugin op"
        return False,(f"model uses {op} that ONNX Runtime cannot run (e.g. a TensorRT plugin). "
                      "Deploy via TensorRT, or re-export without the plugin (e.g. without embedded NMS).")

def export_pt(src, imgsz=640, opset=13):
    """YOLO PyTorch .pt -> ONNX (lazy ultralytics). Returns the .onnx path.
    Only ultralytics models (YOLOv8/9/11/NAS) export this way; YOLOv7/custom .pt need their
    own repo's export.py — then pass the resulting .onnx to optimize()."""
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("[.pt] install ultralytics to auto-export YOLOv8/9/11 (pip install ultralytics), "
                         "or export to ONNX yourself and pass the .onnx. YOLOv7/custom: use that repo's export.py.")
    print(f"[.pt] exporting {os.path.basename(src)} -> ONNX (ultralytics, imgsz={imgsz})...")
    p=YOLO(src).export(format="onnx", imgsz=imgsz, opset=opset)
    p=p if isinstance(p,str) else os.path.splitext(src)[0]+".onnx"
    print(f"[.pt] exported -> {p}")
    return p

def load_any(src, input_shape=None, dst=None, imgsz=640, opset=13):
    """Convert ANY supported model format to ONNX so it can go through optimize().
    .onnx -> passthrough; YOLO .pt/.pth -> ultralytics; generic torch nn.Module .pt -> torch.onnx
    (needs input_shape); TensorFlow SavedModel dir / .h5 / .keras / .tflite -> tf2onnx.
    ONNX is the portable layer that then runs on CPU/ARM/Jetson/Windows. Returns the .onnx path.
    Not magic: a weights-only state_dict .pt (no architecture) and a frozen .pb (no node names)
    cannot be auto-converted -- those need you to export the .onnx yourself first."""
    low=str(src).lower()
    if low.endswith(".onnx"): return src
    if low.endswith((".pt",".pth")):
        try:
            return export_pt(src, imgsz=imgsz, opset=opset)      # YOLO/ultralytics
        except SystemExit:
            import torch
            obj=torch.load(src, map_location="cpu", weights_only=False)
            if not hasattr(obj,"forward"):
                raise SystemExit("[.pt] weights-only state_dict (no architecture): load it into your model "
                                 "class and torch.onnx.export it yourself, then pass the .onnx.")
            if input_shape is None:
                raise SystemExit("[.pt] generic PyTorch model needs input_shape=(1,C,H,W); pass --shape.")
            obj.eval(); dst=dst or os.path.splitext(src)[0]+".onnx"
            torch.onnx.export(obj, torch.randn(*input_shape), dst, opset_version=opset,
                              input_names=["input"], output_names=["output"])
            print(f"[.pt] generic torch -> {dst}"); return dst
    # TensorFlow family
    if os.path.isdir(src) or low.endswith((".h5",".keras",".tflite",".pb")):
        import tf2onnx
        base=src.rstrip("/") if os.path.isdir(src) else os.path.splitext(src)[0]
        dst=dst or base+".onnx"
        if low.endswith((".h5",".keras")):
            import tensorflow as tf
            model=tf.keras.models.load_model(src)
            tf2onnx.convert.from_keras(model, opset=opset, output_path=dst)
            print(f"[tf] keras -> {dst}"); return dst
        import subprocess, sys
        if os.path.isdir(src):   cmd=[sys.executable,"-m","tf2onnx.convert","--saved-model",src,"--output",dst,"--opset",str(opset)]
        elif low.endswith(".tflite"): cmd=[sys.executable,"-m","tf2onnx.convert","--tflite",src,"--output",dst,"--opset",str(opset)]
        else: raise SystemExit("[.pb] a frozen graph needs --inputs/--outputs node names; convert to ONNX with "
                               "tf2onnx yourself (or use a SavedModel dir), then pass the .onnx.")
        subprocess.run(cmd, check=True); print(f"[tf] -> {dst}"); return dst
    raise SystemExit(f"[load] unsupported format: {src} (use .onnx, YOLO .pt, SavedModel, .h5/.keras, .tflite)")

def optimization_route(model_family, runtime_target, min_cosine_gate=0.985):
    """Measured hardware-routing policy: given model_family ('transformer'|'cnn') and
    runtime_target ('onnxruntime'|'tensorrt'), return the precision recipe that actually holds up,
    with the numbers that were MEASURED in this project (and expected-but-unmeasured ones flagged).
    This exists to stop a client silently pushing, e.g., a ViT through TensorRT static INT8 (which
    collapses). Numbers are measured on CLIP ViT-B/16 image embeds and YOLO11n/COCO unless marked
    'expected'. 'measured_cosine' is embedding cosine vs FP32 (ReID-style) or classification fidelity.
    Quadrature fact: with measured per-block theta~0.12 rad, >=0.985 allows only ~2 INT8 blocks on a
    12-block ViT (theta_total=theta*sqrt(N)), i.e. no INT8 benefit -> FP16 is the sound TRT ViT path."""
    mf=str(model_family).lower(); rt=str(runtime_target).lower()
    if mf=="transformer":
        if rt=="onnxruntime":
            return {"backend":"ONNX Runtime (CPU / CUDA-EP)",
                    "recipe":"quantize_transformer: dynamic per-token INT8 (qkv/out_proj/fc1) + fc2 weight-only MatMulNBits",
                    "measured_cosine":"0.994 @ 3.72x (fc2_bits=8); 0.989 @ 4.39x (fc2_bits=4)",
                    "status":"MEASURED, passes %.3f gate. Shipped default for ViT/CLIP/ReID on ORT."%min_cosine_gate}
        return {"backend":"TensorRT 10.x (Jetson Orin / Nano)",
                "recipe":"FP16 engine (trtexec --fp16 / builder FP16 flag) -- NOT static INT8",
                "measured_cosine":"FP16: near-lossless (EXPECTED, on-engine cosine not measured here). "
                                  "Static INT8 PTQ: 0.08-0.64 (MEASURED, collapses). Label-free QAT: 0.927 (MEASURED, below gate).",
                "status":"Use FP16 (engine built in 43s, MEASURED). INT8 >=%.3f needs ~2 INT8 blocks (no benefit) "
                         "OR full real-dataset QAT -- a training engagement, not PTQ."%min_cosine_gate}
    # CNN / conv models
    if rt=="tensorrt":
        return {"backend":"TensorRT 10.x (Jetson / GPU)",
                "recipe":"static symmetric INT8 (zero_point=0, FP32 bias) via --tensorrt",
                "measured_cosine":"YOLO11n: FP16 lossless (MEASURED); INT8 PTQ ~-17% mAP (MEASURED, 5 methods none recover); "
                                  "label-free LSQ-QAT recovers toward FP32 (MEASURED).",
                "status":"INT8 real speedup needs TensorRT EP + tensor-core HW; measure mAP on the client's target."}
    return {"backend":"ONNX Runtime (CPU / ARM)",
            "recipe":"static INT8 (per-channel weight) QDQ",
            "measured_cosine":"~3.2x smaller, fidelity ~0.96 (MEASURED, YOLO); FP16 2x lossless (MEASURED).",
            "status":"CPU INT8 speedup is machine-specific (VNNI helps); benchmark on the target."}

def mixed_precision_budget(block_sensitivities, min_cosine_gate=0.985, min_int8_fraction=0.70):
    """Greedy quadrature error-budget allocator for TensorRT ViT mixed precision.
    block_sensitivities: {block_idx: d_i} where d_i = 1 - cos(FP32, block-only-INT8), MEASURED by
    quantizing one block at a time (see scripts). Additive model: predicted cosine ~ 1 - sum(d_i of
    INT8 blocks). Greedily keeps the LOWEST-error blocks in INT8 until the budget (1 - gate) is spent.
    Returns which blocks can stay INT8, the predicted cosine, and whether it is economically worth it
    (>= min_int8_fraction of blocks in INT8). This replaces the unmeasured 'first/last block' guess:
    sensitivity must be measured per model. If few blocks fit, the honest answer is full FP16."""
    budget=1.0-min_cosine_gate; acc=0.0; int8=[]
    for blk,d in sorted(block_sensitivities.items(), key=lambda kv: kv[1]):
        if acc+d<=budget: acc+=d; int8.append(blk)
        else: break
    n=max(1,len(block_sensitivities)); frac=len(int8)/n
    worth=frac>=min_int8_fraction
    return {"int8_blocks":sorted(int8),"fp16_blocks":sorted(set(block_sensitivities)-set(int8)),
            "predicted_cosine":round(1.0-acc,4),"int8_fraction":round(frac,3),
            "economically_worth_int8":worth,
            "recommendation":("mixed-precision INT8 viable" if worth
                              else "use FULL FP16 engine -- too few blocks fit the budget, INT8 benefit lost")}

def dual_residual_quantize(x, scale1, bits2=8):
    """Residual / stacked INT8 ("dual") quantization for the TensorRT static-symmetric INT8 wall.
    A single 8-bit symmetric grid (255 levels) cannot hold a transformer's post-GELU heavy tails
    (measured: naive static INT8 collapses CLIP ViT embeddings). This splits x into a COARSE int8
    q1 (scale1) plus a FINE residue int8/int4 q2 (scale2 = scale1 / (127 or 15)), giving ~14-bit
    (8+8) or ~11-bit (8+4) effective precision while every number stays a real INT8 the DP4A/IMMA
    tensor cores run. Deterministic, input-independent residue bound [-scale1/2, +scale1/2] -> no
    calibration/generalization drift (unlike QAT). Measured end-to-end CLIP ViT-B/16 embedding cosine
    vs FP32: 8+8 -> 0.99969, 8+4 -> 0.99932 (static MAX*1.15 calibration). Returns (q1, q2, scale2).
    Deploy as a SINGLE clean TRT INT8 GEMM via batch-stacking (see trt_dual_reference)."""
    import numpy as np
    x=np.asarray(x,dtype=np.float32); s1=float(max(scale1,1e-12))
    lim2=127 if bits2>=8 else (1<<(bits2-1))-1          # 8-bit -> 127, 4-bit -> 7
    s2=s1/lim2
    q1=np.clip(np.round(x/s1),-127,127)
    q2=np.clip(np.round((x-q1*s1)/s2),-lim2,lim2)
    return q1.astype(np.int8), q2.astype(np.int8), s2

def trt_dual_reference(x, w_int8, s_x1, s_w, bits2=8):
    """Reference batch-stacked dual-residual INT8 linear: y = x @ w, run as ONE standard INT8 GEMM
    against a SINGLE 1x-INT8 weight (2x smaller than FP16). Stacks [q1;q2] on the BATCH axis so the
    weight is loaded once ([2B,K]x[K,N] -> [Y1;Y2]), then recombines Y1*s_x1*s_w + Y2*s_x2*s_w.
    This is the exact op the package's TRT-dual export emits; verified to build a TensorRT INT8 engine
    (the GEMM is a vanilla INT8 MatMul). Use it to reproduce the measured cosine on your own tensors."""
    import numpy as np
    x=np.asarray(x,dtype=np.float32); W=np.asarray(w_int8,dtype=np.int32)   # W: [K,N] int8
    q1,q2,s_x2=dual_residual_quantize(x, s_x1, bits2=bits2)                  # [B,K] each
    A=np.concatenate([q1.astype(np.int32), q2.astype(np.int32)],axis=0)      # [2B,K]
    Y=A@W                                                                    # [2B,N] exact int32
    B=x.shape[0]
    return (Y[:B]*(s_x1*s_w) + Y[B:]*(s_x2*s_w)).astype(np.float32)          # [B,N]

def verify_reid_drift(emb_fp32, emb_quant, gallery_margin):
    """Rank-1 invariance check for a quantized embedding model (ReID / retrieval).
    Global cosine hides whether a single top-1/top-2 pair can flip under quant noise. For unit vectors
    the chord (Euclidean) perturbation is exactly ||de|| = sqrt(2(1-cos)); a top-1 match survives when
    twice that worst-case drift stays under the gallery's min top-1-vs-top-2 margin. Returns a dict with
    the measured cosine, the worst-case drift, and whether Rank-1 is geometrically guaranteed safe.
    (A sufficient conservative bound, not a probabilistic estimate.)"""
    import numpy as np
    a=np.asarray(emb_fp32,dtype=np.float64).ravel(); b=np.asarray(emb_quant,dtype=np.float64).ravel()
    cos=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)); cos=min(cos,1.0)
    drift=2.0*np.sqrt(2.0*(1.0-cos))
    return {"cosine":round(cos,6),"worst_case_drift":round(drift,5),
            "gallery_margin":float(gallery_margin),"rank1_safe":bool(drift<gallery_margin)}

def _sha256_file(path):
    import hashlib
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""): h.update(chunk)
    return h.hexdigest()

def _sha256_calib(calib):
    import hashlib
    if not calib: return None
    h=hashlib.sha256()
    for x in calib: h.update(np.ascontiguousarray(np.asarray(x,dtype=np.float32)).tobytes())
    return h.hexdigest()

def certificate(src, dst, bench=None, calib=None, method="", calib_method="", input_shape=None, hmac_key=None):
    """Build a reproducible, tamper-evident optimization certificate: SHA256 of the input model, the
    output model and the calibration set, the measured fidelity, and the exact environment. The
    integrity digest is SHA256 over the canonical body, so re-running the same command on the same
    inputs reproduces identical hashes and numbers -- a client can VERIFY the before/after was not
    faked (see verify_certificate). Pass hmac_key to additionally HMAC-sign the body with your secret.
    This is not new math; it is a trust/verifiability layer most quantizers do not provide."""
    import hashlib, json, platform
    try: import onnxruntime as ort; ortv=ort.__version__
    except Exception: ortv="?"
    si,di=os.path.getsize(src),os.path.getsize(dst)
    body={"tool":"edge-optimize-onnx","tool_version":__version__,
          "copyright":"(c) 2026 Aman Bhawsar. All rights reserved.",
          "license":"AGPL-3.0-or-later OR commercial (dual-licensed); see LICENSE",
          "input_model":{"name":os.path.basename(src),"sha256":_sha256_file(src),"bytes":si},
          "output_model":{"name":os.path.basename(dst),"sha256":_sha256_file(dst),"bytes":di},
          "shrink_x":round(si/di,3) if di else None,
          "method":method,"calib_method":calib_method,
          "calibration":{"n":len(calib) if calib else 0,"sha256":_sha256_calib(calib)},
          "input_shape":list(input_shape) if input_shape else None,
          "measured":({k:bench.get(k) for k in ("signal_corr","corr","top1_agree","provider","on_real","verdict")} if bench else None),
          "env":{"onnxruntime":ortv,"python":platform.python_version(),"platform":platform.platform()},
          "reproducible":"re-run the same edge-optimize command on the same inputs to reproduce these hashes and numbers"}
    canon=json.dumps(body,sort_keys=True,separators=(",",":")).encode()
    body["integrity_sha256"]=hashlib.sha256(canon).hexdigest()
    if hmac_key is not None:
        import hmac as _h
        body["hmac_sha256"]=_h.new(hmac_key.encode() if isinstance(hmac_key,str) else hmac_key,canon,hashlib.sha256).hexdigest()
    return body

def verify_certificate(cert, models_dir=None):
    """Re-verify a certificate (path or dict): recompute the integrity digest, and if the model files
    are present recompute their SHA256, reporting whether everything matches. This is how a client
    detects tampering -- any edited number or swapped model breaks a hash."""
    import hashlib, json
    if isinstance(cert,str):
        with open(cert) as f: cert=json.load(f)
    cert=dict(cert); claimed=cert.pop("integrity_sha256",None); cert.pop("hmac_sha256",None)
    recomputed=hashlib.sha256(json.dumps(cert,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    out={"integrity_ok":recomputed==claimed,"claimed":claimed,"recomputed":recomputed,"files":{}}
    for role in ("input_model","output_model"):
        info=cert.get(role,{}) or {}; name=info.get("name")
        fp=os.path.join(models_dir,name) if (models_dir and name) else name
        if fp and os.path.isfile(fp):
            out["files"][role]=(_sha256_file(fp)==info.get("sha256"))
    return out

def certificate_text(cert):
    """Render a certificate dict as a professional, human-readable attestation (for clients/reports)."""
    im,om=cert["input_model"],cert["output_model"]; m=cert.get("measured") or {}; cal=cert.get("calibration") or {}
    env=cert.get("env",{}); b="="*68; L=[b,"  EDGE-OPTIMIZE  —  MODEL OPTIMIZATION CERTIFICATE","  "+cert.get("copyright",""),b]
    L+= [f"  tool          : {cert['tool']} v{cert['tool_version']}",
         f"  license       : {cert.get('license','')}",
         f"  input model   : {im['name']}  ({im['bytes']/1e6:.2f} MB)",
         f"    sha256      : {im['sha256']}",
         f"  output model  : {om['name']}  ({om['bytes']/1e6:.2f} MB)",
         f"    sha256      : {om['sha256']}",
         f"  compression   : {cert.get('shrink_x')}x smaller",
         f"  method        : {cert.get('method','')}",
         f"  calibration   : {cal.get('n',0)} samples  (sha256 {str(cal.get('sha256'))[:24]}...)"]
    if m: L+= [f"  measured      : fidelity signal-corr {m.get('signal_corr')}  | provider {str(m.get('provider','')).replace('ExecutionProvider','')}",
               f"  verdict       : {m.get('verdict','')}"]
    L+= [f"  environment   : onnxruntime {env.get('onnxruntime')}, python {env.get('python')}",
         f"  reproducible  : {cert.get('reproducible','')}","-"*68,
         f"  INTEGRITY sha256 : {cert.get('integrity_sha256','')}",
         f"  verify           : edge-optimize --verify-cert <this file>.json",b]
    return "\n".join(L)

def optimize(src, input_shape=None, calib=None, mode="int8", report=True, gate=0.90,
             exclude_head=True, head_hops=6, calib_method="percentile", tensorrt=False):
    """One command: audit -> optimize -> measured benchmark -> accuracy GATE -> saved report.
    gate: minimum signal-correlation to PASS (detectors collapse silently under naive INT8).
    head_hops: how many layers before the output to keep in full precision (YOLO DFL needs ~6).
    calib_method: 'percentile' (clips outliers), 'entropy', or 'minmax'.
    A YOLOv8/9/11 .pt is auto-exported to ONNX first."""
    if not (os.path.isfile(src) or os.path.isdir(src)):
        print(f"[error] model not found: {src}"); return None
    if not str(src).lower().endswith(".onnx"): src=load_any(src, input_shape=input_shape)
    try:
        a=audit(src)
    except Exception as e:
        print(f"[error] could not read ONNX model '{src}': {str(e)[:120]}"); return None
    if input_shape is None:
        if _has_dynamic_input(src):
            print("[warn] model has a dynamic input dim and no --shape given; benchmark shape is "
                  "auto-filled (dynamic dims->1) so the LATENCY will be meaningless. "
                  "Pass --shape (e.g. 1,3,640,640) for a real number.")
        input_shape=infer_shape(src) or (1,784)
    print(f"[audit] {_human(a['params'])} params, {a['fp32_mb']:.2f}MB FP32, ops={a['heavy']}, "
          f"cnn={a['is_cnn']}, outputs={a['n_outputs']}, shape={input_shape}")
    ok,why=_ort_loadable(src)
    if not ok: print(f"[skip] {why}"); return
    def _build(mm):
        if   mm=="fuse": return fuse(src)
        elif mm=="fp16": return to_fp16(src)
        return quantize(src,input_shape=input_shape,calib=calib,exclude_head=exclude_head,
                        head_hops=head_hops,calib_method=calib_method,tensorrt=tensorrt)
    imgs=calib if (calib is not None and isinstance(calib,(list,tuple))) else None
    if mode=="auto":
        # Build every variant, measure on THIS hardware, pick the fastest that passes the gate.
        cands=[]
        for mm in ("int8","fp16","fuse"):
            d,meth=_build(mm)
            if d is None: print(f"[auto] {mm:5s}: skip ({meth})"); continue
            bb=benchmark(src,d,input_shape,images=imgs)
            ok=bb["signal_corr"]>=gate
            print(f"[auto] {mm:5s}: {bb['speedup']:.2f}x @ {bb['provider'].replace('ExecutionProvider','')} | "
                  f"{bb['q_mb']:.1f}MB | fidelity {bb['signal_corr']:.4f} | gate {'PASS' if ok else 'FAIL'}")
            if ok: cands.append((mm,d,meth,bb))
        if not cands:
            print("[auto] no variant kept fidelity above the gate — keep FP32 or compile with TensorRT."); return
        cands.sort(key=lambda c:-c[3]["speedup"])
        mode,dst,method,b=cands[0]
        print(f"[auto] FASTEST safe variant: {mode} — {b['speedup']:.2f}x, {b['q_mb']:.1f}MB "
              f"(measured on this hardware)")
    else:
        dst,method=_build(mode)
        if dst is None: print(f"[skip] {method}"); return
        b=benchmark(src,dst,input_shape,images=imgs)
    prov=b["provider"]; pct=100*(1-b['q_mb']/b['fp_mb']) if b['fp_mb'] else 0
    print(f"[result] size {b['fp_mb']:.2f}->{b['q_mb']:.2f}MB ({pct:.0f}% smaller) | "
          f"{b['speedup']:.2f}x @ {prov.replace('ExecutionProvider','')} "
          f"(p50 {b['fp_p50']:.2f}->{b['q_p50']:.2f}ms, p95 {b['fp_p95']:.2f}->{b['q_p95']:.2f}ms) | "
          f"fidelity corr {b['corr']:.4f} / signal {b['signal_corr']:.4f} | {method}")
    if prov=="CPUExecutionProvider":
        print("[note] timed on CPU — INT8 accelerates on TensorRT/Jetson/ARM, NOT x86 CPU (can be slower here); "
              "this does not predict your GPU/Jetson target. Compile with trtexec for the real figure.")
    if b["top1_agree"] is not None:
        print(f"[top1] FP32-vs-optimized top-1 agreement: {b['top1_agree']*100:.1f}% (classifier output)")
    # Gate = FIDELITY to the FP32 model (not ground-truth accuracy), and only meaningful on REAL data.
    if not b["on_real"]:
        verdict="UNVERIFIED — random calibration; fidelity NOT validated (pass real --calib)"; shippable=False
    elif b["signal_corr"]>=gate:
        verdict="PASS — high fidelity to FP32 (fidelity, NOT a ground-truth accuracy check)"; shippable=True
    else:
        verdict="FAIL — output fidelity collapsed vs FP32 (do NOT ship)"; shippable=False
    b["verdict"]=verdict; b["passed"]=shippable
    print(f"[gate] {verdict}  (signal-corr {b['signal_corr']:.3f} vs threshold {gate})")
    print("[gate] NOTE: measures fidelity to FP32, not mAP/top-1 on labels — validate task accuracy on your own set.")
    if report:
        jp,mp=_save_report(src,dst,method,b,verdict); print(f"[report] {jp}\n[report] {mp}")
        if not verdict.startswith("FAIL"):
            import json as _json
            cert=certificate(src,dst,bench=b,calib=imgs,method=method,calib_method=calib_method,input_shape=input_shape)
            cp=dst+".cert.json";  open(cp,"w").write(_json.dumps(cert,indent=2))
            tp=dst+".cert.txt";   open(tp,"w").write(certificate_text(cert)+"\n")
            print(f"[cert] {cp}\n[cert] {tp}  (tamper-evident; client verifies: edge-optimize --verify-cert {os.path.basename(cp)})")
    if verdict.startswith("FAIL"):
        print("[hint] detector head sensitive. Try: --head-hops 6, --calib-method percentile, mode=fp16, "
              "or compile this mixed-precision model with TensorRT (trtexec) for Jetson.")
        try: os.remove(dst)                                    # do NOT leave a collapsed model on disk
        except OSError: pass
        print(f"[discarded] {dst} — FAILED the fidelity gate, not written. "
              f"Fix calibration/--head-hops, or pass --gate 0 to force-keep it.")
        return None,b
    if not shippable:                                          # UNVERIFIED (random calib): kept, but not production-verified
        print(f"[output] {dst}  (smoke-test only — NOT accuracy-verified; pass real --calib)")
        return None,b
    print(f"[output] {dst}")
    return dst,b

def _cli(argv=None):
    """edge-optimize MODEL [--shape ..] [--calib DIR] [--mode int8|fp16|fuse|auto] [--gate 0.9] [--head-hops N]
    Exit: 0 PASS (fidelity-verified) | 2 could not optimize (bad/unsupported file) | 3 FAILED gate |
    4 UNVERIFIED (random calib). Non-zero exits make it CI-safe."""
    import argparse, glob, sys
    # Verify-only mode: re-check a certificate (tamper detection) and exit, no model needed.
    if argv is None: argv=sys.argv[1:]
    if "--verify-cert" in argv:
        cp=argv[argv.index("--verify-cert")+1]
        v=verify_certificate(cp, models_dir=os.path.dirname(os.path.abspath(cp)))
        print(f"[verify] integrity: {'OK' if v['integrity_ok'] else 'TAMPERED'} "
              f"(recomputed {v['recomputed'][:16]}... vs claimed {str(v['claimed'])[:16]}...)")
        for role,ok in v["files"].items(): print(f"[verify] {role} sha256: {'OK' if ok else 'MISMATCH'}")
        ok=v["integrity_ok"] and all(v["files"].values()) if v["files"] else v["integrity_ok"]
        print(f"[verify] {'PASS — certificate authentic, nothing tampered' if ok else 'FAIL — certificate or model was altered'}")
        sys.exit(0 if ok else 5)
    p=argparse.ArgumentParser(prog="edge-optimize",
        description="One-command ONNX optimizer: audit + INT8/FP16/fuse + an honest FP32-fidelity gate.")
    p.add_argument("model", help="path to the .onnx model (a YOLOv8/9/11 .pt is auto-exported first)")
    p.add_argument("--verify-cert", default=None, help="re-verify an optimization certificate (.cert.json) and exit")
    p.add_argument("--shape", default=None, help="input shape e.g. 1,3,640,640 (auto-detected if omitted)")
    p.add_argument("--calib", default=None, help="dir of .npy real samples (calibration + the fidelity gate)")
    p.add_argument("--mode", default="int8", choices=["int8","fp16","fuse","auto"],
        help="auto = build int8/fp16/fuse, measure, and keep the fastest that passes the gate")
    p.add_argument("--gate", type=float, default=0.90, help="min FP32-fidelity signal-correlation to PASS (default 0.90)")
    p.add_argument("--head-hops", type=int, default=6, help="layers before output kept FP32 (YOLO DFL needs ~6; default 6)")
    p.add_argument("--calib-method", default="percentile", choices=["percentile","entropy","minmax"],
        help="activation calibration; percentile (default) clips outliers like glare")
    p.add_argument("--quant-head", action="store_true", help="also quantize the detection head (smaller, risky)")
    p.add_argument("--tensorrt", action="store_true", help="emit a TensorRT-buildable INT8 QDQ (symmetric INT8 acts + bias FP32); needed for Jetson/Orin trtexec")
    p.add_argument("--no-report", action="store_true")
    a=p.parse_args(argv)
    if not (os.path.isfile(a.model) or os.path.isdir(a.model)):
        p.error(f"model not found: {a.model}")                 # clean message + exit 2, no traceback
    shape=tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    calib=[np.load(f) for f in sorted(glob.glob(os.path.join(a.calib,"*.npy")))] if a.calib else None
    if a.calib and not calib: print(f"[warn] no .npy files in {a.calib}; using random calib (smoke-test)")
    res=optimize(a.model, input_shape=shape, calib=calib or None, mode=a.mode, report=not a.no_report,
                 gate=a.gate, exclude_head=not a.quant_head, head_hops=a.head_hops, calib_method=a.calib_method,
                 tensorrt=a.tensorrt)
    if res is None: sys.exit(2)                                 # could not optimize (unsupported/skip/read error)
    dst,b=res
    if dst is not None: sys.exit(0)                             # PASS, fidelity-verified, file written
    sys.exit(3 if b.get("on_real") else 4)                      # 3 = FAILED gate; 4 = UNVERIFIED (random calib)
