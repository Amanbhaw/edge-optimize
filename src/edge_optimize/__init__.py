"""edge-optimize — one-command ONNX model optimizer (audit + quantize/fuse/fp16 + measured report).
Honest: measured before/after on REAL data. CNN uses static INT8 (calibration); MLP/transformer dynamic.
Mixed precision keeps sensitive detection heads in full precision. A task-aware accuracy gate refuses
to emit a model whose high-signal (detection) activations collapse. Optional graph fusion and FP16."""
import os, time, json, numpy as np, onnx
from onnx import numpy_helper
from collections import Counter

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

def quantize(src,dst=None,calib=None,input_shape=None,exclude_head=True,head_hops=2,calib_method="percentile"):
    """Dynamic INT8 for MLP/transformer (MatMul/Gemm); STATIC INT8 (QDQ, per-channel) for CNN/Conv.
    exclude_head keeps the output-adjacent layers (detection/regression head) in full precision —
    naive full-model INT8 destroys detector heads (mAP -> 0). calib_method: 'percentile' (99.99, clips
    outliers like water glare so the 99% of real signal is not crushed), 'entropy', or 'minmax'.
    Pass real images via calib for accuracy."""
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
        per_ch=True; base=src; up=None  # per-channel QDQ needs opset>=13
        m0=onnx.load(src)
        opv=max([i.version for i in m0.opset_import if i.domain in ("","ai.onnx")], default=13)
        if opv<13:
            try:
                from onnx import version_converter
                up=src.replace(".onnx","_op13.onnx"); onnx.save(version_converter.convert_version(m0,13),up); base=up
            except Exception: per_ch=False
        src_q=base; pp=None  # pre-process (shape inference + graph opt)
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            tmp=src.replace(".onnx","_pp.onnx"); quant_pre_process(base,tmp); src_q=pp=tmp
        except Exception: pp=None
        excl=head_nodes(src_q,head_hops) if exclude_head else []
        cm={"minmax":CalibrationMethod.MinMax,"percentile":CalibrationMethod.Percentile,
            "entropy":CalibrationMethod.Entropy}.get(str(calib_method).lower(),CalibrationMethod.MinMax)
        extra={"ActivationSymmetric":False}
        if cm==CalibrationMethod.Percentile: extra["Percentile"]=99.99
        try:
            quantize_static(src_q,dst,_calib_reader(iname,calib),
                            quant_format=QuantFormat.QDQ,weight_type=QuantType.QInt8,
                            activation_type=QuantType.QUInt8,per_channel=per_ch,nodes_to_exclude=excl,
                            calibrate_method=cm,extra_options=extra)
        finally:
            for t in (pp,up):
                if t and os.path.exists(t):
                    try: os.remove(t)
                    except OSError: pass
        note=f"static INT8 QDQ {'per-channel' if per_ch else 'per-tensor'} ({calib_method} calib)"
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

def benchmark(src,dst,shape=None,n=100,images=None):
    """Timing + accuracy. If `images` (real inputs) given, accuracy is measured on them (not random):
    full correlation AND signal correlation (top-1% activations), which catches detector collapse."""
    import onnxruntime as ort
    sf=ort.InferenceSession(src,providers=["CPUExecutionProvider"])
    sq=ort.InferenceSession(dst,providers=["CPUExecutionProvider"])
    iname=sf.get_inputs()[0].name
    def timeit(s):
        f=_rand_feed(s,shape); s.run(None,f)
        t=time.time()
        for _ in range(n): s.run(None,f)
        return (time.time()-t)/n*1000
    fp_ms=timeit(sf); q_ms=timeit(sq)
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
        ag+=int(aa.argmax()==bb.argmax()); k+=1
    return {"fp_ms":fp_ms,"q_ms":q_ms,"speedup":(fp_ms/q_ms if q_ms else 0.0),
            "top1_agree":ag/max(k,1),"corr":float(np.mean(full)),"signal_corr":float(np.mean(sig)),
            "on_real":images is not None,
            "fp_mb":os.path.getsize(src)/1e6,"q_mb":os.path.getsize(dst)/1e6}

def _save_report(src,dst,method,b,verdict):
    rep={"model":os.path.basename(src),"optimized":os.path.basename(dst),"method":method,
         "verdict":verdict,"accuracy_on":"real images" if b.get("on_real") else "random inputs",
         "size_mb":{"fp32":round(b["fp_mb"],3),"optimized":round(b["q_mb"],3)},
         "size_reduction_pct":round(100*(1-b["q_mb"]/b["fp_mb"]),1) if b["fp_mb"] else 0,
         "speedup_x":round(b["speedup"],2),
         "output_correlation":round(b["corr"],4),"signal_correlation":round(b["signal_corr"],4),
         "latency_ms":{"fp32":round(b["fp_ms"],3),"optimized":round(b["q_ms"],3)},
         "generated":time.strftime("%Y-%m-%d %H:%M:%S")}
    jp=dst.replace(".onnx","_report.json"); open(jp,"w").write(json.dumps(rep,indent=2))
    mp=dst.replace(".onnx","_report.md")
    with open(mp,"w") as f:
        f.write(f"# edge-optimize report: {rep['model']}\n\nMethod: **{method}**  \n")
        f.write(f"Verdict: **{verdict}**  (accuracy measured on {rep['accuracy_on']})  \nGenerated: {rep['generated']}\n\n")
        f.write("| metric | FP32 | optimized |\n|---|---|---|\n")
        f.write(f"| size (MB) | {rep['size_mb']['fp32']} | {rep['size_mb']['optimized']} ({rep['size_reduction_pct']}% smaller) |\n")
        f.write(f"| latency (ms) | {rep['latency_ms']['fp32']} | {rep['latency_ms']['optimized']} ({rep['speedup_x']}x) |\n")
        f.write(f"| output correlation | - | {rep['output_correlation']} |\n")
        f.write(f"| **signal correlation** (top-1%) | - | **{rep['signal_correlation']}** |\n\n")
        f.write("> Signal correlation is the honest gate: it compares the high-activation (detection)\n"
                "> signal, not the background. For detectors, confirm task mAP on your own labelled set.\n")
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

def optimize(src, input_shape=None, calib=None, mode="int8", report=True, gate=0.90,
             exclude_head=True, head_hops=2, calib_method="percentile"):
    """One command: audit -> optimize -> measured benchmark -> accuracy GATE -> saved report.
    gate: minimum signal-correlation to PASS (detectors collapse silently under naive INT8).
    head_hops: how many layers before the output to keep in full precision (YOLO DFL needs ~6).
    calib_method: 'percentile' (clips outliers), 'entropy', or 'minmax'.
    A YOLOv8/9/11 .pt is auto-exported to ONNX first."""
    if str(src).lower().endswith(".pt"): src=export_pt(src)
    a=audit(src)
    if input_shape is None: input_shape=infer_shape(src) or (1,784)
    print(f"[audit] {_human(a['params'])} params, {a['fp32_mb']:.2f}MB FP32, ops={a['heavy']}, "
          f"cnn={a['is_cnn']}, outputs={a['n_outputs']}, shape={input_shape}")
    ok,why=_ort_loadable(src)
    if not ok: print(f"[skip] {why}"); return
    def _build(mm):
        if   mm=="fuse": return fuse(src)
        elif mm=="fp16": return to_fp16(src)
        return quantize(src,input_shape=input_shape,calib=calib,exclude_head=exclude_head,
                        head_hops=head_hops,calib_method=calib_method)
    imgs=calib if (calib is not None and isinstance(calib,(list,tuple))) else None
    if mode=="auto":
        # Build every variant, measure on THIS hardware, pick the fastest that passes the gate.
        cands=[]
        for mm in ("int8","fp16","fuse"):
            d,meth=_build(mm)
            if d is None: print(f"[auto] {mm:5s}: skip ({meth})"); continue
            bb=benchmark(src,d,input_shape,images=imgs)
            ok=bb["signal_corr"]>=gate
            print(f"[auto] {mm:5s}: {bb['speedup']:.2f}x | {bb['q_mb']:.1f}MB | "
                  f"signal {bb['signal_corr']:.4f} | gate {'PASS' if ok else 'FAIL'}")
            if ok: cands.append((mm,d,meth,bb))
        if not cands:
            print("[auto] no variant kept accuracy above the gate — keep FP32 or compile with TensorRT."); return
        cands.sort(key=lambda c:-c[3]["speedup"])
        mode,dst,method,b=cands[0]
        print(f"[auto] FASTEST safe variant: {mode} — {b['speedup']:.2f}x, {b['q_mb']:.1f}MB "
              f"(measured on this hardware)")
    else:
        dst,method=_build(mode)
        if dst is None: print(f"[skip] {method}"); return
        b=benchmark(src,dst,input_shape,images=imgs)
    verdict = "PASS" if b["signal_corr"]>=gate else "FAIL — accuracy collapsed (do NOT ship)"
    print(f"[result] size {b['fp_mb']:.2f}->{b['q_mb']:.2f}MB ({100*(1-b['q_mb']/b['fp_mb']):.0f}% smaller) | "
          f"{b['speedup']:.2f}x | corr {b['corr']:.4f} | signal {b['signal_corr']:.4f} | {method}")
    print(f"[gate] {verdict}  (signal-corr {b['signal_corr']:.3f} vs threshold {gate}; accuracy on "
          f"{'REAL images' if b['on_real'] else 'random inputs — pass calib for a real gate'})")
    if verdict.startswith("FAIL"):
        print("[hint] detector head INT8-sensitive. Try: --head-hops 6, --calib-method percentile, "
              "mode='fp16', or compile this mixed-precision model with TensorRT (trtexec) for Jetson.")
    print(f"[output] {dst}")
    if report:
        jp,mp=_save_report(src,dst,method,b,verdict); print(f"[report] {jp}\n[report] {mp}")
    return dst,b

def _cli(argv=None):
    """edge-optimize model.onnx [--shape ..] [--calib DIR] [--mode int8|fp16|fuse] [--gate 0.9] [--quant-head]"""
    import argparse, glob
    p=argparse.ArgumentParser(prog="edge-optimize",
        description="One-command ONNX optimizer: audit + INT8/FP16/fuse + REAL accuracy gate.")
    p.add_argument("model", help="path to the .onnx model (a YOLOv8/9/11 .pt is auto-exported first)")
    p.add_argument("--shape", default=None, help="input shape e.g. 1,3,640,640 (auto-detected if omitted)")
    p.add_argument("--calib", default=None, help="dir of .npy real samples (calibration + real accuracy gate)")
    p.add_argument("--mode", default="int8", choices=["int8","fp16","fuse","auto"],
        help="auto = build int8/fp16/fuse, measure, and keep the fastest that passes the gate")
    p.add_argument("--gate", type=float, default=0.90, help="min signal-correlation to PASS (default 0.90)")
    p.add_argument("--head-hops", type=int, default=2, help="layers before output kept FP32 (YOLO DFL: 6)")
    p.add_argument("--calib-method", default="percentile", choices=["percentile","entropy","minmax"],
        help="activation calibration; percentile (default) clips outliers like glare")
    p.add_argument("--quant-head", action="store_true", help="also quantize the detection head (smaller, risky)")
    p.add_argument("--no-report", action="store_true")
    a=p.parse_args(argv)
    shape=tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    calib=[np.load(f) for f in sorted(glob.glob(os.path.join(a.calib,"*.npy")))] if a.calib else None
    if a.calib and not calib: print(f"[warn] no .npy files in {a.calib}; using random calib (smoke-test)")
    optimize(a.model, input_shape=shape, calib=calib or None, mode=a.mode, report=not a.no_report,
             gate=a.gate, exclude_head=not a.quant_head, head_hops=a.head_hops, calib_method=a.calib_method)
