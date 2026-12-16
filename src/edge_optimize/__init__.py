"""edge-optimize — one-command ONNX model optimizer (audit + quantize/fuse/fp16 + measured report).
Honest: measured before/after. CNN uses static INT8 (calibration); MLP/transformer dynamic INT8.
Optional graph fusion and FP16. Saves a JSON + Markdown benchmark report."""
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
    return {"params":params,"fp32_mb":params*4/1e6,"ops":dict(ops),"heavy":heavy,"is_cnn":"Conv" in heavy}

def infer_shape(path):
    """Best-effort input shape from the ONNX graph (dynamic dims -> 1). None if unknown."""
    m=onnx.load(path); inits={t.name for t in m.graph.initializer}
    ins=[i for i in m.graph.input if i.name not in inits]
    if not ins: return None
    dims=ins[0].type.tensor_type.shape.dim
    shp=[(d.dim_value if d.dim_value>0 else 1) for d in dims]
    return tuple(shp) if shp else None

def _calib_reader(input_name, samples):
    """Wrap a list/iterable of input arrays as an ONNX CalibrationDataReader."""
    from onnxruntime.quantization import CalibrationDataReader
    class _R(CalibrationDataReader):
        def __init__(s): s.it=iter(samples)
        def get_next(s):
            x=next(s.it,None)
            return None if x is None else {input_name:np.asarray(x,dtype=np.float32)}
    return _R()

def quantize(src,dst=None,calib=None,input_shape=None):
    """Dynamic INT8 for MLP/transformer (MatMul/Gemm); STATIC INT8 (QDQ, per-channel) for CNN/Conv.
    CNN needs calibration: pass calib=<iterable of samples> for real accuracy, or input_shape=... for
    random calib (smoke-test only)."""
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, QuantFormat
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
        # per-channel QDQ needs opset>=13; older models -> upgrade, else fall back to per-tensor (still valid)
        per_ch=True; base=src; up=None
        m0=onnx.load(src)
        opv=max([i.version for i in m0.opset_import if i.domain in ("","ai.onnx")], default=13)
        if opv<13:
            try:
                from onnx import version_converter
                up=src.replace(".onnx","_op13.onnx"); onnx.save(version_converter.convert_version(m0,13),up); base=up
            except Exception: per_ch=False
        src_q=base; pp=None  # pre-process (shape inference + graph opt) -> better static quant
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            tmp=src.replace(".onnx","_pp.onnx"); quant_pre_process(base,tmp); src_q=pp=tmp
        except Exception: pp=None
        try:
            quantize_static(src_q,dst,_calib_reader(iname,calib),
                            quant_format=QuantFormat.QDQ,weight_type=QuantType.QInt8,
                            activation_type=QuantType.QUInt8,per_channel=per_ch)
        finally:
            for t in (pp,up):
                if t and os.path.exists(t):
                    try: os.remove(t)
                    except OSError: pass
        note=f"static INT8 QDQ {'per-channel' if per_ch else 'per-tensor'} (Conv/CNN)"
        if opv<13 and per_ch: note+=f" [opset {opv}->13]"
        if synthetic: note+=" [WARN: RANDOM calib = smoke-test only; pass real images for true accuracy]"
        return dst,note
    quantize_dynamic(src,dst,weight_type=QuantType.QInt8)
    return dst, "dynamic INT8 (MatMul/Gemm weights)"

def fuse(src,dst=None):
    """Graph optimization: operator fusion + constant folding via ONNX Runtime. Same precision, no accuracy change."""
    import onnxruntime as ort
    dst=dst or src.replace(".onnx","_opt.onnx")
    so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    so.optimized_model_filepath=dst  # EXTENDED = portable fusions (no hardware-specific layout lock)
    ort.InferenceSession(src,so,providers=["CPUExecutionProvider"])
    return dst,"graph-fused (ORT EXTENDED: operator fusion + const-fold, portable)"

def to_fp16(src,dst=None):
    """FP16 (half precision). Optional — needs: pip install onnxconverter-common."""
    try: from onnxconverter_common import float16
    except Exception: return None,"FP16 needs an extra package: pip install onnxconverter-common"
    dst=dst or src.replace(".onnx","_fp16.onnx")
    onnx.save(float16.convert_float_to_float16(onnx.load(src),keep_io_types=True),dst)
    return dst,"FP16 (half precision weights+activations)"

def _rand_feed(sess,primary_shape=None):
    feed={}
    for i,inp in enumerate(sess.get_inputs()):
        shp=[(d if isinstance(d,int) and d>0 else 1) for d in inp.shape]
        if i==0 and primary_shape is not None: shp=list(primary_shape)
        feed[inp.name]=np.random.randn(*shp).astype(np.float32)
    return feed

def benchmark(src,dst,shape=None,n=100):
    import onnxruntime as ort
    sf=ort.InferenceSession(src,providers=["CPUExecutionProvider"])
    sq=ort.InferenceSession(dst,providers=["CPUExecutionProvider"])
    def timeit(s):
        f=_rand_feed(s,shape); s.run(None,f)
        t=time.time()
        for _ in range(n): s.run(None,f)
        return (time.time()-t)/n*1000
    fp_ms=timeit(sf); q_ms=timeit(sq)
    ag=0; co=[]
    for _ in range(30):
        f=_rand_feed(sf,shape)
        aa=sf.run(None,f)[0]; bb=sq.run(None,f)[0]
        ag+=int(aa.argmax()==bb.argmax())
        c=np.corrcoef(aa.ravel(),bb.ravel())[0,1]; co.append(c if np.isfinite(c) else 0.0)
    return {"fp_ms":fp_ms,"q_ms":q_ms,"speedup":(fp_ms/q_ms if q_ms else 0.0),
            "top1_agree":ag/30,"corr":float(np.mean(co)),
            "fp_mb":os.path.getsize(src)/1e6,"q_mb":os.path.getsize(dst)/1e6}

def _save_report(src,dst,method,b):
    rep={"model":os.path.basename(src),"optimized":os.path.basename(dst),"method":method,
         "size_mb":{"fp32":round(b["fp_mb"],3),"optimized":round(b["q_mb"],3)},
         "size_reduction_pct":round(100*(1-b["q_mb"]/b["fp_mb"]),1) if b["fp_mb"] else 0,
         "speedup_x":round(b["speedup"],2),"top1_agreement_pct":round(100*b["top1_agree"],1),
         "output_correlation":round(b["corr"],4),
         "latency_ms":{"fp32":round(b["fp_ms"],3),"optimized":round(b["q_ms"],3)},
         "generated":time.strftime("%Y-%m-%d %H:%M:%S")}
    jp=dst.replace(".onnx","_report.json"); open(jp,"w").write(json.dumps(rep,indent=2))
    mp=dst.replace(".onnx","_report.md")
    with open(mp,"w") as f:
        f.write(f"# edge-optimize report: {rep['model']}\n\nMethod: **{method}**  \nGenerated: {rep['generated']}\n\n")
        f.write("| metric | FP32 | optimized |\n|---|---|---|\n")
        f.write(f"| size (MB) | {rep['size_mb']['fp32']} | {rep['size_mb']['optimized']} ({rep['size_reduction_pct']}% smaller) |\n")
        f.write(f"| latency (ms) | {rep['latency_ms']['fp32']} | {rep['latency_ms']['optimized']} ({rep['speedup_x']}x) |\n")
        f.write(f"| top-1 agreement | - | {rep['top1_agreement_pct']}% |\n")
        f.write(f"| output correlation | - | {rep['output_correlation']} |\n")
    return jp,mp

def _ort_loadable(src):
    """True if ONNX Runtime can load the model; else (False, reason). Catches custom/plugin ops."""
    import onnxruntime as ort
    try:
        ort.InferenceSession(src,providers=["CPUExecutionProvider"]); return True,None
    except Exception as e:
        msg=str(e)
        import re; m=re.search(r"([A-Za-z0-9_]+)\(-?\d*\) is not a registered", msg)
        op=m.group(1) if m else "a custom/plugin op"
        return False,(f"model uses {op} that ONNX Runtime cannot run (e.g. a TensorRT plugin). "
                      "Deploy it via TensorRT, or re-export the model without the plugin (e.g. without embedded NMS).")

def optimize(src, input_shape=None, calib=None, mode="int8", report=True):
    """One command: audit -> optimize (int8|fp16|fuse) -> measured benchmark -> saved report."""
    a=audit(src)
    if input_shape is None: input_shape=infer_shape(src) or (1,784)
    print(f"[audit] {_human(a['params'])} params, {a['fp32_mb']:.2f}MB FP32, ops={a['heavy']}, cnn={a['is_cnn']}, shape={input_shape}")
    ok,why=_ort_loadable(src)
    if not ok: print(f"[skip] {why}"); return
    if   mode=="fuse": dst,method=fuse(src)
    elif mode=="fp16": dst,method=to_fp16(src)
    else:              dst,method=quantize(src,input_shape=input_shape,calib=calib)
    if dst is None: print(f"[skip] {method}"); return
    b=benchmark(src,dst,input_shape)
    print(f"[result] size {b['fp_mb']:.3f}->{b['q_mb']:.3f}MB ({100*(1-b['q_mb']/b['fp_mb']):.0f}% smaller) | "
          f"{b['speedup']:.2f}x | top1 {100*b['top1_agree']:.0f}% | corr {b['corr']:.4f} | {method}")
    print(f"[output] {dst}")
    if report:
        jp,mp=_save_report(src,dst,method,b); print(f"[report] {jp}\n[report] {mp}")
    return dst,b

def _cli(argv=None):
    """Shell entry point: edge-optimize model.onnx [--shape ..] [--calib DIR] [--mode int8|fp16|fuse]"""
    import argparse, glob
    p=argparse.ArgumentParser(prog="edge-optimize",
        description="One-command ONNX optimizer: audit + INT8/FP16/fuse + measured before/after report.")
    p.add_argument("model", help="path to the .onnx model")
    p.add_argument("--shape", default=None, help="input shape e.g. 1,3,224,224 (auto-detected from model if omitted)")
    p.add_argument("--calib", default=None, help="dir of .npy calibration samples for CNN (real accuracy); omit = random smoke-test")
    p.add_argument("--mode", default="int8", choices=["int8","fp16","fuse"],
        help="int8 (default) | fp16 (half precision) | fuse (graph optimization, no accuracy change)")
    p.add_argument("--no-report", action="store_true", help="do not save the JSON/Markdown report")
    a=p.parse_args(argv)
    shape=tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    calib=[np.load(f) for f in sorted(glob.glob(os.path.join(a.calib,"*.npy")))] if a.calib else None
    if a.calib and not calib: print(f"[warn] no .npy files in {a.calib}; using random calib (smoke-test)")
    optimize(a.model, input_shape=shape, calib=calib or None, mode=a.mode, report=not a.no_report)
