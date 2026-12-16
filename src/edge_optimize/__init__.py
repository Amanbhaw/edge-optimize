"""edge-optimize — one-command ONNX model optimizer (audit + quantize + benchmark).
Honest: measured before/after; CNN uses static quant (needs calibration), MLP/transformer dynamic."""
import os, time, numpy as np, onnx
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
    is_cnn="Conv" in heavy
    return {"params":params,"fp32_mb":params*4/1e6,"ops":dict(ops),"heavy":heavy,"is_cnn":is_cnn}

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
    """Dynamic INT8 for MLP/transformer (MatMul/Gemm); STATIC INT8 (QDQ, per-channel)
    for CNN/Conv. CNN needs calibration: pass calib=<iterable of input samples> for
    real accuracy, or input_shape=... to auto-generate random calib (smoke-test only)."""
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, QuantFormat
    import onnxruntime as ort
    dst=dst or src.replace(".onnx","_int8.onnx")
    a=audit(src)
    if a["is_cnn"]:
        iname=ort.InferenceSession(src,providers=["CPUExecutionProvider"]).get_inputs()[0].name
        synthetic=False
        if calib is None:
            if input_shape is None:
                return None,"CNN/Conv: static quant needs calib=<samples> or input_shape=... to calibrate."
            calib=[np.random.randn(*input_shape).astype(np.float32) for _ in range(20)]
            synthetic=True
        src_q=src; pp=None  # pre-process (shape inference + graph opt) -> better static quant
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process
            tmp=src.replace(".onnx","_pp.onnx"); quant_pre_process(src,tmp); src_q=pp=tmp
        except Exception: pp=None
        try:
            quantize_static(src_q,dst,_calib_reader(iname,calib),
                            quant_format=QuantFormat.QDQ,weight_type=QuantType.QInt8,
                            activation_type=QuantType.QUInt8,per_channel=True)
        finally:
            if pp and os.path.exists(pp):
                try: os.remove(pp)
                except OSError: pass
        note="static INT8 QDQ per-channel (Conv/CNN)"
        if synthetic: note+=" [WARN: RANDOM calib = smoke-test only; pass real images for true accuracy]"
        return dst,note
    quantize_dynamic(src,dst,weight_type=QuantType.QInt8)
    return dst, "dynamic INT8 (MatMul/Gemm weights)"

def benchmark(src,dst,shape,n=100):
    import onnxruntime as ort
    def run(p):
        s=ort.InferenceSession(p,providers=["CPUExecutionProvider"]); inp=s.get_inputs()[0].name
        x=np.random.randn(*shape).astype(np.float32); s.run(None,{inp:x})
        t=time.time()
        for _ in range(n): s.run(None,{inp:x})
        return (time.time()-t)/n*1000, inp
    fp_ms,inp=run(src); q_ms,_=run(dst)
    import onnxruntime as ort2
    sf=ort.InferenceSession(src); sq=ort.InferenceSession(dst); ag=0; co=[]
    for _ in range(30):
        xi=np.random.randn(*shape).astype(np.float32)
        aa=sf.run(None,{inp:xi})[0]; bb=sq.run(None,{inp:xi})[0]
        ag+= aa.argmax()==bb.argmax(); co.append(np.corrcoef(aa.ravel(),bb.ravel())[0,1])
    return {"fp_ms":fp_ms,"q_ms":q_ms,"speedup":fp_ms/q_ms,"top1_agree":ag/30,"corr":float(np.mean(co)),
            "fp_mb":os.path.getsize(src)/1e6,"q_mb":os.path.getsize(dst)/1e6}

def optimize(src, input_shape=(1,784), calib=None):
    a=audit(src); print(f"[audit] {_human(a['params'])} params, {a['fp32_mb']:.2f}MB FP32, ops={a['heavy']}, cnn={a['is_cnn']}")
    dst,method=quantize(src,input_shape=input_shape,calib=calib)
    if dst is None: print(f"[skip] {method}"); return
    b=benchmark(src,dst,input_shape)
    print(f"[result] size {b['fp_mb']:.3f}->{b['q_mb']:.3f}MB ({100*(1-b['q_mb']/b['fp_mb']):.0f}% smaller) | "
          f"{b['speedup']:.2f}x | top1 {100*b['top1_agree']:.0f}% | corr {b['corr']:.4f} | {method}")
    print(f"[output] {dst}  (optimized model + measured report)")
    return dst,b

def _cli(argv=None):
    """Shell entry point: edge-optimize model.onnx [--shape 1,3,224,224] [--calib DIR]"""
    import argparse, glob
    p=argparse.ArgumentParser(prog="edge-optimize",
        description="One-command ONNX INT8 optimizer: audit + quantize + measured before/after.")
    p.add_argument("model", help="path to the .onnx model")
    p.add_argument("--shape", default="1,784",
        help="input shape, comma-separated (e.g. 1,3,224,224). Default 1,784")
    p.add_argument("--calib", default=None,
        help="dir of .npy calibration samples for CNN (real accuracy). Omit = random smoke-test.")
    a=p.parse_args(argv)
    shape=tuple(int(x) for x in a.shape.split(","))
    calib=None
    if a.calib:
        calib=[np.load(f) for f in sorted(glob.glob(os.path.join(a.calib,"*.npy")))] or None
        if calib is None: print(f"[warn] no .npy files in {a.calib}; using random calib (smoke-test)")
    optimize(a.model, input_shape=shape, calib=calib)
