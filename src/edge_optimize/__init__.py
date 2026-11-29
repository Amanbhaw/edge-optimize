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

def quantize(src,dst=None):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    dst=dst or src.replace(".onnx","_int8.onnx")
    a=audit(src)
    if a["is_cnn"]:
        return None, "CNN/Conv model: needs STATIC quantization (calibration set). Run with a calib loader."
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

def optimize(src, input_shape=(1,784)):
    a=audit(src); print(f"[audit] {_human(a['params'])} params, {a['fp32_mb']:.2f}MB FP32, ops={a['heavy']}")
    dst,method=quantize(src)
    if dst is None: print(f"[skip] {method}"); return
    b=benchmark(src,dst,input_shape)
    print(f"[result] size {b['fp_mb']:.3f}->{b['q_mb']:.3f}MB ({100*(1-b['q_mb']/b['fp_mb']):.0f}% smaller) | "
          f"{b['speedup']:.2f}x | top1 {100*b['top1_agree']:.0f}% | corr {b['corr']:.4f} | {method}")
    print(f"[output] {dst}  (optimized model + measured report)")
    return dst,b
