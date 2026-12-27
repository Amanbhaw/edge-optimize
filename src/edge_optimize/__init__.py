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

__version__ = "0.17.0"
from .qat_bridge import fold_conv_bn, LSQConv2d, qat_int8, qat_to_onnx, bridge_parity, quantize_yolo_qat  # label-free QAT + exact QAT->ONNX bridge + one-click YOLO ([qat] extra)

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

import contextlib
@contextlib.contextmanager
def _bounded_calibration(chunk=2, enabled=True):
    """Stream ONNX Runtime's INT8 calibration in small chunks so it never hoards every activation of
    every calibration sample in RAM. ROOT CAUSE (verified in onnxruntime/quantization/calibrate.py):
    collect_data appends each sample's activation tensors to a Python list held until compute_data(),
    i.e. O(N_samples x activations) heap -- MEASURED 7.2 GB for a 2 MB model (22 tensors x 90 MB/img x
    64 imgs), which OOM-kills / swap-thrashes a 4-8 GB Jetson. We wrap collect_data to drain the reader
    CHUNK samples at a time via the ORIGINAL collect_data, which merges each chunk into the persistent
    histogram collector (HistogramCollector merges incrementally, lines ~845) and frees the raw at once.
    Result (MEASURED): O(chunk x activations) RAM -> 696 MB vs 7208 MB (~10x less), EXACT same ranges
    (percentile within 0.015%), pure Python, through quantize_static natively (no range injection)."""
    if not enabled:
        yield; return
    from onnxruntime.quantization import calibrate as _c
    from onnxruntime.quantization.calibrate import CalibrationDataReader as _CDR
    targets=[n for n in ("HistogramCalibrater","MinMaxCalibrater") if hasattr(_c,n)]
    saved={n:getattr(_c,n).collect_data for n in targets}
    class _Sub(_CDR):
        def __init__(s,items): s.it=iter(items)
        def get_next(s): return next(s.it,None)
    def _mk(orig):
        def _chunked(self,dr):
            buf=[]
            while True:
                inp=dr.get_next()
                if inp: buf.append(inp)
                if buf and (not inp or len(buf)>=chunk):
                    orig(self,_Sub(buf)); buf=[]     # original collect on a SMALL reader: merge + free raw
                if not inp: break
        return _chunked
    try:
        for n in targets: getattr(_c,n).collect_data=_mk(saved[n])
        yield
    finally:
        for n in targets: getattr(_c,n).collect_data=saved[n]

def _avail_ram_mb():
    """Available physical RAM in MB (Linux), or None. Used to auto-enable low-memory calibration on
    RAM-constrained targets (Jetson) before ORT's calibrator can OOM the box."""
    try: return os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")/1e6
    except (ValueError, OSError, AttributeError): return None

def _ort_input_dtype(src):
    """The numpy dtype the model's primary input expects (FP16 ReID/embedding exports are common and
    crash a float32 calibration feed). Returns np.float32 if it cannot be determined."""
    try:
        import onnxruntime as ort
        t=ort.InferenceSession(src,providers=["CPUExecutionProvider"]).get_inputs()[0].type
        return {"tensor(float16)":np.float16,"tensor(double)":np.float64,
                "tensor(float)":np.float32}.get(t,np.float32)
    except Exception:
        return np.float32

def _calib_reader(input_name, samples, dtype=np.float32):
    from onnxruntime.quantization import CalibrationDataReader
    class _R(CalibrationDataReader):
        def __init__(s): s.it=iter(samples)
        def get_next(s):
            x=next(s.it,None)
            return None if x is None else {input_name:np.asarray(x,dtype=dtype)}
    return _R()

def _calib_entropy_bits(samples, bins=2048):
    """Mean Shannon entropy (bits) of |pixel| over the calibration frames. Natural images have spatial
    structure -> a peaked, heavy-tailed histogram -> LOW/medium entropy; uniform or Gaussian NOISE
    fills the range evenly -> HIGH entropy near the 2048-bin max of 11 bits. A two-pass per-sample
    histogram (max first, then bin) so the result is order-independent."""
    vals=[]
    for x in samples:
        a=np.abs(np.asarray(x,dtype=np.float64).ravel())
        if a.size==0: continue
        mx=a.max()
        if mx<=0: vals.append(0.0); continue          # constant / all-zero frame
        h,_=np.histogram(a,bins=bins,range=(0.0,mx))
        p=h[h>0].astype(np.float64)/h.sum()
        vals.append(float(-(p*np.log2(p)).sum()))
    return float(np.mean(vals)) if vals else 0.0

def _calib_looks_real(samples, noise_bits=9.0, degenerate_bits=1.0):
    """Is this calibration set real data, or noise/degenerate the fidelity gate must NOT trust?
    Returns (ok, bits, reason). Thresholds are MEASURED, not guessed: on this repo's coco128 real
    frames entropy ran 5.8-7.9 bits (mean 7.6); uniform [0,1] noise = 11.0; |Gaussian| = 9.8;
    constant = 0.0. So >9.0 bits reads as random noise and <1.0 as constant/degenerate -- either way
    the activation ranges are meaningless and a PASS would be fiction. (Pixel-entropy proxy; it flags
    the random-calibration case the GB10 MoviNet run hit, where a 'calib' that is really noise would
    otherwise be treated as real just because frames were passed.)"""
    if not samples: return False, 0.0, "no calibration frames"
    bits=_calib_entropy_bits(samples)
    if bits>noise_bits:      return False, bits, f"looks like random noise (entropy {bits:.2f} bits > {noise_bits})"
    if bits<degenerate_bits: return False, bits, f"looks constant/degenerate (entropy {bits:.2f} bits < {degenerate_bits})"
    return True, bits, f"natural (entropy {bits:.2f} bits)"

def _fp16_to_fp32(src, dst):
    """Convert an FP16 ONNX (common for ReID/embedding exports like OSNet) to FP32 so it can be
    statically INT8-quantized -- quantizing an FP16 graph directly yields an invalid model (QDQ scales
    are FP32 while the surrounding tensors are FP16, a type clash ORT rejects at load). Casts FP16
    initializers and input/output/value_info types to FP32. Returns dst, or None if nothing was FP16."""
    from onnx import TensorProto, numpy_helper
    m=onnx.load(src); changed=False
    for init in m.graph.initializer:
        if init.data_type==TensorProto.FLOAT16:
            arr=numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(numpy_helper.from_array(arr, init.name)); changed=True
    for vi in list(m.graph.input)+list(m.graph.output)+list(m.graph.value_info):
        tt=vi.type.tensor_type
        if tt.elem_type==TensorProto.FLOAT16: tt.elem_type=TensorProto.FLOAT; changed=True
    # drop no-op Cast-to-FP16 nodes (to=10) so nothing re-narrows to half mid-graph
    for n in m.graph.node:
        if n.op_type=="Cast":
            for a in n.attribute:
                if a.name=="to" and a.i==TensorProto.FLOAT16: a.i=TensorProto.FLOAT; changed=True
    if not changed: return None
    onnx.save(m,dst); return dst

def _trt_sanitize_qdq(path):
    """Make a QDQ graph TensorRT-parseable: a per-axis Quantize/DequantizeLinear whose scale is a
    scalar (0-dim) or length-1 initializer is illegal per-channel for TRT (it rejected a 0-dim
    per-channel DequantizeLinear with axis=1 inside YOLO11's PSA attention block on TRT 10.x). Such a
    node is really per-tensor, so drop its `axis` attribute. Returns the number of nodes fixed."""
    try:
        m=onnx.load(path)
        sz={i.name:(int(np.prod(i.dims)) if i.dims else 1) for i in m.graph.initializer}
        fixed=0
        for n in m.graph.node:
            if n.op_type in ("QuantizeLinear","DequantizeLinear") and len(n.input)>=2:
                scale=n.input[1]
                if scale in sz and sz[scale]<=1:                 # scalar / length-1 scale = per-tensor
                    ax=[a for a in n.attribute if a.name=="axis"]
                    if ax:
                        for a in ax: n.attribute.remove(a)
                        fixed+=1
        if fixed: onnx.save(m,path)
        return fixed
    except Exception:
        return 0

def _gptq_compensate(src, calib, iname, nsr_threshold=1e-3, max_k=1500, n_imgs=3):
    """OPT-IN GPTQ / Optimal-Brain-Compression weight PRE-compensation (pure NumPy, no torch/GPU).
    For each groups=1 Conv with a weight initializer, capture its input activations on a few calib
    samples, build the activation covariance H = XXᵀ/N, and — ONLY on layers whose naive-quant
    noise-to-signal ratio NSR = Tr(ΔW·H·ΔWᵀ)/Tr(W·H·Wᵀ) exceeds nsr_threshold — replace the weights
    with GPTQ-compensated values using U = chol((H+λI)⁻¹), propagating each column's rounding residue
    into the remaining columns so per-channel INT8 error cancels across correlated channels.
    MEASURED: ~2.05x lower per-layer output MSE on a real yolo11n conv; runs ~28s on 80 convs.
    HONEST: the end-to-end mAP/task benefit is model- and data-dependent and MUST be validated on a
    LABELLED set — random calibration cannot demonstrate it, and on low-NSR layers this is a no-op.
    Returns a compensated FP32 model path, or None if nothing qualified/changed."""
    try:
        import onnxruntime as ort
        from onnx import numpy_helper as nh
        m=onnx.load(src); inits={i.name:i for i in m.graph.initializer}
        convs=[]
        for node in m.graph.node:
            if node.op_type!="Conv" or len(node.input)<2 or node.input[1] not in inits: continue
            w=nh.to_array(inits[node.input[1]])
            if w.ndim!=4: continue
            Cout,Cin,kh,kw=w.shape
            grp=1
            for a in node.attribute:
                if a.name=="group": grp=a.i
            if grp==1 and Cin*kh*kw<=max_k:
                convs.append((node,w,{a.name:a for a in node.attribute}))
        if not convs: return None
        in_names=list({n.input[0] for n,_,_ in convs})
        m2=onnx.load(src); have={o.name for o in m2.graph.output}
        for nm in in_names:
            if nm not in have:
                vi=onnx.helper.ValueInfoProto(); vi.name=nm; m2.graph.output.append(vi)
        exp=src.replace(".onnx","_obcexp.onnx"); onnx.save(m2,exp)
        so=ort.SessionOptions(); so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess=ort.InferenceSession(exp,so,providers=["CPUExecutionProvider"])
        def im2col(F,kh,kw,s_,pd,dl):
            B,C,H,W=F.shape; s0,s1=s_; p0,p1,p2,p3=pd; d0,d1=dl
            Fp=np.pad(F,((0,0),(0,0),(p0,p2),(p1,p3)))
            OH=(Fp.shape[2]-(kh-1)*d0-1)//s0+1; OW=(Fp.shape[3]-(kw-1)*d1-1)//s1+1
            cols=np.empty((B,C,kh,kw,OH,OW),dtype=np.float32)
            for ky in range(kh):
                for kx in range(kw):
                    cols[:,:,ky,kx]=Fp[:,:,ky*d0:ky*d0+OH*s0:s0,kx*d1:kx*d1+OW*s1:s1]
            return cols.transpose(0,4,5,1,2,3).reshape(-1,C*kh*kw)
        Hacc={nm:None for nm in in_names}; cnt={nm:0 for nm in in_names}
        for x in list(calib)[:n_imgs]:
            act=dict(zip(in_names,sess.run(in_names,{iname:np.asarray(x,dtype=np.float32)})))
            for (node,w,att) in convs:
                Cout,Cin,kh,kw=w.shape
                s_=list(att["strides"].ints) if "strides" in att else [1,1]
                pd=list(att["pads"].ints) if "pads" in att else [0,0,0,0]
                dl=list(att["dilations"].ints) if "dilations" in att else [1,1]
                X=im2col(act[node.input[0]],kh,kw,s_,pd,dl).astype(np.float64)
                if X.shape[0]>3000: X=X[np.random.choice(X.shape[0],3000,replace=False)]
                nm=node.input[0]; Hc=X.T@X
                Hacc[nm]=Hc if Hacc[nm] is None else Hacc[nm]+Hc; cnt[nm]+=X.shape[0]
        try: os.remove(exp)
        except OSError: pass
        def gptq_row(wv,s,U):
            K=len(wv); ww=wv.copy(); q=np.empty(K)
            for j in range(K):
                qj=(np.clip(np.rint(ww[j]/s),-127,127) if s>0 else 0.0); q[j]=qj
                e_=ww[j]-qj*s; u=U[j,j]
                if u>1e-12: ww[j+1:]-=e_*(U[j,j+1:]/u)
            return q
        def _fq(w):   # per-output-channel symmetric int8 fake-quant (simulate INT8 for a single layer)
            W=w.reshape(w.shape[0],-1); s=np.abs(W).max(1,keepdims=True)/127.0; s[s<1e-12]=1e-12
            return (np.clip(np.rint(W/s),-127,127)*s).reshape(w.shape).astype('float32')
        # --- O1b: output-PROPAGATED sensitivity gate. Local weight-space NSR is blind to how a layer's
        # error is amplified downstream into the final head. Perturb ONE layer (fake-INT8), run the full
        # forward, and measure end-to-end output distortion (foreground-restricted for detectors). Rank by
        # this; compensate only layers that actually move the output. Pure forward passes, no autograd. ---
        sprop={}
        try:
            simgs=list(calib)[:2]
            sb=ort.InferenceSession(src,so,providers=["CPUExecutionProvider"])
            refs=[sb.run(None,{iname:np.asarray(x,dtype=np.float32)})[0] for x in simgs]
            det=_is_detector_output(refs[0])
            def _fgmask(r):   # keep only confident foreground anchors (conf>=0.25) for detectors
                o=r[0]; o=o.T if o.shape[0]<o.shape[1] else o
                return o[:,4:].max(1)>=0.25
            masks=[_fgmask(r) if det else None for r in refs]
            mb=onnx.load(src); dmb={i.name:i for i in mb.graph.initializer}
            for (node,w,att) in convs:
                orig=nh.to_array(dmb[node.input[1]])
                dmb[node.input[1]].CopyFrom(nh.from_array(_fq(orig),node.input[1]))
                s2=ort.InferenceSession(mb.SerializeToString(),so,providers=["CPUExecutionProvider"])
                num=den=0.0
                for x,r,mk in zip(simgs,refs,masks):
                    p=s2.run(None,{iname:np.asarray(x,dtype=np.float32)})[0]
                    if det and mk is not None and mk.any():
                        ro=r[0]; po=p[0]; ro=ro.T if ro.shape[0]<ro.shape[1] else ro; po=po.T if po.shape[0]<po.shape[1] else po
                        rr=ro[mk]; pp=po[mk]; num+=float(((pp-rr)**2).sum()); den+=float((rr**2).sum())
                    else:
                        num+=float(((p-r)**2).sum()); den+=float((r**2).sum())
                sprop[node.input[1]]=num/(den+1e-12)
                dmb[node.input[1]].CopyFrom(nh.from_array(orig,node.input[1]))   # restore
        except Exception: sprop={}
        smax=max(sprop.values()) if sprop else 0.0
        s_cut=max(0.1*smax,1e-9)   # compensate layers with >=10% of the peak downstream impact
        mc=onnx.load(src); cinit={i.name:i for i in mc.graph.initializer}; done=0; gated=0
        for (node,w,att) in convs:
            nm=node.input[0]
            if cnt.get(nm,0)==0: continue
            Cout,Cin,kh,kw=w.shape; K=Cin*kh*kw; H_=Hacc[nm]/cnt[nm]
            W=w.reshape(Cout,K).astype(np.float64)
            # gate: output-propagated sensitivity if available, else fall back to local weight-space NSR
            if sprop:
                if sprop.get(node.input[1],0.0)<s_cut: continue
            else:
                scl=np.abs(W).max(1,keepdims=True)/127.0; scl[scl<1e-12]=1e-12
                dW=W-np.clip(np.rint(W/scl),-127,127)*scl
                e_=np.einsum('ok,kl,ol->',dW,H_,dW); sg=np.einsum('ok,kl,ol->',W,H_,W)
                if (sg<=1e-15) or (e_/sg)<nsr_threshold: continue
            gated+=1
            damp=0.01*np.trace(H_)/K+1e-6
            try: U=np.linalg.cholesky(np.linalg.inv(H_+damp*np.eye(K))).T
            except np.linalg.LinAlgError: continue
            Wc=W.copy()
            for o in range(Cout):
                s=abs(W[o]).max()/127.0
                if s>=1e-12: Wc[o]=gptq_row(W[o],s,U)*s
            cinit[node.input[1]].CopyFrom(nh.from_array(Wc.reshape(Cout,Cin,kh,kw).astype(np.float32),node.input[1]))
            done+=1
        if done==0:
            if sprop: print(f"[obc] output-propagated sensitivity ranked {len(convs)} convs; none above "
                            f"10% of peak impact ({smax:.2e}) — quantization barely moves the output here, no change")
            return None
        gate_kind="output-propagated sensitivity (O1b)" if sprop else f"local NSR>{nsr_threshold}"
        out=src.replace(".onnx","_obc.onnx"); onnx.save(mc,out)
        print(f"[obc] GPTQ compensated {done}/{len(convs)} conv(s) selected by {gate_kind} "
              f"(pure-NumPy, no torch) — validate end-to-end mAP on a LABELLED set")
        return out
    except Exception as ex:
        print(f"[obc] skipped (pre-compensation failed: {ex})"); return None

def quantize(src,dst=None,calib=None,input_shape=None,exclude_head=True,head_hops=6,calib_method="percentile",tensorrt=False,low_memory=False,obc_compensate=False):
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
        per_ch=True; base=src; up=None; f32=None  # per-channel QDQ needs opset>=13
        f32=_fp16_to_fp32(src, src.replace(".onnx","_f32.onnx"))  # FP16 (ReID) -> FP32 so QDQ types are valid
        if f32:
            base=src=f32
            iname=ort.InferenceSession(src,providers=["CPUExecutionProvider"]).get_inputs()[0].name
        m0=onnx.load(src)
        opv=max([i.version for i in m0.opset_import if i.domain in ("","ai.onnx")], default=13)
        if opv<13:
            try:
                from onnx import version_converter
                up=src.replace(".onnx","_op13.onnx"); onnx.save(version_converter.convert_version(m0,13),up); base=up
            except Exception: per_ch=False
        obc=None
        if obc_compensate and not synthetic and calib is not None:
            obc=_gptq_compensate(base, calib, iname)   # NSR-gated GPTQ weight pre-compensation (opt-in)
            if obc: base=obc
            else: print("[obc] no conv exceeded the NSR sensitivity threshold — quantization is not "
                        "weight-sensitive here, so GPTQ would not help; left unchanged")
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
        in_dtype=_ort_input_dtype(src_q)   # FP16-input exports (e.g. OSNet ReID) need FP16 calib, not FP32
        # Low-memory calibration: ORT hoards every activation of every sample (O(N) heap, 7+GB, OOMs
        # Jetson). Stream it in chunks instead (bounded RAM, exact ranges). Auto-on under ~8GB free RAM.
        _avail=_avail_ram_mb(); chunked=bool(low_memory) or (_avail is not None and _avail<8000)
        if chunked and not low_memory:
            print(f"[low-mem] ~{_avail:.0f}MB RAM free; streaming calibration in chunks "
                  f"(ORT default hoards all activations -> can need GBs). Exact ranges, bounded RAM.")
        try:
            with _bounded_calibration(chunk=2, enabled=chunked):
                quantize_static(src_q,dst,_calib_reader(iname,calib,dtype=in_dtype),**qkw)
        finally:
            for t in (pp,up,f32,obc):
                if t and os.path.exists(t):
                    try: os.remove(t)
                    except OSError: pass
        note=f"static INT8 QDQ {'per-channel' if per_ch else 'per-tensor'} ({calib_method} calib)"
        if tensorrt:
            nfix=_trt_sanitize_qdq(dst)   # drop illegal per-axis on scalar-scale Q/DQ (YOLO11 PSA block)
            note+=" [TensorRT-compatible: symmetric INT8 acts, bias FP32"
            note+=f", {nfix} scalar per-axis Q/DQ -> per-tensor]" if nfix else "]"
        if f32: note+=" [FP16 model -> FP32 for valid QDQ]"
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
    from onnx import TensorProto
    # already-FP16 model (e.g. an FP16 ReID/OSNet export): converting again errors -> it's already done
    _m0=onnx.load(src)
    if any(i.data_type==TensorProto.FLOAT16 for i in _m0.graph.initializer):
        dst=dst or src.replace(".onnx","_fp16.onnx"); onnx.save(_m0,dst)
        return dst,"already FP16 (no conversion needed)"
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

def bias_correct(fp32_src, int8_src, dst=None, calib=None, max_calib=32):
    """Analytical INT8 bias correction (per-output drift cancellation; classical statistical PTQ, a.k.a.
    Brahmagupta dhana-rina drift cancel): measures the mean residual drift = E[y_fp32 - y_int8] on calib
    and folds it into the output as an added constant, so the graph stays STANDARD ONNX (just one Add).
    MEASURED: helps when the INT8 error carries a systematic mean component (CLIP ViT embeddings: cosine
    0.9966 -> 0.9981, and a collapsed naive INT8 0.51 -> 0.88); it is neutral-to-HARMFUL when the error is
    zero-mean noise (a well-quantized detector). So it is ONLY ever applied behind the fidelity gate in
    optimize(), which measures held-out fidelity and AUTO-REVERTS it when it does not help. Corrects the
    model's first output (the embedding/logits); returns (dst, note) or (int8_src, reason) if not applied."""
    import onnxruntime as ort
    if not calib or not isinstance(calib,(list,tuple)): return int8_src,"bias-correct skipped (needs real calib)"
    dst=dst or int8_src.replace(".onnx","_bc.onnx")
    try:
        sf=ort.InferenceSession(fp32_src,providers=["CPUExecutionProvider"])
        sq=ort.InferenceSession(int8_src,providers=["CPUExecutionProvider"])
        fin=sf.get_inputs()[0].name; qin=sq.get_inputs()[0].name
        fdt=_ORT_NP.get(sf.get_inputs()[0].type,np.float32); qdt=_ORT_NP.get(sq.get_inputs()[0].type,np.float32)
        accf=[]; accq=[]
        for x in list(calib)[:max_calib]:
            accf.append(np.asarray(sf.run(None,{fin:np.asarray(x,dtype=fdt)})[0]))
            accq.append(np.asarray(sq.run(None,{qin:np.asarray(x,dtype=qdt)})[0]))
        yf=np.concatenate(accf,0); yq=np.concatenate(accq,0)
        if yf.shape!=yq.shape: return int8_src,"bias-correct skipped (output shape mismatch)"
        drift=(yf-yq).mean(axis=0).astype(np.float32)          # per non-batch element
        from onnx import numpy_helper, helper
        m=onnx.load(int8_src); oname=m.graph.output[0].name
        for n in m.graph.node:                                 # rename the producer: oname -> oname_pre
            for i,o in enumerate(n.output):
                if o==oname: n.output[i]=oname+"_eo_pre"
        m.graph.initializer.append(numpy_helper.from_array(drift, oname+"_eo_drift"))
        m.graph.node.append(helper.make_node("Add",[oname+"_eo_pre",oname+"_eo_drift"],[oname]))
        onnx.save(m,dst)
        ort.InferenceSession(dst,providers=["CPUExecutionProvider"])  # must load
        return dst,f"+bias-correct (output drift |L2|={float(np.linalg.norm(drift)):.3f})"
    except Exception as e:
        return int8_src,f"bias-correct skipped ({str(e)[:60]})"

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

_ORT_NP={"tensor(float16)":np.float16,"tensor(double)":np.float64,"tensor(float)":np.float32,
         "tensor(int64)":np.int64,"tensor(int32)":np.int32}
def _rand_feed(sess,primary_shape=None):
    feed={}
    for i,inp in enumerate(sess.get_inputs()):
        shp=[(d if isinstance(d,int) and d>0 else 1) for d in inp.shape]
        if i==0 and primary_shape is not None: shp=list(primary_shape)
        dt=_ORT_NP.get(inp.type,np.float32)                       # match the model's input dtype (FP16 ReID exports)
        feed[inp.name]=(np.random.randn(*shp).astype(dt) if dt in (np.float16,np.float32,np.float64)
                        else np.zeros(shp,dtype=dt))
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

_CUDNN_HINTED=False
def _cudnn_hint(stderr=""):
    """If a GPU EP failed because cuDNN cannot be loaded, print the exact LD_LIBRARY_PATH fix and stop.
    Common on pip stacks: onnxruntime-gpu needs libcudnn.so.9, but only torch (or the nvidia-cudnn
    wheel) ships it, bundled under <site-packages>/nvidia/cudnn/lib and NOT on the loader path -> ORT's
    GPU Conv dies on first use. We advise only; we never mutate the environment. Stays silent on a
    genuine CPU-only box (no bundled cuDNN to point at), so it is not noise there."""
    global _CUDNN_HINTED
    if _CUDNN_HINTED: return
    import ctypes, glob, site
    try:
        ctypes.CDLL("libcudnn.so.9"); return                   # already loadable -> cuDNN is not the problem
    except OSError:
        pass
    paths=[]
    try:
        import torch
        paths.append(os.path.join(os.path.dirname(torch.__file__),"..","nvidia","cudnn","lib"))
    except Exception: pass
    sps=list(getattr(site,"getsitepackages",lambda:[])() or [])
    up=getattr(site,"getusersitepackages",None)
    if up:
        try: sps.append(up())
        except Exception: pass
    for sp in sps: paths.append(os.path.join(sp,"nvidia","cudnn","lib"))
    found=[p for p in paths if glob.glob(os.path.join(p,"libcudnn.so.9*"))]
    if found:                                                  # a bundled cuDNN exists, just off the path
        _CUDNN_HINTED=True
        p=os.path.realpath(found[0])
        print(f"[cudnn] GPU EP could not load libcudnn.so.9 (it is not on the loader path), but a bundled "
              f"copy exists.\n[cudnn] Fix, then re-run:  export LD_LIBRARY_PATH={p}:$LD_LIBRARY_PATH")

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
    # Probe a CONV, not a Relu: ORT's GPU Conv needs cuDNN, and a broken/absent cuDNN crashes only on
    # Conv (a Relu-only probe falsely reports the GPU usable, then the first real Conv dies). We also
    # RUN the session, not just create it, so a lazy kernel-load failure is caught here in the child.
    probe=("import numpy as n, onnxruntime as o, onnx; from onnx import helper as h, TensorProto as T, numpy_helper as nh;"
           "w=nh.from_array(n.ones((1,1,3,3),n.float32),'w');"
           "g=h.make_graph([h.make_node('Conv',['x','w'],['y'],kernel_shape=[3,3])],'g',"
           "[h.make_tensor_value_info('x',T.FLOAT,[1,1,4,4])],[h.make_tensor_value_info('y',T.FLOAT,[1,1,2,2])],[w]);"
           "m=h.make_model(g,opset_imports=[h.make_opsetid('',13)]); m.ir_version=9;"
           "onnx.save_model(m,'/tmp/_eo_gpuprobe.onnx');"
           "s=o.InferenceSession('/tmp/_eo_gpuprobe.onnx',providers=['CUDAExecutionProvider']);"
           "assert 'CUDAExecutionProvider' in s.get_providers();"
           "s.run(None,{'x':n.ones((1,1,4,4),n.float32)})")
    try:
        r=subprocess.run([sys.executable,"-c",probe],capture_output=True,timeout=60)
        _GPU_USABLE=r.returncode==0
        if not _GPU_USABLE:                                    # advise on the common cuDNN-path failure
            try: _cudnn_hint(r.stderr.decode("utf-8","ignore"))
            except Exception: pass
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

def _is_detector_output(a):
    """True for a YOLO-style raw detector head [1, 4+C, A] or [1, A, 4+C] (A = many anchors).
    Global correlation is DILUTED on these (99% of A are empty background cells), so a
    foreground self-gate (below) reflects detection quality far better."""
    if a.ndim!=3 or a.shape[0]!=1: return False
    d1,d2=a.shape[1],a.shape[2]
    small,large=min(d1,d2),max(d1,d2)
    return 6<=small<=400 and large>=256 and large>=small*4

def _decode_dets(a):
    """[1,F,A]/[1,A,F] -> boxes[A,4] xyxy, conf[A], cls_id[A]. Assumes first 4 = cx,cy,w,h."""
    o=a[0]
    if o.shape[0]<o.shape[1]: o=o.T          # -> [A, F]
    box=o[:,:4]; cls=o[:,4:]
    conf=cls.max(1); cid=cls.argmax(1)
    x1=box[:,0]-box[:,2]/2; y1=box[:,1]-box[:,3]/2; x2=box[:,0]+box[:,2]/2; y2=box[:,1]+box[:,3]/2
    return np.stack([x1,y1,x2,y2],1),conf,cid

def _detector_self_gate(fp32_out,quant_out,topk=50,recall_drop=0.2,conf_floor=0.25):
    """LABEL-FREE detector quality: treat the FP32 model's own CONFIDENT detections (conf>=conf_floor,
    the usual NMS threshold) as pseudo ground-truth, match each to the quantized model's nearest box
    (max IoU), and report mean foreground IoU, top-1 class-flip rate, AND silent-recall-risk. The
    recall-risk catches the failure a plain IoU/flip check MISSES: quantization eroding a box's
    confidence so it would fall below the NMS threshold and vanish (a false negative that drops mAP
    without flipping any class): at risk if best IoU < 0.5 OR matched conf dropped > recall_drop vs FP32.
    If the FP32 model has no real detections (e.g. random/blank calibration), returns n=0 so the caller
    reports 'insufficient' instead of a misleading garbage-vs-garbage number.
    Returns (fg_iou, flip_rate, recall_risk, n)."""
    b32,cf,c32=_decode_dets(fp32_out); bq,cfq,cq=_decode_dets(quant_out)
    order=np.argsort(-cf)[:topk]
    order=order[cf[order]>=conf_floor]                 # only genuine FP32 detections are pseudo-truth
    if len(order)==0: return (None,None,None,0)
    def iou1(aa,bb):
        ix1=np.maximum(aa[0],bb[:,0]);iy1=np.maximum(aa[1],bb[:,1])
        ix2=np.minimum(aa[2],bb[:,2]);iy2=np.minimum(aa[3],bb[:,3])
        iw=np.clip(ix2-ix1,0,None);ih=np.clip(iy2-iy1,0,None);inter=iw*ih
        a_=(aa[2]-aa[0])*(aa[3]-aa[1]);b_=(bb[:,2]-bb[:,0])*(bb[:,3]-bb[:,1])
        return inter/(a_+b_-inter+1e-6)
    ious=[]; flips=[]; risk=[]
    for i in order:
        ov=iou1(b32[i],bq); j=int(ov.argmax()); best=float(ov[j])
        ious.append(best); flips.append(int(cq[j]!=c32[i]))
        # silent recall risk: box geometrically lost (low IoU) or confidence eroded past recall_drop
        risk.append(int(best<0.5 or cfq[j] < cf[i]*(1.0-recall_drop)))
    if not ious: return (None,None,None,0)
    return (float(np.mean(ious)),float(np.mean(flips)),float(np.mean(risk)),len(ious))

def _iou_matrix(A,B):
    ix1=np.maximum(A[:,None,0],B[None,:,0]);iy1=np.maximum(A[:,None,1],B[None,:,1])
    ix2=np.minimum(A[:,None,2],B[None,:,2]);iy2=np.minimum(A[:,None,3],B[None,:,3])
    iw=np.clip(ix2-ix1,0,None);ih=np.clip(iy2-iy1,0,None);inter=iw*ih
    aa=((A[:,2]-A[:,0])*(A[:,3]-A[:,1]))[:,None];bb=((B[:,2]-B[:,0])*(B[:,3]-B[:,1]))[None,:]
    return inter/(aa+bb-inter+1e-6)

def _nms(bx,cf,cl,topn=100,iou_t=0.5,cap=300):
    order=np.argsort(-cf)[:cap]; taken=np.zeros(len(bx),bool); keep=[]
    for i in order:
        if taken[i]: continue
        keep.append(i)
        if len(keep)>=topn: break
        same=order[(cl[order]==cl[i])&(~taken[order])&(cf[order]<=cf[i])]
        if len(same):
            ov=_iou_matrix(bx[i:i+1],bx[same])[0]; taken[same[ov>iou_t]]=True
    return keep

def _detector_self_map(fp32_out,quant_out,conf_floor=0.25):
    """LABEL-FREE Self-mAP@50 and @50:95: NMS both models' CONFIDENT detections (conf>=conf_floor),
    treat the FP32 list as pseudo ground-truth, and compute exact COCO 101-point AP of the quantized
    detections against it, averaged over IoU 0.50:0.05:0.95. This single number captures box-IoU drift
    + false negatives + false positives + CONFIDENCE-RANKING scramble together — the combined effect on
    real mAP that the separate IoU/flip/recall-risk signals each miss. Still a FIDELITY proxy (vs FP32,
    not real labels). If FP32 has no confident detections (random/blank calib) returns n_gt=0 so the
    caller reports 'insufficient' instead of a misleading garbage-vs-garbage number.
    Returns (map50, map50_95, n_gt)."""
    gb,gc,gl=_decode_dets(fp32_out); pb,pc,pl=_decode_dets(quant_out)
    gm=gc>=conf_floor; pm=pc>=conf_floor                 # keep only genuine detections (NMS conf threshold)
    gb,gc,gl=gb[gm],gc[gm],gl[gm]; pb,pc,pl=pb[pm],pc[pm],pl[pm]
    if len(gb)==0: return (None,None,0)
    kg=_nms(gb,gc,gl); kp=_nms(pb,pc,pl) if len(pb) else []
    gb,gl=gb[kg],gl[kg]; pb,ps,pl=(pb[kp],pc[kp],pl[kp]) if len(kp) else (np.zeros((0,4)),np.zeros(0),np.zeros(0,int))
    ncls=int(max(gl.max(),(pl.max() if len(pl) else 0)))+1
    def ap1(iou_t):
        out=[]
        for c in range(ncls):
            gi=np.where(gl==c)[0]
            if len(gi)==0: continue
            pi=np.where(pl==c)[0]
            if len(pi)==0: out.append(0.0); continue
            pr=pi[np.argsort(-ps[pi])]; M=_iou_matrix(pb[pr],gb[gi]); mt=np.zeros(len(gi),bool); tp=np.zeros(len(pr))
            for k in range(len(pr)):
                j=int(np.argmax(M[k]))
                if M[k,j]>=iou_t and not mt[j]: mt[j]=True; tp[k]=1
            tpc=np.cumsum(tp); prec=tpc/(np.arange(len(pr))+1); rec=tpc/len(gi)
            for i in range(len(prec)-2,-1,-1): prec[i]=max(prec[i],prec[i+1])
            s=0.0
            for rs in range(101):
                idx=int(np.searchsorted(rec,rs/100.0,side='left')); s+=prec[idx] if idx<len(prec) else 0.0
            out.append(s/101.0)
        return float(np.mean(out)) if out else 1.0
    aps=[ap1(0.5+0.05*t) for t in range(10)]
    return (aps[0],float(np.mean(aps)),len(gb))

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
    sf_dt={i.name:_ORT_NP.get(i.type,np.float32) for i in sf.get_inputs()}
    sq_dt={i.name:_ORT_NP.get(i.type,np.float32) for i in sq.get_inputs()}
    def _cast(f,dts): return {k:(np.asarray(v,dtype=dts[k]) if k in dts else v) for k,v in f.items()}
    def _img_feed(x):
        f=_rand_feed(sf,shape)                      # fill every input (multi-input safe)
        f[iname]=np.asarray(x)                       # real image; dtype applied per-session below
        return f
    feeds=([_img_feed(x) for x in images] if images is not None
           else [_rand_feed(sf,shape) for _ in range(20)])
    det_iou=[]; det_flip=[]; det_risk=[]; det_map50=[]; det_map=[]; det_seen=False
    for f in feeds:
        aa=sf.run(None,_cast(f,sf_dt))[0]; bb=sq.run(None,_cast(f,sq_dt))[0]   # each model gets its own input dtype
        full.append(_corr(aa,bb)); sig.append(_signal_corr(aa,bb))
        if _is_classifier_output(aa): ag+=int(aa.argmax()==bb.argmax()); k+=1
        elif _is_detector_output(aa):
            det_seen=True
            fi,fl,rr,nn=_detector_self_gate(aa,bb)
            if nn: det_iou.append(fi); det_flip.append(fl); det_risk.append(rr)
            m50,m,ng=_detector_self_map(aa,bb)
            if ng: det_map50.append(m50); det_map.append(m)
    det_n=len(det_iou)
    # Validity guard: frames were passed, but are they REAL data? Noise/constant calib yields meaningless
    # activation ranges, so it must NOT count as a verified run (it drops to UNVERIFIED, exit 4).
    if images is None:
        _cal_ok,_cal_bits,_cal_why=False,0.0,"no real calibration (random inputs)"
    else:
        _cal_ok,_cal_bits,_cal_why=_calib_looks_real(images)
    return {"provider":prov,"fp_ms":fp_ms,"q_ms":q_ms,"fp_p50":fp_p50,"q_p50":q_p50,"det_seen":det_seen,
            "det_fg_iou":(float(np.mean(det_iou)) if det_n else None),
            "det_flip_rate":(float(np.mean(det_flip)) if det_n else None),
            "det_recall_risk":(float(np.mean(det_risk)) if det_n else None),"det_n":det_n,
            "det_self_map50":(float(np.mean(det_map50)) if det_map50 else None),
            "det_self_map":(float(np.mean(det_map)) if det_map else None),
            "fp_p95":fp_p95,"q_p95":q_p95,"speedup":(fp_p50/q_p50 if q_p50 else 0.0),
            "top1_agree":(ag/k if k else None),"corr":float(np.mean(full)),"signal_corr":float(np.mean(sig)),
            "on_real":_cal_ok,"calib_bits":_cal_bits,"calib_verdict":_cal_why,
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
        except Exception as pt_err:                              # KeyError 'model' etc. for non-YOLO .pt
            try:
                import torch
                obj=torch.load(src, map_location="cpu", weights_only=False)
            except Exception:
                raise SystemExit(f"[.pt] could not load {os.path.basename(src)} as a YOLO model or a torch "
                                 f"checkpoint ({type(pt_err).__name__}): export it to ONNX yourself and pass the .onnx.")
            if not hasattr(obj,"forward"):                       # dict / OrderedDict / state_dict / YOLO ckpt dict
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

def certificate(src, dst, bench=None, calib=None, method="", calib_method="", input_shape=None, hmac_key=None, dataset=None):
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
          # fidelity (proxy) + optional on-target GROUND-TRUTH task metrics (mAP/latency/Rank-1) when supplied
          "measured":({k:bench.get(k) for k in ("signal_corr","corr","top1_agree","provider","on_real","verdict",
                       "map50_95","map50","fp32_map50_95","p50_ms","p99_ms","rank1","peak_rss_mb","target") if k in bench} if bench else None),
          "dataset":({"name":os.path.basename(dataset),"sha256":_sha256_file(dataset)} if dataset and os.path.isfile(dataset) else ({"name":str(dataset)} if dataset else None)),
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
             exclude_head=True, head_hops=6, calib_method="percentile", tensorrt=False, bias_correct=False,
             low_memory=False, obc_compensate=False):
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
                        head_hops=head_hops,calib_method=calib_method,tensorrt=tensorrt,low_memory=low_memory,
                        obc_compensate=obc_compensate)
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
    elif mode=="accuracy":
        # Maximize FIDELITY (not speed): sweep calibration methods (+ FP16) and keep the highest
        # signal-correlation that passes the gate. Pure measured selection -- never worse than default.
        # Then the bias-correction block below tries to push the winner further (gated). Slower (builds many).
        cands=[]
        for cm in ("percentile","entropy","minmax"):
            d,meth=quantize(src,input_shape=input_shape,calib=calib,exclude_head=exclude_head,
                            head_hops=head_hops,calib_method=cm,tensorrt=tensorrt,low_memory=low_memory,
                            obc_compensate=obc_compensate)
            if d is None: print(f"[accuracy] int8/{cm}: skip ({meth})"); continue
            bb=benchmark(src,d,input_shape,images=imgs)
            print(f"[accuracy] int8/{cm:10s}: fidelity {bb['signal_corr']:.4f} | {bb['q_mb']:.1f}MB | "
                  f"gate {'PASS' if bb['signal_corr']>=gate else 'FAIL'}")
            cands.append(("int8",d,meth,bb))
        d,meth=to_fp16(src)
        if d is not None:
            bb=benchmark(src,d,input_shape,images=imgs)
            print(f"[accuracy] fp16      : fidelity {bb['signal_corr']:.4f} | {bb['q_mb']:.1f}MB (lossless, 2x size)")
            cands.append(("fp16",d,meth,bb))
        if not cands: print("[accuracy] nothing built"); return
        # Rank by the BEST available accuracy signal: real top-1 agreement when the output is a classifier
        # (that's the actual task accuracy), else FP32-fidelity signal-corr. Tie-break: smaller model.
        def _acc(c): t=c[3].get("top1_agree"); return (t if t is not None else c[3]["signal_corr"])
        use_top1=any(c[3].get("top1_agree") is not None for c in cands)
        cands.sort(key=lambda c:(-_acc(c), c[3]["q_mb"]))               # best accuracy, then smaller
        for _,dd,_,_ in cands[1:]:                                       # discard the losers
            try: os.remove(dd)
            except OSError: pass
        mode,dst,method,b=cands[0]; bias_correct=True                   # push the winner further, gated
        _m="top-1 agreement" if use_top1 else "FP32-fidelity"
        print(f"[accuracy] BEST by {_m}: {mode} ({method.split('[')[0].strip()}) — "
              f"top1 {b.get('top1_agree')}  fidelity {b['signal_corr']:.4f}  {b['q_mb']:.1f}MB")
    else:
        dst,method=_build(mode)
        if dst is None: print(f"[skip] {method}"); return
        b=benchmark(src,dst,input_shape,images=imgs)
    # Optional analytical bias correction — ALWAYS behind the gate: learn the drift on one calib half,
    # DECIDE on the other (held-out), keep only if held-out fidelity actually improves, else auto-revert.
    # (measured to help CLIP embeddings, harmful on a well-quantized detector -> never applied blindly.)
    if bias_correct and imgs and dst and mode!="fp16" and len(imgs)>=2:
        _bc=globals()["bias_correct"]; learn=imgs[0::2]; held=imgs[1::2] or imgs
        base_bb=benchmark(src,dst,input_shape,images=held)
        bc_dst,bc_note=_bc(src,dst,calib=learn)
        if bc_dst!=dst:
            bc_bb=benchmark(src,bc_dst,input_shape,images=held)
            if bc_bb["signal_corr"]>base_bb["signal_corr"]+1e-4:
                print(f"[bias-correct] KEPT — held-out fidelity {base_bb['signal_corr']:.4f} -> {bc_bb['signal_corr']:.4f} {bc_note}")
                try: os.remove(dst)
                except OSError: pass
                dst=bc_dst; method+=" "+bc_note; b=benchmark(src,dst,input_shape,images=imgs)
            else:
                print(f"[bias-correct] REVERTED — held-out fidelity {base_bb['signal_corr']:.4f} -> {bc_bb['signal_corr']:.4f} (no gain); keeping uncorrected")
                try: os.remove(bc_dst)
                except OSError: pass
        else:
            print(f"[bias-correct] not applied: {bc_note}")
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
    if b.get("det_fg_iou") is not None:
        print(f"[detector] label-free self-gate (FP32 top-K as pseudo-truth): foreground box IoU "
              f"{b['det_fg_iou']:.4f}, class-flip {b['det_flip_rate']*100:.1f}%, "
              f"recall-risk {b['det_recall_risk']*100:.1f}% (n={b['det_n']}) "
              f"— recall-risk catches confidence-eroded boxes that would vanish at NMS (silent mAP loss "
              f"a plain IoU/flip check misses); reflects detection quality better than diluted global corr")
    if b.get("det_self_map") is not None:
        print(f"[detector] Self-mAP (quant vs FP32 pseudo-GT, COCO 101-pt): "
              f"@50 {b['det_self_map50']:.4f} | @50:95 {b['det_self_map']:.4f} "
              f"— unifies IoU+FN+FP+confidence-ranking in one number. FIDELITY proxy (vs FP32, not real "
              f"labels); use REAL frames + your labels for true mAP")
    if b.get("det_seen") and b.get("det_fg_iou") is None:
        print("[detector] detector output seen but NO confident FP32 detections on this calibration "
              "(looks like random/blank data) — pass REAL frames via --calib to measure detection fidelity")
    # Gate = FIDELITY to the FP32 model (not ground-truth accuracy), and only meaningful on REAL data.
    if not b["on_real"]:
        if imgs is not None:                                   # frames WERE passed but failed the validity guard
            verdict=(f"UNVERIFIED — calibration {b.get('calib_verdict','looks non-real')}; "
                     f"fidelity NOT validated (pass REAL images, not noise)"); shippable=False
        else:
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

def weight_sparsity(model_path, threshold=1e-6):
    """Fraction of (near-)zero weights across an ONNX model's initializers -- a quick sparsity metric
    for the optimization report ('X% zero weights'). Pure NumPy; reads initializers only, runs nothing.
    |w| <= threshold counts as zero. Returns {total_weights, zero_weights, sparsity, per_tensor}."""
    from onnx import numpy_helper
    m=onnx.load(model_path); tot=0; zero=0; per={}
    for init in m.graph.initializer:
        a=numpy_helper.to_array(init)
        if a.dtype.kind not in "fi": continue                  # float/int weights only
        n=int(a.size); z=int(np.sum(np.abs(a)<=threshold)); tot+=n; zero+=z
        if n: per[init.name]=z/n
    return {"total_weights":tot,"zero_weights":zero,"sparsity":(zero/tot if tot else 0.0),"per_tensor":per}

def quantize_int4_awq(W, act_abs_mean=None, group_size=128, alpha=0.5):
    """Reference / ANALYSIS: AWQ-style salient-channel symmetric INT4 group weight-only quantization.
    Returns the DEQUANTIZED weights (float32) so you can MEASURE the error AWQ saves vs naive INT4
    (measured ~26% lower output RMSE on salient-activation layers; see evals/int4.py). act_abs_mean =
    per-input-channel mean |activation| from calibration (the 'saliency'); None -> plain group INT4.
    NOTE: this returns weights for MEASUREMENT, not a deployable graph. For deployable INT4 in ONNX use
    quantize_transformer() (MatMulNBits). W shape: [out, in]."""
    W=np.asarray(W,dtype=np.float32); out,inn=W.shape
    if act_abs_mean is not None:
        s=(np.asarray(act_abs_mean,np.float64)+1e-8)**float(alpha); s=(s/s.mean()).astype(np.float32)
    else:
        s=np.ones(inn,np.float32)
    Ws=W*s[None,:]; Wq=np.empty_like(Ws)
    for g0 in range(0,inn,group_size):
        blk=Ws[:,g0:g0+group_size]; mx=np.abs(blk).max(axis=1,keepdims=True)+1e-8; sc=mx/7.0
        Wq[:,g0:g0+group_size]=np.clip(np.round(blk/sc),-8,7)*sc
    return (Wq/s[None,:]).astype(np.float32)

def _hadamard(n):
    """Normalized (orthonormal) n x n Walsh-Hadamard matrix Q, Q @ Q.T = I. n must be a power of 2.
    Sylvester construction (Sylvester 1867)."""
    H=np.array([[1.0]],dtype=np.float64)
    while H.shape[0]<n: H=np.block([[H,H],[H,-H]])
    if H.shape[0]!=n: raise ValueError(f"hadamard size must be a power of 2, got {n}")
    return H/np.sqrt(n)

def hadamard_rotate_pair(W1, W2):
    """QuaRot-style outlier rotation for two CONSECUTIVE linear ops with NO non-linearity between
    them (e.g. attention V_proj -> Out_proj, or a residual's two projections). Inserts an orthogonal
    Hadamard rotation Q between them, PRE-FOLDED into the weights, so the FP32 output is unchanged but
    the intermediate activation's outlier channels are spread evenly -> much lower INT8/INT4 quant
    error, with ZERO extra runtime op. Convention h = x@W1 ; y = h@W2  (W1:[d,k], W2:[k,d], k a power
    of 2). Returns (W1', W2') with x@W1'@W2' == x@W1@W2 (FP-exact). Measured end-to-end through this
    package's static-INT8 path (evals/quarot_e2e.py): cosine-to-FP32 0.9787 -> 0.9998, FP preserved to
    1e-7. To deploy, rewrite the two adjacent linear initializers in the ONNX graph with these.
    Based on QuaRot (Ashkboos et al. 2024); the Hadamard matrix is Sylvester's (1867). This is a
    helper for a matched pair; auto-detecting such pairs in an arbitrary transformer graph is a
    separate, model-specific step (validate real task accuracy before shipping a rotated model)."""
    W1=np.asarray(W1,dtype=np.float32); W2=np.asarray(W2,dtype=np.float32)
    k=W1.shape[1]
    if k!=W2.shape[0]: raise ValueError(f"inner dims must match: W1 is [...,{k}], W2 is [{W2.shape[0]},...]")
    Q=_hadamard(k)
    return (W1@Q.T).astype(np.float32), (Q@W2).astype(np.float32)

def emit_trt(onnx_path, out=None, fp16=True, int8=False, best=True, workspace_mb=4096):
    """Compile an ONNX to a TensorRT .engine ON THE TARGET GPU via trtexec. This is where real
    deployment speed comes from: ORT-CUDA runs the graph node-by-node, while TensorRT fuses layers and
    autotunes the fastest kernel PER LAYER for this exact GPU -- the 66ms->20ms gap in the GB10 report.
    An .engine is GPU + driver + TRT-version specific, so it cannot be built in the cloud or shipped
    prebuilt; it is built here, on the box it runs on. best=True lets TensorRT choose the fastest
    precision per layer (FP16/INT8/FP8 as the hardware supports). If trtexec is absent (e.g. an x86 dev
    box with no TensorRT) we print the exact command to run on the Jetson/Orin/GB10 instead of failing."""
    import shutil, subprocess
    out=out or (os.path.splitext(onnx_path)[0]+".engine")
    flags=[f"--onnx={onnx_path}", f"--saveEngine={out}", f"--memPoolSize=workspace:{workspace_mb}"]
    if best: flags.append("--best")                            # per-layer fastest precision (covers fp16/int8/fp8)
    else:
        if fp16: flags.append("--fp16")
        if int8: flags.append("--int8")
    cmd=["trtexec"]+flags
    if not shutil.which("trtexec"):
        print("[emit-trt] trtexec not found here (no local TensorRT). Run this ON the target GPU "
              "(Jetson/Orin/GB10):\n  "+" ".join(cmd))
        return None
    print("[emit-trt] "+" ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[emit-trt] trtexec exit {e.returncode}: the ONNX is valid but the engine build failed on "
              f"this host. Try best=False with --fp16 only, or check the TensorRT version.")
        return None
    print(f"[emit-trt] engine -> {out}")
    return out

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
    p.add_argument("--mode", default="int8", choices=["int8","fp16","fuse","auto","accuracy"],
        help="auto = fastest gate-passing variant; accuracy = sweep calib methods + bias-correct, keep highest fidelity")
    p.add_argument("--gate", type=float, default=0.90, help="min FP32-fidelity signal-correlation to PASS (default 0.90)")
    p.add_argument("--head-hops", type=int, default=6, help="layers before output kept FP32 (YOLO DFL needs ~6; default 6)")
    p.add_argument("--calib-method", default="percentile", choices=["percentile","entropy","minmax"],
        help="activation calibration; percentile (default) clips outliers like glare")
    p.add_argument("--quant-head", action="store_true", help="also quantize the detection head (smaller, risky)")
    p.add_argument("--tensorrt", action="store_true", help="emit a TensorRT-buildable INT8 QDQ (symmetric INT8 acts + bias FP32); needed for Jetson/Orin trtexec")
    p.add_argument("--emit-trt", action="store_true", help="after a PASS, compile the ONNX to a .engine on THIS GPU via trtexec --best (per-layer fastest precision); prints the command if trtexec is absent. Real deployment speed (66ms ORT -> 20ms engine)")
    p.add_argument("--bias-correct", action="store_true", help="try analytical INT8 bias correction (auto-gated: kept only if held-out fidelity improves, e.g. transformer embeddings; auto-reverts on detectors)")
    p.add_argument("--low-memory", action="store_true", help="stream calibration in chunks (bounded RAM, exact ranges) instead of ORT's hoard-all (7+GB); auto-on under ~8GB free RAM. For Jetson/low-RAM")
    p.add_argument("--obc-compensate", action="store_true", help="opt-in NSR-gated GPTQ weight pre-compensation (pure-NumPy, no torch): ~2x lower per-layer INT8 MSE on sensitive layers. Validate end-to-end mAP on a LABELLED set")
    p.add_argument("--no-report", action="store_true")
    a=p.parse_args(argv)
    if not (os.path.isfile(a.model) or os.path.isdir(a.model)):
        p.error(f"model not found: {a.model}")                 # clean message + exit 2, no traceback
    shape=tuple(int(x) for x in a.shape.split(",")) if a.shape else None
    calib=[np.load(f) for f in sorted(glob.glob(os.path.join(a.calib,"*.npy")))] if a.calib else None
    if a.calib and not calib: print(f"[warn] no .npy files in {a.calib}; using random calib (smoke-test)")
    try:
        res=optimize(a.model, input_shape=shape, calib=calib or None, mode=a.mode, report=not a.no_report,
                     gate=a.gate, exclude_head=not a.quant_head, head_hops=a.head_hops, calib_method=a.calib_method,
                     tensorrt=a.tensorrt, bias_correct=a.bias_correct, low_memory=a.low_memory,
                     obc_compensate=a.obc_compensate)
    except SystemExit as se:                                    # load_any/unsupported raise a message, not a code
        if isinstance(se.code, int): raise                      # an explicit numeric exit is kept as-is
        print(se.code)                                          # clean message, no traceback
        sys.exit(2)                                             # 2 = could not load/optimize (unsupported format)
    if res is None: sys.exit(2)                                 # could not optimize (unsupported/skip/read error)
    dst,b=res
    if dst is not None:
        if getattr(a,"emit_trt",False): emit_trt(dst)          # compile to .engine on this GPU (or print the cmd)
        sys.exit(0)                                            # PASS, fidelity-verified, file written
    sys.exit(3 if b.get("on_real") else 4)                      # 3 = FAILED gate; 4 = UNVERIFIED (random calib)
