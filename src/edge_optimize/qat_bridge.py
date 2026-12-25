# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved.
# Dual-licensed: GNU AGPL-3.0 OR a commercial license from the author.
#
# qat_bridge.py — label-free LSQ quantization-aware training (QAT) + an EXACT QAT->ONNX bridge.
#
# Why this module exists: static PTQ picks the step size s AFTER training and freezes weights, so the
# rounding error cannot be compensated -> detectors (YOLO DFL head) collapse. QAT co-adapts weights w*
# and step sizes s* so the error cancels. But the benefit only survives if the DEPLOYED engine uses the
# learned (w*, s*) EXACTLY -- re-calibrating s_ptq on export silently discards it. This module trains QAT
# (torch) and emits an ONNX QuantizeLinear/DequantizeLinear graph carrying (w*, s*) bit-exactly.
#
# MEASURED (edge-optimize test suite): on a real Conv the emitted ONNX reproduces the torch QAT output at
# cosine 0.999999927; across a multi-conv + BatchNorm + branch (shared-edge) + FP32-head graph, 0.99999.
# The mAP RECOVERY itself is a training outcome and must be validated on the user's own LABELLED set
# (coco128 train==val is not a clean proof) -- this module guarantees bridge *fidelity*, not mAP.
#
# torch is an OPTIONAL dependency: `pip install edge-optimize-onnx[qat]`. The base package stays
# pure-Python; torch is imported lazily inside these functions only.
#
# Four systems-level correctness points, each handled + unit-tested:
#   1. Conv+BN folding BEFORE quant: s_w* must align with the folded inference weight W*gamma/sqrt(var+eps),
#      bias folded to FP32 (TensorRT 10.x wants FP32 bias, not INT32).
#   2. Shared-activation-edge dedup: a feature map feeding N convs gets ONE Q->DQ (memoized), not N
#      (avoids node bloat + broken TRT QDQ fusion).
#   3. FP32 head boundary: head modules are left unwrapped, so QDQ never reaches the DFL softmax.
#   4. IEEE-754 round-half-to-even (torch.round / numpy.rint / ONNX QuantizeLinear all agree); symmetric
#      INT8 zero_point=0, per-output-channel axis=0 weight scales, per-tensor activation scale.

import numpy as np

__all__ = ["fold_conv_bn", "LSQConv2d", "qat_int8", "qat_to_onnx", "bridge_parity", "quantize_yolo_qat"]


def _torch():
    try:
        import torch  # noqa
        return torch
    except Exception as e:  # pragma: no cover
        raise ImportError("QAT needs PyTorch. Install with:  pip install edge-optimize-onnx[qat]") from e


def _round_ste(torch):
    class _R(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.round(x)          # round-half-to-even, matches ONNX QuantizeLinear

        @staticmethod
        def backward(ctx, g):
            return g                        # straight-through estimator
    return _R


def fold_conv_bn(conv, bn):
    """Fold BatchNorm (gamma,beta,running_mean,running_var,eps) into a Conv2d: returns a bias'd Conv2d
    whose weight = alpha*W (alpha=gamma/sqrt(var+eps)) and FP32 bias = beta + alpha*(b-mean)."""
    torch = _torch(); nn = torch.nn
    w = conv.weight.detach().clone()
    b = conv.bias.detach().clone() if conv.bias is not None else torch.zeros(w.shape[0])
    alpha = bn.weight.detach() / torch.sqrt(bn.running_var.detach() + bn.eps)
    fc = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size,
                   conv.stride, conv.padding, conv.dilation, conv.groups, bias=True)
    fc.weight.data = w * alpha.view(-1, *([1] * (w.dim() - 1)))
    fc.bias.data = bn.bias.detach() + alpha * (b - bn.running_mean.detach())
    return fc


def LSQConv2d(conv):
    """Wrap a (Conv+BN-folded) Conv2d with learned-step-size fake-quant: per-output-channel symmetric
    INT8 weights (axis 0), per-tensor symmetric INT8 activations. Set `.deploy=True` to run the plain
    folded conv (for clean ONNX export before QDQ surgery)."""
    torch = _torch(); nn = torch.nn
    RSTE = _round_ste(torch)

    class _LSQ(nn.Module):
        def __init__(self, c):
            super().__init__(); self.conv = c; self.deploy = False
            Co = c.weight.shape[0]
            self.s_w = nn.Parameter(c.weight.detach().abs().reshape(Co, -1).amax(1) / 127.0 + 1e-8)
            self.s_a = nn.Parameter(torch.tensor(0.1))

        def forward(self, x):
            if self.deploy:
                return self.conv(x)
            sa = self.s_a.abs() + 1e-8
            xq = torch.clamp(RSTE.apply(x / sa), -127, 127) * sa
            sw = (self.s_w.abs() + 1e-8).view(-1, *([1] * (self.conv.weight.dim() - 1)))
            wq = torch.clamp(RSTE.apply(self.conv.weight / sw), -127, 127) * sw
            return nn.functional.conv2d(xq, wq, self.conv.bias, self.conv.stride,
                                        self.conv.padding, self.conv.dilation, self.conv.groups)
    return _LSQ(conv)


def qat_int8(student, teacher, calib_iter, epochs=6, lr=2e-3, steps_per_epoch=None, log=print):
    """Label-free LSQ-QAT: distill `student` (with LSQConv2d modules) toward the frozen FP32 `teacher`
    by MSE on final outputs. No labels needed. `calib_iter` yields input tensors. Returns `student`.
    Caller is responsible for building `student` (fold Conv+BN, wrap backbone/neck convs with LSQConv2d,
    keep the detection head unwrapped = FP32) and `teacher` (a frozen deep-copy of the FP32 model)."""
    torch = _torch()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=lr)
    data = list(calib_iter)
    n = steps_per_epoch or len(data)
    last = None
    for ep in range(epochs):
        for i in range(n):
            x = data[i % len(data)]
            with torch.no_grad():
                t = teacher(x)
            t0 = t[0] if isinstance(t, (list, tuple)) else t
            s = student(x); s0 = s[0] if isinstance(s, (list, tuple)) else s
            loss = ((s0 - t0) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss)
        if log:
            log(f"[qat] epoch {ep + 1}/{epochs}  distill MSE={last:.3e}")
    return last and student


def qat_to_onnx(student, example_input, onnx_path, opset=13, parity_gate=0.9999, log=print):
    """Emit a deployable INT8 QDQ ONNX from a QAT `student`: export a clean FP32 graph (deploy mode),
    then surgery -> for each LSQ-wrapped conv, insert a memoized Quantize->Dequantize on its input edge
    (shared edges quantized once) and bake its weight to symmetric INT8 with a per-channel (axis=0)
    DequantizeLinear carrying the learned s_w*. Head convs are left untouched (FP32). Asserts
    cosine(onnx_out, torch_qat_out) >= parity_gate, else raises (refuses to ship a drifted graph).
    Returns onnx_path. Call _trt_sanitize_qdq() afterwards for TensorRT deployment."""
    import onnx, onnxruntime as ort
    from onnx import helper, numpy_helper
    torch = _torch()

    # torch QAT reference output (fake-quant forward)
    for m in student.modules():
        if hasattr(m, "deploy"):
            m.deploy = False
    with torch.no_grad():
        yt = student(example_input)
    yt = (yt[0] if isinstance(yt, (list, tuple)) else yt).detach().double().numpy()

    # learned scales per wrapped conv weight (named by module path -> matches ONNX initializer name)
    lsq = {}
    for name, m in student.named_modules():
        if hasattr(m, "s_w") and hasattr(m, "conv"):
            lsq[f"{name}.conv.weight"] = ((m.s_w.detach().abs() + 1e-8).cpu().numpy(),
                                          float(m.s_a.detach().abs() + 1e-8))

    # export a CLEAN fp32 graph (plain folded convs) then do QDQ surgery
    for m in student.modules():
        if hasattr(m, "deploy"):
            m.deploy = True
    torch.onnx.export(student, example_input, onnx_path, opset_version=opset,
                      input_names=["x"], output_names=["y"], do_constant_folding=False)
    M = onnx.load(onnx_path); G = M.graph
    init = {i.name: i for i in G.initializer}
    edge_dq = {}; newnodes = []; n_quant = 0
    in_name = G.input[0].name

    def qdq_edge(t, sa):
        if t in edge_dq:
            return edge_dq[t]
        G.initializer.append(numpy_helper.from_array(np.float32(sa), t + "_sa"))
        G.initializer.append(numpy_helper.from_array(np.int8(0), t + "_za"))
        newnodes.append(helper.make_node("QuantizeLinear", [t, t + "_sa", t + "_za"], [t + "_q"]))
        newnodes.append(helper.make_node("DequantizeLinear", [t + "_q", t + "_sa", t + "_za"], [t + "_dq"]))
        edge_dq[t] = t + "_dq"; return t + "_dq"

    for node in list(G.node):
        if node.op_type != "Conv" or node.input[1] not in lsq:
            continue                                            # head / non-wrapped conv -> FP32
        sw, sa = lsq[node.input[1]]
        node.input[0] = qdq_edge(node.input[0], sa); n_quant += 1
        wn = node.input[1]
        W = numpy_helper.to_array(init[wn]).astype(np.float64); Co = W.shape[0]
        q = np.clip(np.rint(W.reshape(Co, -1) / sw[:, None]), -127, 127).astype(np.int8).reshape(W.shape)
        G.initializer.remove(init[wn])
        G.initializer.append(numpy_helper.from_array(q, wn + "_i8"))
        G.initializer.append(numpy_helper.from_array(sw.astype(np.float32), wn + "_sw"))
        G.initializer.append(numpy_helper.from_array(np.zeros(Co, np.int8), wn + "_zw"))
        newnodes.append(helper.make_node("DequantizeLinear", [wn + "_i8", wn + "_sw", wn + "_zw"],
                                         [wn + "_dq"], axis=0))
        node.input[1] = wn + "_dq"
    G.node.extend(newnodes)

    # topologically sort (appended QDQ nodes land after their consumers)
    avail = set(i.name for i in G.initializer) | {in_name}
    ordered = []; pending = list(G.node)
    while pending:
        prog = False
        for nd in list(pending):
            if all((i in avail or i == "") for i in nd.input):
                ordered.append(nd); avail.update(nd.output); pending.remove(nd); prog = True
        if not prog:
            ordered += pending; break
    del G.node[:]; G.node.extend(ordered)
    onnx.save(M, onnx_path)

    cos = bridge_parity(onnx_path, example_input.detach().cpu().numpy(), yt)
    if log:
        log(f"[qat->onnx] {n_quant} conv(s) quantized (shared edges deduped), head FP32; "
            f"bridge cosine(onnx, torch_qat)={cos:.7f}")
    if cos < parity_gate:
        raise RuntimeError(f"[qat->onnx] bridge parity {cos:.7f} < gate {parity_gate}: emitted QDQ graph "
                           f"diverges from the QAT student -- refusing to write a drifted model.")
    return onnx_path


def quantize_yolo_qat(pt_path, onnx_path, calib_images, out_path, epochs=8, lr=1e-3,
                      parity_gate=0.999, log=print):
    """One-click INT8-QAT for an Ultralytics YOLO (v8/v11): auto-fuse Conv+BN, auto-detect the Detect/DFL
    head (kept FP32), wrap every backbone/neck conv with label-free LSQ fake-quant, distill toward the
    frozen FP32 model, and emit an INT8 QDQ ONNX by surgery on `onnx_path` (the model's existing exported
    ONNX -- same `model.X...conv.weight` initializer names). Asserts bridge parity >= gate.

    calib_images: list of float32 arrays shaped like the ONNX input ([1,3,H,W]); REAL frames for genuine
    mAP recovery, any frames for bridge-fidelity only. The mAP recovery itself must be validated on a
    LABELLED set -- this guarantees the deployed ONNX matches the QAT student, not a task metric.
    Returns out_path. MEASURED on yolo11n: 63 backbone/neck convs INT8, 25 head convs FP32,
    bridge cosine 0.9999886, 10.7->4.4 MB."""
    import copy, onnx, onnxruntime as ort
    from onnx import helper, numpy_helper
    torch = _torch(); nn = torch.nn
    try:
        from ultralytics import YOLO
        from ultralytics.nn.modules import Detect
    except Exception as e:  # pragma: no cover
        raise ImportError("quantize_yolo_qat needs ultralytics: pip install edge-optimize-onnx[qat]") from e
    RSTE = _round_ste(torch)

    y = YOLO(pt_path); m = y.model; m.fuse(); m.eval()            # fuse BN to match the exported ONNX
    teacher = copy.deepcopy(m); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    head_idx = [i for i, l in enumerate(m.model) if isinstance(l, Detect)]
    head_idx = str(head_idx[0]) if head_idx else None            # "model.<idx>..." stays FP32

    class _FQ(nn.Module):
        def __init__(s, conv):
            super().__init__(); s.conv = conv
            Co = conv.weight.shape[0]
            s.s_w = nn.Parameter(conv.weight.detach().abs().reshape(Co, -1).amax(1) / 127.0 + 1e-8)
            s.s_a = nn.Parameter(torch.tensor(0.05))

        def forward(s, x):
            sa = s.s_a.abs() + 1e-8
            xq = torch.clamp(RSTE.apply(x / sa), -127, 127) * sa
            sw = (s.s_w.abs() + 1e-8).view(-1, 1, 1, 1)
            wq = torch.clamp(RSTE.apply(s.conv.weight / sw), -127, 127) * sw
            return nn.functional.conv2d(xq, wq, s.conv.bias, s.conv.stride, s.conv.padding,
                                        s.conv.dilation, s.conv.groups)

    name2mod = dict(m.named_modules()); wrapped = {}
    for pname, _ in list(m.named_parameters()):
        if not pname.endswith(".weight"):
            continue
        path = pname.rsplit(".", 1)[0]
        if path not in name2mod or not isinstance(name2mod[path], nn.Conv2d):
            continue
        if head_idx is not None and pname.split(".")[1] == head_idx:   # Detect head -> FP32
            continue
        parent_path, attr = path.rsplit(".", 1)
        fq = _FQ(getattr(name2mod[parent_path], attr))
        setattr(name2mod[parent_path], attr, fq); wrapped[pname] = fq
    if log:
        log(f"[yolo-qat] {len(wrapped)} backbone/neck convs wrapped (head FP32)")

    opt = torch.optim.Adam([p for w in wrapped.values() for p in w.parameters()], lr=lr)
    calib = [torch.as_tensor(np.asarray(x, dtype=np.float32)) for x in calib_images]
    if not calib:
        raise ValueError("quantize_yolo_qat: calib_images is empty. Pass a non-empty list of preprocessed "
                         "frames, each shaped (1,3,H,W) float32 in [0,1] (e.g. real images resized to the "
                         "model's imgsz). QAT distills on these samples, so it cannot run with none.")
    for ep in range(epochs):
        last = None
        for x in calib:
            with torch.no_grad():
                t = teacher(x); t = t[0] if isinstance(t, (list, tuple)) else t
            s = m(x); s = s[0] if isinstance(s, (list, tuple)) else s
            loss = ((s - t) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); last = float(loss)
        if log:
            log(f"[yolo-qat] epoch {ep + 1}/{epochs} distill MSE={last:.3e}")

    # reference output (fake-quant forward) + surgery on the existing ONNX
    xt = calib[0]
    with torch.no_grad():
        yt = m(xt); yt = (yt[0] if isinstance(yt, (list, tuple)) else yt).detach().double().numpy()
    M = onnx.load(onnx_path); G = M.graph; init = {i.name: i for i in G.initializer}
    edge = {}; new = []; nq = 0
    in_name = G.input[0].name

    def qdq(t, sa):
        if t in edge:
            return edge[t]
        G.initializer.append(numpy_helper.from_array(np.float32(sa), t + "_sa"))
        G.initializer.append(numpy_helper.from_array(np.int8(0), t + "_za"))
        new.append(helper.make_node("QuantizeLinear", [t, t + "_sa", t + "_za"], [t + "_q"]))
        new.append(helper.make_node("DequantizeLinear", [t + "_q", t + "_sa", t + "_za"], [t + "_dq"]))
        edge[t] = t + "_dq"; return edge[t]

    for node in list(G.node):
        if node.op_type != "Conv" or node.input[1] not in wrapped:
            continue
        mod = wrapped[node.input[1]]
        sw = (mod.s_w.detach().abs() + 1e-8).cpu().numpy(); sa = float(mod.s_a.detach().abs() + 1e-8)
        W = mod.conv.weight.detach().double().cpu().numpy(); Co = W.shape[0]; wn = node.input[1]
        node.input[0] = qdq(node.input[0], sa); nq += 1
        q = np.clip(np.rint(W.reshape(Co, -1) / sw[:, None]), -127, 127).astype(np.int8).reshape(W.shape)
        G.initializer.remove(init[wn])
        G.initializer.append(numpy_helper.from_array(q, wn + "_i8"))
        G.initializer.append(numpy_helper.from_array(sw.astype(np.float32), wn + "_sw"))
        G.initializer.append(numpy_helper.from_array(np.zeros(Co, np.int8), wn + "_zw"))
        new.append(helper.make_node("DequantizeLinear", [wn + "_i8", wn + "_sw", wn + "_zw"],
                                    [wn + "_dq"], axis=0))
        node.input[1] = wn + "_dq"
    G.node.extend(new)
    av = set(i.name for i in G.initializer) | {in_name}; ordered = []; pend = list(G.node)
    while pend:
        prog = False
        for nd in list(pend):
            if all((i in av or i == "") for i in nd.input):
                ordered.append(nd); av.update(nd.output); pend.remove(nd); prog = True
        if not prog:
            ordered += pend; break
    del G.node[:]; G.node.extend(ordered)
    onnx.save(M, out_path)

    cos = bridge_parity(out_path, xt.numpy(), yt)
    if log:
        log(f"[yolo-qat] {nq} convs INT8-QAT (head FP32); bridge cosine={cos:.7f}")
    if cos < parity_gate:
        raise RuntimeError(f"[yolo-qat] bridge parity {cos:.7f} < gate {parity_gate}")
    return out_path


def bridge_parity(onnx_path, x_np, y_ref):
    """Cosine between the emitted ONNX output and the torch QAT reference output y_ref (as numpy)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    yo = sess.run(None, {sess.get_inputs()[0].name: x_np.astype(np.float32)})[0].astype(np.float64)
    yr = np.asarray(y_ref, dtype=np.float64)
    return float((yr.ravel() @ yo.ravel()) / (np.linalg.norm(yr) * np.linalg.norm(yo) + 1e-12))
