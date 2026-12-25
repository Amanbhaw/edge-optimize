# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved. Dual-licensed: AGPL-3.0 OR commercial.
"""QAT->ONNX bridge tests. Skipped when torch is not installed (the [qat] extra)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import edge_optimize as eo


def test_round_half_to_even_vs_away():
    """ONNX QuantizeLinear / torch.round use round-half-to-even; round-half-away (C roundf) diverges."""
    ties = np.array([0.5, 1.5, 2.5, 3.5, -0.5, -2.5])
    even = np.rint(ties)
    away = np.sign(ties) * np.floor(np.abs(ties) + 0.5)
    assert (even != away).sum() == 4                 # 4/6 ties differ -> must use rint/nearbyint


def test_conv_bn_fold_parity():
    """Folding BatchNorm into Conv reproduces Conv+BN output exactly."""
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(8); bn.running_var.data = torch.rand(8) * 0.5 + 0.3
    bn.weight.data = torch.rand(8) + 0.5; bn.bias.data = torch.randn(8) * 0.1
    bn.eval()
    fc = eo.fold_conv_bn(conv, bn)
    x = torch.randn(1, 3, 16, 16)
    ref = bn(conv(x)); got = fc(x)
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()
    assert cos > 0.99999


def _multi_conv_net():
    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1 = nn.Conv2d(3, 8, 3, padding=1, bias=False); s.b1 = nn.BatchNorm2d(8)
            s.c2 = nn.Conv2d(8, 8, 3, padding=1, bias=False); s.b2 = nn.BatchNorm2d(8)
            s.c3 = nn.Conv2d(8, 8, 3, padding=1, bias=False); s.b3 = nn.BatchNorm2d(8)
            s.head = nn.Conv2d(16, 4, 1)
            for m in s.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.running_var.data = torch.rand(m.num_features) * 0.5 + 0.3
                    m.weight.data = torch.rand(m.num_features) + 0.5

        def forward(s, x):
            a = torch.relu(s.b1(s.c1(x)))
            return s.head(torch.cat([s.b2(s.c2(a)), s.b3(s.c3(a))], 1))
    return Net().eval()


def test_full_graph_bridge_parity_and_dedup(tmp_path):
    """Full QAT->ONNX: BN fold + shared-edge dedup + FP32 head + bridge cosine >= 0.9999."""
    import copy, onnx
    torch.manual_seed(0)
    base = _multi_conv_net()
    teacher = copy.deepcopy(base)

    class QNet(nn.Module):
        def __init__(s, b):
            super().__init__()
            s.q1 = eo.LSQConv2d(eo.fold_conv_bn(b.c1, b.b1))
            s.q2 = eo.LSQConv2d(eo.fold_conv_bn(b.c2, b.b2))
            s.q3 = eo.LSQConv2d(eo.fold_conv_bn(b.c3, b.b3))
            s.head = copy.deepcopy(b.head)               # FP32

        def forward(s, x):
            a = torch.relu(s.q1(x))
            return s.head(torch.cat([s.q2(a), s.q3(a)], 1))
    stu = QNet(base)

    calib = [torch.randn(4, 3, 16, 16) for _ in range(8)]
    eo.qat_int8(stu, teacher, calib, epochs=4, lr=2e-3, log=None)

    out = str(tmp_path / "q.onnx")
    xt = torch.randn(1, 3, 16, 16)
    eo.qat_to_onnx(stu, xt, out, parity_gate=0.9999, log=None)   # raises if cosine < gate

    M = onnx.load(out)
    nq = sum(1 for n in M.graph.node if n.op_type == "QuantizeLinear")
    assert nq == 2                                               # 3 convs, c2&c3 share edge -> 2 (deduped)
    # head conv weight must remain a raw FP32 initializer (never baked to int8 / DQ)
    head_conv = [n for n in M.graph.node if n.op_type == "Conv" and n.input[1].endswith("head.weight")]
    assert head_conv and not head_conv[0].input[1].endswith("_dq")
