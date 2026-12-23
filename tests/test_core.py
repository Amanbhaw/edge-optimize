# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Aman Bhawsar. All rights reserved. Dual-licensed: AGPL-3.0 OR commercial. See LICENSE.
"""Lightweight tests for edge-optimize: build tiny ONNX models in-process (no external files)."""
import os, numpy as np, onnx
from onnx import helper, TensorProto
import edge_optimize as eo


def _tiny_mlp(path):
    """input [1,8] -> Gemm(8x4) -> output [1,4] (classifier-shaped)."""
    W = helper.make_tensor("W", TensorProto.FLOAT, [8, 4], np.random.randn(8, 4).astype(np.float32).ravel())
    B = helper.make_tensor("B", TensorProto.FLOAT, [4], np.zeros(4, np.float32))
    node = helper.make_node("Gemm", ["X", "W", "B"], ["Y"])
    g = helper.make_graph([node], "g",
                          [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 8])],
                          [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])], [W, B])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.save(m, path)


def test_pure_helpers():
    assert eo._human(1500).endswith("K")
    assert eo._is_classifier_output(np.zeros((1, 10)))            # classifier logits
    assert not eo._is_classifier_output(np.zeros((1, 84, 8400)))  # YOLO-style -> not classifier
    assert eo._corr(np.arange(10.0), np.arange(10.0)) > 0.99


def test_audit_and_infer_shape(tmp_path):
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    a = eo.audit(p)
    assert a["params"] > 0 and "Gemm" in a["ops"]
    assert eo.infer_shape(p) == (1, 8)


def test_quantize_dynamic(tmp_path):
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    dst, method = eo.quantize(p)
    assert dst and os.path.exists(dst) and "INT8" in method


def test_benchmark_keys_and_top1(tmp_path):
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    dst, _ = eo.quantize(p)
    b = eo.benchmark(p, dst, (1, 8), n=5)
    for k in ("provider", "speedup", "signal_corr", "corr", "fp_p50", "q_p95", "on_real", "top1_agree"):
        assert k in b
    assert b["top1_agree"] is not None          # classifier-shaped output -> top-1 computed


def test_optimize_missing_file_is_clean():
    assert eo.optimize("/no/such/model.onnx") is None   # clean return, no traceback


def test_optimize_random_calib_is_unverified(tmp_path):
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    res = eo.optimize(p, report=False)      # no real calib -> random -> UNVERIFIED
    dst, b = res
    assert dst is None                      # not shippable without real calibration
    assert b["passed"] is False and "UNVERIFIED" in b["verdict"]


def test_head_nodes_default_six(tmp_path):
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    assert isinstance(eo.head_nodes(p, 6), list)
