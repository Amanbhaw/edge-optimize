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


def test_load_any_state_dict_clean_refuse(tmp_path):
    # regression: a weights-only state_dict .pt must give a clean 'state_dict' SystemExit,
    # not a cryptic KeyError 'model' leaking from the ultralytics export path.
    import pytest
    torch = pytest.importorskip("torch")
    from collections import OrderedDict
    p = str(tmp_path / "sd.pt")
    torch.save(OrderedDict([("layer.weight", torch.randn(4, 4))]), p)
    with pytest.raises(SystemExit) as ei:
        eo.load_any(p)
    assert "state_dict" in str(ei.value)


def test_cli_unsupported_format_exits_2(tmp_path):
    # regression: an unsupported input must exit 2 (not 1 from a leaked SystemExit string).
    import subprocess, sys
    bad = tmp_path / "x.txt"; bad.write_text("not a model")
    r = subprocess.run([sys.executable, "-m", "edge_optimize", str(bad), "--mode", "int8"],
                       capture_output=True, text=True)
    assert r.returncode == 2, f"expected exit 2, got {r.returncode}"


def test_cli_gate_fail_exits_3(tmp_path):
    # the full exit-code contract: real calib provided (on_real) + an impossible gate -> FAIL -> exit 3
    # (distinct from exit 4 UNVERIFIED, which is when no calib is given).
    import subprocess, sys
    p = str(tmp_path / "m.onnx"); _tiny_mlp(p)
    cdir = tmp_path / "calib"; cdir.mkdir()
    for i in range(3):
        np.save(str(cdir / f"c{i}.npy"), np.random.randn(1, 8).astype(np.float32))
    # gate 1.1 is physically unreachable (signal-corr <= 1.0), so the FAIL->exit-3 path fires
    # deterministically regardless of how clean int8 happens to be on this tiny model.
    r = subprocess.run([sys.executable, "-m", "edge_optimize", p, "--mode", "int8",
                        "--calib", str(cdir), "--gate", "1.1", "--no-report"],
                       capture_output=True, text=True)
    assert r.returncode == 3, f"expected exit 3 (gate FAIL), got {r.returncode}"


def test_hadamard_rotate_pair_fp_exact():
    """QuaRot adjacent-layer rotation must preserve FP32 output exactly and flatten outliers."""
    import numpy as np, edge_optimize as e
    rng = np.random.default_rng(7)
    d, k = 64, 128
    W1 = rng.standard_normal((d, k)).astype(np.float32) * 0.1
    W1[:, rng.choice(k, 3, replace=False)] *= 15          # intermediate outlier channels
    W2 = rng.standard_normal((k, d)).astype(np.float32) * 0.1
    x = (rng.standard_normal((8, d)) * 0.3).astype(np.float32)
    W1r, W2r = e.hadamard_rotate_pair(W1, W2)
    y = (x @ W1) @ W2
    yr = (x @ W1r) @ W2r
    cos = float(np.sum(y * yr) / (np.linalg.norm(y) * np.linalg.norm(yr)))
    assert cos > 0.999999, f"FP output not preserved: cos={cos}"
    assert np.abs(x @ W1r).max() < np.abs(x @ W1).max(), "rotation did not flatten outliers"
