#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert Robust Video Matting (MobileNetV3, ONNX) to ncnn for the Vulkan GPU path.

The ONNX model has a dynamic size and a `downsample_ratio` input; ncnn wants a static graph.
This fixes the input to 512x288 at ratio 0.6 (what WebKam Studio uses), simplifies the graph and runs
pnnx, which writes models/rvm_mobilenetv3_512x288.ncnn.{param,bin} (fp16 weights).

Needs a separate environment with the converters (they pull in PyTorch, ~2 GB):
    python -m venv /tmp/convenv && /tmp/convenv/bin/pip install onnx onnxsim onnxruntime pnnx numpy
    /tmp/convenv/bin/python tools/convert_rvm_ncnn.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxsim import simplify

HERE = Path(__file__).resolve().parent.parent
SRC = HERE / "models" / "rvm_mobilenetv3_fp32.onnx"      # webkam_studio.py downloads it (model "rvm")
W, H, RATIO = 512, 288, 0.6


def main():
    if not SRC.exists():
        sys.exit(f"{SRC} is missing - run WebKam Studio once with model = \"rvm\" to download it")
    s = ort.InferenceSession(str(SRC), providers=["CPUExecutionProvider"])
    zero = [np.zeros((1, 1, 1, 1), np.float32)] * 4
    outs = s.run(None, {"src": np.zeros((1, 3, H, W), np.float32), "r1i": zero[0], "r2i": zero[1], "r3i": zero[2],
                        "r4i": zero[3], "downsample_ratio": np.array([RATIO], np.float32)})
    rec_shapes = [o.shape for o in outs[2:]]
    m = onnx.load(str(SRC))
    g = m.graph
    g.input.remove(next(i for i in g.input if i.name == "downsample_ratio"))
    g.initializer.append(numpy_helper.from_array(np.array([RATIO], np.float32), "downsample_ratio"))
    dims = {"src": (1, 3, H, W), **{f"r{k + 1}i": rec_shapes[k] for k in range(4)}}
    for inp in g.input:
        for d, v in zip(inp.type.tensor_type.shape.dim, dims[inp.name]):
            d.ClearField("dim_param")
            d.dim_value = v
    m, ok = simplify(m)
    if not ok:
        sys.exit("onnxsim could not validate the simplified model")
    with tempfile.TemporaryDirectory() as tmp:
        static = Path(tmp) / "rvm_static.onnx"
        onnx.save(m, str(static))
        shape = ",".join(f"[{','.join(map(str, d))}]" for d in dims.values())
        pnnx = Path(sys.executable).parent / "pnnx"          # next to this Python (venv not activated)
        pnnx = str(pnnx) if pnnx.exists() else (shutil.which("pnnx") or "pnnx")
        subprocess.run([pnnx, str(static), f"inputshape={shape}"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        for ext in ("param", "bin"):
            dst = HERE / "models" / f"rvm_mobilenetv3_{W}x{H}.ncnn.{ext}"
            shutil.copy(Path(tmp) / f"rvm_static.ncnn.{ext}", dst)
            print("wrote", dst)
    print("recurrent state shapes:", rec_shapes)


if __name__ == "__main__":
    main()
