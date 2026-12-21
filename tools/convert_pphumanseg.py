# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Convert PaddleSeg's PP-HumanSeg v2 portrait model (Apache-2.0) to ONNX for WebKam Studio.

PaddleSeg publishes the model only in Paddle's own format, and paddle2onnx cannot convert its
adaptive pooling layers while the input size is dynamic. So: run the model once in Paddle with
a 256x144 input, write every tensor's real shape into the program, save it, then convert.

Needs a separate Python 3.12 environment (paddle and onnx have no wheels for newer Pythons):

    python3.12 -m venv /tmp/p2o && /tmp/p2o/bin/pip install paddlepaddle "paddle2onnx==1.2.11" "onnx<1.17"
    FLAGS_enable_pir_api=0 /tmp/p2o/bin/python tools/convert_pphumanseg.py

Result: models/pphumansegv2_portrait_256x144.onnx (WebKam Studio checks its sha256).
"""
import io
import os
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import paddle

URL = ("https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/"
       "portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip")
NAME = "portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax"
W, H = 256, 144
OUT = Path(__file__).resolve().parent.parent / "models" / "pphumansegv2_portrait_256x144.onnx"


def main():
    if os.environ.get("FLAGS_enable_pir_api") != "0":
        sys.exit("run with FLAGS_enable_pir_api=0 (the model uses Paddle's legacy program format)")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("downloading", URL)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=60).read())).extractall(tmp / "src")

        paddle.enable_static()
        exe = paddle.static.Executor(paddle.CPUPlace())
        prog, feeds, fetches = paddle.static.load_inference_model(str(tmp / "src" / NAME / "model"), exe)
        blk = prog.global_block()
        names = [n for n, v in blk.vars.items()
                 if not v.persistable and n not in ("feed", "fetch")
                 and v.type == paddle.framework.core.VarDesc.VarType.LOD_TENSOR]
        outs = exe.run(prog, feed={feeds[0]: np.zeros((1, 3, H, W), np.float32)},
                       fetch_list=names, return_numpy=False)
        for n, o in zip(names, outs):
            try:
                blk.var(n).desc.set_shape(list(np.array(o).shape))
            except Exception:
                pass
        blk.var(feeds[0]).desc.set_shape([1, 3, H, W])
        paddle.static.save_inference_model(str(tmp / "fixed" / "model"), [blk.var(feeds[0])], fetches, exe,
                                           program=prog)

        OUT.parent.mkdir(exist_ok=True)
        p2o = Path(sys.executable).with_name("paddle2onnx")
        subprocess.run([str(p2o), "--model_dir", str(tmp / "fixed"), "--model_filename", "model.pdmodel",
                        "--params_filename", "model.pdiparams", "--save_file", str(OUT),
                        "--opset_version", "11"], check=True)
    print("written", OUT)


if __name__ == "__main__":
    main()
