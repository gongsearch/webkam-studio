# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fine-tune PP-HumanSeg v2 on your own room and chair (step 2 of 2).

Needs PyTorch (CPU is enough: the model is small) in a separate Python 3.12 environment:

    python3.12 -m venv /tmp/ft && /tmp/ft/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
    /tmp/ft/bin/pip install onnx2torch "onnx<1.18" onnxruntime opencv-python-headless numpy
    nice /tmp/ft/bin/python tools/finetune_pphumanseg.py

Reads backgrounds/training/dataset.npz (tools/make_training_set.py) and the converted model
models/pphumansegv2_portrait_256x144.onnx, writes models/pphumansegv2_portrait_256x144_tuned.onnx
(use it with --model pphumanseg-tuned).

Training: cross-entropy on the labelled pixels; on the "unsure" pixels the model is held to the
original model's answer (so it keeps what it already did well); BatchNorm statistics stay frozen
(the data comes from one room); about a third of the samples paste you in front of the empty
chair / empty room. The original model is evaluated first, so every report compares against it.
"""
import argparse
import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
SIZE = (256, 144)


# ---- ONNX -> PyTorch -------------------------------------------------------------------------

def load_torch(path):
    """paddle2onnx output -> trainable PyTorch module (weights as initializers, explicit pads)."""
    import onnx
    import onnx2torch
    from onnx import helper, shape_inference

    m = onnx.load(str(path))
    g = m.graph
    keep = []
    for n in g.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].name == "value":
            t = n.attribute[0].t
            t.name = n.output[0]
            g.initializer.append(t)
        else:
            keep.append(n)
    del g.node[:]
    g.node.extend(keep)

    m = shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    inits = {t.name: list(t.dims) for t in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type not in ("Conv", "AveragePool", "MaxPool"):
            continue
        at = {a.name: a for a in n.attribute}
        mode = at["auto_pad"].s.decode() if "auto_pad" in at else "NOTSET"
        if mode in ("NOTSET", "VALID"):
            continue
        ins = shapes[n.input[0]][2:]
        k = list(at["kernel_shape"].ints) if "kernel_shape" in at else inits[n.input[1]][2:]
        s = list(at["strides"].ints) if "strides" in at else [1] * len(k)
        d = list(at["dilations"].ints) if "dilations" in at else [1] * len(k)
        begin, end = [], []
        for i, kk, ss, dd in zip(ins, k, s, d):
            tot = max((math.ceil(i / ss) - 1) * ss + (kk - 1) * dd + 1 - i, 0)
            small = tot // 2
            b, e = (small, tot - small) if mode == "SAME_UPPER" else (tot - small, small)
            begin.append(b)
            end.append(e)
        rest = [a for a in n.attribute if a.name not in ("auto_pad", "pads")]
        del n.attribute[:]
        n.attribute.extend(rest + [helper.make_attribute("pads", begin + end)])
    return onnx2torch.convert(m)


def forward(net, x):
    out = net(x)
    return out[0] if isinstance(out, (list, tuple)) else out      # softmax (N, 2, H, W)


def freeze_bn(net):
    for mod in net.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


# ---- data ------------------------------------------------------------------------------------

def to_input(bgr):
    """Exactly what the service feeds the model: blur (sigma 1 at work size), shrink, normalise."""
    small = cv2.GaussianBlur(bgr, (0, 0), 1.0)
    small = cv2.resize(small, SIZE, interpolation=cv2.INTER_AREA)
    return (small[..., ::-1].astype(np.float32) - 127.5) / 127.5          # RGB, [-1, 1]


def to_label(lab):
    return cv2.resize(lab, SIZE, interpolation=cv2.INTER_NEAREST)


def augment(img, lab, rng):
    h, w = lab.shape
    if rng.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    # zoom in up to 15% and shift (the desk height moves the view)
    s = rng.uniform(1.0, 1.15)
    tx, ty = rng.uniform(-0.04, 0.04) * w, rng.uniform(-0.06, 0.06) * h
    M = np.float32([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]])
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    lab = cv2.warpAffine(np.ascontiguousarray(lab), M, (w, h), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    # light: brightness, contrast, colour temperature, gamma, sensor noise
    f = img.astype(np.float32)
    f = f * rng.uniform(0.7, 1.3) * rng.uniform(0.92, 1.08, 3)
    f = (f - f.mean()) * rng.uniform(0.8, 1.2) + f.mean()
    f = 255 * (np.clip(f, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    f += rng.normal(0, rng.uniform(0, 4), f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), lab


def composite(person, plab, back, rng):
    """Paste the labelled person in front of an empty-chair / empty-room frame."""
    core = (plab == 1).astype(np.uint8)
    reach = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    alpha = cv2.GaussianBlur(reach.astype(np.float32), (0, 0), 1.5)[..., None]
    img = (person * alpha + back * (1 - alpha)).astype(np.uint8)
    lab = np.full(plab.shape, 255, np.uint8)
    lab[alpha[..., 0] < 0.02] = 0
    lab[core.astype(bool) & (alpha[..., 0] > 0.98)] = 1
    return img, lab


class Data:
    def __init__(self, path, seed=0):
        d = np.load(path)
        self.x, self.y, self.clip, self.test = d["x"], d["y"], d["clip"], d["test"]
        self.kind = np.array([c.split("_")[0] if not c.startswith("desk") else "sweep" for c in self.clip])
        self.rng = np.random.default_rng(seed)
        tr = ~self.test
        self.person = np.where(tr & (self.kind == "person"))[0]
        self.empty = np.where(tr & (self.kind != "person"))[0]
        self.chair = np.where(tr & (self.kind == "chair"))[0]
        self.all = np.where(tr)[0]

    def batch(self, n):
        xs, ys = [], []
        for _ in range(n):
            r = self.rng.random()
            if r < 0.3 and len(self.person) and len(self.empty):
                back = self.chair if len(self.chair) and self.rng.random() < 0.7 else self.empty
                i, j = self.rng.choice(self.person), self.rng.choice(back)
                img, lab = composite(self.x[i], self.y[i], self.x[j], self.rng)
            else:
                # half the real samples are you, the rest empty chair / room
                pool = self.person if r < 0.65 and len(self.person) else self.all
                i = self.rng.choice(pool)
                img, lab = self.x[i], self.y[i]
            img, lab = augment(img, lab, self.rng)
            xs.append(to_input(img))
            ys.append(to_label(lab))
        x = torch.from_numpy(np.stack(xs).transpose(0, 3, 1, 2).copy())
        return x, torch.from_numpy(np.stack(ys).astype(np.int64))

    def test_set(self, kind):
        idx = np.where(self.test & (self.kind == kind))[0]
        if not len(idx):
            return None
        x = torch.from_numpy(np.stack([to_input(self.x[i]) for i in idx]).transpose(0, 3, 1, 2).copy())
        return x, torch.from_numpy(np.stack([to_label(self.y[i]) for i in idx]).astype(np.int64))


# ---- training --------------------------------------------------------------------------------

@torch.no_grad()
def predict(net, x):
    net.eval()
    return torch.cat([forward(net, x[i:i + 16])[:, 1] for i in range(0, len(x), 16)])


@torch.no_grad()
def evaluate(net, data, ref):
    """On the test frames: 'mistaken' = background the ORIGINAL model called person (mostly the
    chair) that this model still calls person; 'kept' = how much of you is kept."""
    res = {}
    for kind in ("person", "chair", "sweep"):
        t = data.test_set(kind)
        if t is None:
            continue
        x, y = t
        p = predict(net, x)
        hard, fg = (y == 0) & (ref[kind] > 0.5), y == 1
        if hard.any():
            res[f"{kind}: mistaken"] = float(p[hard].mean()) * 100
        if fg.any():
            res[f"{kind}: kept"] = float(p[fg].mean()) * 100
    return res


def show(tag, res):
    print(f"{tag:>14s}  " + "  ".join(f"{k} {v:5.1f}%" for k, v in res.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "backgrounds" / "training" / "dataset.npz")
    ap.add_argument("--base", type=Path, default=HERE / "models" / "pphumansegv2_portrait_256x144.onnx")
    ap.add_argument("--out", type=Path, default=HERE / "models" / "pphumansegv2_portrait_256x144_tuned.onnx")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--keep", type=float, default=0.5, help="weight: stay with the original on unsure pixels")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    data = Data(args.data)
    print(f"training: {len(data.person)} frames with you, {len(data.chair)} empty chair, "
          f"{len(data.empty) - len(data.chair)} empty room; test: {int(data.test.sum())} frames", flush=True)
    net = load_torch(args.base)
    orig = copy.deepcopy(net).eval()
    for p in orig.parameters():
        p.requires_grad_(False)
    ref = {k: predict(orig, t[0]) for k in ("person", "chair", "sweep") if (t := data.test_set(k))}
    show("original", evaluate(net, data, ref))

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    best, t0 = None, time.time()
    for step in range(1, args.steps + 1):
        net.train()
        freeze_bn(net)
        x, y = data.batch(args.batch)
        p = forward(net, x).clamp(1e-6, 1 - 1e-6)
        logp = torch.log(p)
        known = y != 255
        loss = F.nll_loss(logp, y, ignore_index=255) if known.any() else p.sum() * 0
        unsure = ~known
        if args.keep and unsure.any():
            with torch.no_grad():
                q = forward(orig, x).clamp(1e-6, 1 - 1e-6)
            kl = (q * (torch.log(q) - logp)).sum(1)
            loss = loss + args.keep * kl[unsure].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}/{args.steps}  loss {loss.item():.4f}  "
                  f"{el / step * 1000:.0f} ms/step, {el / step * (args.steps - step) / 60:.1f} min left", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            res = evaluate(net, data, ref)
            show(f"step {step}", res)
            # keep the checkpoint that removes most of the chair without losing you
            score = sum(v for k, v in res.items() if "mistaken" in k) \
                - 2 * sum(100 - v for k, v in res.items() if "kept" in k)
            if best is None or score < best[0]:
                best = (score, step, copy.deepcopy(net.state_dict()))

    print(f"best: step {best[1]}")
    net.load_state_dict(best[2])
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 3, SIZE[1], SIZE[0]), str(args.out), opset_version=11,
                      input_names=["x"], output_names=["prob"], dynamo=False)
    # the exported file must give what the PyTorch model gives
    import onnxruntime as ort
    x, _ = data.batch(2)
    o = ort.InferenceSession(str(args.out)).run(None, {"x": x[:1].numpy()})[0]
    with torch.no_grad():
        diff = float(np.abs(o - forward(net, x[:1]).numpy()).max())
    print(f"written {args.out} (export check: max diff {diff:.2e})")


if __name__ == "__main__":
    main()
