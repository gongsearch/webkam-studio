# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn recorded clips into a labelled training set for fine-tuning PP-HumanSeg (step 1 of 2).

Runs in WebKam Studio's own environment, because WebKam Studio's hybrid pipeline is the "teacher":

    .venv/bin/python tools/make_training_set.py            # all clips in backgrounds/training/

Clips (recorded with `webkam_studio.py capture-training chair|person`, plus the plate sweep video):

* backgrounds/sweeps/*.avi        empty room at every desk height   -> everything background
* backgrounds/training/chair_*    the empty chair, moved around      -> everything background;
                                  frames where someone is in view are skipped (+-1 s): either
                                  model sees a person (the multiclass model alone misses you when
                                  you are cut off by the frame edge; PP-HumanSeg sees ~0% on the
                                  empty chair)
* backgrounds/training/person_*   you in the chair                   -> per pixel:
      person      the hybrid (plates + AI + chair veto) is sure AND the multiclass model agrees
      background  the hybrid is sure it is background, OR the multiclass model is sure (= chair),
                  but the latter only in frames where the multiclass model sees you at all
      unsure      everything else, incl. a band along every edge: ignored by the training

Output: backgrounds/training/dataset.npz with frames at work size (sharp, as the camera saw them),
labels (0 bg, 1 person, 255 ignore), the clip name and a "test" flag (last 15% of each clip).
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import webkam_studio as sc  # noqa: E402

EDGE_SHARE = 0.12                   # empty-chair clips: left/right edges are not labelled
FACE_SKIN_HAIR = (1, 2, 3)          # multiclass classes: 0 bg, 1 hair, 2 body skin, 3 face, 4 clothes, 5 other


def multiclass(veto, small):
    """All six class probabilities of the multiclass model at the size of `small`."""
    x = cv2.cvtColor(cv2.resize(small, veto.size, interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    veto.it.set_tensor(veto.inp, x[None])
    veto.it.invoke()
    z = veto.it.get_tensor(veto.out)[0]
    e = np.exp(z - z.max(axis=2, keepdims=True))
    p = e / e.sum(axis=2, keepdims=True)
    return cv2.resize(p, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_LINEAR)


def frames(path, every):
    cap = cv2.VideoCapture(str(path))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            yield i, f
        i += 1


def empty_clip(path, every, ws, veto, net, check_person):
    """Background-only clip. Returns frames (and drops the ones where someone is in view)."""
    keep, seen = [], []
    for i, f in frames(path, every):
        small = cv2.resize(f, ws, interpolation=cv2.INTER_AREA)
        present = False
        if check_person:
            p = multiclass(veto, small)
            present = ((p[..., FACE_SKIN_HAIR].sum(axis=2) > 0.5).mean() > 0.002
                       or (net(cv2.GaussianBlur(small, (0, 0), 1.0)) > 0.5).mean() > 0.003)
        seen.append(present)
        keep.append(small)
    seen = np.array(seen)
    if check_person:
        # a margin around every frame with someone in view (walking in/out, a hand at the edge)
        pad = max(1, round(30 / every))
        seen = np.convolve(seen.astype(float), np.ones(2 * pad + 1), "same") > 0
    out = [k for k, s in zip(keep, seen) if not s]
    labels = [np.zeros(ws[::-1], np.uint8) for _ in out]
    if check_person:
        # a sliver of you at the left/right edge is seen by neither model: leave the edges out
        edge = round(ws[0] * EDGE_SHARE)
        for lab in labels:
            lab[:, :edge] = lab[:, -edge:] = 255
    return out, labels, int(seen.sum())


def person_clip(path, every, ws, a, veto):
    """You in the chair: labels from the hybrid pipeline plus the multiclass model."""
    with contextlib.redirect_stderr(io.StringIO()):
        seg = sc.make_segmenter(a)
    out, labels = [], []
    edge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for i, f in frames(path, 1):
        alpha = seg.process(f)      # every frame, so the pipeline's temporal state is right
        if i % every:
            continue
        small = cv2.resize(f, ws, interpolation=cv2.INTER_AREA)
        al = cv2.resize(alpha, ws, interpolation=cv2.INTER_AREA)
        p = multiclass(veto, small)
        bg_mc = p[..., 0]
        lab = np.full(ws[::-1], 255, np.uint8)
        lab[al < 0.1] = 0
        # the multiclass model may only overrule the hybrid (= take the chair out) if it sees you
        # in this frame at all; cut off by the frame edge it misses you completely
        sees_you = (p[..., FACE_SKIN_HAIR].sum(axis=2) > 0.5).mean() > 0.002
        fg = al > 0.9
        if sees_you and (bg_mc[fg] >= 0.9).mean() < 0.5:
            lab[bg_mc >= 0.9] = 0
        lab[fg & (bg_mc < 0.5)] = 1
        # no labels right at the person's outline: neither teacher is exact there
        edge = cv2.morphologyEx((al > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, edge_k) > 0
        lab[edge] = 255
        out.append(small)
        labels.append(lab)
    return out, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=HERE / "backgrounds")
    ap.add_argument("--out", type=Path, default=None, help="default: <dir>/training/dataset.npz")
    ap.add_argument("--every", type=int, default=3, help="use every n-th frame of person/chair clips")
    ap.add_argument("--sweep-every", type=int, default=10, help="every n-th frame of the sweep videos")
    ap.add_argument("--test-share", type=float, default=0.15, help="last part of each clip kept for testing")
    args = ap.parse_args()

    a = sc.parse_config(["run"])
    a.veto, a.veto_sync, a.segmenter = "multiclass", True, "hybrid"
    a.bg_dir = args.dir
    a.width, a.height = 1280, 720
    ws = (a.work_width, round(a.work_width * a.height / a.width))
    sc._VETO = None
    veto = sc.VetoNet(a, sync=True)
    net = sc.PersonNet("pphumanseg")

    clips = [(p, "sweep") for p in sorted((args.dir / "sweeps").glob("*.avi"))]
    clips += [(p, p.name.split("_")[0]) for p in sorted((args.dir / "training").glob("*.avi"))]
    if not any(k == "person" for _, k in clips):
        sys.exit("no person_*.avi in backgrounds/training - record one: webkam_studio.py capture-training person")

    X, Y, C, T = [], [], [], []
    for path, kind in clips:
        if kind == "sweep":
            x, y, skipped = empty_clip(path, args.sweep_every, ws, veto, net, False)
        elif kind == "chair":
            x, y, skipped = empty_clip(path, args.every, ws, veto, net, True)
        elif kind == "person":
            x, y = person_clip(path, args.every, ws, a, veto)
            skipped = 0
        else:
            continue
        n = len(x)
        test = np.arange(n) >= round(n * (1 - args.test_share))
        lab = np.stack(y) if y else np.zeros((0, *ws[::-1]), np.uint8)
        share = [(lab == v).mean() * 100 for v in (0, 1, 255)] if n else [0, 0, 0]
        print(f"{path.name:32s} {kind:6s} {n:5d} frames"
              f"{f' ({skipped} with someone in view skipped)' if skipped else ''}  "
              f"bg {share[0]:.0f}% person {share[1]:.0f}% unsure {share[2]:.0f}%", flush=True)
        X += x; Y += y; C += [path.stem] * n; T += list(test)

    out = args.out or args.dir / "training" / "dataset.npz"
    np.savez(out, x=np.stack(X), y=np.stack(Y), clip=np.array(C), test=np.array(T))
    print(f"{len(X)} frames -> {out}")


if __name__ == "__main__":
    main()
