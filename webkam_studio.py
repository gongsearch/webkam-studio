#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""
WebKam Studio - a PipeWire virtual camera that replaces the background.

The person is found by comparing each frame against previously captured "clean plate"
background photos (no person in view). Because the camera sits on a height-adjustable
desk, the view shifts when the desk moves. WebKam Studio therefore:

  * keeps several plates (e.g. one per desk memory preset: sitting, standing, ...),
  * picks the best-matching plate and aligns it to the live frame
    (phase correlation + ECC refinement, using only pixels currently believed to be background),
  * compensates exposure / white-balance drift with per-channel gains,
  * tolerates small misalignments (min/max neighbourhood comparison) and soft shadows,
  * cleans up the mask (morphology, connected components, hole filling, guided filter,
    temporal smoothing) and composites the person over a replacement image.

The result is published as a native PipeWire Video/Source node ("WebKam Studio") and, optionally,
written to a v4l2loopback device for apps that only speak V4L2.

Subcommands:
  calibrate         lock exposure / white balance (written to webkam-studio.toml)
  capture-bg NAME   capture a clean background plate (step out of view!)
  capture-sweep     record a video while the desk moves -> plates for every height
  build-plates VID  rebuild plates from a recorded sweep video
  run               run the virtual camera
  snapshot          process a single frame and write debug PNGs (for tuning)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import faulthandler
import os
import json
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import gi

import animated
import automation
import effects
import micmute
import recorder
import screencast
import studio

gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo  # noqa: E402

HERE = Path(__file__).resolve().parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
BG_EXT = IMG_EXT | {".gif"} | animated.VIDEO_EXT      # what can be a background
NOISE_SUFFIX = ".noise"          # plate "sit.png" may have "sit.noise.png" (per-pixel std * NOISE_SCALE)
NOISE_SCALE = 4.0
VIEWS = ["composite", "mask", "diff", "plate", "split"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------
# PipeWire helpers
# --------------------------------------------------------------------------------------------

def pw_objects() -> list[dict]:
    try:
        out = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=5).stdout
        return json.loads(out or "[]")
    except Exception:
        return []


def find_camera(exclude: str) -> str | None:
    """node.name of the first real camera (Video/Source with media.role=Camera)."""
    for o in pw_objects():
        p = (o.get("info") or {}).get("props") or {}
        if p.get("media.class") == "Video/Source" and p.get("node.name") != exclude \
                and p.get("media.role") == "Camera":
            return p.get("node.name")
    return None


def node_has_consumers(node_name: str) -> bool | None:
    """True if some link reads from our node; None if the node is not (yet) visible."""
    objs = pw_objects()
    node_id = None
    for o in objs:
        p = (o.get("info") or {}).get("props") or {}
        if o.get("type", "").endswith(":Node") and p.get("node.name") == node_name:
            node_id = o["id"]
            break
    if node_id is None:
        return None
    for o in objs:
        if o.get("type", "").endswith(":Link") and (o.get("info") or {}).get("output-node-id") == node_id:
            return True
    return False


def window_size(a):
    try:
        w, h = (int(x) for x in str(a.window_size).lower().split("x"))
        return max(320, w) // 2 * 2, max(180, h) // 2 * 2
    except ValueError:
        return 1920, 1080


class WindowOutput:
    """Frames for the tray's output window, in shared memory ($XDG_RUNTIME_DIR/webkam-studio-window,
    private to the user; else /dev/shm/webkam-studio-window-<uid>): a 32-byte header (magic 'SCW1',
    frame counter u64, width u32, height u32) and BGR pixels. The counter is 0 while a frame is
    being written (the tray skips it then). A new size makes a new file that replaces the old one,
    so a reader still mapping the old one is never cut short. Nothing is sent when nobody reads."""

    PATH = (Path(os.environ["XDG_RUNTIME_DIR"]) / "webkam-studio-window" if os.environ.get("XDG_RUNTIME_DIR")
            else Path("/dev/shm/webkam-studio-window-%d" % os.getuid()))

    def __init__(self):
        self.mm = None
        self.size = None
        self.seq = 0
        self.lock = threading.Lock()

    def write(self, img):
        with self.lock:
            self._write(img)

    def _write(self, img):
        import mmap
        h, w = img.shape[:2]
        if self.size != (w, h):
            if self.mm is not None:
                self.mm.close()
            import tempfile
            n = 32 + w * h * 3
            fd, tmp = tempfile.mkstemp(prefix=".webkam-studio-window-", dir=self.PATH.parent)   # (mode 0600)
            try:
                os.ftruncate(fd, n)
                self.mm = mmap.mmap(fd, n)
                os.replace(tmp, self.PATH)
            except BaseException:
                os.unlink(tmp)
                raise
            finally:
                os.close(fd)
            self.size = (w, h)
        self.mm[4:12] = b"\0" * 8                         # (being written)
        self.mm[32:] = np.ascontiguousarray(img).tobytes() if not img.flags.c_contiguous else memoryview(img).cast("B")
        self.seq += 1
        self.mm[0:20] = b"SCW1" + struct.pack("<QII", self.seq, w, h)


def consumer_apps(node_name: str) -> list[str]:
    """Names of the apps reading from our node (application.name, else the program)."""
    objs = pw_objects()
    ids = {o["id"] for o in objs if o.get("type", "").endswith(":Node")
           and ((o.get("info") or {}).get("props") or {}).get("node.name") == node_name}
    readers = {(o.get("info") or {}).get("input-node-id") for o in objs
               if o.get("type", "").endswith(":Link") and (o.get("info") or {}).get("output-node-id") in ids}
    names = set()
    for o in objs:
        if o.get("id") in readers:
            p = (o.get("info") or {}).get("props") or {}
            n = p.get("application.name") or p.get("application.process.binary") or p.get("node.name")
            if n:
                names.add(str(n))
    return sorted(names)


# --------------------------------------------------------------------------------------------
# GStreamer I/O
# --------------------------------------------------------------------------------------------

def default_v4l2_device() -> str:
    """First stable /dev/v4l/by-id capture node (index0), else /dev/video0."""
    byid = sorted(Path("/dev/v4l/by-id").glob("*-video-index0")) if Path("/dev/v4l/by-id").exists() else []
    return str(byid[0]) if byid else "/dev/video0"


class CameraMissing(RuntimeError):
    pass


def source_description(a) -> str:
    w, h, fps = a.width, a.height, a.fps
    if a.source:
        head = a.source
    elif a.input == "v4l2":
        # MJPEG gives full resolution at 30 fps on most UVC webcams
        dev = a.device or default_v4l2_device()
        head = (f"v4l2src device={dev} ! image/jpeg,width={w},height={h},framerate={fps}/1 "
                f"! jpegdec")
    else:
        # The PipeWire (libcamera) node offers the full resolutions only as MJPEG; uncompressed
        # YUY2 stops at 640x480 (USB bandwidth). Asking for raw 1280x720 never negotiates.
        target = a.camera or find_camera(exclude=a.node_name)
        if not target:
            # never let PipeWire choose: it may hand us our own virtual camera
            raise CameraMissing("no camera found - is it plugged in?")
        tgt = f" target-object={target}" if target else ""
        if a.pipewire_format == "mjpeg":
            head = f"pipewiresrc{tgt} ! image/jpeg,width={w},height={h} ! jpegdec"
        else:
            head = f"pipewiresrc{tgt} ! video/x-raw,width={a.capture_width},height={a.capture_height}"
    return (f"{head} ! videoconvert ! videoscale "
            f"! video/x-raw,format=BGR,width={w},height={h} "
            f"! appsink name=sink max-buffers=1 drop=true sync=false")


def sink_description(a) -> str:
    w, h, fps = a.width, a.height, a.fps
    props = (f'"props,media.class=(string)Video/Source,media.role=(string)Camera,'
             f'node.name=(string){a.node_name},node.description=(string)\\"{a.node_description}\\""')
    caps = f"video/x-raw,format=BGR,width={w},height={h},framerate={fps}/1"
    desc = (f"appsrc name=src is-live=true format=time do-timestamp=true caps={caps} "
            f"! videoconvert ! tee name=t "
            f"t. ! queue leaky=downstream max-size-buffers=2 ! videoconvert ! video/x-raw,format={a.out_format} "
            # without drop-allocation, videoconvert writes into pipewiresink's pool and the
            # stream stalls at a few fps
            f"! identity drop-allocation=true "
            f"! pipewiresink mode=provide sync=false client-name={a.node_name} stream-properties={props}")
    if a.v4l2_out:
        desc += (f" t. ! queue leaky=downstream max-size-buffers=2 ! videoconvert ! video/x-raw,format=YUY2 "
                 f"! v4l2sink device={a.v4l2_out} sync=false")
    return desc


def sample_to_bgr(sample, lut: np.ndarray | None = None) -> np.ndarray:
    caps = sample.get_caps()
    try:
        info = GstVideo.VideoInfo.new_from_caps(caps)
    except AttributeError:  # older bindings
        info = GstVideo.VideoInfo()
        info.from_caps(caps)
    buf = sample.get_buffer()
    ok, mi = buf.map(Gst.MapFlags.READ)
    if not ok:
        raise RuntimeError("cannot map buffer")
    try:
        w, h, stride = info.width, info.height, info.stride[0]
        arr = np.ndarray((h, w, 3), dtype=np.uint8, buffer=mi.data, strides=(stride, 3, 1))
        # (with a colour table the lookup makes the copy: no second pass over the frame)
        return arr.copy() if lut is None else cv2.LUT(arr, lut)
    finally:
        buf.unmap(mi)


def apply_camera_controls(dev: str, spec: str | dict, quiet: bool = False):
    """Set V4L2 controls one by one, in order (auto modes must be switched off before the
    manual values are accepted). spec: "name=value,name=value" or a dict."""
    items = list(spec.items()) if isinstance(spec, dict) else \
        [kv.split("=", 1) for kv in spec.replace(" ", "").split(",") if kv]
    for k, v in items:
        r = subprocess.run(["v4l2-ctl", "-d", dev, "-c", f"{k}={v}"], capture_output=True, text=True)
        if r.returncode != 0 and not quiet:
            log(f"camera control {k}={v} failed: {r.stderr.strip()}")


class Source:
    """Camera -> numpy frames. Can be stopped/started (camera LED off when idle)."""

    def __init__(self, a):
        self.a = a
        self.pipe = None
        self.sink = None

    def start(self):
        self._controls_pending = bool(self.a.camera_controls and not self.a.source)
        if self.a.input == "v4l2" and self._controls_pending:
            apply_camera_controls(self.a.device or default_v4l2_device(), self.a.camera_controls)
        desc = source_description(self.a)
        if desc != getattr(self, "_logged", None):     # retries (camera busy) stay quiet
            log("source:", desc)
            self._logged = desc
        self.pipe = Gst.parse_launch(desc)
        self.sink = self.pipe.get_by_name("sink")
        self.pipe.set_state(Gst.State.PLAYING)

    def stop(self):
        if self.pipe:
            self.pipe.set_state(Gst.State.NULL)
        self.pipe = self.sink = None

    @property
    def running(self):
        return self.pipe is not None

    def read(self, timeout_s=2.0) -> np.ndarray | None:
        check_bus(self.pipe, "source")
        sample = self.sink.emit("try-pull-sample", int(timeout_s * Gst.SECOND))
        if sample is None:
            return None
        frame = sample_to_bgr(sample, self._color_lut())
        if getattr(self, "_controls_pending", False):
            # again once streaming: libcamera (PipeWire input) switches auto exposure back on
            # when it starts a stream; values set after that stay
            self._controls_pending = False
            apply_camera_controls(self.a.device or default_v4l2_device(), self.a.camera_controls)
        elif self.a.camera_controls and not self.a.source and time.monotonic() - getattr(self, "_checked", 0) > 10:
            # libcamera resets the controls whenever another client starts a stream on the
            # camera (a browser, a second reader): check now and then, re-apply if changed
            self._checked = time.monotonic()
            threading.Thread(target=self._verify_controls, daemon=True).start()
        return frame

    def _verify_controls(self):
        dev = self.a.device or default_v4l2_device()
        want = dict(kv.split("=", 1) for kv in self.a.camera_controls.replace(" ", "").split(",") if kv)
        try:
            out = subprocess.run(["v4l2-ctl", "-d", dev, "-C", ",".join(want)], capture_output=True,
                                 text=True, timeout=5).stdout
        except Exception:
            return
        have = {}
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                have[k.strip()] = v.split()[0] if v.split() else ""
        changed = [k for k, v in want.items() if k in have and have[k] != v]
        if changed:
            log("camera controls were reset (" + ", ".join(changed) + ") - applying them again")
            apply_camera_controls(dev, self.a.camera_controls)

    def _color_lut(self):
        """Software white balance: fixed B,G,R gains (the camera's manual WB can't reach neutral)."""
        spec = self.a.color_gains
        if getattr(self, "_lut_spec", None) != spec:
            self._lut_spec, self._lut = spec, None
            if spec:
                g = [float(x) for x in spec.split(",")]
                ramp = np.arange(256, dtype=np.float32)
                self._lut = np.dstack([np.clip(ramp * gi, 0, 255) for gi in g]).astype(np.uint8)
        return self._lut


class Output:
    def __init__(self, a):
        desc = sink_description(a)
        log("output:", desc)
        self.pipe = Gst.parse_launch(desc)
        self.src = self.pipe.get_by_name("src")
        self.pipe.set_state(Gst.State.PLAYING)

    def push(self, frame: np.ndarray):
        check_bus(self.pipe, "output")
        self.src.emit("push-buffer", Gst.Buffer.new_wrapped(np.ascontiguousarray(frame).tobytes()))

    def close(self, timeout: float = 3.0) -> bool:
        """Stop the pipeline; False if it hangs (pipewiresink can block mid-negotiation)."""
        def _stop():
            self.src.emit("end-of-stream")
            self.pipe.set_state(Gst.State.NULL)
        t = threading.Thread(target=_stop, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            log("output pipeline did not stop within %.0fs" % timeout)
            return False
        return True


PWCAM_OUT = HERE / "pwcam-out"


def camera_modes(dev: str) -> list[tuple[int, int, int]]:
    """MJPEG modes (w, h, max fps) the webcam offers, from v4l2-ctl."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats-ext"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception:
        return []
    modes, cur, fmt = {}, None, None
    for line in out.splitlines():
        if m := re.search(r"'(\w+)'", line) if "[" in line and "]" in line else None:
            fmt = m.group(1)
        elif fmt == "MJPG" and (m := re.search(r"Size: Discrete (\d+)x(\d+)", line)):
            cur = (int(m.group(1)), int(m.group(2)))
        elif fmt == "MJPG" and cur and (m := re.search(r"\(([\d.]+) fps\)", line)):
            modes[cur] = max(modes.get(cur, 0), round(float(m.group(1))))
    return [(w, h, f) for (w, h), f in modes.items()]


def capture_size(out_w: int, out_h: int, a) -> tuple[int, int]:
    """Camera mode to capture for an output size: the smallest 16:9 mode that covers it, but
    never beyond --capture-max (on some cameras the larger modes see a wider field than the plates)."""
    mw, mh = a.capture_max
    cands = sorted((w, h) for w, h, _ in a.cam_modes if abs(w / h - 16 / 9) < 0.02 and a.work_width <= w <= mw and h <= mh) \
        or [(a.width, a.height)]
    for w, h in cands:
        if w >= out_w and h >= out_h:
            return w, h
    return cands[-1]


class PwcamOutput:
    """Virtual camera via the pwcam-out helper: offers every resolution in --modes, the
    application picks one (FORMAT events), frames are scaled to it here."""

    def __init__(self, a):
        modes = [f"{w}x{h}@{f}" for w, h, f in a.out_modes]
        log("output: pwcam-out", " ".join(modes))
        self.proc = subprocess.Popen([str(PWCAM_OUT), a.node_name, a.node_description, *modes],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        w, h, f = a.out_modes[0]
        self.mode, self.streaming, self.state = (w, h, f), False, "connecting"
        threading.Thread(target=self._events, daemon=True).start()

    def _events(self):
        for line in self.proc.stdout:
            parts = line.decode(errors="replace").split()
            if parts[:1] == ["FORMAT"] and len(parts) == 4:
                self.mode = tuple(int(x) for x in parts[1:])
                log("client format: %dx%d @ %d fps" % self.mode)
            elif parts[:1] == ["STATE"] and len(parts) == 2:
                self.state = parts[1]
                self.streaming = parts[1] == "streaming"

    def _write_all(self, data):
        # the pipe is unbuffered: a write can take only part (e.g. interrupted by a signal); a
        # frame cut short would shift every later header, so finish it
        view = memoryview(data)
        while view:
            n = self.proc.stdin.write(view)
            if n is None:                            # (would block: not on a blocking pipe)
                time.sleep(0.001)
                continue
            view = view[n:]

    def push(self, frame: np.ndarray):
        if self.proc.poll() is not None or self.state == "error":
            raise RuntimeError(f"pwcam-out ended (state {self.state}, exit {self.proc.returncode})")
        w, h, _ = self.mode
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cover_resize(frame, w, h) if abs(frame.shape[1] / frame.shape[0] - w / h) > 0.01 \
                else cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if w < frame.shape[1] else cv2.INTER_LINEAR)
        yuy2 = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_YUY2)
        try:
            self._write_all(struct.pack("<4I", 0x31464353, w, h, yuy2.nbytes))
            self._write_all(memoryview(yuy2).cast("B"))     # (no copy of the frame)
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"pwcam-out: {e}")

    def close(self, timeout: float = 3.0) -> bool:
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout)
        except Exception:
            self.proc.kill()
        return True


def make_output(a):
    if a.output == "pwcam" or (a.output == "auto" and PWCAM_OUT.exists() and not a.v4l2_out):
        return PwcamOutput(a)
    return Output(a)


def check_bus(pipe, what):
    bus = pipe.get_bus()
    while True:
        msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.WARNING | Gst.MessageType.EOS)
        if msg is None:
            return
        if msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            raise RuntimeError(f"{what}: {err.message} ({dbg})")
        if msg.type == Gst.MessageType.EOS:
            raise RuntimeError(f"{what}: end of stream")
        w, _ = msg.parse_warning()
        log(f"{what} warning:", w.message)


# --------------------------------------------------------------------------------------------
# Background plates & segmentation
# --------------------------------------------------------------------------------------------

@dataclass
class Plate:
    name: str
    bgr: np.ndarray           # work-res uint8, lightly blurred
    gray: np.ndarray          # work-res float32 for alignment
    noise: np.ndarray         # work-res float32 per-pixel std (0 if unknown)
    acc: np.ndarray | None = None   # float32 BGR accumulator for live updates
    learned: bool = False           # loaded from (or to be saved to) <bg_dir>/learned/
    dirty: bool = False             # changed since the last save


LEARNED_DIR = "learned"


def save_learned(directory: Path, plates: list[Plate]) -> list[str]:
    """Write changed plates to <directory>/learned/ (atomically). Returns the names saved."""
    out = directory / LEARNED_DIR
    saved = []
    for p in plates:
        if not p.dirty:
            continue
        p.dirty = False           # first: a change made while we write marks it again
        out.mkdir(exist_ok=True)
        bgr = p.bgr if p.acc is None else np.clip(p.acc + 0.5, 0, 255).astype(np.uint8)
        noise = np.clip(p.noise * NOISE_SCALE + 0.5, 0, 255).astype(np.uint8)
        for name, img in ((p.name + ".png", bgr), (p.name + NOISE_SUFFIX + ".png", noise)):
            tmp = out / (".tmp-" + name)
            cv2.imwrite(str(tmp), img)
            os.replace(tmp, out / name)
        p.learned = True
        saved.append(p.name)
    return saved


def load_plates(directory: Path, work_size: tuple[int, int]) -> list[Plate]:
    plates = []
    for p in sorted(directory.glob("*")):
        if p.suffix.lower() not in IMG_EXT or p.stem.endswith(NOISE_SUFFIX):
            continue
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        lp = directory / LEARNED_DIR / (p.stem + ".png")
        if lp.exists() and lp.stat().st_mtime >= p.stat().st_mtime:
            # what the plate learned in earlier sessions; saved at work resolution, already
            # blurred. Ignored once the original is newer (new capture) or the size changed.
            limg = cv2.imread(str(lp), cv2.IMREAD_COLOR)
            lnoise = cv2.imread(str(lp.with_name(p.stem + NOISE_SUFFIX + ".png")), cv2.IMREAD_GRAYSCALE)
            if limg is not None and limg.shape[1::-1] == tuple(work_size) and lnoise is not None \
                    and lnoise.shape[::-1] == tuple(work_size):
                gray = cv2.cvtColor(limg, cv2.COLOR_BGR2GRAY).astype(np.float32)
                plates.append(Plate(p.stem, limg, gray, lnoise.astype(np.float32) / NOISE_SCALE, learned=True))
                continue
        img = cv2.resize(img, work_size, interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), 1.0)
        npath = p.with_name(p.stem + NOISE_SUFFIX + ".png")
        noise = np.zeros(work_size[::-1], np.float32)
        if npath.exists():
            n = cv2.imread(str(npath), cv2.IMREAD_GRAYSCALE)
            if n is not None:
                noise = cv2.resize(n, work_size, interpolation=cv2.INTER_AREA).astype(np.float32) / NOISE_SCALE
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        plates.append(Plate(p.stem, img, gray, noise))
    return plates


# MediaPipe selfie segmenter (Apache-2.0). Runs in OpenCV's own TFLite importer: no extra deps.
MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/image_segmenter"
MODELS = {
    # name: (file, sha256, input (w, h))
    "landscape": ("selfie_segmenter_landscape.tflite",
                  "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e", (256, 144)),
    "square": ("selfie_segmenter.tflite",
               "191ac9529ae506ee0beefa6b2c945a172dab9d07d1e802a290a4e4038226658b", (256, 256)),
    # PaddleSeg PP-HumanSeg v2 portrait (Apache-2.0), converted to ONNX locally (see README):
    # leaves the office chair out far better than the MediaPipe models
    "pphumanseg": ("pphumansegv2_portrait_256x144.onnx",
                   "465702ac619b681dd64dc498dd2ae6cd01d04dfd42d931c132530c3ec515e532", (256, 144)),
    # PP-HumanSeg v2 fine-tuned on your own room and chair (tools/finetune_pphumanseg.py);
    # made here, so no checksum
    "pphumanseg-tuned": ("pphumansegv2_portrait_256x144_tuned.onnx", None, (256, 144)),
    # PP-HumanSeg v1 as published in the OpenCV model zoo (Apache-2.0)
    "pphumanseg-v1": ("human_segmentation_pphumanseg_2023mar.onnx",
                      "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24", (192, 192)),
    # Robust Video Matting, MobileNetV3 (GPL-3.0): a matting model with memory between frames -
    # crisp hair and edges, the chair left out; ~4x the CPU of PP-HumanSeg (runs at 15 fps)
    "rvm": ("rvm_mobilenetv3_fp32.onnx",
            "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828", (512, 288)),
}
# where a model comes from, if not from MediaPipe's storage; None = no download (build it locally)
MODEL_URLS = {
    "pphumanseg": None,
    "pphumanseg-tuned": None,
    "pphumanseg-v1": "https://github.com/opencv/opencv_zoo/raw/main/models/human_segmentation_pphumanseg/"
                     "human_segmentation_pphumanseg_2023mar.onnx",
    "rvm": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
}


# slower multiclass model (background, hair, body skin, face skin, clothes, others), needs LiteRT
VETO_MODELS = {
    "multiclass": ("selfie_multiclass_256x256.tflite",
                   "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0", (256, 256)),
}


def download(url: str, path: Path, sha: str | None = None, timeout: float = 30):
    """Fetch url to path: written to a .part file first, checked, then renamed - an interrupted
    download never leaves a broken file behind. Network problems raise SystemExit (the callers
    treat that as 'not available')."""
    import hashlib
    import urllib.request
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"cannot download {url}: {e}")
    if sha is not None and h.hexdigest() != sha:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"checksum mismatch for {path.name}")
    os.replace(tmp, path)


def model_needs_download(name: str, table: dict = MODELS) -> bool:
    """True if using this model would first download it (and so take a while)."""
    if name not in table:
        return False
    if table is MODELS and name == "rvm" and (HERE / "models" / f"{RVMNet.NCNN}.param").exists():
        return False                                    # the GPU model is shipped
    return not (HERE / "models" / table[name][0]).exists() and MODEL_URLS.get(name, "") is not None


_fetching: set = set()


def fetch_async(key: str, fn, done):
    """Run fn (a download) on a thread; done(error or None) afterwards. One per key at a time."""
    if key in _fetching:
        return
    _fetching.add(key)

    def run():
        err = None
        try:
            fn()
        except (SystemExit, Exception) as e:
            err = e
        finally:
            _fetching.discard(key)
        done(err)
    threading.Thread(target=run, name=f"fetch-{key}", daemon=True).start()


def ensure_model(name: str, table: dict = MODELS, precision: str = "float16") -> tuple[Path, tuple[int, int]]:
    import hashlib
    fname, sha, size = table[name]
    path = HERE / "models" / fname
    if not path.exists():
        url = MODEL_URLS.get(name, f"{MODEL_BASE}/{fname.removesuffix('.tflite')}/{precision}/latest/{fname}")
        if url is None:
            how = "tools/finetune_pphumanseg.py" if sha is None else "README ('Models')"
            raise SystemExit(f"{path} is missing - it has no download; see {how} or pick another --model")
        log(f"downloading {url}")
        download(url, path, sha)
    elif sha is not None and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"{path} has an unexpected checksum - delete it to re-download")
    return path, size


class PersonNet:
    """Person probability (0..1) from a single frame."""

    def __init__(self, name: str):
        path, self.size = ensure_model(name)
        self.onnx = path.suffix == ".onnx"
        self.net = cv2.dnn.readNetFromONNX(str(path)) if self.onnx else cv2.dnn.readNetFromTFLite(str(path))
        log(f"person model: {path.name}")

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        if self.onnx:
            # PaddleSeg: RGB, (x - 127.5) / 127.5, output softmax [background, person]
            blob = cv2.dnn.blobFromImage(cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA),
                                         1 / 127.5, self.size, (127.5, 127.5, 127.5), swapRB=True)
            self.net.setInput(blob)
            out = self.net.forward()[0]
            prob = out[1] if out.shape[0] == 2 else out[0]
            return cv2.resize(prob, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        blob = cv2.dnn.blobFromImage(bgr, 1 / 255.0, self.size, swapRB=True)
        self.net.setInput(blob)
        prob = self.net.forward()[0, 0]
        return cv2.resize(prob, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)


class RVMNet:
    """Robust Video Matting (MobileNetV3): alpha matte (0..1) with recurrent state, so it needs
    consecutive frames - the state is reset after a pause. It gets the sharp full frame (512x288
    inside, downsample ratio 0.6) and runs in the background (see Segmenter.process).

    On the GPU through ncnn + Vulkan when models/rvm_mobilenetv3_512x288.ncnn.* exist (made by
    tools/convert_rvm_ncnn.py; fp16): about 8 ms of CPU per frame instead of ~120 ms with
    onnxruntime on 4 CPU threads, at the same ~30 ms per frame."""

    full_input = True
    NCNN = "rvm_mobilenetv3_512x288.ncnn"
    REC = [(16, 86, 154), (20, 43, 77), (40, 22, 39), (64, 11, 20)]      # state shapes at 512x288

    def __init__(self, name: str = "rvm", threads: int = 4, gpu: bool = True):
        self.size = MODELS[name][2]
        self.gpu = False
        if gpu and (HERE / "models" / f"{self.NCNN}.param").exists():
            try:
                import ncnn
                if ncnn.get_gpu_count() > 0:
                    net = ncnn.Net()
                    net.opt.use_vulkan_compute = True
                    net.opt.num_threads = 1
                    # fp16 throughout: the GPU's fp32 path gives wrong mattes on RADV here
                    net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = True
                    net.load_param(str(HERE / "models" / f"{self.NCNN}.param"))
                    net.load_model(str(HERE / "models" / f"{self.NCNN}.bin"))
                    self.ncnn, self.net, self.gpu = ncnn, net, True
                    log(f"person model: {self.NCNN} (matting, GPU: {ncnn.get_gpu_info(0).device_name()})")
            except Exception as e:                  # no ncnn / no Vulkan: the CPU path below
                log(f"RVM on the GPU failed ({e}) - using the CPU")
        if not self.gpu:
            path, _ = ensure_model(name)             # (the ONNX model: only the CPU path needs it)
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
            o.log_severity_level = 3
            self.sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
            self.ratio = np.array([0.6], np.float32)
            log(f"person model: {path.name} (matting, CPU, {threads} threads)")
        self.cheap = self.gpu                       # little CPU: no hand-over to PP-HumanSeg needed
        self.reset()
        self.last = 0.0

    def reset(self):
        if self.gpu:
            self.rec = [np.zeros(sh, np.float32) for sh in self.REC]
        else:
            self.rec = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def __call__(self, bgr: np.ndarray, out_size=None) -> np.ndarray:
        now = time.monotonic()
        if now - self.last > 0.5:                # a pause (camera off, model switched): start over
            self.reset()
        self.last = now
        x = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)
        if self.gpu:
            # colour order, planes and scaling in one native pass (the same values as below);
            # (the recurrent states are copied out on purpose: ncnn reuses the output Mats' memory)
            m = self.ncnn.Mat.from_pixels(x, self.ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.size[0], self.size[1])
            m.substract_mean_normalize([], [1 / 255] * 3)
            ex = self.net.create_extractor()
            ex.input("in0", m)
            for k in range(4):
                ex.input(f"in{k + 1}", self.ncnn.Mat(self.rec[k]))
            pha = np.array(ex.extract("out1")[1]).reshape(self.size[1], self.size[0])
            self.rec = [np.array(ex.extract(f"out{k + 2}")[1]) for k in range(4)]
        else:
            x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1) * (1 / 255)
            _, p, *self.rec = self.sess.run(None, {"src": x[None], "r1i": self.rec[0], "r2i": self.rec[1],
                                                   "r3i": self.rec[2], "r4i": self.rec[3], "downsample_ratio": self.ratio})
            pha = p[0, 0]
        w, h = out_size or (bgr.shape[1], bgr.shape[0])
        return cv2.resize(np.clip(pha, 0, 1), (w, h), interpolation=cv2.INTER_AREA)


def make_net(name: str):
    """The person model by name (MODELS)."""
    net = RVMNet(name) if name == "rvm" else PersonNet(name)
    net.name = name
    return net


class VetoNet:
    """The MediaPipe multiclass selfie model, on its own thread at --veto-fps. It is ~30x slower
    than the person model but knows hair/skin/clothes apart from everything else, so it does not
    count a mesh office chair behind the head as part of the person. Its background map is used
    as a veto (see Segmenter.process). Needs the LiteRT runtime (pip install ai-edge-litert)."""

    def __init__(self, a, sync: bool = False):
        from ai_edge_litert.interpreter import Interpreter
        path, self.size = ensure_model("multiclass", VETO_MODELS, "float32")
        self.it = Interpreter(model_path=str(path), num_threads=a.veto_threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]["index"]
        self.out = self.it.get_output_details()[0]["index"]
        self.interval = 1.0 / max(a.veto_fps, 0.1)
        self.sync = sync
        self.result = None          # (background probability at work res, gray then, time)
        self._job = None
        self._ev = threading.Event()
        if not sync:
            threading.Thread(target=self._loop, name="veto", daemon=True).start()
        log(f"veto model: {path.name} ({'every frame' if sync else f'{a.veto_fps:g}/s'})")

    def _run(self, small):
        x = cv2.cvtColor(cv2.resize(small, self.size, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.it.set_tensor(self.inp, x[None])
        self.it.invoke()
        z = self.it.get_tensor(self.out)[0]
        e = np.exp(z - z.max(axis=2, keepdims=True))
        bg = e[..., 0] / e.sum(axis=2)
        return cv2.resize(bg, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_LINEAR)

    def submit(self, small, gray):
        """Offer the newest frame; the thread takes whatever is newest when it is free."""
        if self.sync:
            self.result = (self._run(small), gray, time.monotonic())
            return
        self._job = (small, gray)
        self._ev.set()

    def _loop(self):
        while True:
            self._ev.wait()
            self._ev.clear()
            job, self._job = self._job, None
            if job is None:
                continue
            t0 = time.monotonic()
            try:
                self.result = (self._run(job[0]), job[1], t0)
            except Exception as e:     # never take the video down
                log("veto model failed:", e)
            time.sleep(max(0.0, self.interval - (time.monotonic() - t0)))


_VETO = None


def get_veto(a):
    """One veto model per process (segmenters are rebuilt on reload; the thread stays)."""
    global _VETO
    sync = getattr(a, "veto_sync", False)
    if a.veto == "off":
        return None
    if _VETO is None or _VETO.sync != sync:
        try:
            _VETO = VetoNet(a, sync)
        except ImportError:
            if a.veto == "multiclass":
                raise SystemExit("--veto multiclass needs the LiteRT runtime: pip install ai-edge-litert")
            log("veto: LiteRT runtime not installed (pip install ai-edge-litert) - off")
            return None             # (a.veto stays as set: not saved as "off" to the config)
    return _VETO


def logit(p):
    return np.log(p / (1 - p))


@dataclass
class SegState:
    plate_idx: int = 0
    warp: np.ndarray = field(default_factory=lambda: np.eye(2, 3, dtype=np.float32))
    score: float = 0.0
    gains: np.ndarray = field(default_factory=lambda: np.ones(3, np.float32))
    alpha: np.ndarray | None = None          # work-res float32, temporally smoothed
    fg_good: np.ndarray | None = None        # last fg mask with good alignment (uint8)
    fg_prev: np.ndarray | None = None        # last fg mask (uint8)
    frame_no: int = 0
    last_full_search: float = 0.0
    bg_err: float = 0.0
    gain_grid: np.ndarray | None = None      # coarse per-region B,G,R gains (rows, cols, 3)
    thr_offset: float = 0.0                  # noise-adaptive threshold shift
    good_frames: int = 0                     # consecutive well-aligned frames


class Segmenter:
    def __init__(self, a, plates: list[Plate], net: PersonNet | None, mode: str):
        self.a = a
        self.plates = plates
        self.net = net
        self.mode = mode            # plate | ml | hybrid
        self.ml = None              # last person probability (work res)
        self.quality = 0            # automatic quality level (main loop)
        self.light_net = None       # PP-HumanSeg stand-in for a heavy model at quality level 2
        self._heavy_job, self._heavy_t = None, 0.0   # the matting model's running job, its start
        self._pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="net")
        self._align_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="align")
        self._align_job = None
        self._last_global = 0.0
        self._gain_field = np.ones(3, np.float32)
        self.veto = get_veto(a) if (net is not None and mode == "hybrid") else None
        self.debug_veto = None
        self._learn_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="learn")
        self._learn_job = None
        self.ws = (a.work_width, round(a.work_width * a.height / a.width))
        self.st = SegState()
        self.motion = {"translation": cv2.MOTION_TRANSLATION, "euclidean": cv2.MOTION_EUCLIDEAN,
                       "affine": cv2.MOTION_AFFINE}[a.motion]
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        k = 2 * a.tolerance + 1
        self.tol_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self._cache_key = None
        self.debug: dict[str, np.ndarray] = {}

    # ---------------- alignment ----------------
    def _align_mask(self) -> np.ndarray | None:
        """Pixels that are probably background (in frame coordinates), or None for 'all'."""
        fg = self.st.fg_good
        if self.ml is not None:     # the net knows where the person is even while the desk moves
            mlfg = (self.ml > 0.3).astype(np.uint8)
            fg = mlfg if fg is None else (fg | mlfg)
        if fg is None:
            return None
        k = max(3, self.ws[0] // 25)
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        m = (fg == 0).astype(np.uint8)
        return m if m.mean() > 0.15 else None

    def _estimate(self, plate: Plate, gray: np.ndarray, mask, init: np.ndarray | None):
        if init is None:
            fill = gray.copy()
            if mask is not None:
                fill[mask == 0] = float(gray[mask > 0].mean())
            win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
            (dx, dy), _ = cv2.phaseCorrelate(plate.gray, fill, win)
            init = np.float32([[1, 0, dx], [0, 1, dy]])
        try:
            cc, w = cv2.findTransformECC(plate.gray, gray, init.copy(), self.motion, self.criteria, mask, 5)
        except cv2.error:
            return -1.0, init
        return float(cc), w

    def _align_compute(self, gray, mask, full: bool, idx0: int, warp0, score0: float, first: bool):
        """Pure computation (runs on the align thread): returns (full, idx, warp, score)."""
        if full:
            best = (-9.0, idx0, warp0, score0)
            # plates are sorted (sweep plates by height): when tracking well, only look at
            # neighbouring heights; otherwise search all
            n = len(self.plates)
            # every 30 s all plates again, so a wrong pick can't trap the neighbour search
            if not first and score0 > 0.6 and n > 5 and time.monotonic() - self._last_global < 30:
                cand = range(max(0, idx0 - 2), min(n, idx0 + 3))
            else:
                cand = range(n)
            for i in cand:
                p = self.plates[i]
                cc, w = self._estimate(p, gray, mask, None)
                if i == idx0:  # also try refining from the current warp
                    cc2, w2 = self._estimate(p, gray, mask, warp0)
                    if cc2 > cc:
                        cc, w = cc2, w2
                # prefer plates that need little shifting (less uncovered border, less parallax)
                score = cc - self.a.shift_penalty * float(np.hypot(w[0, 2], w[1, 2])) / self.ws[1]
                if score > best[0]:
                    best = (score, i, w, cc)
            _, idx, w, cc = best
            if len(cand) == n:
                self._last_global = time.monotonic()
            return True, idx, w, cc
        cc, w = self._estimate(self.plates[idx0], gray, mask, warp0)
        return False, idx0, w, cc

    def _align_apply(self, res):
        full, idx, w, cc = res
        st = self.st
        if full:
            if idx != st.plate_idx:
                log(f"plate -> {self.plates[idx].name} (score {cc:.3f})")
            st.plate_idx, st.warp, st.score = idx, w, cc
        elif cc > 0 and idx == st.plate_idx:
            st.warp, st.score = w, cc

    def align(self, gray: np.ndarray, full: bool, background: bool = False):
        """Align the plates to this frame. background=True hands the work to the align thread;
        its result is applied on a later frame (_poll_align), so a full search (~35 ms) never
        stalls the video."""
        st = self.st
        args = (gray, self._align_mask(), full, st.plate_idx, st.warp.copy(), st.score, st.frame_no <= 1)
        if full:
            st.last_full_search = time.monotonic()
        if not background:
            self._align_apply(self._align_compute(*args))
            return
        self._align_job = self._align_pool.submit(self._align_compute, *args)

    def _poll_align(self) -> bool:
        """Apply a finished background alignment; False while one is still running."""
        job = self._align_job
        if job is None:
            return True
        if not job.done():
            return False
        self._align_job = None
        try:
            self._align_apply(job.result())
        except Exception as e:      # never let the helper thread kill the video
            log("alignment failed:", e)
        return True

    def aligned_plate(self):
        key = (self.st.plate_idx, self.st.warp.tobytes())
        if key != self._cache_key:
            p = self.plates[self.st.plate_idx]
            w = self.st.warp
            self._plate_bgr = cv2.warpAffine(p.bgr, w, self.ws, flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE)
            self._plate_noise = cv2.warpAffine(p.noise, w, self.ws, flags=cv2.INTER_LINEAR,
                                               borderMode=cv2.BORDER_REPLICATE)
            self._cache_key = key
        return self._plate_bgr, self._plate_noise

    # ---------------- per frame ----------------
    def process(self, frame: np.ndarray) -> np.ndarray:
        """Returns full-resolution alpha (float32, 1 = person)."""
        a, st = self.a, self.st
        st.frame_no += 1

        # the net runs on a worker thread while the plate is aligned and compared here (both are
        # OpenCV calls that release the GIL). Alignment meanwhile uses the previous frame's net
        # mask, which is good enough to keep the person out of the ECC fit.
        net = self.net
        if getattr(net, "full_input", False) and not getattr(net, "cheap", False) and self.quality >= 2:
            # CPU short: the light model stands in for the matting model
            if self.light_net is None:
                try:
                    self.light_net = PersonNet("pphumanseg")
                except (SystemExit, Exception) as e:
                    log("light stand-in model not available:", e)
                    self.light_net = False
            if self.light_net:
                net = self.light_net
        matting = self.mode == "ml" and getattr(net, "full_input", False)
        if matting:
            # the matting model takes the full frame and needs none of the small pictures below
            # (made only when the light control or a preview asks for one: _MatteDebug)
            sharp = small = gray = None
        else:
            sharp = cv2.resize(frame, self.ws, interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(sharp, (0, 0), 1.0)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        net_job = None
        if net is not None and not getattr(net, "full_input", False):
            self._heavy_job = None          # a matting run still in flight belongs to another model
        if net is not None:
            if getattr(net, "full_input", False):
                # the matting model runs on its own, never waited for: each frame takes the newest
                # finished matte; a new run starts at most 15x a second (10 when the CPU is short)
                job = self._heavy_job
                if job is not None and job.done():
                    self.ml, self._heavy_job, job = job.result(), None, None
                now = time.monotonic()
                gap = 1 / 15 if self.quality < 1 else 1 / 10
                if job is None and now - self._heavy_t >= gap:
                    self._heavy_t = now
                    self._heavy_job = self._pool.submit(net, frame, self.ws)
                if self.ml is None:
                    self.ml, self._heavy_job = self._heavy_job.result(), None
            else:
                net_job = self._pool.submit(net, small)
        if net_job is not None and (st.frame_no == 1 or self.ml is None):
            # first frame: the plate choice needs to know where the person is (otherwise the
            # person dominates the fit and a wrong desk height wins)
            self.ml = net_job.result()
        if matting:
            return self._matte_alpha(frame)
        if self.mode == "ml":
            if net_job is not None:
                self.ml = net_job.result()
            d = None
            fused = self.ml
            plate_p = None
        else:
            d, soft, plate = self._plate_evidence(small, gray)
            if net_job is not None:
                self.ml = net_job.result()
            if self.veto is not None and self.mode == "hybrid":
                self._apply_veto(sharp, gray)   # unblurred: the multiclass model is blur-sensitive
            plate_p = soft
            if self.mode == "plate":
                fused = soft
            else:
                # combine both as independent evidence (log-odds). A confident net wins inside
                # the body (camouflage) and against moved furniture; where the net is unsure
                # (edges, hair, objects in hand) the crisp plate difference decides. While the
                # desk moves the plate is unreliable, so the net takes over.
                wp = a.plate_weight * (0.3 if st.bg_err > a.realign_error else 1.0)
                z = wp * logit(np.clip(soft, 0.05, 0.95)) + a.ml_weight * logit(np.clip(self.ml, 0.01, 0.99))
                fused = 1 / (1 + np.exp(-z))
                if a.keep_attached > 0 and st.bg_err < a.realign_error:
                    # things right next to the person that differ from the plate (the office
                    # chair, a headset, a mug in hand) count as part of the person: inside this
                    # band the plate decides alone, so they stay fully visible instead of
                    # flickering at the net's whim
                    k = max(3, int(a.keep_attached * self.ws[0])) | 1
                    band = cv2.dilate((self.ml > 0.5).astype(np.uint8),
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
                    fused = np.where(band, np.maximum(fused, soft), fused)
        soft = fused.astype(np.float32)

        # --- cleanup
        binm = (soft > 0.5).astype(np.uint8)
        binm = cv2.morphologyEx(binm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        kc = max(3, self.ws[0] // 60) | 1
        binm = cv2.morphologyEx(binm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        binm = self._components(binm)
        binm = self._fill_holes(binm)

        # alignment quality: residual in pixels we think are background
        bgsel = cv2.erode(1 - binm, np.ones((5, 5), np.uint8)).astype(bool)
        if d is not None:
            st.bg_err = float(np.median(d[bgsel])) if bgsel.any() else 1e9
        st.fg_prev = binm
        if st.bg_err < a.realign_error:
            st.fg_good = binm
        # the residual says whether the plate matches; the ECC score depends on how much of the
        # picture is usable (person mask, gradients), so it is only a sanity check
        aligned = d is not None and st.bg_err < a.realign_error and st.score > 0.5
        st.good_frames = st.good_frames + 1 if aligned else 0

        # slow quantities (noise level, plate learning): every 5th frame, on the "learn" thread;
        # results are applied here on a later frame, so all state changes stay on this thread
        self._poll_learn()
        if aligned and st.frame_no % 5 == 0 and self._learn_job is None:
            self._learn_job = self._learn_pool.submit(
                self._learn, small, d, None if self.ml is None else self.ml.copy(), binm.copy(),
                fused, st.plate_idx, st.warp.copy(), st.good_frames, self._gain_field)

        # --- soft edges + temporal smoothing
        alpha = binm.astype(np.float32)
        if a.guided_radius > 0:
            guide = gray.astype(np.uint8)          # gray guide: ~5x cheaper than colour
            alpha = cv2.ximgproc.guidedFilter(guide, alpha, a.guided_radius, a.guided_eps)
        # tighten the soft edge: removes the halo of background colour around hair/shoulders
        alpha = np.clip((alpha - a.edge_low) / (a.edge_high - a.edge_low), 0, 1)
        if st.alpha is not None and st.alpha.shape == alpha.shape:
            alpha = a.temporal * st.alpha + (1 - a.temporal) * alpha
        st.alpha = alpha

        self.debug = {"small": small, "plate": plate if d is not None else small, "plate_p": plate_p,
                      "ml": self.ml, "fused": soft}
        full = cv2.resize(alpha, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(full, 0, 1)

    def _matte_alpha(self, frame):
        """AI-only with a matting model (RVM): its matte already has soft, temporally stable edges,
        so it is used as it is - no thresholding, hole filling or guided filter, which would cut
        hair and soft edges back to a hard mask. Only stray specks away from the person are
        removed, and a light temporal blend hides the steps between the matte's 15 runs a second."""
        a, st = self.a, self.st
        matte = self.ml
        binm = self._components((matte > 0.5).astype(np.uint8))
        k = max(3, self.ws[0] // 30) | 1                      # keep the soft edge around kept parts
        keep = cv2.dilate(binm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        alpha = matte * keep
        if st.alpha is not None and st.alpha.shape == alpha.shape:
            t = min(a.temporal, 0.25)
            alpha = t * st.alpha + (1 - t) * alpha
        # (matte, keep and the blend stay within 0..1, and so does a bilinear resize of them: the
        # clip is done here on the small mask, ~20x cheaper than on the full-size one)
        alpha = np.clip(alpha, 0, 1, out=alpha)
        st.alpha = alpha
        st.fg_prev = binm
        self.debug = _MatteDebug(frame, self.ws, matte)
        return cv2.resize(solid_core(alpha), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)

    def _learn(self, small, d, ml, binm, fused, plate_idx, warp, good_frames, gain_field):
        """Runs on the learn thread. Returns (threshold target or None, plate update or None)."""
        a = self.a
        # confident background: our mask, the fused probability and the net all agree,
        # plus a margin around the person
        person = (binm > 0) | (fused > 0.1)
        if ml is not None:
            person |= ml > 0.1
        k = max(3, self.ws[0] // 20) | 1
        person = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        confident_bg = person == 0
        # where to measure the noise: pixels the *net* calls background (independent of the
        # plate decision, which would hide its own false positives). Without the net only
        # raising the thresholds is safe.
        if ml is not None:
            ref = cv2.dilate((ml > 0.3).astype(np.uint8),
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) == 0
            lowest = -0.3 * a.thresh_low
        else:
            ref, lowest = confident_bg, 0.0
        want = None
        if a.adaptive_thresholds and ref.mean() > 0.1:
            # keep the background's 95th-percentile difference at 60% of the lower threshold
            p95 = float(np.percentile(d[::2, ::2][ref[::2, ::2]], 95))
            want = float(np.clip(p95 - 0.6 * a.thresh_low, lowest, 3 * a.thresh_high))
        upd = None
        if a.plate_update > 0 and good_frames > 10:
            # learn the scene, not the lighting: undo the current exposure / white-balance gains
            # first (they are tracked separately). Otherwise the parts hidden behind the person
            # keep the old light and the plate becomes two-tone.
            scene = np.clip(small.astype(np.float32) / np.maximum(gain_field, 0.2), 0, 255)
            upd = self._update_plate(scene, confident_bg, plate_idx, warp)
        return want, upd

    def save_learned(self, wait: bool = False):
        """Persist what the plates learned (on the learn thread, never concurrent with learning)."""
        if not any(p.dirty for p in self.plates):
            return

        def _save():
            try:
                names = save_learned(self.a.bg_dir, self.plates)
                if names:
                    log("saved learned plates:", ", ".join(names))
            except Exception as e:
                log("saving learned plates failed:", e)
        job = self._learn_pool.submit(_save)
        if wait:
            job.result(timeout=10)

    def _poll_learn(self):
        job = self._learn_job
        if job is None or not job.done():
            return
        self._learn_job = None
        try:
            want, upd = job.result()
        except Exception as e:
            log("background learning failed:", e)
            return
        if want is not None:
            self.st.thr_offset += 0.25 * (want - self.st.thr_offset)
        if upd is not None:
            idx, acc, noise, bgr, gray = upd
            p = self.plates[idx]
            p.acc, p.noise, p.bgr, p.gray = acc, noise, bgr, gray
            p.dirty = True
            if idx == self.st.plate_idx:
                self._cache_key = None                  # re-warp the plate next frame

    def _update_plate(self, small: np.ndarray, confident_bg: np.ndarray, plate_idx: int, w):
        """Blend confident-background pixels of the live frame into a plate (in plate
        coordinates), so slow changes - daylight, moved furniture - are absorbed. Time constant
        --plate-update seconds. The noise map learns the real per-pixel noise at the same time.
        Saved to <bg_dir>/learned/ by save_learned (run --save-learned). Builds new arrays: the main
        thread keeps using the old ones until _poll_learn swaps them in."""
        p = self.plates[plate_idx]
        acc = p.bgr.astype(np.float32) if p.acc is None else p.acc.copy()
        inv = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        fr = cv2.warpAffine(small.astype(np.float32), w, self.ws, flags=inv, borderMode=cv2.BORDER_REPLICATE)
        um = cv2.warpAffine(confident_bg.astype(np.float32), w, self.ws,
                            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)      # outside view: keep
        r = 1.0 - np.exp(-5.0 / (self.a.fps * self.a.plate_update))         # called every 5th frame
        k = um * r
        diff = fr - acc
        acc += k[..., None] * diff
        res = np.abs(diff).max(axis=2) * 1.25 / 1.6     # ~std, comparable to the sweep's noise map
        noise = p.noise + k * (res - p.noise)
        bgr = np.clip(acc, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return plate_idx, acc, noise, bgr, gray

    def _apply_veto(self, sharp, gray):
        """Where the multiclass model is sure it is not the person (the office chair behind the
        head), make the fast model neutral, so the plate difference decides: a mesh chair looks
        like the wall behind it and goes, a dark shoulder in front of the wall stays. Pixels that
        changed since the frame the veto model saw are left alone, so its lag never cuts into
        a moving person."""
        a, st = self.a, self.st
        self.veto.submit(sharp, gray)
        res = self.veto.result
        if res is None or st.bg_err > a.realign_error:
            return
        bg, g0, t0 = res
        if time.monotonic() - t0 > 1.0 or g0.shape != gray.shape:
            return
        k = max(3, self.ws[0] // 40) | 1
        moved = cv2.dilate((np.abs(gray - g0) > a.veto_motion).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        # graded: at 0.8 "background" the fast model becomes neutral (the plate decides), from 0.85
        # on it is overruled, also against a clear plate difference (the chair's dark frame). Measured here: chair wings 0.82-0.91, a dark shoulder the
        # multiclass model half-misses 0.71 (untouched).
        veto = (bg > a.veto_threshold) & ~moved
        cap = 0.5 - 0.45 * np.clip((bg - a.veto_threshold) / 0.05, 0, 1)
        self.ml = np.where(veto, np.minimum(self.ml, cap), self.ml).astype(np.float32)
        self.debug_veto = veto

    def _plate_evidence(self, small, gray):
        a, st = self.a, self.st
        # --- (re)align: full plate search if misaligned or periodically, cheap refine otherwise
        now = time.monotonic()
        moving = st.bg_err > a.realign_error
        if st.frame_no == 1:
            self.align(gray, full=True)                  # nothing to fall back on yet
        elif self._poll_align():                         # align thread idle (result applied)
            if (moving and now - st.last_full_search > 0.5) or now - st.last_full_search > a.search_interval:
                self.align(gray, full=True, background=True)
            elif moving or st.frame_no % a.align_every == 0:
                self.align(gray, full=False, background=True)
        plate, noise = self.aligned_plate()

        # --- photometric compensation (auto exposure / white balance drift)
        # median of per-pixel ratios over likely-background pixels (robust to the person)
        f32 = small.astype(np.float32)
        p32 = plate.astype(np.float32)
        fg_ref = st.fg_good if st.fg_good is not None else st.fg_prev
        sel = np.ones(gray.shape, bool) if fg_ref is None else \
            cv2.dilate(fg_ref, np.ones((9, 9), np.uint8)) == 0
        if sel.mean() < 0.1:
            sel[:] = True
        # gains are smooth quantities: estimate them on a quarter-resolution copy (much cheaper)
        qs = (self.ws[0] // 4, self.ws[1] // 4)
        fq = cv2.resize(f32, qs, interpolation=cv2.INTER_AREA)
        pq = cv2.resize(p32, qs, interpolation=cv2.INTER_AREA)
        mq = cv2.resize(sel.astype(np.float32), qs, interpolation=cv2.INTER_AREA)
        ratio = np.clip((fq + 4) / (pq + 4), 0.4, 2.5)
        g = np.median(ratio[mq > 0.99], axis=0) if (mq > 0.99).sum() > 50 else np.median(ratio.reshape(-1, 3), axis=0)
        rate = 0.5 if st.frame_no < 10 else 0.2
        st.gains = (1 - rate) * st.gains + rate * g.astype(np.float32)
        if a.gain_grid:
            # coarse per-region gains: uneven daylight (window side brighter) is not one number.
            # Cells mostly covered by the person fall back to the global gain.
            gx, gy = a.gain_grid
            num = cv2.resize(ratio * mq[..., None], (gx, gy), interpolation=cv2.INTER_AREA)
            den = cv2.resize(mq, (gx, gy), interpolation=cv2.INTER_AREA)[..., None]
            cell = np.where(den > 0.25, num / np.maximum(den, 1e-6), st.gains)
            if st.gain_grid is None or st.gain_grid.shape != cell.shape:
                st.gain_grid = np.broadcast_to(st.gains, cell.shape).astype(np.float32).copy()
            st.gain_grid += rate * (cell.astype(np.float32) - st.gain_grid)
            field_ = cv2.resize(st.gain_grid, self.ws, interpolation=cv2.INTER_LINEAR)
            p32 = np.clip(p32 * field_, 0, 255)
            self._gain_field = field_
        else:
            p32 = np.clip(p32 * st.gains, 0, 255)
            self._gain_field = st.gains.copy()

        # --- difference with misalignment tolerance (compare against local min/max of plate)
        fy = cv2.cvtColor(f32, cv2.COLOR_BGR2YCrCb)
        py = cv2.cvtColor(p32, cv2.COLOR_BGR2YCrCb)
        pmax = cv2.dilate(py, self.tol_kernel)
        pmin = cv2.erode(py, self.tol_kernel)
        over = np.maximum(fy - pmax, 0)
        under = np.maximum(pmin - fy, 0)
        dY_pos, dY_neg = over[..., 0], under[..., 0]
        dC = np.hypot(over[..., 1] + under[..., 1], over[..., 2] + under[..., 2])
        # shadows: darker, same chroma, not too dark -> mostly background
        ratio = (fy[..., 0] + 1) / (py[..., 0] + 1)
        shadow = (ratio > a.shadow_min_ratio) & (ratio < 1.0) & (dC < a.shadow_chroma)
        dY_neg = np.where(shadow, dY_neg * a.shadow_weight, dY_neg)
        d = np.sqrt((a.luma_weight * (dY_pos + dY_neg)) ** 2 + (a.chroma_weight * dC) ** 2)
        d = np.maximum(d - a.noise_k * noise, 0)

        t_lo, t_hi = a.thresh_low + st.thr_offset, a.thresh_high + st.thr_offset
        soft = np.clip((d - t_lo) / (t_hi - t_lo), 0, 1).astype(np.float32)

        return d, soft, plate

    def _components(self, binm):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        if n <= 1:
            return binm
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_area = self.a.min_area * binm.size
        largest = areas.max()
        keep = np.zeros(n, np.uint8)
        for i, ar in enumerate(areas, start=1):
            if ar < min_area or ar < self.a.keep_ratio * largest:
                continue
            if self.a.require_bottom and stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] < binm.shape[0] - 2:
                continue
            keep[i] = 1
        return keep[lab]

    def _fill_holes(self, binm):
        """Fill enclosed holes. A person enters the frame from the bottom, so each blob is
        closed along its own stretch of the bottom edge first: holes there (dark shirt in
        front of dark furniture) are filled too, up to --max-hole-bottom."""
        h, w = binm.shape
        padded = np.vstack([binm, np.zeros((1, w), np.uint8)])
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        for i in range(1, n):
            cols = np.flatnonzero(lab[h - 1] == i)
            if len(cols):
                padded[h, cols.min():cols.max() + 1] = 1
        inv = (1 - padded).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        H = h + 1
        out = padded.copy()
        for i in range(1, n):
            x, y, bw, bh, ar = stats[i]
            if x == 0 or y == 0 or x + bw >= w or y + bh >= H:
                continue
            limit = self.a.max_hole_bottom if y + bh >= h else self.a.max_hole
            if ar <= limit * binm.size:
                out[lab == i] = 1
        return out[:h]

    def status(self) -> str:
        w = self.st.warp
        if self.mode == "ml":
            return "ml-only"
        name = self.plates[self.st.plate_idx].name if self.plates else "-"
        return f"{self.mode} {name} thr{self.st.thr_offset:+.1f} dx={w[0, 2]:+.1f} dy={w[1, 2]:+.1f} cc={self.st.score:.2f} err={self.st.bg_err:.1f}"


# --------------------------------------------------------------------------------------------
# Compositing
# --------------------------------------------------------------------------------------------

def solid_core(alpha: np.ndarray, thr: float = 0.35) -> np.ndarray:
    """Make the inside of the person opaque: a matting model is unsure on large plain areas (crossed
    arms in a dark sweater), and the background shines through. Only where everything within ~1/40
    of the width is probably the person (> thr), so edges, hair and gaps (an arm on the hip) stay as
    the model made them. Worked out at half size; returns a new mask."""
    h, w = alpha.shape
    small = cv2.resize(alpha, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    r = max(2, w // 80)
    # (the body goes on below the picture: the bottom edge does not count as an edge)
    body = cv2.copyMakeBorder((small > thr).astype(np.uint8), 0, 2 * r, 0, 0, cv2.BORDER_REPLICATE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(body, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)[:h // 2]
    core = cv2.GaussianBlur(core.astype(np.float32), (0, 0), r / 3)
    return np.maximum(alpha, cv2.resize(core, (w, h), interpolation=cv2.INTER_LINEAR))


class _MatteDebug(dict):
    """The segmenter's debug pictures in matting mode: the small picture (for the light control,
    every third frame, and the plate preview) is made only when asked for."""

    def __init__(self, frame, ws, matte):
        super().__init__(plate_p=None, ml=matte, fused=matte)
        self._frame, self._ws = frame, ws

    def __missing__(self, key):
        if key not in ("small", "plate"):
            raise KeyError(key)
        small = cv2.GaussianBlur(cv2.resize(self._frame, self._ws, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        self["small"] = self["plate"] = small
        return small


def face_stats(small: np.ndarray, alpha: np.ndarray):
    """(luma, R/B) of the skin pixels in the head area of the detected person, or None."""
    h = alpha.shape[0]
    m = alpha > 0.8
    rows = np.flatnonzero(m.sum(1) > 3)
    if len(rows) < 10:
        return None
    y0 = rows[0]
    y1 = y0 + max(4, int(0.4 * (h - y0)))                 # head: upper 40% of the person
    head = np.zeros_like(m)
    head[y0:y1] = m[y0:y1]
    ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    Y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    skin = head & (cr >= 133) & (cr <= 180) & (cb >= 77) & (cb <= 135) & (Y > 30) & (Y < 245)
    if skin.sum() < 0.002 * m.size:
        return None
    b, g, r = small[skin].reshape(-1, 3).mean(0).astype(np.float64)
    return float(Y[skin].mean()), float(r / max(b, 1.0))


class LightControl:
    """Drives a Logitech Litra Glow (via its lcli tool) while the camera is on: brightness and
    colour temperature are nudged so your face keeps the brightness and warmth learned during
    'calibrate'. The light is switched off with the camera, and when daylight makes it
    unnecessary. lcli cannot read the light's state, so the last values are kept in a file."""

    STATE = Path.home() / ".cache" / "webkam-studio" / "light.json"
    T_MIN, T_MAX = 2700, 6500

    def __init__(self, a):
        self.a = a
        self.cli = a.light
        self.bright, self.temp = 50.0, 4600.0
        try:
            st = json.loads(self.STATE.read_text())
            self.bright, self.temp = float(st["bright"]), float(st["temp"])
        except Exception:
            pass
        self.target = None
        self.bias = (0.0, 1.0)           # light follows the background: (face brightness +, R/B x)
        if a.light_target:
            ty, trb = (float(x) for x in a.light_target.split(","))
            self.target = (ty, trb)
        self.lit = False
        self.sent = (None, None)
        self.acc = []                    # measurements since the last step
        self.last_step = 0.0
        self.too_bright_since = None
        self.q: list[list[str]] = []
        self.cv = threading.Condition()
        threading.Thread(target=self._worker, daemon=True).start()
        if not self.target:
            log("light: no light_target yet - run 'calibrate' to learn it; only on/off for now")

    # -- commands run in a worker thread so the video loop never waits for USB
    def _cmd(self, *args):
        with self.cv:
            self.q.append([self.cli, *map(str, args)])
            self.cv.notify()

    def _worker(self):
        while True:
            with self.cv:
                while not self.q:
                    self.cv.wait()
                cmd = self.q.pop(0)
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                if r.returncode != 0:
                    log("light:", " ".join(cmd[1:]), "failed:", (r.stderr or r.stdout).strip()[-200:])
            except Exception as e:
                log("light:", e)

    def flush(self, timeout=2.0):
        t0 = time.monotonic()
        while self.q and time.monotonic() - t0 < timeout:
            time.sleep(0.02)

    def _save(self):
        try:
            self.STATE.parent.mkdir(parents=True, exist_ok=True)
            self.STATE.write_text(json.dumps({"bright": round(self.bright, 1), "temp": round(self.temp)}))
        except OSError:
            pass

    def _apply(self, force=False):
        b, t = max(1, round(self.bright)), int(round(self.temp / 50) * 50)
        if force or b != self.sent[0]:
            self._cmd("bright", b)
        if force or t != self.sent[1]:
            self._cmd("temp", t)
        self.sent = (b, t)

    def on(self, bright=None, temp=None):
        if bright is not None:
            self.bright, self.temp = float(bright), float(temp)
        self._cmd("on")
        self._apply(force=True)
        self.lit = True
        self.acc.clear()
        self.last_step = time.monotonic() + self.a.light_settle   # let the camera see it first
        log(f"light on ({round(self.bright)}%, {round(self.temp)} K)")

    def state(self):
        return {"on": bool(getattr(self, "lit", False)), "brightness": round(self.bright),
                "temperature": round(self.temp), "background_bias": [round(self.bias[0], 1), round(self.bias[1], 3)]}

    def follow_background(self, stats, strength):
        """stats: (mean luma, R/B) of the background or None. A warm scene asks for a warmer face
        (warmer light), a bright scene for a slightly brighter face; strength 0..1."""
        if stats is None or strength <= 0:
            self.bias = (0.0, 1.0)
            return
        y, rb = stats
        self.bias = (float(np.clip(0.15 * strength * (y - 110), -12, 12)),
                     float(np.clip(rb ** (0.35 * strength), 0.8, 1.25)))

    def off(self, reason=""):
        if self.lit:
            self._cmd("off")
            self.lit = False
            self._save()
            log("light off" + (f" ({reason})" if reason else ""))

    def feed(self, stats):
        """Called per processed frame with face_stats(); steps the controller about once a second."""
        if not self.target:
            return
        if stats is not None:
            self.acc.append(stats)
        now = time.monotonic()
        if now - self.last_step < self.a.light_interval or len(self.acc) < 5:
            return
        y = float(np.median([s[0] for s in self.acc]))
        rb = float(np.median([s[1] for s in self.acc]))
        self.acc.clear()
        self.last_step = now
        ty, trb = self.target
        ty, trb = ty + self.bias[0], trb * self.bias[1]
        ey = ty - y                                    # >0: face too dark

        if not self.lit:                               # off because daylight was enough
            if ey > 2 * self.a.light_deadband:
                self.on(bright=1, temp=self.temp)
            return

        if abs(ey) > self.a.light_deadband:
            self.bright = float(np.clip(self.bright + np.clip(0.3 * ey, -4, 4), 1, 100))
        # face too dark at full power: nothing more the light can do
        # face too bright at minimum power: the light is not needed
        if self.bright <= 1 and ey < -self.a.light_deadband:
            self.too_bright_since = self.too_bright_since or now
            if self.a.light_auto_off and now - self.too_bright_since > 10:
                self.off("enough daylight")
                self.too_bright_since = None
                return
        else:
            self.too_bright_since = None

        ec = np.log(rb / trb)                          # >0: face too warm/red -> cooler light
        if abs(ec) > 0.02:
            self.temp = float(np.clip(self.temp + np.clip(ec * 4000, -150, 150), self.T_MIN, self.T_MAX))
        self._apply()
        if getattr(self.a, "verbose", False):
            log(f"light: face Y {y:.0f}/{ty:.0f} R/B {rb:.2f}/{trb:.2f} -> {round(self.bright)}% "
                f"{round(self.temp)} K")


def cover_resize(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    img = cv2.resize(img, (max(w, round(iw * s)), max(h, round(ih * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])


def replacement_images() -> list[str]:
    """Images in the project directory (the choices offered for --replace)."""
    return [str(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix.lower() in BG_EXT]


def find_replacement(spec: str | None) -> str:
    if spec:
        if spec.startswith("~"):
            spec = os.path.expanduser(spec)
        if spec != "blur" and not spec.startswith("#") and not Path(spec).is_absolute() \
                and (HERE / spec).exists():
            return str(HERE / spec)
        return spec
    for p in sorted(HERE.iterdir()):
        if p.is_file() and p.suffix.lower() in BG_EXT:
            return str(p)
    return "blur"


class Compositor:
    # a moving background (video / animated image) plays on; a new Compositor with the same
    # file, size and blur keeps the player, anything else closes it
    _player: list = [None]

    on_error = None                          # set by cmd_run: reports a problem to the tray

    def __init__(self, a):
        self.a = a
        self.spec = find_replacement(a.replace)
        try:
            self.reload()
        except (SystemExit, Exception) as e:
            # a missing or broken background must never take the camera down: blur the room
            msg = f"background {self.spec!r} cannot be used ({e}) - blurring the room instead"
            log(msg)
            if Compositor.on_error is not None:
                Compositor.on_error(msg)
            self.spec = "blur"
            self.reload()

    def kind(self):
        if self.player is not None:
            return "video" if isinstance(self.player, animated.Video) else "animated"
        return "blur" if self.spec == "blur" else "colour" if self.spec.startswith("#") else "image"

    def reload(self):
        a, spec = self.a, self.spec
        self.image = self.player = None
        sigma = a.image_blur * a.height / 720 if a.image_blur > 0 else 0.0
        old = Compositor._player[0]
        if spec not in ("blur",) and not spec.startswith("#") and animated.is_moving(spec):
            key = (spec, a.width, a.height, sigma)
            if old is not None and old.key == key:
                self.player = old
            else:
                if old is not None:
                    old.close()
                try:
                    self.player = animated.open_player(spec, a.width, a.height, sigma, log=log, max_fps=a.fps)
                except Exception as e:
                    Compositor._player[0] = None
                    raise SystemExit(f"cannot play background {spec!r}: {e}")
                log("replacement:", spec, f"({'video, ' + self.player.decoder if isinstance(self.player, animated.Video) else 'animated image, %d frames' % len(self.player.frames)})")
            Compositor._player[0] = self.player
            return
        if old is not None:
            old.close()
            Compositor._player[0] = None
        if spec.startswith("#") and len(spec) == 7:
            r, g, b = (int(spec[i:i + 2], 16) for i in (1, 3, 5))
            self.image = np.full((a.height, a.width, 3), (b, g, r), np.uint8)
        elif spec != "blur":
            img = cv2.imread(spec, cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f"cannot read replacement image {spec!r}")
            self.image = cover_resize(img, a.width, a.height)
            if a.image_blur > 0:
                # fake depth of field: done once at load, costs nothing per frame
                sigma = a.image_blur * a.height / 720
                self.image = cv2.GaussianBlur(self.image, (0, 0), sigma)
        log("replacement:", spec)

    fx: effects.Effects | None = None        # set once by cmd_run, shared by every Compositor

    def bg_stats(self):
        """(mean luma, R/B) of the background, for the light; None for the (blurred) real room."""
        img = None
        if self.player is not None:
            now = time.monotonic()
            if now - getattr(self, "_stats_t", 0) > 2 and getattr(self.player, "current", None) is not None:
                self._stats_t, self._stats = now, None
                img = self.player.current if isinstance(self.player, animated.Video) else self.player.frames[0]
            else:
                return getattr(self, "_stats", None)
        elif self.image is not None:
            if getattr(self, "_stats", None) is not None:
                return self._stats
            img = self.image
        if img is None:
            return None
        m = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32).mean(0) + 1
        self._stats = (float(m @ np.array([0.114, 0.587, 0.299])), float(m[2] / m[0]))
        return self._stats

    def background(self, frame, alpha=None):
        if self.player is not None:
            self.player.paused = bool(getattr(self.a, "background_paused", False))
            return self.player.frame()
        if self.image is not None:
            return self.image
        if alpha is not None and self.fx is not None and getattr(self.a, "portrait", False) and self.fx.quality < 2:
            return self.fx.portrait_background(frame, alpha)
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), self.a.blur / 8)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def compose(self, frame, alpha):
        if self.fx is not None and (self.fx.wanted() or (self.image is None and self.player is None
                                                         and getattr(self.a, "portrait", False))):
            return self.fx.compose(frame, alpha, self.background)
        bg = self.background(frame)
        return cv2.blendLinear(frame, bg, alpha, 1.0 - alpha)


def render_view(view, frame, alpha, seg: Segmenter, comp: Compositor, fps: float, composite=None):
    """composite: the finished picture of this frame, if already made (the preview of another
    view then does not compose a second time - that would also step the effects twice)."""
    h, w = frame.shape[:2]
    if view == "composite":
        return composite if composite is not None else comp.compose(frame, alpha)
    if view == "mask":
        return cv2.cvtColor((alpha * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if view == "diff":
        # red = plate difference, green = AI net (yellow = both agree), blue = final decision
        dbg = seg.debug
        z = np.zeros_like(dbg["fused"])
        r = dbg["plate_p"] if dbg["plate_p"] is not None else z
        g = dbg["ml"] if dbg["ml"] is not None else z
        img = (np.dstack([dbg["fused"] * 0.6, g, r]) * 255).clip(0, 255).astype(np.uint8)
        return cv2.resize(img, (w, h))
    if view == "plate":
        return cv2.resize(seg.debug["plate"], (w, h))
    # split: 2x2 grid
    hw, hh = w // 2, h // 2
    tiles = [frame, render_view("plate", frame, alpha, seg, comp, fps),
             render_view("diff", frame, alpha, seg, comp, fps),
             composite if composite is not None else comp.compose(frame, alpha)]
    tiles = [cv2.resize(t, (hw, hh), interpolation=cv2.INTER_AREA) for t in tiles]
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    grid = cv2.resize(grid, (w, h))
    cv2.putText(grid, f"{seg.status()}  {fps:.0f}fps", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2, cv2.LINE_AA)
    return grid


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------

def light_for_capture(a):
    """Plates must be captured with the light as it is during use (it also lights the wall)."""
    if not getattr(a, "light", ""):
        return None
    light = LightControl(a)
    light.on()                    # last values the controller used
    light.flush()
    return light


def chime(name: str):
    """Audible cue (you are away from the screen while capturing)."""
    snd = Path("/usr/share/sounds/freedesktop/stereo") / f"{name}.oga"
    if snd.exists():
        subprocess.Popen(["pw-play", str(snd)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("\a", end="", file=sys.stderr, flush=True)


def countdown(src: "Source", seconds: int, what: str):
    for i in range(seconds, 0, -1):
        log(f"{what} ... {i}")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1:
            src.read()                          # keep auto-exposure settling


def cmd_capture_bg(a):
    Gst.init(None)
    a.bg_dir.mkdir(parents=True, exist_ok=True)
    light = light_for_capture(a)
    src = Source(a)
    src.start()
    try:
        countdown(src, a.delay, "leave the camera view")
        chime("bell")
        frames = []
        while len(frames) < a.frames:
            f = src.read()
            if f is not None:
                frames.append(f)
        log(f"captured {len(frames)} frames")
    finally:
        src.stop()
        if light:
            light.off()
            light.flush()
    stack = np.stack(frames).astype(np.float32)
    med = np.median(stack, axis=0).astype(np.uint8)
    std = stack.std(axis=0).max(axis=2)
    out = a.bg_dir / f"{a.name}.png"
    cv2.imwrite(str(out), med)
    cv2.imwrite(str(a.bg_dir / f"{a.name}{NOISE_SUFFIX}.png"), np.clip(std * NOISE_SCALE, 0, 255).astype(np.uint8))
    log(f"saved {out}  (median noise {np.median(std):.2f})")
    chime("complete")


def cmd_capture_sweep(a):
    """Record a video of the empty scene while the desk travels, then build plates from it."""
    Gst.init(None)
    vdir = a.bg_dir / "sweeps"
    vdir.mkdir(parents=True, exist_ok=True)
    video = vdir / f"{a.name}.avi"
    light = light_for_capture(a)
    src = Source(a)
    src.start()
    n = 0
    try:
        countdown(src, a.delay, "leave the camera view")
        vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (a.width, a.height))
        if not vw.isOpened():
            raise SystemExit(f"cannot write {video}")
        chime("bell")
        log(f"RECORDING {a.duration}s - now move the desk through its whole range "
            f"(all the way down, all the way up, and back)")
        t0, last = time.monotonic(), None
        while (el := time.monotonic() - t0) < a.duration:
            f = src.read()
            if f is None:
                continue
            vw.write(f)
            n += 1
            left = int(a.duration - el)
            if left % 5 == 0 and left != last:
                last = left
                log(f"  {left}s left")
        vw.release()
    finally:
        src.stop()
        if light:
            light.off()
            light.flush()
    chime("complete")
    log(f"recorded {n} frames -> {video}")
    build_plates_from_video(a, video, a.name)


TRAINING_HINTS = {
    "chair": "EMPTY CHAIR: put the chair somewhere, step out of view for ~5s, then move/turn it "
             "(behind the desk, left, right, turned, tilted back, desk up and down) and step out again",
    "person": "YOU IN THE CHAIR: sit, talk, turn, lean back against the headrest, lean to the sides, "
              "stand up and sit down, roll the chair around; change the desk height a few times",
}


def cmd_capture_training(a):
    """Record a clip for fine-tuning the person model (videos go to backgrounds/training/)."""
    Gst.init(None)
    vdir = a.bg_dir / "training"
    vdir.mkdir(parents=True, exist_ok=True)
    video = vdir / f"{a.kind}_{time.strftime('%Y%m%d_%H%M%S')}.avi"
    light = light_for_capture(a)
    src = Source(a)
    src.start()
    n = 0
    try:
        log(TRAINING_HINTS[a.kind])
        countdown(src, a.delay, "get ready")
        vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), a.fps, (a.width, a.height))
        if not vw.isOpened():
            raise SystemExit(f"cannot write {video}")
        chime("bell")
        log(f"RECORDING {a.duration}s")
        t0, last = time.monotonic(), None
        while (el := time.monotonic() - t0) < a.duration:
            f = src.read()
            if f is None:
                continue
            vw.write(f)
            n += 1
            left = int(a.duration - el)
            if left % 10 == 0 and left != last:
                last = left
                log(f"  {left}s left")
                if left:
                    chime("message")
        vw.release()
    finally:
        src.stop()
        if light:
            light.off()
            light.flush()
    chime("complete")
    log(f"recorded {n} frames -> {video}")


def cmd_build_plates(a):
    build_plates_from_video(a, Path(a.video), a.name or Path(a.video).stem)


def track_offsets(video: Path, tw: int = 320):
    """Cumulative (dx, dy) of the scene in every frame, relative to the first frame,
    in units of tracking-resolution pixels. Keyframe-based phase correlation (little drift)."""
    cap = cv2.VideoCapture(str(video))
    offs, key, key_off, win, th = [], None, np.zeros(2), None, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if th is None:
            th = round(tw * f.shape[0] / f.shape[1])
            win = cv2.createHanningWindow((tw, th), cv2.CV_32F)
        g = cv2.cvtColor(cv2.resize(f, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        if key is None:
            key, cur = g, np.zeros(2)
        else:
            (dx, dy), resp = cv2.phaseCorrelate(key, g, win)
            cur = key_off + (dx, dy) if resp > 0.03 else (offs[-1] if offs else key_off)
            if np.abs(cur - key_off).max() > 0.08 * th:         # re-key to limit overlap loss
                key, key_off = g, cur.copy()
        offs.append(np.array(cur, dtype=np.float64))
    cap.release()
    return np.array(offs), tw, th


def build_plates_from_video(a, video: Path, name: str):
    log(f"tracking camera movement in {video} ...")
    offs, tw, th = track_offsets(video)
    if len(offs) < 10:
        raise SystemExit("video too short")
    dy = offs[:, 1]
    lo, hi = float(dy.min()), float(dy.max())
    step = a.step * th
    nb = int(np.ceil((hi - lo) / step)) + 1 if hi - lo > step * 0.5 else 1
    centers = np.linspace(lo, hi, nb) if nb > 1 else np.array([np.median(dy)])
    log(f"view moved {100 * (hi - lo) / th:.0f}% of the frame height -> {nb} plates")
    if hi - lo < 0.02 * th:
        log("warning: hardly any movement detected - did the desk move?")
    member = np.abs(dy[:, None] - centers[None, :]).argmin(1)

    # choose up to N frames per plate, spread over time (median removes passers-by)
    chosen: dict[int, int] = {}
    for b in range(nb):
        idx = np.flatnonzero(member == b)
        if len(idx) == 0:
            continue
        # prefer frames closest to the bin centre, then spread in time
        idx = idx[np.argsort(np.abs(dy[idx] - centers[b]))][:max(a.per_plate * 3, 1)]
        idx = np.sort(idx)[np.linspace(0, len(idx) - 1, min(a.per_plate, len(idx))).astype(int)]
        for i in idx:
            chosen[int(i)] = b

    pw, ph = a.plate_width, round(a.plate_width * th / tw)
    sc = pw / tw
    stacks: dict[int, list] = {b: [] for b in range(nb)}
    cap = cv2.VideoCapture(str(video))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        b = chosen.get(i)
        if b is not None:
            f = cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32)
            cx = float(np.median(offs[member == b, 0]))
            t = np.float32([[1, 0, (cx - offs[i, 0]) * sc], [0, 1, (centers[b] - offs[i, 1]) * sc]])
            warped = cv2.warpAffine(f, t, (pw, ph), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 3)
            stacks[b].append((abs(centers[b] - offs[i, 1]), warped))
        i += 1
    cap.release()

    for old in a.bg_dir.glob(f"{name}_[0-9][0-9]*.png"):
        old.unlink()
    for b in range(nb):
        if not stacks[b]:
            continue
        st = np.stack([w for _, w in stacks[b]])
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore")
            med = np.nanmedian(st, axis=0)
            std = np.nanstd(st, axis=0).max(axis=2)
        # pixels never covered (edge of the frame): take the best-aligned frame, edge-extended
        fb = min(stacks[b], key=lambda x: x[0])[1]
        hole = np.isnan(med)
        if hole.any():
            valid = (~np.isnan(fb[..., 0])).astype(np.uint8)
            fill = cv2.inpaint(np.nan_to_num(fb).clip(0, 255).astype(np.uint8), 1 - valid, 3,
                               cv2.INPAINT_TELEA).astype(np.float32)
            med[hole] = fill[hole]
        std = np.nan_to_num(std, nan=0.0)
        base = a.bg_dir / f"{name}_{b:02d}"
        cv2.imwrite(str(base) + ".png", med.clip(0, 255).astype(np.uint8))
        cv2.imwrite(str(base) + NOISE_SUFFIX + ".png", np.clip(std * NOISE_SCALE, 0, 255).astype(np.uint8))
        log(f"  {base.name}.png  height offset {100 * (centers[b] - lo) / th:4.0f}%  "
            f"from {len(stacks[b])} frames")
    log(f"done - {nb} plates in {a.bg_dir} (send SIGHUP to a running WebKam Studio to reload)")


def cmd_calibrate(a):
    """Lock exposure and white balance to what the camera's automatic mode chooses right now."""
    Gst.init(None)
    if a.input != "v4l2" or a.source:
        raise SystemExit("calibrate needs --input v4l2")
    dev = a.device or default_v4l2_device()
    a.camera_controls = ""                     # start from automatic mode, not old locked values
    a.color_gains = ""
    src = Source(a)

    def ctl(**kw):
        apply_camera_controls(dev, {k: v for k, v in kw.items()})

    def measure(settle=0.6):
        t0 = time.monotonic()
        while time.monotonic() - t0 < settle:  # let the sensor apply the new setting
            src.read()
        fs = [f for f in (src.read() for _ in range(5)) if f is not None]
        m = np.mean([cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA).reshape(-1, 3).mean(0)
                     for f in fs], axis=0)      # mean B, G, R
        return m

    ctl(auto_exposure=3, white_balance_automatic=1, exposure_dynamic_framerate=0)
    light = None
    if a.light:
        # calibrate with the light at a middle setting, so the controller can go both ways
        light = LightControl(a)
        light.on(bright=a.light_calib_bright, temp=a.light_calib_temp)
        light.flush()
    src.start()
    face_ref = None
    try:
        # the camera may still hold locked values from a previous run: re-enable the automatic
        # modes while streaming and wait until brightness and colour actually stop changing
        ctl(auto_exposure=3, white_balance_automatic=1)
        log("automatic mode, waiting until it has settled ...")
        prev = measure(settle=3.0)
        t0 = time.monotonic()
        while True:
            ref = measure(settle=1.5)
            d = np.abs(ref / np.maximum(prev, 1) - 1).max()
            if d < 0.01 or time.monotonic() - t0 > 25:
                break
            log(f"  still adjusting (B,G,R {ref.round(0).tolist()})")
            prev = ref
        if time.monotonic() - t0 > 25:
            log("warning: automatic mode did not settle within 25 s")
        if light:
            net = make_net(a.model)
            ws = (a.work_width, round(a.work_width * a.height / a.width))
            fs = []
            for _ in range(15):
                f = src.read()
                if f is None:
                    continue
                small = cv2.GaussianBlur(cv2.resize(f, ws, interpolation=cv2.INTER_AREA), (0, 0), 1.0)
                st = face_stats(small, net(small))
                if st:
                    fs.append(st)
            if len(fs) >= 5:
                face_ref = (float(np.median([x[0] for x in fs])), float(np.median([x[1] for x in fs])))
                log(f"face reference: brightness {face_ref[0]:.0f}, R/B {face_ref[1]:.2f}")
            else:
                log("warning: no face found - sit at the desk as usual; light target not learned")
        ref_y = float(ref @ [0.114, 0.587, 0.299])
        ref_bg, ref_rg = ref[0] / ref[1], ref[2] / ref[1]
        log(f"auto: brightness {ref_y:.1f}  B/G {ref_bg:.3f}  R/G {ref_rg:.3f}")

        # --- exposure: binary search (log scale); 333 x 100us = 1/30 s keeps 30 fps
        ctl(auto_exposure=1, gain=0)
        lo, hi = 3.0, float(a.max_exposure)
        for _ in range(9):
            mid = (lo * hi) ** 0.5
            ctl(exposure_time_absolute=int(mid))
            y = float(measure() @ [0.114, 0.587, 0.299])
            log(f"  exposure {int(mid):4d} -> {y:.1f}")
            lo, hi = (mid, hi) if y < ref_y else (lo, mid)
        exposure = int(round((lo * hi) ** 0.5))
        ctl(exposure_time_absolute=exposure)
        gain = 0
        y = float(measure() @ [0.114, 0.587, 0.299])
        if y < ref_y * 0.9:                    # too dark even at the longest exposure: add gain
            glo, ghi = 0, 255
            while ghi - glo > 4:
                g = (glo + ghi) // 2
                ctl(gain=g)
                y = float(measure() @ [0.114, 0.587, 0.299])
                glo, ghi = (g, ghi) if y < ref_y else (glo, g)
            gain = (glo + ghi) // 2
            ctl(gain=gain)
        log(f"exposure {exposure} (x100us), gain {gain}")

        # --- white balance: this webcam's manual WB cannot reach neutral at any temperature,
        # so lock it at the temperature that needs the least correction and match the automatic
        # colours with fixed software gains (applied to every frame in Source.read)
        ctl(white_balance_automatic=0)
        best = None
        for t in range(2000, 7501, 500):
            ctl(white_balance_temperature=t)
            m = measure()
            gb, gr = ref_bg / (m[0] / m[1]), ref_rg / (m[2] / m[1])
            cost = max(abs(np.log(gb)), abs(np.log(gr)))
            log(f"  {t} K -> B/G {m[0] / m[1]:.3f} R/G {m[2] / m[1]:.3f}  needs gains B {gb:.2f} R {gr:.2f}")
            if best is None or cost < best[0]:
                best = (cost, t, gb, gr)
        _, temp, gb, gr = best
        ctl(white_balance_temperature=temp)
        m = measure(settle=1.5)                # re-measure at the chosen setting
        gb, gr = ref_bg / (m[0] / m[1]), ref_rg / (m[2] / m[1])
        color_gains = f"{gb:.3f},1.000,{gr:.3f}"
        log(f"white balance locked at {temp} K + software gains B {gb:.3f} R {gr:.3f}")
    finally:
        src.stop()
        if light:
            light.off()
            light.flush()

    controls = (f"auto_exposure=1,exposure_dynamic_framerate=0,exposure_time_absolute={exposure},"
                f"gain={gain},white_balance_automatic=0,white_balance_temperature={temp}")
    if a.lock_focus:
        controls += f",focus_automatic_continuous=0,focus_absolute={a.lock_focus}"
    log("camera_controls =", controls)
    log("color_gains =", color_gains)
    if a.write_config:
        set_config_value(a.config, "camera_controls", controls)
        set_config_value(a.config, "color_gains", color_gains)
        if face_ref:
            set_config_value(a.config, "light_target", f"{face_ref[0]:.1f},{face_ref[1]:.3f}")
        log(f"written to {a.config} - restart WebKam Studio, then re-run capture-sweep so the plates match")


def set_config_value(cfg: Path, key: str, value: str):
    """Set a top-level string key in the TOML config, keeping comments and layout."""
    import re
    text = cfg.read_text() if cfg.exists() else ""
    line = f'{key} = "{value}"'
    pat = rf"^#?\s*{key}\s*=.*$"
    if re.search(pat, text, flags=re.M):
        text = re.sub(pat, line, text, count=1, flags=re.M)
    else:   # top-level keys must come before the first [section]
        m = re.search(r"^\[", text, flags=re.M)
        text = text[:m.start()] + line + "\n\n" + text[m.start():] if m else text + "\n" + line + "\n"
    cfg.write_text(text)


def make_segmenter(a) -> Segmenter:
    plates = load_plates(a.bg_dir, (a.work_width, round(a.work_width * a.height / a.width)))
    mode = a.segmenter
    if not plates:
        if mode == "plate":
            raise SystemExit(f"no background plates in {a.bg_dir} - run: webkam_studio.py capture-sweep")
        log(f"no background plates in {a.bg_dir} - using the AI model only")
        mode = "ml"
    else:
        log("plates:", ", ".join(p.name + (" (learned)" if p.learned else "") for p in plates))
    net = None
    if mode != "plate":
        try:
            net = make_net(a.model)
        except (SystemExit, ImportError, Exception) as e:
            if a.model == "landscape":
                raise
            # (a.model stays as set: the fallback is only for this run, never saved to the config)
            log(f"{e} - falling back to --model landscape")
            net = make_net("landscape")
    log("segmenter:", mode)
    return Segmenter(a, plates, net, mode)


def cmd_snapshot(a):
    Gst.init(None)
    a.veto_sync = True          # reproducible: run the veto model on every frame
    seg, comp = make_segmenter(a), Compositor(a)
    if a.image:
        frame = cv2.resize(cv2.imread(a.image), (a.width, a.height))
        frames = [frame] * 10
    else:
        src = Source(a)
        src.start()
        frames = [f for f in (src.read() for _ in range(30)) if f is not None][-10:]
        src.stop()
    t0 = time.perf_counter()
    for f in frames:                          # a few iterations: alignment/gains/temporal settle
        alpha = seg.process(f)
    dt = (time.perf_counter() - t0) / len(frames)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    frame = frames[-1]
    cv2.imwrite(str(out / "frame.png"), frame)
    cv2.imwrite(str(out / "mask.png"), (alpha * 255).astype(np.uint8))
    cv2.imwrite(str(out / "composite.png"), comp.compose(frame, alpha))
    cv2.imwrite(str(out / "split.png"), render_view("split", frame, alpha, seg, comp, 1 / dt))
    log(f"{seg.status()}  {dt * 1000:.1f} ms/frame -> {out}")


def cmd_run(a):
    Gst.init(None)
    cv2.setNumThreads(a.threads)
    dev = a.device or default_v4l2_device()
    a.cam_modes = camera_modes(dev) or [(a.width, a.height, a.fps)]
    if a.modes:
        a.out_modes = [tuple(int(x) for x in re.split("[x@]", m)) + ((a.fps,) if "@" not in m else ())
                       for m in a.modes.replace(" ", "").split(",") if m]
    else:
        # every resolution the camera has, at our frame rate; the configured size first (= default)
        a.out_modes = [(a.width, a.height, a.fps)] + sorted(
            {(w, h, a.fps) for w, h, _ in a.cam_modes} - {(a.width, a.height, a.fps)},
            key=lambda m: (-m[0] * m[1]))
    out_size = (a.width, a.height)
    a.width, a.height = capture_size(*out_size, a)
    fx = Compositor.fx = effects.Effects(a)
    early_errors: list[str] = []          # (problems before the D-Bus server is up: shown once it is)
    Compositor.on_error = lambda m: early_errors.append(f"{time.strftime('%H:%M:%S')} {m}")
    gestures = [None]

    later: list = []                         # work handed back by download threads, run by the main loop

    def report(msg):
        log(msg)
        if control is not None:
            control.errors.append(f"{time.strftime('%H:%M:%S')} {msg}")

    def update_gestures():
        """Start the recognizer the first time gestures are switched on; pause it when off."""
        if gestures[0] is not None:
            gestures[0].enabled = bool(a.gestures)
            return
        if not a.gestures:
            return
        path = HERE / "models" / "gesture_recognizer.task"
        if not path.exists():
            # in the background: a slow download must not stall the camera (the watchdog)
            log("downloading", effects.Gestures.MODEL_URL, "(gestures start when it is done)")

            def fetched(err):
                if err is not None:
                    later.append(lambda: report(f"gesture model: {err}"))
                else:
                    later.append(update_gestures)
            fetch_async("gestures", lambda: download(effects.Gestures.MODEL_URL, path), fetched)
            return
        try:
            gestures[0] = effects.Gestures(path, lambda r: (log("gesture:", r), fx.trigger(r)), log=log)
            log("gestures on")
        except ImportError:
            a.gestures = False
            raise RuntimeError("gestures need the mediapipe package: .venv/bin/pip install mediapipe")
    seg, comp = make_segmenter(a), Compositor(a)
    out = [make_output(a)]
    src = Source(a)

    def push(img):
        try:
            out[0].push(img)
        except RuntimeError as e:
            # e.g. a client failed format negotiation: rebuild the virtual camera instead of dying
            log("output error:", e, "- recreating the virtual camera")
            if not out[0].close():
                log("cannot recover in-process - exiting for a clean restart")
                os._exit(3)
            time.sleep(1)
            out[0] = make_output(a)
    view = [a.view]
    reload_req = threading.Event()
    stop = threading.Event()

    # compose + scale + YUY2 + write run on their own thread, in parallel with the next frame's
    # segmentation (OpenCV releases the GIL); only the newest job is kept
    job, job_ev, ptick = [None], threading.Event(), [time.monotonic()]
    pstat = [0, 0.0]                      # frames composed, seconds spent (for auto quality)
    missing = [False]                     # the camera is gone (unplugged): wait quietly
    winout = WindowOutput()
    rec = recorder.Recorder(log)
    rec.on_error = lambda m: report(m)

    def window_sink(img):
        if a.presenter_output == "window":
            winout.write(img)
        rec.feed("window", img)
    fx.window_sink = window_sink
    fx.mic = micmute.MicMute(a.mute_sources, log)
    posture = automation.Posture(a.bg_dir, 0, log)

    def standing_from():
        return a.standing_from or max(1, (len(posture.plates) + 1) // 2)
    posture.standing_from = standing_from()
    schedule = {"idx": None, "t": 0.0}

    def follow_schedule(force=False):
        """Time-of-day backgrounds: at each listed time the background switches (once; a choice
        by hand holds until the next time comes)."""
        if not a.time_backgrounds or control is None or (not force and time.monotonic() - schedule["t"] < 10):
            return
        schedule["t"] = time.monotonic()
        try:
            cur = automation.scheduled(automation.parse_schedule(a.time_backgrounds))
        except ValueError as e:
            log(e)
            return
        if cur is None or cur[0] == schedule["idx"]:
            return
        schedule["idx"] = cur[0]
        if str(a.replace) != cur[1]:
            log(f"time of day: background {cur[1]}")
            try:
                control.set_values({"replace": cur[1]}, from_scene=True)
            except ValueError as e:
                log("time of day:", e)

    def present(item):
        job[0] = item
        job_ev.set()

    # the tray's preview: made here from the frame that goes out anyway, only while it is asked for
    pv = {"until": 0.0, "view": "composite", "width": 480, "jpeg": b""}

    def make_preview(out_img, v, frame, alpha, seg_, comp_, fps_):
        img = out_img if pv["view"] == v else render_view(pv["view"], frame, alpha, seg_, comp_, fps_,
                                                          composite=out_img if v == "composite" else None)
        w = pv["width"]
        img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            pv["jpeg"] = buf.tobytes()

    perr = [0.0]
    last_good = [None]

    def safe_picture(frame, alpha, last):
        h, w = frame.shape[:2]
        if last is not None and last.shape == frame.shape:
            return last
        small = cv2.GaussianBlur(cv2.resize(frame, (w // 8, h // 8), interpolation=cv2.INTER_AREA), (0, 0), 4)
        room = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        try:
            return cv2.blendLinear(frame, room, alpha, 1.0 - alpha)
        except Exception:
            return room

    def presenter():
        # the thread that composes and sends every frame: it must never end while we run
        while not stop.is_set():
            try:
                presenter_step()
            except Exception:
                log("compose thread error (going on):\n" + traceback.format_exc())
                time.sleep(0.05)

    def presenter_step():
        if not job_ev.wait(0.5):
            ptick[0] = time.monotonic()
            return
        job_ev.clear()
        item, job[0] = job[0], None
        ptick[0] = time.monotonic()
        if item is None:
            return
        if item[0] == "idle":
            pv["jpeg"] = b""
            push(item[1])
        else:
            _, frame, alpha, v, seg_, comp_, fps_ = item
            tr = time.perf_counter()
            try:
                img = render_view(v, frame, alpha, seg_, comp_, fps_)
                last_good[0] = img
            except Exception:
                # one bad frame must never stop the camera - and never show the real room:
                # the last good picture, else you over the blurred room, else all blurred
                if time.monotonic() - perr[0] > 30:
                    perr[0] = time.monotonic()
                    log("compose failed (sending a safe picture):\n" + traceback.format_exc())
                    if control is not None:
                        control.errors.append(f"{time.strftime('%H:%M:%S')} compose failed - see the log")
                img = safe_picture(frame, alpha, last_good[0])
            pstat[0] += 1
            pstat[1] += time.perf_counter() - tr
            push(img)
            rec.feed("camera", img)
            if time.monotonic() < pv["until"]:
                try:
                    make_preview(img, v, frame, alpha, seg_, comp_, fps_)
                except Exception as e:          # a preview must never stop the camera
                    log("preview failed:", e)
                    pv["until"] = 0.0
        ptick[0] = time.monotonic()
    threading.Thread(target=presenter, daemon=True).start()

    def on_hup(*_):
        reload_req.set()

    def on_usr1(*_):
        view[0] = VIEWS[(VIEWS.index(view[0]) + 1) % len(VIEWS)]
        log("view:", view[0])

    signal.signal(signal.SIGHUP, on_hup)
    signal.signal(signal.SIGUSR1, on_usr1)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    # on-demand: only open the real camera while someone consumes the virtual one
    consumers = [not a.on_demand]
    # pwcam-out announces the node and its formats without frames, so it can start idle;
    # the gst output only shows up once real frames flow, so it starts briefly with the camera
    warm_start = a.on_demand and not isinstance(out[0], PwcamOutput)
    last_seen = [time.monotonic() if warm_start else -1e9]

    watch_until = [0.0]                 # the tray's window is open: keep the camera on for its preview
    apps = [False]                      # a real app consumes the virtual camera
    app_names: list = [[]]
    control_ref = [None]                # the D-Bus control, once it exists (used by poll_consumers)

    def poll_consumers():
        # react fast when an app opens us (cheap with pwcam-out; the gst fallback asks pw-dump)
        while not stop.wait(1.5 if src.running else 0.4 if isinstance(out[0], PwcamOutput) else 1.0):
            try:
                poll_consumers_once()
            except Exception as e:      # (this thread must not die: the camera would stay on/off)
                log("consumer check failed:", e)

    def poll_consumers_once():
        o = out[0]
        c = o.streaming if isinstance(o, PwcamOutput) else node_has_consumers(a.node_name)
        if bool(c) != apps[0] or (c and time.monotonic() - getattr(poll_consumers, "t", 0) > 10):
            poll_consumers.t = time.monotonic()
            names = consumer_apps(a.node_name) if c else []
            if names != app_names[0]:
                app_names[0] = names
                if names:
                    log("used by: " + ", ".join(names))
                    if control_ref[0]:
                        control_ref[0].auto_scene(names)
        apps[0] = bool(c)
        if c or time.monotonic() < watch_until[0] or rec.active:   # (a recording keeps it on too)
            last_seen[0] = time.monotonic()
        consumers[0] = c is None or c or time.monotonic() - last_seen[0] < a.idle_timeout
    if a.on_demand:
        threading.Thread(target=poll_consumers, daemon=True).start()
        consumers[0] = warm_start  # gst: start briefly so the node gets announced with real frames

    log(f'virtual camera "{a.node_description}" (node.name={a.node_name}) is up; '
        f"SIGUSR1 cycles views, SIGHUP reloads config/plates/replacement")
    idle_frame = np.zeros((a.height, a.width, 3), np.uint8)
    fps, t_last, n = 0.0, time.monotonic(), 0
    timing = np.zeros(3)                  # per-frame: waiting for the camera, segmentation, rest
    light = LightControl(a) if a.light else None
    # diagnostics + self-healing: SIGUSR2 dumps all thread stacks; if the main loop stalls,
    # dump stacks and exit so systemd (Restart=on-failure) brings the camera back
    faulthandler.register(signal.SIGUSR2, all_threads=True)
    tick = [time.monotonic()]
    last_save = [time.monotonic()]
    last_item = [None]                    # newest (frame, alpha, seg, comp, fps), for the preview
    stats = {"fps": 0.0, "segmentation_ms": 0.0, "frame_wait_ms": 0.0}

    def state(raw=False):
        if raw:
            return last_item[0]
        o = out[0]
        return {
            "camera_on": src.running,
            "apps": apps[0],
            "preview_hold": time.monotonic() < watch_until[0],
            "client": list(o.mode) if isinstance(o, PwcamOutput) and src.running else None,
            "capture": [a.width, a.height],
            "view": view[0],
            "image": comp.spec,
            "image_kind": comp.kind(),
            "video_decoder": getattr(comp.player, "decoder", None),
            "model_in_use": getattr(seg.net, "name", a.model) if seg.net is not None else None,
            "veto_active": seg.veto is not None,
            "segmenter": seg.status() if src.running else seg.mode,
            # what the detection settings act on: hybrid / plate / ml / matte (AI alone with a
            # matting model: its own edges are used, so the edge settings do nothing either)
            "detection": ("matte" if seg.mode == "ml" and getattr(seg.net, "full_input", False) else seg.mode),
            "light": light.state() if light else None,
            "app_names": app_names[0],
            "presenter_state": (fx.screen.state if fx.screen else "off"),
            "brb_showing": fx.brb.k > 0,
            "away": fx.brb.away,
            "low_light_active": fx.low_light.active,
            "camera_missing": missing[0],
            "quality_level": quality["level"],
            "compose_ms": quality["compose_ms"],
            "output_fps": quality["out_fps"],
            "reactions_running": fx.active(),
            "last_reaction": fx.last_reaction,
            "gesture_seen": gestures[0].last_seen[0] if gestures[0] and gestures[0].last_seen else None,
            "mic_muted": fx.mic.muted if fx.mic else None,
            "recording": rec.state(),
            **(posture.status() if posture.usable else {"posture": None}),
            "standing_from": standing_from(),
            **stats,
        }
    control = ControlServer(a, state, watch_until, pv) if a.control else None
    if control is not None:
        control.errors.extend(early_errors)
        Compositor.on_error = lambda m: control.errors.append(f"{time.strftime('%H:%M:%S')} {m}")
    def react(name):
        if name == "lower_third":
            fx.show_lower_third()
        else:
            fx.trigger(name)

    def choose_screen():
        screencast.ScreenCast.forget_choice()
        screen_reset[0] = True

    screen_reset = [False]
    quality = {"level": 0, "bad": 0, "good": 0, "compose_ms": 0.0, "out_fps": 0.0}
    control_ref[0] = control
    def record(action):
        """Record: start / stop / toggle. The output window's picture while it shows the
        presenter overlay, else the camera picture."""
        if action == "toggle":
            action = "stop" if rec.active else "start"
        if action == "stop":
            info = rec.stop()
            return {"ok": True, "recording": None, "finished": info}
        if action != "start":
            raise ValueError("action: start, stop or toggle")
        if rec.active:
            return {"ok": True, "recording": rec.state()}
        window = a.presenter != "off" and a.presenter_output == "window"
        size = window_size(a) if window else (a.width, a.height)
        folder = Path(a.record_dir).expanduser() if a.record_dir else recorder.videos_dir()
        path = folder / time.strftime("WebKam Studio %Y-%m-%d %H-%M-%S.mp4")
        mic = (recorder.default_source() or "") if a.record_audio else None
        rec.start(path, "window" if window else "camera", size, mic, a.fps)
        watch_until[0] = max(watch_until[0], time.monotonic() + 3)     # the camera comes on now
        return {"ok": True, "recording": rec.state()}

    if control:
        control.on_react = react
        control.on_choose_screen = choose_screen
        control.on_record = record
    try:
        update_gestures()
    except Exception as e:
        log("gestures:", e)

    def apply_control():
        nonlocal seg, comp
        changes, reload_cfg = control.take()
        if reload_cfg:
            reload_req.set()
        kinds = set()
        before = {}
        for k, v in changes:
            kind = TUNABLES[k][0]
            if kind == "view":
                view[0] = v
            else:
                before.setdefault(k, getattr(a, k, None))
                setattr(a, k, v)
            kinds.add(kind)
        if not changes:
            return
        log("tray: " + ", ".join(f"{k}={v}" for k, v in changes))
        try:
            if "image" in kinds:
                comp = Compositor(a)
            if "net" in kinds and seg.net is not None and model_needs_download(a.model):
                name = a.model

                def fetched(err, name=name):
                    if err is not None:
                        later.append(lambda: report(f"model {name}: {err}"))
                    else:
                        later.append(lambda: control.set_values({"model": name}))
                fetch_async("model-" + name, lambda: ensure_model(name), fetched)
                raise RuntimeError(f"downloading the {name} model first - it switches over when done")
            if "veto" in kinds and a.veto != "off" and model_needs_download("multiclass", VETO_MODELS):
                fetch_async("veto", lambda: ensure_model("multiclass", VETO_MODELS, "float32"),
                            lambda err: later.append(lambda: report(f"veto model: {err}") if err
                                                     else control.set_values({"veto": "multiclass"})))
                raise RuntimeError("downloading the chair-filter model first - it switches on when done")
            if "net" in kinds and seg.net is not None:
                seg.net = make_net(a.model)
                seg.light_net = None
                seg._heavy_job = None
            if "veto" in kinds or "net" in kinds:
                seg.veto = get_veto(a) if seg.net is not None and seg.mode == "hybrid" else None
            if "gestures" in kinds:
                update_gestures()
            if "schedule" in kinds:
                schedule["idx"] = None              # a new list: its current entry applies now
            if "posture" in kinds:
                posture.standing_from = standing_from()
            if "presenter" in kinds and fx.screen is not None and (a.presenter == "off" or fx.screen.state in ("cancelled", "failed")):
                fx.screen.close()
                fx.screen = None
        except (SystemExit, Exception) as e:
            control.errors.append(f"{time.strftime('%H:%M:%S')} {e}")
            log("tray change failed (undone):", e)
            for k, v in before.items():
                setattr(a, k, v)

    def govern_quality(seg_ms, wait_ms):
        """Every 5 s: lighten the effects one step when frames are lost to the CPU (not to the
        camera), and restore them after 30 s with headroom."""
        budget = 1000.0 / max(1, a.fps)
        lvl = quality["level"]
        if not a.auto_quality:
            new = 0
        else:
            busy = max(seg_ms, quality["compose_ms"])
            short = quality["out_fps"] < 0.85 * min(a.fps, fps or a.fps) or busy > 0.95 * budget
            camera_bound = wait_ms > 0.5 * budget and busy < 0.7 * budget
            quality["bad"] = quality["bad"] + 1 if short and not camera_bound else 0
            quality["good"] = quality["good"] + 1 if not short and busy < 0.55 * budget else 0
            new = lvl
            if quality["bad"] >= 2 and lvl < 2:
                new, quality["bad"] = lvl + 1, 0
            elif quality["good"] >= 6 and lvl > 0:
                new, quality["good"] = lvl - 1, 0
        if new != lvl:
            quality["level"] = fx.quality = new
            log(f"quality level {new} ({['full', 'lighter effects', 'lightest'][new]})")
            if gestures[0] is not None:
                gestures[0].interval = 1 / 6 if new == 0 else 1 / 3
            seg.quality = new
            if new >= 2 and seg.veto is not None:
                seg.veto, quality["veto_parked"] = None, True
            elif new < 2 and quality.pop("veto_parked", False) and seg.net is not None and seg.mode == "hybrid":
                seg.veto = get_veto(a)

    def watchdog():
        while not stop.wait(2):
            if time.monotonic() - min(tick[0], ptick[0]) > a.watchdog:
                log(f"main loop stalled for {a.watchdog:.0f}s - dumping stacks and exiting")
                faulthandler.dump_traceback(all_threads=True)
                os._exit(3)
    if a.watchdog > 0:
        threading.Thread(target=watchdog, daemon=True).start()

    try:
        while not stop.is_set():
            tick[0] = time.monotonic()
            if control:
                apply_control()
                follow_schedule()
            while later:
                try:
                    later.pop(0)()
                except Exception as e:
                    log("deferred:", e)
            if reload_req.is_set():
                reload_req.clear()
                reload_config(a)
                try:
                    update_gestures()
                except Exception as e:
                    log("gestures:", e)
                seg.save_learned(wait=True)
                seg, comp = make_segmenter(a), Compositor(a)
                seg.quality = quality["level"]
            if a.save_learned > 0 and time.monotonic() - last_save[0] > a.save_learned:
                last_save[0] = time.monotonic()
                seg.save_learned()
            if not consumers[0]:
                if src.running:
                    log("no consumers - camera off")
                    src.stop()
                    posture.reset()
                    if a.save_learned > 0:
                        seg.save_learned()
                    if light:
                        light.off()
                    if fx.screen is not None:
                        fx.screen.close()
                        fx.screen = None
                last_item[0] = None
                stats.update(fps=0.0, segmentation_ms=0.0, frame_wait_ms=0.0)
                present(("idle", idle_frame))  # keep the node alive & negotiable
                time.sleep(0.2)
                continue
            want = capture_size(*out[0].mode[:2], a) if isinstance(out[0], PwcamOutput) else (a.width, a.height)
            if want != (a.width, a.height):
                # the client picked a size the current camera mode can't serve well
                log("camera mode %dx%d -> %dx%d" % (a.width, a.height, *want))
                src.stop()
                a.width, a.height = want
                comp = Compositor(a)
            if not src.running:
                try:
                    src.start()
                except CameraMissing as e:
                    if not missing[0]:
                        log("waiting for the camera:", e)
                    missing[0] = True
                    present(("idle", idle_frame))
                    time.sleep(2)
                    continue
                if missing[0]:
                    log("camera is back")
                    missing[0] = False
                log("camera on")
                if light:
                    light.on()
                if a.lower_third_auto and str(a.lower_third_name).strip():
                    fx.show_lower_third()
                    fx.lower_third.t0 = time.monotonic() + 2.0       # after the picture settled
            # presenter overlay: the screen capture runs while it is wanted and the camera is on
            want_screen = a.presenter != "off"
            # captured at the size it is shown at: the output window's while that is open, else
            # the camera's. Switching sizes renegotiates the running capture (no restart, so no
            # gap: the effects scale a frame of the old size until the new size arrives)
            screen_size = window_size(a) if a.presenter_output == "window" else (a.width, a.height)
            if fx.screen is not None and (not want_screen or screen_reset[0]):
                fx.screen.close()
                fx.screen = None
                screen_reset[0] = False
            if want_screen and fx.screen is None:
                fx.screen = screencast.ScreenCast(*screen_size, log=log)
            elif fx.screen is not None:
                fx.screen.resize(*screen_size)
            t0 = time.perf_counter()
            try:
                frame = src.read()
            except RuntimeError as e:
                log("source error:", e, "- retrying in 2s")
                src.stop()
                time.sleep(2)
                continue
            if frame is None:
                continue
            t1 = time.perf_counter()
            if gestures[0] is not None:
                gestures[0].submit(frame)
            alpha = seg.process(frame)
            t2 = time.perf_counter()
            if posture.usable:
                turned = posture.feed(frame, seg.st.alpha if seg.st.alpha is not None else alpha)
                scene = (a.standing_scene if turned == "standing" else a.sitting_scene) if turned else ""
                if scene and control:
                    try:
                        control.apply_scene(scene)
                    except ValueError as e:
                        log(f"posture scene {scene!r}:", e)
            present(("frame", frame, alpha.copy(), view[0], seg, comp, fps))
            last_item[0] = (frame, alpha, seg, comp, fps)
            if light and n % 3 == 0:
                light.feed(face_stats(seg.debug["small"], seg.st.alpha))
            n += 1
            timing += (t1 - t0, t2 - t1, time.perf_counter() - t2)
            if time.monotonic() - t_last >= 5:
                fps = n / (time.monotonic() - t_last)
                w, pr, rest = timing / max(n, 1) * 1000
                stats.update(fps=round(fps, 1), segmentation_ms=round(pr, 1), frame_wait_ms=round(w, 1))
                dt5 = time.monotonic() - t_last
                quality["out_fps"] = round(pstat[0] / dt5, 1)
                quality["compose_ms"] = round(pstat[1] / max(1, pstat[0]) * 1000, 1)
                pstat[0], pstat[1] = 0, 0.0
                govern_quality(pr, w)
                if light:
                    light.follow_background(None if fx.presenting() else comp.bg_stats(), a.light_follow)
                if a.verbose:
                    log(f"{fps:.1f} fps  frame wait {w:.1f} ms, segmentation {pr:.1f} ms, rest {rest:.1f} ms  {seg.status()}")
                t_last, n, timing = time.monotonic(), 0, np.zeros(3)
    except Exception:
        # (traceback: the module's - a local import here would make it local to all of cmd_run,
        # and every other use in cmd_run's threads would fail with a NameError)
        log("fatal:", traceback.format_exc())     # log before cleanup, which might hang
        raise
    finally:
        stop.set()
        if rec.active:
            rec.stop()                              # finish the file properly
        src.stop()
        if a.save_learned > 0:
            try:
                seg.save_learned(wait=True)
            except Exception as e:
                log("saving learned plates failed:", e)
        if light:
            light.off()
            light.flush()
        if not out[0].close():
            os._exit(1)


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("input / output")
    g.add_argument("--input", choices=["v4l2", "pipewire"], default="v4l2",
                   help="v4l2 = MJPEG straight from the webcam device; "
                        "pipewire = via the PipeWire camera node (MJPEG, same resolutions)")
    g.add_argument("--camera", help="PipeWire node.name of the camera (default: auto-detect)")
    g.add_argument("--device", help="device for --input v4l2 (default: first /dev/v4l/by-id camera)")
    g.add_argument("--pipewire-format", choices=["mjpeg", "raw"], default="mjpeg",
                   help="--input pipewire: mjpeg = full resolution; raw = uncompressed (max ~640x480)")
    g.add_argument("--capture-width", type=int, default=640, help="raw camera mode for --input pipewire")
    g.add_argument("--capture-height", type=int, default=360)
    g.add_argument("--camera-controls", default="",
                   help="V4L2 controls applied whenever the camera is opened, "
                        "e.g. 'auto_exposure=1,exposure_time_absolute=250' (see: calibrate)")
    g.add_argument("--light", default="", help="path to the Litra 'lcli' tool to control the light "
                   "(e.g. lcli from the litra-driver project); empty = no light control")
    g.add_argument("--light-target", default="", help="face 'brightness,R/B' to hold (learned by calibrate)")
    g.add_argument("--light-auto-off", action=argparse.BooleanOptionalAction, default=True,
                   help="switch the light off when daylight alone is bright enough")
    g.add_argument("--light-interval", type=float, default=1.0, help="seconds between light adjustments")
    g.add_argument("--light-deadband", type=float, default=3.0, help="ignore face brightness errors below this")
    g.add_argument("--light-settle", type=float, default=2.0, help="wait after switching on before adjusting")
    g.add_argument("--light-calib-bright", type=int, default=50, help="light brightness used by calibrate")
    g.add_argument("--light-calib-temp", type=int, default=4600, help="light temperature used by calibrate")
    g.add_argument("--color-gains", default="",
                   help="software white balance: 'B,G,R' gains applied to every frame (see: calibrate)")
    g.add_argument("--source", help="custom GStreamer source head, e.g. 'videotestsrc'")
    g.add_argument("--output", choices=["auto", "pwcam", "gst"], default="auto",
                   help="run: pwcam = pwcam-out helper, apps can choose the resolution (default "
                        "when built); gst = GStreamer pipewiresink, one fixed size")
    g.add_argument("--modes", default="",
                   help="run: resolutions the virtual camera offers, e.g. '1280x720,1920x1080@30' "
                        "(default: every MJPEG size the webcam has)")
    g.add_argument("--capture-max", type=lambda v: tuple(int(x) for x in v.split("x")), default=(1600, 896),
                   help="largest camera mode to capture (bigger ones see a wider field than the "
                        "plates on some cameras); larger outputs are scaled up")
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--height", type=int, default=720)
    g.add_argument("--fps", type=int, default=30)
    g.add_argument("--bg-dir", type=Path, default=HERE / "backgrounds", help="directory of background plates")
    g.add_argument("--node-name", default="webkam-studio")
    g.add_argument("--node-description", default="WebKam Studio")

    s = common.add_argument_group("segmentation")
    s.add_argument("--segmenter", choices=["hybrid", "plate", "ml"], default="hybrid",
                   help="hybrid = background plates + AI person model (default); "
                        "plate = plates only; ml = AI model only (no plates needed)")
    s.add_argument("--model", choices=list(MODELS), default="landscape",
                   help="AI person model: landscape/square = MediaPipe selfie segmenter; pphumanseg = "
                        "PP-HumanSeg v2 portrait (keeps the office chair out, ~8 ms); pphumanseg-v1 = "
                        "OpenCV zoo version (downloaded); pphumanseg-tuned = fine-tuned on your room "
                        "(tools/finetune_pphumanseg.py)")
    s.add_argument("--ml-weight", type=float, default=1.5, help="hybrid: weight of the AI model")
    s.add_argument("--veto", choices=["auto", "multiclass", "off"], default="auto",
                   help="hybrid: second, slower AI model (multiclass, needs ai-edge-litert) that keeps "
                        "objects next to you, like a mesh office chair, out of the mask; auto = when installed")
    s.add_argument("--veto-fps", type=float, default=3,
                   help="how often the veto model runs per second (each run ~0.2 core-seconds)")
    s.add_argument("--veto-threshold", type=float, default=0.8,
                   help="multiclass background probability where the veto starts (full at +0.05)")
    s.add_argument("--veto-threads", type=int, default=2, help="CPU threads for the veto model")
    s.add_argument("--veto-motion", type=float, default=12,
                   help="pixels that changed by more than this since the veto model's frame are not vetoed")
    s.add_argument("--plate-weight", type=float, default=1.0, help="hybrid: weight of the plate difference")
    s.add_argument("--work-width", type=int, default=480, help="processing resolution (width)")
    s.add_argument("--motion", choices=["translation", "euclidean", "affine"], default="translation",
                   help="alignment model for desk movement")
    s.add_argument("--align-every", type=int, default=10, help="refine alignment every N frames")
    s.add_argument("--search-interval", type=float, default=5.0, help="seconds between full plate searches")
    s.add_argument("--realign-error", type=float, default=6.0,
                   help="background residual above which the view counts as moved")
    s.add_argument("--keep-attached", type=float, default=0.0,
                   help="hybrid: keep objects that touch the person and differ from the plate within "
                        "this band (fraction of the width, e.g. 0.12); 0 = off, the AI model decides. "
                        "Does not help with see-through mesh chairs: they look like the wall behind")
    s.add_argument("--shift-penalty", type=float, default=0.5,
                   help="plate choice: score = fit - penalty * shift/height")
    s.add_argument("--tolerance", type=int, default=2, help="misalignment tolerance in work pixels")
    s.add_argument("--luma-weight", type=float, default=1.0)
    s.add_argument("--chroma-weight", type=float, default=2.0)
    s.add_argument("--thresh-low", type=float, default=10.0)
    s.add_argument("--thresh-high", type=float, default=25.0)
    s.add_argument("--noise-k", type=float, default=2.5, help="subtract k*plate-noise from the difference")
    s.add_argument("--shadow-min-ratio", type=float, default=0.55)
    s.add_argument("--shadow-chroma", type=float, default=6.0)
    s.add_argument("--shadow-weight", type=float, default=0.12)
    s.add_argument("--min-area", type=float, default=0.005, help="min blob area (fraction of frame)")
    s.add_argument("--keep-ratio", type=float, default=0.15, help="keep blobs >= ratio * largest blob")
    s.add_argument("--require-bottom", action=argparse.BooleanOptionalAction, default=False,
                   help="only keep blobs touching the bottom edge")
    s.add_argument("--max-hole", type=float, default=0.01, help="fill holes up to this fraction of frame")
    s.add_argument("--max-hole-bottom", type=float, default=0.08,
                   help="fill holes reaching the bottom edge inside a person up to this fraction")
    s.add_argument("--guided-radius", type=int, default=4)
    s.add_argument("--guided-eps", type=float, default=50.0)
    s.add_argument("--plate-update", type=float, default=60.0,
                   help="self-updating plates: time constant in seconds (0 = off)")
    s.add_argument("--gain-grid", type=lambda v: tuple(int(x) for x in v.lower().split("x")) if v not in ("0", "") else None,
                   default=(6, 4), help="per-region brightness/colour correction grid, e.g. 6x4 (0 = global)")
    s.add_argument("--adaptive-thresholds", action=argparse.BooleanOptionalAction, default=True,
                   help="shift thresholds with the measured background noise")
    s.add_argument("--edge-low", type=float, default=0.3, help="alpha below this -> background")
    s.add_argument("--edge-high", type=float, default=0.9, help="alpha above this -> person")
    s.add_argument("--temporal", type=float, default=0.4, help="mask smoothing (0 = off, 0.9 = heavy)")

    c = common.add_argument_group("compositing")
    c.add_argument("--replace", help="image path, '#rrggbb' or 'blur' (default: first image in project dir)")
    c.add_argument("--blur", type=float, default=25.0, help="blur strength for --replace blur")
    c.add_argument("--image-blur", type=float, default=0.0,
                   help="soften the replacement image (Gaussian sigma at 720p; ~2 subtle, ~6 strong)")
    c.add_argument("--background-paused", action=argparse.BooleanOptionalAction, default=False,
                   help="a video / animated background stands still")
    c.add_argument("--portrait", action=argparse.BooleanOptionalAction, default=False,
                   help="with --replace blur: depth-of-field look (blur grows with the distance from you, bokeh)")

    st = common.add_argument_group("studio")
    st.add_argument("--light-wrap", type=float, default=0.5,
                    help="blend you into the background: light wrap + colour match (0 = off, 1 = strong)")
    st.add_argument("--low-light", choices=["auto", "on", "off"], default="auto",
                    help="denoise + shadow lift for a dark picture (auto: only when it is dark)")
    st.add_argument("--light-follow", type=float, default=0.5,
                    help="the Litra light follows the background's warmth and brightness (0 = off, 1 = strong)")
    st.add_argument("--brb", action=argparse.BooleanOptionalAction, default=False, help="show 'be right back'")
    st.add_argument("--brb-auto", type=float, default=0.0,
                    help="show 'be right back' when nobody is seen for this many seconds (0 = never)")
    st.add_argument("--brb-style", choices=["card", "freeze"], default="card",
                    help="card: a card over the blurred background; freeze: the last picture stands still")
    st.add_argument("--brb-text", default="Be right back")
    st.add_argument("--switch-text", default="One moment, please",
                    help="card shown while a new screen or window is being chosen for the presenter overlay")
    st.add_argument("--switch-subtext", default="switching the screen", help="its second line (empty = none)")
    st.add_argument("--brb-subtext", default="since {time}",
                    help="second line of the card; {time} = when it started (empty = no second line)")
    try:
        import pwd
        me = pwd.getpwuid(os.getuid()).pw_gecos.split(",")[0].strip()
    except Exception:
        me = ""
    st.add_argument("--lower-third-name", default=me, help="name shown in the lower third")
    st.add_argument("--lower-third-title", default="", help="second line of the lower third (role, company)")
    st.add_argument("--lower-third-color", default=studio.LOWER_THIRD_COLOR,
                    help="colour of the line at the left of the lower third, #rrggbb")
    st.add_argument("--lower-third-auto", action=argparse.BooleanOptionalAction, default=False,
                    help="show the lower third each time the camera starts")
    st.add_argument("--lower-third-always", action=argparse.BooleanOptionalAction, default=False,
                    help="keep the lower third shown the whole time (it slides in once and stays)")
    st.add_argument("--lower-third-seconds", type=float, default=7.0)
    st.add_argument("--presenter", choices=["off", "large", "small"], default="off",
                    help="presenter overlay: your screen behind you (large) or you in a bubble (small)")
    st.add_argument("--presenter-size", type=float, default=0.6, help="large: your size (fraction of the height)")
    st.add_argument("--bubble-size", type=float, default=0.28, help="small: bubble diameter (fraction of the height)")
    st.add_argument("--presenter-position", default="bottom-right",
                    choices=["bottom-right", "bottom-left", "top-right", "top-left", "bottom-center"])
    st.add_argument("--presenter-output", choices=["camera", "window"], default="camera",
                    help="camera: the overlay goes out as the camera picture; window: into the tray's output "
                         "window (share it as a screen) and the camera sends the normal picture")
    st.add_argument("--window-size", default="1920x1080", help="size of the output window's picture")
    st.add_argument("--mute-indicator", choices=["off", "top-left", "top-right", "bottom-left", "bottom-right"],
                    default="top-left", help="a crossed-out microphone in this corner while the mic is muted")
    st.add_argument("--mute-sources", action="append", default=[],
                    help="besides the default microphone, also show the badge when this PipeWire source is "
                         "muted (repeatable; e.g. a headset's own mic)")
    st.add_argument("--soft-focus", type=float, default=0.0, help="skin smoothing on the face, 0..1 (0 = off)")
    st.add_argument("--record-audio", action=argparse.BooleanOptionalAction, default=True,
                    help="recordings include the default microphone")
    st.add_argument("--record-dir", default="", help="where recordings go (default: the XDG videos folder)")
    st.add_argument("--time-background", dest="time_backgrounds", action="append", default=[],
                    help="HH:MM=background: switch to that background at that time of day (repeatable)")
    st.add_argument("--standing-from", type=int, default=0,
                    help="desk level (plate number from capture-sweep, 0 = lowest) from which you count as "
                         "standing; 0 = the upper half of the plates")
    st.add_argument("--sitting-scene", default="", help="scene to switch to when you sit down (empty: none)")
    st.add_argument("--standing-scene", default="", help="scene to switch to when you stand up (empty: none)")
    st.add_argument("--auto-quality", action=argparse.BooleanOptionalAction, default=True,
                    help="lighten effects when the CPU cannot keep up, restore them when it can")

    e = common.add_argument_group("effects")
    e.add_argument("--studio-light", type=float, default=0.0,
                   help="brighten and even out your face, dim the room (0 = off, 1 = strong)")
    e.add_argument("--center-stage", action=argparse.BooleanOptionalAction, default=False,
                   help="keep you framed: smooth automatic zoom and pan")
    e.add_argument("--center-stage-zoom", type=float, default=1.6, help="largest Center Stage zoom")
    e.add_argument("--gestures", action=argparse.BooleanOptionalAction, default=False,
                   help="hand gestures trigger reactions (needs the mediapipe package)")

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=HERE / "webkam-studio.toml")
    sub = p.add_subparsers(dest="cmd", required=True)

    ca = sub.add_parser("calibrate", parents=[common],
                        help="lock exposure + white balance to the current automatic values")
    ca.add_argument("--max-exposure", type=int, default=333, help="longest exposure (x100us); 333 = 30 fps")
    ca.add_argument("--lock-focus", type=int, default=0, help="also lock focus at this focus_absolute (0 = keep AF)")
    ca.add_argument("--no-write-config", dest="write_config", action="store_false",
                    help="only print the result")
    ca.set_defaults(func=cmd_calibrate)

    cb = sub.add_parser("capture-bg", parents=[common], help="capture a background plate")
    cb.add_argument("name", help="plate name, e.g. sit / stand / 95cm")
    cb.add_argument("--frames", type=int, default=45)
    cb.add_argument("--delay", type=int, default=5, help="seconds to leave the view")
    cb.set_defaults(func=cmd_capture_bg)

    sw = sub.add_parser("capture-sweep", parents=[common],
                        help="record a video while the desk moves, build plates for every height")
    sw.add_argument("name", nargs="?", default="desk", help="plate name prefix (default: desk)")
    sw.add_argument("--duration", type=int, default=60, help="seconds to record")
    sw.add_argument("--delay", type=int, default=10, help="seconds to leave the view")
    sw.add_argument("--step", type=float, default=0.05, help="one plate per this fraction of view shift")
    sw.add_argument("--per-plate", type=int, default=15, help="frames merged per plate")
    sw.add_argument("--plate-width", type=int, default=640)
    sw.set_defaults(func=cmd_capture_sweep)

    tr = sub.add_parser("capture-training", parents=[common],
                        help="record a clip (empty chair / you) for fine-tuning the person model")
    tr.add_argument("kind", choices=list(TRAINING_HINTS), help="what the clip shows")
    tr.add_argument("--duration", type=int, default=90, help="seconds to record")
    tr.add_argument("--delay", type=int, default=10, help="seconds before recording starts")
    tr.set_defaults(func=cmd_capture_training)

    bp = sub.add_parser("build-plates", parents=[common], help="(re)build plates from a sweep video")
    bp.add_argument("video")
    bp.add_argument("--name", help="plate name prefix (default: video file name)")
    bp.add_argument("--step", type=float, default=0.05)
    bp.add_argument("--per-plate", type=int, default=15)
    bp.add_argument("--plate-width", type=int, default=640)
    bp.set_defaults(func=cmd_build_plates)

    r = sub.add_parser("run", parents=[common], help="run the virtual camera")
    r.add_argument("--view", choices=VIEWS, default="composite")
    r.add_argument("--out-format", default="YUY2", help="pixel format offered to PipeWire")
    r.add_argument("--v4l2-out", help="also write to this v4l2loopback device, e.g. /dev/video10")
    r.add_argument("--on-demand", action=argparse.BooleanOptionalAction, default=True,
                   help="only open the camera while the virtual camera is in use")
    r.add_argument("--idle-timeout", type=float, default=5.0)
    r.add_argument("--control", action=argparse.BooleanOptionalAction, default=True,
                   help=f"live control over D-Bus ({DBUS_NAME}) for the tray app")
    r.add_argument("--threads", type=int, default=2,
                   help="OpenCV worker threads (4 is not faster here, but costs ~0.7 core more)")
    r.add_argument("--save-learned", type=float, default=300,
                   help="save what the plates learned to <bg-dir>/learned/ every N seconds, when the "
                        "camera goes off and at exit (0 = keep it in memory only); delete that "
                        "folder to go back to the captured plates")
    r.add_argument("--watchdog", type=float, default=10.0,
                   help="exit (for systemd restart) if the main loop stalls this long; 0 = off")
    r.add_argument("-v", "--verbose", action="store_true")
    r.set_defaults(func=cmd_run)

    sn = sub.add_parser("snapshot", parents=[common], help="process one frame, write debug PNGs")
    sn.add_argument("--image", help="process this image instead of the camera")
    sn.add_argument("--out", default="snapshot")
    sn.set_defaults(func=cmd_snapshot)
    return p


def parse_config(argv=None):
    """Command line on top of webkam-studio.toml (top level + the section of the subcommand)."""
    p = build_parser()
    pre, _ = p.parse_known_args(argv)
    if pre.config and pre.config.exists():
        cfg = tomllib.loads(pre.config.read_text())
        defaults = {k.replace("-", "_"): v for k, v in cfg.items() if not isinstance(v, dict)}
        defaults.update({k.replace("-", "_"): v for k, v in cfg.get(pre.cmd, {}).items()})
        for sp in p._subparsers._group_actions[0].choices.values():
            sp.set_defaults(**defaults)
    a = p.parse_args(argv)
    if isinstance(a.bg_dir, str):
        a.bg_dir = Path(a.bg_dir)
    if not a.bg_dir.is_absolute():
        a.bg_dir = HERE / a.bg_dir
    a.argv = argv
    a.initial = dict(vars(a))     # as started: a reload compares the restart-only keys with this
    return a


# settings the running service only takes at startup (sizes, devices, the virtual camera itself)
RESTART_KEYS = {"cmd", "func", "config", "argv", "input", "output", "device", "node_name",
                "node_description", "width", "height", "fps", "modes", "capture_max", "on_demand",
                "watchdog", "light"}


def reload_config(a) -> bool:
    """SIGHUP: re-read webkam-studio.toml into the running settings. Returns False if it is broken."""
    try:
        new = parse_config(a.argv)
    except (SystemExit, Exception) as e:
        log(f"config reload failed ({e}) - keeping the current settings")
        return False
    changed, need_restart = [], []
    for k, v in vars(new).items():
        if k == "initial":
            continue
        if k in RESTART_KEYS:
            if a.initial.get(k) != v:
                need_restart.append(k)
        elif getattr(a, k, None) != v:
            setattr(a, k, v)
            changed.append(f"{k}={v}")
    if "threads" in [c.split("=")[0] for c in changed]:
        cv2.setNumThreads(a.threads)
    log("config reloaded: " + (", ".join(changed) or "no changes"))
    if need_restart:
        log("needs a restart to take effect: " + ", ".join(need_restart))
    return True


# --------------------------------------------------------------------------------------------
# Live control over D-Bus (used by the tray app, tray/)
# --------------------------------------------------------------------------------------------

# what the tray may change while running: key -> (how it is applied, type, limits or choices)
#   live: read every frame | image: rebuild the background image | net/veto: swap the model
TUNABLES = {
    "replace": ("image", str, None),
    "image_blur": ("image", float, (0, 20)),
    "blur": ("live", float, (2, 80)),
    "model": ("net", str, list(MODELS)),
    "veto": ("veto", str, ["auto", "multiclass", "off"]),
    "veto_threshold": ("live", float, (0.5, 0.99)),
    "veto_motion": ("live", float, (0, 60)),
    "ml_weight": ("live", float, (0, 5)),
    "plate_weight": ("live", float, (0, 5)),
    "thresh_low": ("live", float, (0, 80)),
    "thresh_high": ("live", float, (1, 120)),
    "luma_weight": ("live", float, (0, 5)),
    "chroma_weight": ("live", float, (0, 5)),
    "noise_k": ("live", float, (0, 6)),
    "shadow_weight": ("live", float, (0, 1)),
    "keep_attached": ("live", float, (0, 0.5)),
    "guided_radius": ("live", int, (0, 16)),
    "guided_eps": ("live", float, (1, 500)),
    "edge_low": ("live", float, (0, 0.95)),
    "edge_high": ("live", float, (0.05, 1)),
    "temporal": ("live", float, (0, 0.95)),
    "adaptive_thresholds": ("live", bool, None),
    "portrait": ("live", bool, None),
    "background_paused": ("live", bool, None),
    "studio_light": ("live", float, (0, 1)),
    "center_stage": ("live", bool, None),
    "center_stage_zoom": ("live", float, (1.1, 2.5)),
    "gestures": ("gestures", bool, None),
    "light_wrap": ("live", float, (0, 1)),
    "low_light": ("live", str, ["auto", "on", "off"]),
    "light_follow": ("live", float, (0, 1)),
    "brb": ("live", bool, None),
    "brb_auto": ("live", float, (0, 600)),
    "brb_style": ("live", str, ["card", "freeze"]),
    "brb_text": ("live", str, None),
    "brb_subtext": ("live", str, None),
    "switch_text": ("live", str, None),
    "switch_subtext": ("live", str, None),
    "lower_third_name": ("live", str, None),
    "lower_third_title": ("live", str, None),
    "lower_third_color": ("live", str, None),
    "lower_third_auto": ("live", bool, None),
    "lower_third_always": ("live", bool, None),
    "lower_third_seconds": ("live", float, (2, 30)),
    "presenter": ("presenter", str, ["off", "large", "small"]),
    "presenter_size": ("live", float, (0.3, 1.0)),
    "bubble_size": ("live", float, (0.15, 0.5)),
    "presenter_position": ("live", str, ["bottom-right", "bottom-left", "top-right", "top-left", "bottom-center"]),
    "auto_quality": ("live", bool, None),
    "presenter_output": ("presenter", str, ["camera", "window"]),
    "mute_indicator": ("live", str, ["off", "top-left", "top-right", "bottom-left", "bottom-right"]),
    "soft_focus": ("live", float, (0, 1)),
    "record_audio": ("live", bool, None),
    "time_backgrounds": ("schedule", list, None),
    "standing_from": ("posture", int, (0, 50)),
    "sitting_scene": ("live", str, None),
    "standing_scene": ("live", str, None),
    "view": ("view", str, VIEWS),
}
DBUS_NAME = "io.github.webkam_studio"
DBUS_PATH = "/io/github/webkam_studio"
DBUS_XML = f"""<node><interface name="{DBUS_NAME}.Control">
  <method name="GetState"><arg type="s" name="json" direction="out"/></method>
  <method name="Set"><arg type="s" name="values" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="Reload"><arg type="s" name="json" direction="out"/></method>
  <method name="Watch"><arg type="d" name="seconds" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="Save"><arg type="s" name="dry_run_json" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="SaveScene"><arg type="s" name="json" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="ApplyScene"><arg type="s" name="name" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="DeleteScene"><arg type="s" name="name" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="ChooseScreen"><arg type="s" name="json" direction="out"/></method>
  <method name="Record"><arg type="s" name="action" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="React"><arg type="s" name="reaction" direction="in"/><arg type="s" name="json" direction="out"/></method>
  <method name="GetPreview"><arg type="i" name="width" direction="in"/><arg type="s" name="view" direction="in"/>
    <arg type="ay" name="jpeg" direction="out"/></method>
</interface></node>"""


def check_value(key, value):
    """Validated value for a tunable, or raises ValueError."""
    if key not in TUNABLES:
        raise ValueError(f"{key} cannot be changed while running")
    _, typ, lim = TUNABLES[key]
    if typ is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{key}: expected true/false")
        return value
    if typ is list:
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise ValueError(f"{key}: expected a list of texts")
        if key == "time_backgrounds":
            for _, bg in automation.parse_schedule(value):          # raises for a malformed entry
                if bg != "blur" and re.fullmatch(r"#[0-9a-fA-F]{6}", bg) is None and not Path(find_replacement(bg)).is_file():
                    raise ValueError(f"time_backgrounds: no such background: {bg}")
        return list(value)
    if typ in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key}: expected a number")
        value = typ(value)
        if not lim[0] <= value <= lim[1]:
            raise ValueError(f"{key}: {value} is outside {lim[0]}..{lim[1]}")
        return value
    if value is None and key == "replace":
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key}: expected text")
    if lim is None and key != "replace" and len(value) > 80:
        raise ValueError(f"{key}: at most 80 characters")
    if isinstance(lim, list) and value not in lim:
        raise ValueError(f"{key}: {value!r} is not one of {', '.join(lim)}")
    if key == "lower_third_color" and re.fullmatch(r"#[0-9a-fA-F]{6}", value) is None:
        raise ValueError(f"{key}: expected a colour like {studio.LOWER_THIRD_COLOR}")
    if key == "replace" and value != "blur":
        if re.fullmatch(r"#[0-9a-fA-F]{6}", value) is None and not Path(find_replacement(value)).is_file():
            raise ValueError(f"no such image: {value}")
        if Path(value).parent == HERE:
            value = Path(value).name                    # images of the project dir by name
    if key == "model":
        fname = MODELS[value][0]
        if not (HERE / "models" / fname).exists() and MODEL_URLS.get(value, "") is None:
            raise ValueError(f"model file {fname} is missing")
    return value


# what a scene remembers (look, effects, presenting - not the detection tuning)
SCENE_KEYS = ["replace", "image_blur", "blur", "portrait", "background_paused", "studio_light",
              "center_stage", "center_stage_zoom", "light_wrap", "low_light", "light_follow",
              "gestures", "presenter", "presenter_size", "bubble_size", "presenter_position",
              "lower_third_auto", "lower_third_always", "lower_third_title", "lower_third_color",
              "soft_focus", "mute_indicator"]
SCENES_FILE = HERE / "scenes.toml"


_scenes_ok: dict = {}                  # the last scenes read without error
_scenes_bad = [None]                   # (mtime of an unreadable file: logged once)


def load_scenes(strict: bool = False) -> dict:
    """The scenes. A file broken by a hand edit does not make them vanish (the tray would drop
    their shortcuts): the last good ones are kept and the problem is logged once. strict: raise
    instead (before writing, so the hand edit is not overwritten)."""
    global _scenes_ok
    try:
        raw = tomllib.loads(SCENES_FILE.read_text()).get("scenes", {})
        scenes = {}
        for name, sc in raw.items():
            if not isinstance(sc, dict):
                raise ValueError(f"scene {name!r} is not a table")
            apps = sc.get("apps", [])
            sc = {**sc, "apps": [str(x) for x in apps] if isinstance(apps, list) else [str(apps)]}
            scenes[str(name)] = sc
        _scenes_ok = scenes
        _scenes_bad[0] = None
        return dict(scenes)
    except FileNotFoundError:
        _scenes_ok = {}
        return {}
    except Exception as e:
        if strict:
            raise ValueError(f"scenes.toml cannot be read ({e}) - fix it by hand first")
        try:
            mtime = SCENES_FILE.stat().st_mtime
        except OSError:
            mtime = None
        if _scenes_bad[0] != mtime:
            _scenes_bad[0] = mtime
            log("scenes.toml unreadable (keeping the last good scenes):", e)
        return dict(_scenes_ok)


def write_scenes(scenes: dict):
    out = ["# WebKam Studio scenes - written by the tray app (Scenes tab); 'apps' switch a scene on",
           "# automatically when one of these apps starts using the camera.", ""]
    for name, sc in scenes.items():
        out.append(f"[scenes.{json.dumps(name, ensure_ascii=False)}]")
        out.append("apps = [" + ", ".join(json.dumps(x, ensure_ascii=False) for x in sc.get("apps", [])) + "]")
        for k, v in sc.items():
            if k != "apps":
                out.append(f"{k} = {toml_value(v)}")
        out.append("")
    text = "\n".join(out)
    tomllib.loads(text)
    SCENES_FILE.write_text(text)


def toml_value(v) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(round(v, 4)) if isinstance(v, float) else str(v)
    return json.dumps(str(v), ensure_ascii=False)


def write_config_values(path: Path, values: dict, dry_run=False) -> list[str]:
    """Set top-level keys in webkam-studio.toml, keeping comments and layout: an existing line (also
    a commented-out '# key = ...') is replaced in place, its trailing comment kept; new keys go
    before the first [section]. Returns the changes; keeps a backup; checks the result parses."""
    text = path.read_text() if path.exists() else ""
    lines = text.splitlines()
    first_section = next((i for i, l in enumerate(lines) if re.match(r"\s*\[", l)), len(lines))
    current = tomllib.loads(text) if text else {}
    changes, new_lines = [], []
    for key, v in values.items():
        if key in current and current[key] == v:
            continue
        before = current.get(key, "(not set)")
        changes.append(f"{key}: {before} -> {v}")
        # a value: [list], "basic string" (with \" and \\ escapes), 'literal string', or a bare word
        pat = re.compile(rf"^(\s*)#?\s*{re.escape(key)}\s*=\s*(?:\[[^\]]*\]|\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^#\s\[\"'][^#\s]*|)(\s*#.*)?$")
        hits = [i for i in range(first_section) if pat.match(lines[i])]
        active = [i for i in hits if not lines[i].lstrip().startswith("#")]
        if key in current:
            target = active[0] if active else None    # (never a commented-out copy of a set key)
            if target is None:
                raise ValueError(f"cannot update {key!r} in {path.name}: its line has a form this "
                                 "writer does not handle (e.g. a list over several lines) - edit it by hand")
        else:
            target = hits[0] if hits else None
        if target is not None:
            m = pat.match(lines[target])
            comment = m.group(2) or ""
            line = f"{key} = {toml_value(v)}"
            if comment:
                line = line.ljust(36) + " " + comment.strip()
            lines[target] = line
        else:
            new_lines.append(f"{key} = {toml_value(v)}")
    if new_lines:
        lines[first_section:first_section] = ["# --- set by the tray app ---"] + new_lines + [""]
    if not changes or dry_run:
        return changes
    out = "\n".join(lines) + "\n"
    tomllib.loads(out)                                    # never write a file we cannot read back
    if path.exists():
        backup = path.with_name(path.name + time.strftime(".bak-%Y%m%d-%H%M%S"))
        backup.write_text(text)
        for old in sorted(path.parent.glob(path.name + ".bak-*"))[:-5]:      # keep the last five
            old.unlink(missing_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(out)
    os.replace(tmp, path)
    return changes


class ControlServer:
    """D-Bus service for the tray: read the state, change tunables live, write them to the
    config, and a JPEG preview. Runs its own GLib main loop on a thread; changes are queued and
    applied by the main loop between frames (apply())."""

    def __init__(self, a, state, watch_until=None, pv=None):
        from gi.repository import Gio, GLib
        self.a, self.state = a, state           # state(): dict of live values from cmd_run
        self.watch_until = watch_until if watch_until is not None else [0.0]
        self.pv = pv if pv is not None else {"jpeg": b""}
        self.pending: list[tuple[str, object]] = []
        self.lock = threading.Lock()
        self.errors: list[str] = []
        self.reload_requested = False
        self.on_react = lambda name: None
        self.on_choose_screen = lambda: None
        self.on_record = lambda action: {"ok": False}
        self.active_scene = None
        self.known_apps: set[str] = set()
        self.Gio, self.GLib = Gio, GLib
        self.defaults = {k: v for k, v in vars(build_parser().parse_args(["run"])).items() if k in TUNABLES}
        self.defaults["view"] = "composite"
        threading.Thread(target=self._run, name="dbus", daemon=True).start()

    def _run(self):
        Gio, GLib = self.Gio, self.GLib
        ctx = GLib.MainContext.new()
        ctx.push_thread_default()
        info = Gio.DBusNodeInfo.new_for_xml(DBUS_XML).interfaces[0]

        def on_bus(conn, name):
            conn.register_object(DBUS_PATH, info, self._call)

        Gio.bus_own_name(Gio.BusType.SESSION, DBUS_NAME, Gio.BusNameOwnerFlags.NONE, on_bus, None,
                         lambda *_: log(f"D-Bus name {DBUS_NAME} not available - no tray control"))
        GLib.MainLoop.new(ctx, False).run()

    def _call(self, conn, sender, path, iface, method, params, inv):
        GLib = self.GLib
        try:
            args = params.unpack()
            if method == "GetPreview":
                jpeg = self.preview(*args)
                # GLib.Variant("(ay)", ...) builds the array byte by byte in Python (~90 ms with
                # the GIL held for a 26 KB JPEG); from GBytes it is a copy (~0.2 ms)
                ay = GLib.Variant.new_from_bytes(GLib.VariantType.new("ay"), GLib.Bytes.new(jpeg), True)
                inv.return_value(GLib.Variant.new_tuple(ay))
                return
            out = {"GetState": lambda: self.get_state(),
                   "Set": lambda: self.set_values(json.loads(args[0])),
                   "Reload": lambda: self.reload(),
                   "Watch": lambda: self.watch(args[0]),
                   "Save": lambda: self.save(json.loads(args[0] or "false")),
                   "React": lambda: self.react(args[0]),
                   "SaveScene": lambda: self.save_scene(json.loads(args[0])),
                   "ApplyScene": lambda: self.apply_scene(args[0]),
                   "DeleteScene": lambda: self.delete_scene(args[0]),
                   "ChooseScreen": lambda: self.on_choose_screen() or {"ok": True},
                   "Record": lambda: self.on_record(args[0])}[method]()
            inv.return_value(GLib.Variant("(s)", (json.dumps(out),)))
        except Exception as e:                       # report, never kill the camera
            inv.return_dbus_error(f"{DBUS_NAME}.Error", str(e))

    def get_state(self):
        a = self.a
        st = self.state()
        return {
            "settings": {k: getattr(a, k, None) if k != "view" else st["view"] for k in TUNABLES},
            "defaults": self.defaults,
            "limits": {k: (lim if lim is not None else None) for k, (_, _, lim) in TUNABLES.items()},
            "images": replacement_images(),
            "reactions": effects.REACTIONS,
            "scenes": load_scenes(),
            "scene": self.active_scene,
            "known_apps": sorted(self.known_apps),
            "gesture_help": effects.GESTURE_HELP,
            "models": {k: (HERE / "models" / v[0]).exists() or MODEL_URLS.get(k, "") is not None
                       for k, v in MODELS.items()},
            "status": st,
            "errors": self.errors[-5:],
            "config": str(a.config),
        }

    def set_values(self, values: dict, from_scene=False):
        clean = {k: check_value(k, v) for k, v in values.items()}
        if not from_scene and any(k in SCENE_KEYS for k in clean):
            self.active_scene = None             # changed by hand: no longer exactly that scene
        lo = clean.get("edge_low", self.a.edge_low)
        hi = clean.get("edge_high", self.a.edge_high)
        if hi - lo < 0.05:
            raise ValueError("edge_high must be at least 0.05 above edge_low")
        if clean.get("thresh_high", self.a.thresh_high) <= clean.get("thresh_low", self.a.thresh_low):
            raise ValueError("thresh_high must be above thresh_low")
        with self.lock:
            self.pending += list(clean.items())
        return {"ok": True, "queued": list(clean)}

    def save_scene(self, req):
        """{"name": ..., "apps": [...]} - the current settings become a scene (scenes.toml)."""
        name = str(req.get("name", "")).strip()
        if not name or len(name) > 40 or any(c in name for c in '"\\\n'):
            raise ValueError("a scene needs a name (up to 40 characters, no quotes)")
        apps = [str(x).strip() for x in req.get("apps", []) if str(x).strip()]
        scenes = load_scenes(strict=True)
        values = {k: getattr(self.a, k) for k in SCENE_KEYS if getattr(self.a, k, None) is not None}
        scenes[name] = {"apps": apps, **values}
        write_scenes(scenes)
        self.active_scene = name
        return {"ok": True, "scene": name, "values": values}

    def apply_scene(self, name, auto=False):
        scenes = load_scenes()
        if name not in scenes:
            raise ValueError(f"no scene {name!r}")
        values = {k: v for k, v in scenes[name].items() if k in SCENE_KEYS}
        self.set_values(values, from_scene=True)
        self.active_scene = name
        log(f"scene {name!r}" + (" (for the app using the camera)" if auto else ""))
        return {"ok": True, "scene": name}

    def delete_scene(self, name):
        scenes = load_scenes(strict=True)
        if scenes.pop(name, None) is None:
            raise ValueError(f"no scene {name!r}")
        write_scenes(scenes)
        if self.active_scene == name:
            self.active_scene = None
        return {"ok": True}

    def auto_scene(self, apps):
        """An app started using the camera: switch to the scene made for it, if there is one."""
        self.known_apps.update(apps)
        low = [x.lower() for x in apps]
        for name, sc in load_scenes().items():
            if any(r.lower() in x for r in sc.get("apps", []) for x in low):
                try:
                    self.apply_scene(name, auto=True)
                except ValueError as e:
                    self.errors.append(f"{time.strftime('%H:%M:%S')} scene {name}: {e}")
                return

    def react(self, name):
        """Start a reaction (hearts, confetti, ...) or 'lower_third': from the tray, a KDE
        shortcut or gdbus."""
        if not self.state()["camera_on"]:
            raise ValueError("the camera is off - a reaction only plays while an app uses WebKam Studio")
        self.on_react(name)
        return {"ok": True, "reaction": name}

    def watch(self, seconds):
        """Keep the camera on for the next `seconds` (the tray's preview), like an app would."""
        self.watch_until[0] = time.monotonic() + max(0.0, min(float(seconds), 30.0))
        return {"ok": True}

    def reload(self):
        with self.lock:
            self.reload_requested = True
        return {"ok": True}

    def save(self, dry_run=False):
        a = self.a
        path = Path(a.config)
        cfg = tomllib.loads(path.read_text()) if path.exists() else {}
        cfg = {k.replace("-", "_"): v for k, v in cfg.items() if not isinstance(v, dict)}
        # only what differs from what applies now (the file's value, else the program default)
        values = {k: getattr(a, k) for k in TUNABLES if k not in ("view", "presenter_output") and getattr(a, k, None) is not None
                  and getattr(a, k) != cfg.get(k, self.defaults.get(k))}
        changes = write_config_values(path, values, dry_run=bool(dry_run))
        return {"ok": True, "file": str(a.config), "changes": changes, "written": bool(changes) and not dry_run}

    def preview(self, width, view):
        """The newest preview JPEG (made by the presenter thread for the next second; the tray
        asks ~30x/s). Empty while the camera is off."""
        self.pv.update(until=time.monotonic() + 1.0, width=int(min(max(width, 64), 1280)),
                       view=view if view in VIEWS else "composite")
        return self.pv["jpeg"]

    def take(self):
        """Main loop: the queued changes (and whether a config reload was asked for)."""
        with self.lock:
            p, self.pending = self.pending, []
            r, self.reload_requested = self.reload_requested, False
        return p, r


def main(argv=None):
    a = parse_config(argv)
    a.func(a)


if __name__ == "__main__":
    main()
