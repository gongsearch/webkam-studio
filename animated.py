# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Moving backgrounds for WebKam Studio: videos and animated images (GIF, WebP, APNG).

Both play on a clock that only runs while frames are asked for, so the background pauses while
no app uses the camera and goes on from there. They loop; a video crossfades from its last
frame into the start for VIDEO_XFADE seconds, so the jump is not seen.

* Video: a GStreamer pipeline on its own thread decodes (decodebin picks the VA-API hardware
  decoder when there is one), scales to the output size ("cover", like still images), blurs
  if asked, and keeps a few frames ahead. When the queue is full the thread just waits.
* Animated images: every frame is decoded once with Pillow (frame durations kept), scaled and
  blurred, and kept in memory (at most MAX_ANIM_MB).
"""
from __future__ import annotations

import collections
import threading
import time
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".ogv"}
ANIM_EXT = {".gif", ".webp", ".png", ".apng"}
VIDEO_XFADE = 0.5
MAX_ANIM_MB = 400
QUEUE = 4


def is_video(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXT


def is_animated_image(path: str) -> bool:
    """An image with more than one frame (animated GIF, WebP or PNG)."""
    if Path(path).suffix.lower() not in ANIM_EXT:
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            return bool(getattr(im, "is_animated", False)) and getattr(im, "n_frames", 1) > 1
    except Exception:
        return False


def is_moving(path: str) -> bool:
    return is_video(path) or is_animated_image(path)


def cover_resize(img, w, h):
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    img = cv2.resize(img, (max(w, round(iw * s)), max(h, round(ih * s))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    return np.ascontiguousarray(img[y0:y0 + h, x0:x0 + w])


def soft_blur(img, sigma):
    """Gaussian blur done at a quarter of the size: looks the same for sigma >= 2, ~10x cheaper."""
    if sigma <= 0:
        return img
    if sigma < 2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / 4)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class Player:
    """Common part: a play clock that advances only while frame() is called."""

    def __init__(self, path, width, height, blur_sigma):
        self.path, self.w, self.h, self.sigma = path, width, height, blur_sigma
        self.key = (path, width, height, blur_sigma)
        self.clock = 0.0
        self._last_call = None
        self.paused = False

    def _advance(self):
        now = time.monotonic()
        if self._last_call is not None and not self.paused:
            self.clock += min(now - self._last_call, 0.1)    # a gap (camera off) is not skipped over
        self._last_call = now

    def frame(self) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        pass


class AnimatedImage(Player):
    def __init__(self, path, width, height, blur_sigma):
        super().__init__(path, width, height, blur_sigma)
        from PIL import Image, ImageSequence
        frames, ends, total = [], [], 0.0
        budget = MAX_ANIM_MB * 1024 * 1024 // (width * height * 3)
        with Image.open(path) as im:
            for i, fr in enumerate(ImageSequence.Iterator(im)):
                if i >= budget:
                    break
                dur = fr.info.get("duration", im.info.get("duration", 100)) or 100
                total += max(20, dur) / 1000.0                    # browsers treat <20 ms as 100 ms-ish; keep it sane
                rgb = np.asarray(fr.convert("RGB"))
                frames.append(soft_blur(cover_resize(rgb[..., ::-1], width, height), blur_sigma))
                ends.append(total)
        if not frames:
            raise ValueError(f"no frames in {path}")
        self.frames, self.ends, self.total = frames, np.array(ends), total

    def frame(self):
        self._advance()
        t = self.clock % self.total
        return self.frames[min(int(np.searchsorted(self.ends, t, side="right")), len(self.frames) - 1)]


class Video(Player):
    def __init__(self, path, width, height, blur_sigma, log=print, max_fps=30):
        super().__init__(path, width, height, blur_sigma)
        from gi.repository import Gst
        self.Gst, self.log = Gst, log
        self.q: collections.deque = collections.deque()
        self.cv = threading.Condition()
        self.stopped = False
        self.current, self.cur_t = None, 0.0
        self.decoder = "?"
        loc = Gst.filename_to_uri(str(Path(path).resolve()))
        # scale to a size that covers the output keeping the aspect ratio (the crop is a cheap
        # view in Python); with VA-API, colour conversion and scaling run on the GPU and only the
        # small frame is copied to the CPU (~1 core less than videoconvert/videoscale at 1080p)
        # with a blur, a quarter-size frame is enough: blurred and scaled up on the CPU (a light
        # blur, 1..2: half size; the blur there is a little less, the two resizes soften too -
        # mean difference to the full-size blur 0.5 of 255, ~4x cheaper)
        self.div = 4 if blur_sigma >= 2 else 2 if blur_sigma >= 1 else 1
        self.small_sigma = blur_sigma / 4 if self.div == 4 else (max(0.01, (blur_sigma / 2) ** 2 - 0.2)) ** 0.5
        self.tw, self.th = width // self.div, height // self.div
        sw, sh = self._cover_size(loc, self.tw, self.th)
        self.gpu = Gst.ElementFactory.find("vapostproc") is not None
        conv = ("vapostproc ! video/x-raw,format=BGRA" if self.gpu else
                "videoscale n-threads=2 ! videoconvert n-threads=2 ! video/x-raw,format=BGR")
        self.pipe = Gst.parse_launch(
            # videorate drops frames above the output rate while they are still on the GPU
            # (a 60 fps clip at 30 fps output: half the colour conversions and copies)
            f'uridecodebin uri="{loc}" name=dec ! videorate max-rate={max(1, int(max_fps))} ! {conv},width={sw},height={sh},pixel-aspect-ratio=1/1 '
            f'! appsink name=sink sync=false max-buffers=2 drop=false emit-signals=false')
        self.sink = self.pipe.get_by_name("sink")
        self.pipe.get_by_name("dec").connect("deep-element-added", self._element_added)
        if self.pipe.set_state(Gst.State.PAUSED) == Gst.StateChangeReturn.FAILURE:
            raise ValueError(f"cannot play {path}")
        self.thread = threading.Thread(target=self._run, name="bg-video", daemon=True)
        self.thread.start()

    def _cover_size(self, uri, w, h):
        try:
            import gi
            gi.require_version("GstPbutils", "1.0")
            from gi.repository import GstPbutils
            info = GstPbutils.Discoverer.new(5 * self.Gst.SECOND).discover_uri(uri)
            v = info.get_video_streams()[0]
            iw = v.get_width() * v.get_par_num() / max(1, v.get_par_denom())
            ih = v.get_height()
        except Exception as e:
            raise ValueError(f"cannot read video {self.path}: {e}")
        s = max(w / iw, h / ih)
        return max(w, round(iw * s)) // 2 * 2 or w, max(h, round(ih * s)) // 2 * 2 or h

    def _element_added(self, _bin, _sub, element):
        f = element.get_factory()
        klass = (f.get_metadata("klass") or "") if f else ""
        if "Decoder" in klass and "Bin" not in klass:
            self.decoder = f.get_name()

    def _pull(self, timeout_ns):
        s = self.sink.emit("try-pull-sample", timeout_ns)
        if s is None:
            return None, None
        buf = s.get_buffer()
        st = s.get_caps().get_structure(0)
        w, h = st.get_value("width"), st.get_value("height")
        ok, info = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return None, None
        try:
            ch = 4 if st.get_value("format") == "BGRA" else 3
            stride = len(info.data) // h
            img = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, :w * ch].reshape(h, w, ch)
            y0, x0 = max(0, (h - self.th) // 2), max(0, (w - self.tw) // 2)
            img = img[y0:y0 + self.th, x0:x0 + self.tw]
            # copies, so the buffer can go
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) if ch == 4 else np.ascontiguousarray(img)
            if img.shape[:2] != (self.th, self.tw):
                img = cover_resize(img, self.tw, self.th)
            if self.div > 1:
                img = cv2.GaussianBlur(img, (0, 0), self.small_sigma)
                img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            else:
                img = soft_blur(img, self.sigma)
        finally:
            buf.unmap(info)
        pts = buf.pts / 1e9 if buf.pts != self.Gst.CLOCK_TIME_NONE else None
        return img, pts

    def _run(self):
        Gst = self.Gst
        self.pipe.set_state(Gst.State.PLAYING)
        offset, last_pts, step, loop_start = 0.0, 0.0, 1 / 30, None
        last_frame, first = None, True
        while not self.stopped:
            img, pts = self._pull(200 * Gst.MSECOND)
            if img is None:
                if self.sink.get_property("eos"):
                    # loop: seek back; play time continues where the last frame ended
                    offset += last_pts + step
                    loop_start = offset
                    if not self.pipe.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0):
                        # (a file that cannot seek: do not spin at full speed - hold the last frame)
                        self.log("background video: cannot loop (seek failed) - holding the last frame")
                        while not self.stopped:
                            time.sleep(0.5)
                        break
                    last_pts = 0.0
                    self.pipe.get_bus().set_flushing(True)      # (drop the messages piled up so far)
                    self.pipe.get_bus().set_flushing(False)
                    continue
                bus = self.pipe.get_bus()
                msg = bus.pop_filtered(Gst.MessageType.ERROR)
                if msg is not None:
                    err, _ = msg.parse_error()
                    self.log("background video error:", err.message)
                    time.sleep(1)
                continue
            if pts is None:
                pts = last_pts + step
            if pts > last_pts:
                step = min(0.2, max(1 / 120, pts - last_pts)) if not first else step
            first = False
            last_pts = pts
            t = offset + pts
            fading = loop_start is not None and last_frame is not None and t - loop_start < VIDEO_XFADE
            if fading:                       # dissolve from the loop's last frame into its start
                k = (t - loop_start) / VIDEO_XFADE
                img = cv2.addWeighted(last_frame, 1 - k, img, k, 0)
            else:
                last_frame = img
            with self.cv:
                while len(self.q) >= QUEUE and not self.stopped:
                    self.cv.wait(0.5)
                self.q.append((t, img))
                self.cv.notify_all()
        self.pipe.set_state(Gst.State.NULL)

    def frame(self):
        self._advance()
        with self.cv:
            if self.current is None:                         # the very first frame: wait for it
                deadline = time.monotonic() + 2.0
                while not self.q and time.monotonic() < deadline:
                    self.cv.wait(0.1)
                if not self.q:
                    return np.zeros((self.h, self.w, 3), np.uint8)
                self.cur_t, self.current = self.q.popleft()
                self.clock = self.cur_t
            # the newest frame that is due
            while self.q and self.q[0][0] <= self.clock:
                self.cur_t, self.current = self.q.popleft()
            if not self.q and self.clock > self.cur_t + 0.25:
                self.clock = self.cur_t + 0.25               # decoding fell behind: wait, don't jump
            self.cv.notify_all()
        return self.current

    def close(self):
        self.stopped = True
        with self.cv:
            self.cv.notify_all()


def open_player(path, width, height, blur_sigma, log=print, max_fps=30) -> Player:
    if is_video(path):
        return Video(path, width, height, blur_sigma, log=log, max_fps=max_fps)
    return AnimatedImage(path, width, height, blur_sigma)
