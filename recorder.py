# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Short recordings (like Loom): the camera picture or the output window, plus the microphone,
into an MP4. The H.264 encoding runs on the GPU (VA-API) when it can, so a recording costs little
CPU. The file is fragmented MP4: even if WebKam Studio stops abruptly, what was recorded plays.

    rec = Recorder(log)
    rec.start(path, source="camera", audio_device="my_microphone")
    rec.feed("camera", bgr)        # from the output thread, each picture as it goes out
    rec.stop()                     # finishes the file (a second or so)
"""
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np


def default_source() -> str | None:
    """The PipeWire/Pulse default microphone (as apps get it), or None."""
    try:
        r = subprocess.run(["pactl", "get-default-source"], capture_output=True, text=True, timeout=2)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def videos_dir() -> Path:
    try:
        r = subprocess.run(["xdg-user-dir", "VIDEOS"], capture_output=True, text=True, timeout=2)
        p = Path(r.stdout.strip())
        if r.returncode == 0 and str(p) not in ("", str(Path.home())):
            return p
    except (OSError, subprocess.SubprocessError):
        pass
    return Path.home() / "Videos"


class Recorder:
    def __init__(self, log=print):
        self.log = log
        self.lock = threading.Lock()
        self.pipe = self.src = None
        self.source = None          # "camera" or "window": which picture is recorded
        self.size = None
        self.path = None
        self.t0 = 0.0
        self.frames = 0
        self.encoder = None
        self.on_error = None        # called with a message when a recording fails on its own

    @property
    def active(self) -> bool:
        return self.pipe is not None

    def state(self):
        if not self.active:
            return None
        return {"file": str(self.path), "source": self.source, "seconds": round(time.monotonic() - self.t0, 1),
                "encoder": self.encoder}

    def start(self, path: Path, source: str, size, audio_device: str | None, fps: int = 30):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        with self.lock:
            if self.active:
                raise ValueError("already recording")
            w, h = size
            have = lambda e: Gst.ElementFactory.find(e) is not None
            if have("vah264enc"):
                enc, self.encoder = "vah264enc bitrate=6000 key-int-max=60", "vah264enc (GPU)"
            elif have("x264enc"):
                enc, self.encoder = "x264enc speed-preset=veryfast tune=zerolatency bitrate=6000 key-int-max=60", "x264enc (CPU)"
            else:
                enc, self.encoder = "openh264enc bitrate=6000000", "openh264enc (CPU)"
            if have("fdkaacenc"):
                aenc = "fdkaacenc bitrate=128000"
            else:
                aenc = "avenc_aac bitrate=128000"
            path.parent.mkdir(parents=True, exist_ok=True)
            desc = (f"appsrc name=v is-live=true do-timestamp=true format=time block=false "
                    f"caps=video/x-raw,format=BGR,width={w},height={h},framerate={fps}/1 "
                    f"! queue max-size-buffers=8 leaky=downstream ! videoconvert n-threads=2 "
                    f"! video/x-raw,format=NV12 ! {enc} ! h264parse ! queue ! mux. ")
            if audio_device is not None:
                dev = f"device={audio_device}" if audio_device else ""
                desc += (f"pulsesrc {dev} do-timestamp=true ! queue ! audioconvert ! audioresample "
                         f"! audio/x-raw,rate=48000 ! {aenc} ! queue ! mux. ")
            desc += f"mp4mux name=mux fragment-duration=1000 ! filesink location=\"{path}\""
            pipe = Gst.parse_launch(desc)
            self.Gst, self.src = Gst, pipe.get_by_name("v")
            if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                pipe.set_state(Gst.State.NULL)
                raise ValueError("the recording pipeline did not start")
            self.pipe, self.source, self.size, self.path = pipe, source, (w, h), path
            self.t0, self.frames = time.monotonic(), 0
        self.log(f"recording: {path} ({source}, {w}x{h}, {self.encoder}"
                 f"{', microphone ' + (audio_device or 'default') if audio_device is not None else ', no sound'})")

    def feed(self, source: str, img: np.ndarray):
        """A picture of `source`; ignored unless that is what is being recorded."""
        if self.source != source or self.pipe is None:
            return
        with self.lock:
            if self.pipe is None:
                return
            w, h = self.size
            if img.shape[1] != w or img.shape[0] != h:      # (the output window can change size)
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            buf = self.Gst.Buffer.new_wrapped(np.ascontiguousarray(img).tobytes())
            self.src.emit("push-buffer", buf)
            self.frames += 1
            if self.frames % 15 == 1:
                # the encoder failed, the disk is full, the microphone vanished: end it and say so
                # (else it would keep 'recording' into a broken file)
                msg = self.pipe.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
                if msg is not None:
                    err = msg.parse_error()[0].message
                    self.pipe.set_state(self.Gst.State.NULL)
                    self.pipe, self.source = None, None
                    text = f"recording stopped: {err} ({self.path})"
                    self.log(text)
                    if self.on_error is not None:
                        self.on_error(text)

    def stop(self) -> dict | None:
        with self.lock:
            pipe, self.pipe = self.pipe, None
            if pipe is None:
                return None
            Gst = self.Gst
            self.src.emit("end-of-stream")
            pipe.send_event(Gst.Event.new_eos())             # (the microphone source too)
            msg = pipe.get_bus().timed_pop_filtered(5 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
            if msg is not None and msg.type == Gst.MessageType.ERROR:
                self.log("recording: error while finishing:", msg.parse_error()[0].message)
            pipe.set_state(Gst.State.NULL)
            info = {"file": str(self.path), "seconds": round(time.monotonic() - self.t0, 1), "frames": self.frames}
            self.source = None
        self.log(f"recording finished: {info['file']} ({info['seconds']} s, {info['frames']} frames)")
        return info
