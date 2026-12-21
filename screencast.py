# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Screen capture for the presenter overlay, via the XDG desktop portal (ScreenCast).

The first start shows KDE's "share your screen" dialog (a screen or a window); the choice is
kept with a restore token (~/.cache/webkam-studio/screencast.token), so later starts are silent.
Frames come from PipeWire through GStreamer, are scaled to fit the output (letterboxed, never
cropped: it is your screen) and kept as the newest frame. Capture runs at most at 15 fps.
"""
from __future__ import annotations

import os
import random
import string
import threading
import time
from pathlib import Path

import numpy as np

TOKEN = Path.home() / ".cache" / "webkam-studio" / "screencast.token"
PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SC_IFACE = "org.freedesktop.portal.ScreenCast"


class ScreenCast:
    def __init__(self, width, height, log=print, fps=15):
        self.w, self.h, self.log, self.fps = width, height, log, fps
        self.frame = None
        self.state = "starting"        # starting / waiting for you / running / cancelled / failed
        self.error = ""
        self.stopped = False
        self.pipe = None
        self.session = None
        self.source = ""
        threading.Thread(target=self._run, name="screencast", daemon=True).start()

    # ---- portal
    def _request(self, conn, method, args_fn, GLib, Gio, timeout=300):
        """Call a portal method that answers with a Request.Response signal; returns results."""
        token = "sc" + "".join(random.choices(string.ascii_lowercase, k=8))
        sender = conn.get_unique_name()[1:].replace(".", "_")
        path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
        box = {}
        ev = threading.Event()

        def on_resp(_c, _s, _p, _i, _n, params):
            box["r"] = params.unpack()
            ev.set()
        sub = conn.signal_subscribe(PORTAL, "org.freedesktop.portal.Request", "Response", path, None,
                                    Gio.DBusSignalFlags.NONE, on_resp)
        try:
            conn.call_sync(PORTAL, PORTAL_PATH, SC_IFACE, method, args_fn(token), None,
                           Gio.DBusCallFlags.NONE, 30000, None)
            ctx = GLib.MainContext.get_thread_default() or GLib.MainContext.default()
            t0 = time.monotonic()
            while not ev.is_set() and not self.stopped and time.monotonic() - t0 < timeout:
                ctx.iteration(False)
                time.sleep(0.02)
        finally:
            conn.signal_unsubscribe(sub)
        if "r" not in box:
            raise TimeoutError(f"{method}: no answer")
        code, results = box["r"]
        if code == 1:
            raise PermissionError("cancelled")
        if code != 0:
            raise RuntimeError(f"{method} failed ({code})")
        return results

    def _run(self):
        from gi.repository import Gio, GLib, Gst
        ctx = GLib.MainContext.new()
        ctx.push_thread_default()
        try:
            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            V = GLib.Variant
            res = self._request(conn, "CreateSession", lambda tok: V("(a{sv})", ({
                "handle_token": V("s", tok), "session_handle_token": V("s", tok + "s")},)), GLib, Gio)
            self.session = res["session_handle"]
            opts = {"types": V("u", 1 | 2), "multiple": V("b", False), "persist_mode": V("u", 2),
                    "cursor_mode": V("u", 2)}
            if TOKEN.exists() and TOKEN.read_text().strip():
                opts["restore_token"] = V("s", TOKEN.read_text().strip())
            try:
                self._request(conn, "SelectSources", lambda tok: V("(oa{sv})", (self.session, {
                    **opts, "handle_token": V("s", tok)})), GLib, Gio)
            except RuntimeError:
                opts.pop("cursor_mode")                     # older portals: no embedded cursor
                self._request(conn, "SelectSources", lambda tok: V("(oa{sv})", (self.session, {
                    **opts, "handle_token": V("s", tok)})), GLib, Gio)
            self.state = "waiting for you"
            res = self._request(conn, "Start", lambda tok: V("(osa{sv})", (self.session, "", {
                "handle_token": V("s", tok)})), GLib, Gio)
            if res.get("restore_token"):
                TOKEN.parent.mkdir(parents=True, exist_ok=True)
                TOKEN.write_text(res["restore_token"])
            node, props = res["streams"][0]
            self.source = {1: "screen", 2: "window"}.get(props.get("source_type", 0), "screen")
            reply, fds = conn.call_with_unix_fd_list_sync(
                PORTAL, PORTAL_PATH, SC_IFACE, "OpenPipeWireRemote", V("(oa{sv})", (self.session, {})),
                GLib.VariantType.new("(h)"), Gio.DBusCallFlags.NONE, 30000, None, None)
            fd = fds.get(reply.unpack()[0])
            self._play(Gst, fd, node)
        except PermissionError:
            self.state, self.error = "cancelled", "screen sharing was cancelled"
            self.log("presenter:", self.error)
        except Exception as e:
            self.state, self.error = "failed", str(e)
            self.log("presenter: screen capture failed:", e)
        finally:
            ctx.pop_thread_default()

    def _play(self, Gst, fd, node):
        # fit (letterbox) into the output: videoscale add-borders keeps the aspect ratio
        self.pipe = Gst.parse_launch(
            f"pipewiresrc fd={fd} path={node} do-timestamp=true keepalive-time=1000 always-copy=true "
            f"! videorate drop-only=true max-rate={self.fps} ! videoconvert n-threads=2 "
            f"! videoscale add-borders=true n-threads=2 "
            f"! capsfilter name=size caps={self._caps()} "
            f"! appsink name=sink sync=false max-buffers=1 drop=true")
        sink = self.pipe.get_by_name("sink")
        self._size_filter, self._Gst = self.pipe.get_by_name("size"), Gst
        self.pipe.set_state(Gst.State.PLAYING)
        self.state = "running"
        self.log(f"presenter: sharing your {self.source}")
        while not self.stopped:
            s = sink.emit("try-pull-sample", 200 * Gst.MSECOND)
            if s is None:
                msg = self.pipe.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    self.state = "failed"
                    self.error = msg.parse_error()[0].message if msg.type == Gst.MessageType.ERROR else "the shared screen went away"
                    self.log("presenter:", self.error)
                    self.frame = None     # (no frozen screenshot posing as live: back to the camera picture)
                    break
                continue
            st = s.get_caps().get_structure(0)            # the size can change while running
            w, h = st.get_value("width"), st.get_value("height")
            buf = s.get_buffer()
            ok, info = buf.map(Gst.MapFlags.READ)
            if ok:
                try:
                    stride = len(info.data) // h
                    self.frame = np.frombuffer(info.data, np.uint8).reshape(h, stride)[:, :w * 3] \
                        .reshape(h, w, 3).copy()
                finally:
                    buf.unmap(info)
        self.pipe.set_state(Gst.State.NULL)
        try:
            os.close(fd)
        except OSError:
            pass

    def _caps(self):
        return f"video/x-raw,format=BGR,width={self.w},height={self.h},pixel-aspect-ratio=1/1"

    def resize(self, width, height):
        """Change the capture size without restarting it (renegotiates the scaler); frames keep
        coming, the first ones after the change may still have the old size."""
        if (width, height) == (self.w, self.h):
            return
        self.w, self.h = width, height
        f = getattr(self, "_size_filter", None)
        if f is not None:
            f.set_property("caps", self._Gst.Caps.from_string(self._caps()))

    def close(self):
        self.stopped = True
        if self.session:
            try:
                from gi.repository import Gio
                conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
                conn.call_sync(PORTAL, self.session, "org.freedesktop.portal.Session", "Close", None, None,
                               Gio.DBusCallFlags.NONE, 2000, None)
            except Exception:
                pass

    @staticmethod
    def forget_choice():
        """The next start asks again which screen or window to share."""
        try:
            TOKEN.unlink()
        except FileNotFoundError:
            pass
