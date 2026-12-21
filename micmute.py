# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Is the microphone muted? Follows the PipeWire (Pulse) default source - what KDE's mic-mute key
and the volume applet mute - plus optional extra sources (e.g. the headset's own mic). Event
driven: `pactl subscribe` reports changes, nothing is polled. Mutes inside an app (the mute
button in Teams or Zoom) are not visible to the system and cannot be shown."""
import os
import subprocess
import threading
import time

# pactl's output is translated ("Stumm: ja", "Ereignis ... auf Quelle"): read it in English
_ENV = {**os.environ, "LC_ALL": "C"}


class MicMute:
    def __init__(self, extra=(), log=print):
        self.extra = list(extra)
        self.log = log
        self.muted = False
        self.stopped = False
        self._proc = None
        self._pending = False
        self._lock = threading.Lock()
        threading.Thread(target=self._run, name="micmute", daemon=True).start()

    def _query(self) -> bool:
        names = ["@DEFAULT_SOURCE@"] + self.extra
        for n in names:
            try:
                r = subprocess.run(["pactl", "get-source-mute", n], capture_output=True, text=True, timeout=2,
                                   env=_ENV)
            except (OSError, subprocess.SubprocessError):
                continue
            if r.returncode == 0 and r.stdout.strip().lower().endswith("yes"):
                return True
        return False

    def _update(self):
        m = self._query()
        if m != self.muted:
            self.muted = m
            self.log("microphone " + ("muted" if m else "unmuted"))

    def _soon(self):
        # calls change the mic volume several times a second (auto gain): one query per 0.1 s
        with self._lock:
            if self._pending:
                return
            self._pending = True

        def run():
            with self._lock:
                self._pending = False
            self._update()
        threading.Timer(0.1, run).start()

    def _run(self):
        while not self.stopped:
            try:
                self._update()
                self._proc = subprocess.Popen(["pactl", "subscribe"], stdout=subprocess.PIPE, text=True,
                                              stderr=subprocess.DEVNULL, env=_ENV)
                for line in self._proc.stdout:
                    if self.stopped:
                        break
                    # source changes (mute) and server changes (another default source)
                    if " on source " in line or " on server" in line:
                        self._soon()
                self._proc.wait()
            except OSError:
                pass
            if not self.stopped:
                time.sleep(5)                 # pactl gone (PipeWire restarted): try again

    def close(self):
        self.stopped = True
        if self._proc is not None:
            try:
                self._proc.terminate()
            except OSError:
                pass
