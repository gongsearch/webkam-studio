# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Things WebKam Studio does on its own:

* Posture: standing or sitting at the height-adjustable desk. The camera sits on the desk, so
  the room behind you moves in the picture with the desk height; comparing the background
  (you masked out) with the empty-room plates from capture-sweep, which go from the lowest
  (plate 0) to the highest desk position, tells the height. ~1.3 ms, once a second.
* Time-of-day backgrounds: a list of "HH:MM=background"; at each of these times the background
  changes to that one (a choice by hand holds until the next time comes).
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SIZE = (160, 90)


def _norm(g):
    return (g - g.mean()) / (g.std() + 1e-3)


class Posture:
    def __init__(self, plate_dir: Path, standing_from: int, log=print):
        self.log = log
        self.standing_from = standing_from
        self.plates = []
        for p in sorted(Path(plate_dir).glob("*")):
            if p.suffix.lower() not in IMG_EXT or p.stem.endswith(".noise"):
                continue
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.plates.append(_norm(cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)))
        self.level = None          # desk height: index of the best matching plate
        self.state = "unknown"     # sitting / standing / unknown
        self.since = time.monotonic()
        self._cand, self._n = None, 0
        self._t = 0.0

    @property
    def usable(self) -> bool:
        return len(self.plates) >= 2

    def feed(self, frame, alpha) -> str | None:
        """Call with each frame; works once a second. Returns the new posture when it changed."""
        now = time.monotonic()
        if not self.usable or now - self._t < 1.0:
            return None
        self._t = now
        g = _norm(cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32))
        person = cv2.resize(alpha, SIZE, interpolation=cv2.INTER_AREA) > 0.1
        free = cv2.dilate(person.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
        if free.mean() < 0.25:                    # you fill the picture: nothing to compare
            return None
        m = free.astype(np.float32)
        err = [float((np.abs(g - p) * m).sum() / m.sum()) for p in self.plates]
        self.level = int(np.argmin(err))
        new = "standing" if self.level >= self.standing_from else "sitting"
        # three agreeing looks in a row (the desk passes through the levels while it moves)
        if new == self._cand:
            self._n += 1
        else:
            self._cand, self._n = new, 1
        if self._n >= 3 and new != self.state:
            self.state, self.since = new, now
            self.log(f"posture: {new} (desk level {self.level})")
            return new
        return None

    def reset(self):
        """The camera was off: the posture is unknown until it has looked again."""
        self.state, self._cand, self._n = "unknown", None, 0
        self.since = time.monotonic()

    def status(self):
        return {"posture": self.state, "posture_minutes": round((time.monotonic() - self.since) / 60, 1),
                "desk_level": self.level, "desk_levels": len(self.plates)}


def parse_schedule(entries) -> list[tuple[int, str]]:
    """["07:00=/path/a.jpg", ...] -> [(minutes after midnight, background)], sorted. Raises
    ValueError for a malformed entry."""
    out = []
    for e in entries or []:
        m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*=\s*(.+?)\s*", str(e))
        if m is None or int(m.group(1)) > 23 or int(m.group(2)) > 59:
            raise ValueError(f"time_backgrounds: {e!r} is not HH:MM=background")
        out.append((int(m.group(1)) * 60 + int(m.group(2)), m.group(3)))
    return sorted(out)


def scheduled(schedule, minutes=None):
    """The entry in effect now: the last one whose time has passed (before the first time of the
    day, yesterday's last). Returns (index, background) or None."""
    if not schedule:
        return None
    if minutes is None:
        t = time.localtime()
        minutes = t.tm_hour * 60 + t.tm_min
    idx = len(schedule) - 1
    for i, (m, _) in enumerate(schedule):
        if m <= minutes:
            idx = i
    return idx, schedule[idx][1]
