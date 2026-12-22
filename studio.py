# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""WebKam Studio studio features, used by effects.Effects.compose():

* blend_in(): light wrap + colour match - the background's light spills a little over your
  edges and your colours lean slightly towards the scene's, so you look photographed in it.
* LowLight: motion-adaptive temporal denoise and a shadow lift when the picture is dark.
* Brb: "be right back" - a card over the strongly blurred background (by shortcut, or
  automatically when you have left the picture), or a frozen picture with a small badge.
* LowerThird: name and title slide in at the bottom for a few seconds.
* MuteBadge: a small frosted badge with a crossed-out microphone while the mic is muted.
* soft_focus(): edge-preserving smoothing on skin only (like Teams' "soft focus").
* presenter_large() / presenter_small(): your screen (screencast.py) as the background with you
  in front of it, or full screen with you in a round bubble in a corner.

All sizes are for 720p and scaled to the frame height.
"""
from __future__ import annotations

import math
import re
import time
from functools import lru_cache

import cv2
import numpy as np

def find_font(path: str, pattern: str, must_contain: str = "") -> str:
    """A font file: the usual Arch path, else what fontconfig finds for `pattern` (Debian, Fedora,
    ... keep Noto elsewhere). must_contain: the found family must contain this word (else the
    path is returned as is, and the caller's fallback applies)."""
    import os
    import subprocess
    if os.path.exists(path):
        return path
    try:
        r = subprocess.run(["fc-match", "-f", "%{file}\n%{family}", pattern], capture_output=True,
                           text=True, timeout=3)
        found, _, family = r.stdout.partition("\n")
        if r.returncode == 0 and os.path.exists(found) and must_contain.lower() in family.lower():
            return found
    except (OSError, subprocess.SubprocessError):
        pass
    return path


FONT_BOLD = find_font("/usr/share/fonts/noto/NotoSans-Bold.ttf", "Noto Sans:bold")
FONT_MEDIUM = find_font("/usr/share/fonts/noto/NotoSans-Medium.ttf", "Noto Sans:medium")
FONT_REGULAR = find_font("/usr/share/fonts/noto/NotoSans-Regular.ttf", "Noto Sans")


def ease_out(t):
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = min(max(t, 0.0), 1.0)
    return t ** 3


# ---------------------------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=64)
def text_sprite(lines: tuple, shadow=True):
    """Render lines of (text, font file, pixel size, (r, g, b, a)) to a BGRA image (Pillow)."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    fonts = []
    for text, font, size, color in lines:
        try:
            fonts.append(ImageFont.truetype(font, size))
        except OSError:
            fonts.append(ImageFont.load_default(size))
    boxes = [f.getbbox(t) for (t, *_), f in zip(lines, fonts)]
    gap = [int(size * 0.25) for _, _, size, _ in lines]
    w = max(b[2] - min(0, b[0]) for b in boxes) + 16
    h = sum(lines[i][2] * 1.25 for i in range(len(lines))) + sum(gap[:-1]) + 16
    img = Image.new("RGBA", (int(w), int(h)))
    d = ImageDraw.Draw(img)
    y = 8
    for (text, _, size, color), f, g in zip(lines, fonts, gap):
        d.text((8, y), text, font=f, fill=color)
        y += int(size * 1.25) + g
    if shadow:
        sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
        alpha = img.getchannel("A").filter(ImageFilter.GaussianBlur(4)).point(lambda v: int(v * 0.55))
        sh.putalpha(alpha)
        img = Image.alpha_composite(sh, img)
    a = np.array(img)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])


def paste_bgra(dst, sprite, x, y, opacity=1.0):
    h, w = sprite.shape[:2]
    H, W = dst.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or opacity <= 0.01:
        return
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4].astype(np.float32) * (opacity / 255.0)
    roi = dst[y0:y1, x0:x1]
    dst[y0:y1, x0:x1] = (roi * (1 - a) + s[..., :3] * a).astype(np.uint8)


@lru_cache(maxsize=32)
def rounded_mask(w, h, r):
    m = np.zeros((h * 2, w * 2), np.uint8)
    r2 = r * 2
    cv2.rectangle(m, (r2, 0), (w * 2 - r2, h * 2), 255, -1)
    cv2.rectangle(m, (0, r2), (w * 2, h * 2 - r2), 255, -1)
    for cx, cy in ((r2, r2), (w * 2 - r2, r2), (r2, h * 2 - r2), (w * 2 - r2, h * 2 - r2)):
        cv2.circle(m, (cx, cy), r2, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def frosted(img, x0, y0, x1, y1, tint=(255, 255, 255), tint_a=0.16, darken=0.0, radius=14, opacity=1.0, s=1.0):
    """Frosted-glass panel: blur what is behind, lighten it, rounded corners."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    w, h = x1 - x0, y1 - y0
    if w < 4 or h < 4:
        return
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    roi = img[cy0:cy1, cx0:cx1]
    small = cv2.resize(roi, (max(1, roi.shape[1] // 4), max(1, roi.shape[0] // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 6 * s)
    # tint while small (the same, as scaling up is linear), then one blend at full size
    small = cv2.addWeighted(small, (1 - darken) * (1 - tint_a), np.full_like(small, tint[:3] if len(tint) >= 3 else tint),
                            tint_a, 0)
    glass = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = rounded_mask(w, h, max(2, int(radius * s)))[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
    if opacity != 1.0:
        m = m * np.float32(opacity)
    img[cy0:cy1, cx0:cx1] = cv2.blendLinear(glass, roi, m, 1.0 - m)


# ---------------------------------------------------------------------------------------------
# blend into the background: light wrap + colour match
# ---------------------------------------------------------------------------------------------

def blend_in(person, bg, alpha, strength):
    """person (BGR), bg (BGR), alpha (float 0..1) -> person with light wrap and colour match.
    Works only on the region around the person (the rest of `person` is not shown anyway)."""
    if strength <= 0:
        return person
    H, W = person.shape[:2]
    from effects import roi_of
    r = roi_of(alpha, W, H, pad=0.04)
    if r is None:
        return person
    x0, y0, x1, y1 = r
    q = 4
    pr, br, ar = person[y0:y1, x0:x1], bg[y0:y1, x0:x1], alpha[y0:y1, x0:x1]
    sw, sh = max(1, (x1 - x0) // q), max(1, (y1 - y0) // q)
    # (bilinear is enough here: both are only averaged or blurred heavily; ~3x faster than area)
    bs = cv2.resize(br, (sw, sh), interpolation=cv2.INTER_LINEAR)
    ms = cv2.resize(ar, (sw, sh), interpolation=cv2.INTER_AREA)
    ps = cv2.resize(pr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    # colour match: lean the person's colour balance towards the scene's (luma kept)
    gains = np.ones(3, np.float32)
    inside = (ms > 0.7).astype(np.uint8)
    if cv2.countNonZero(inside) > 100:
        bm = np.array(cv2.mean(bs)[:3], np.float32) + 4                     # the scene around you
        pm = np.array(cv2.mean(ps, mask=inside)[:3], np.float32) + 4
        cast = (bm / bm.mean()) / (pm / pm.mean())
        gains = np.clip(cast ** (0.22 * strength), 0.85, 1.15).astype(np.float32)
        gains /= gains @ np.array([0.114, 0.587, 0.299], np.float32)       # keep brightness
    # light wrap: the background's light, blurred, seeps in near your edges (screen blend).
    # screen(p*gains, g*w) = p * gains*(1 - g*w) + g*w: both factors are smooth, so they are made
    # at quarter size and the full-size work is one multiply and one add
    # (the glow is very soft: blurred at eighth size, ~8x cheaper, then back to quarter size)
    glow = cv2.GaussianBlur(cv2.resize(bs, (max(1, sw // 2), max(1, sh // 2)), interpolation=cv2.INTER_AREA),
                            (0, 0), 2.5)
    glow = cv2.resize(glow, (sw, sh), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1 / 255)
    near = cv2.GaussianBlur(1.0 - ms, (0, 0), 3.5)
    wrap = np.clip(near * ms * 2.4 * (0.9 * strength), 0, 0.7).astype(np.float32)
    gw = glow * wrap[..., None]
    mul = ((1.0 - gw) * gains) * 127.5                  # (<= 1.15: stored halved, scale 2/255 below)
    size = (x1 - x0, y1 - y0)
    mul = cv2.resize(mul.astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    add = cv2.resize((gw * 255).astype(np.uint8), size, interpolation=cv2.INTER_LINEAR)
    res = person.copy()
    res[y0:y1, x0:x1] = cv2.add(cv2.multiply(pr, mul, scale=2 / 255), add)
    return res


# ---------------------------------------------------------------------------------------------
# low light
# ---------------------------------------------------------------------------------------------

class LowLight:
    """Temporal denoise where nothing moves (camera noise averages out) and a shadow lift.
    mode 'auto' switches on below a mean brightness of ~80 and off above ~95."""

    def __init__(self):
        self.prev = None
        self.active = False
        self._luma = None
        self._n = 0

    def __call__(self, frame, mode, alpha=None):
        if mode == "off":
            self.prev, self.active = None, False
            return frame
        H, W = frame.shape[:2]
        # the brightness, every 4th frame (averaged over time anyway; the weight keeps the
        # ~1/3 s it took when measured on every frame: 1 - 0.9**4)
        self._n += 1
        if self._luma is None or self._n % 4 == 0:
            small = cv2.resize(frame, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
            y = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
            self._luma = y if self._luma is None else 0.66 * self._luma + 0.34 * y
        if mode == "auto":
            if self.active and self._luma > 95:
                self.active = False
            elif not self.active and self._luma < 80:
                self.active = True
        else:
            self.active = True
        if not self.active:
            self.prev = None
            return frame
        if self.prev is None or self.prev.shape != frame.shape:
            self.prev = frame
        # only around you: the room is replaced or blurred, its noise does not show
        from effects import roi_of
        r = roi_of(alpha, W, H, pad=0.05) if alpha is not None else (0, 0, W // 4 * 4, H // 4 * 4)
        if r is None:
            self.prev = frame
            return frame
        x0, y0, x1, y1 = r
        cur, old = frame[y0:y1, x0:x1], self.prev[y0:y1, x0:x1]
        q = 4
        size = ((x1 - x0) // q, (y1 - y0) // q)
        diff = cv2.absdiff(cv2.resize(cur, size, interpolation=cv2.INTER_AREA), cv2.resize(old, size, interpolation=cv2.INTER_AREA))
        diff = cv2.GaussianBlur(cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
        w_new = np.clip(0.3 + diff / 14.0, 0.3, 1.0)               # still: 30% new, moving: 100%
        w_new = cv2.resize(w_new, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        den = cv2.blendLinear(cur, old, w_new, 1.0 - w_new)
        lift = float(np.clip((90 - self._luma) / 60, 0, 1))      # shadow lift, the darker the more
        out = frame.copy()
        out[y0:y1, x0:x1] = cv2.LUT(den, _lift_lut(round(lift * 20))) if lift > 0.02 else den
        self.prev = frame.copy()
        self.prev[y0:y1, x0:x1] = den                             # the denoised state, unlifted
        return out


@lru_cache(maxsize=32)
def _lift_lut(step):
    k = step / 20
    x = np.arange(256, dtype=np.float32) / 255
    y = x ** (1 - 0.35 * k)                       # gamma lift of the shadows
    return np.clip(y * 255, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------
# be right back
# ---------------------------------------------------------------------------------------------

class Brb:
    """Fades over to a card (or a frozen picture). active(): manual switch or 'away' (no person
    for `auto` seconds; back when you are seen again for half a second)."""

    def __init__(self):
        self.k = 0.0                    # 0 = live, 1 = card
        self.last = time.monotonic()
        self.absent_since = None
        self.present_since = None
        self.away = False
        self.since = None               # wall time when it started (shown on the card)
        self.frozen = None

    def update(self, manual, auto_s, person):
        now = time.monotonic()
        dt = min(0.2, now - self.last)
        self.last = now
        if auto_s > 0:
            if person:
                self.absent_since = None
                self.present_since = self.present_since or now
                if self.away and now - self.present_since > 0.5:
                    self.away = False
            else:
                self.present_since = None
                self.absent_since = self.absent_since or now
                if not self.away and now - self.absent_since > auto_s:
                    self.away = True
        else:
            self.away = False
        on = manual or self.away
        if on and self.since is None:
            self.since = time.strftime("%H:%M")
        target = 1.0 if on else 0.0
        if target > self.k:
            self.k = min(1.0, self.k + dt / 0.45)
        elif target < self.k:
            self.k = max(0.0, self.k - dt / 0.35)
        if self.k == 0:
            self.since, self.frozen = None, None
        return self.k

    def render(self, live, bg, style, text, s, subtext="since {time}"):
        """live: the normal output; bg: the background without you."""
        H, W = live.shape[:2]
        if style == "freeze":
            if self.frozen is None:
                self.frozen = live.copy()
            card = self.frozen.copy()
            sp = text_sprite(((text, FONT_MEDIUM, int(26 * s), (255, 255, 255, 255)),), shadow=False)
            pw, ph = sp.shape[1] + int(36 * s), sp.shape[0] + int(10 * s)
            x0, y0 = W - pw - int(28 * s), H - ph - int(28 * s)
            frosted(card, x0, y0, x0 + pw, y0 + ph, tint=(40, 40, 40), tint_a=0.45, radius=ph // 2 / s, s=s)
            paste_bgra(card, sp, x0 + int(18 * s), y0 + int(5 * s))
        else:
            # strongly blurred, darker background; you are not in it
            small = cv2.resize(bg, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 2.5)
            card = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
            card = cv2.convertScaleAbs(card, alpha=0.62, beta=6)
            lines = [(text, FONT_BOLD, int(64 * s), (255, 255, 255, 255))]
            sub = (subtext or "").replace("{time}", self.since or "").strip()
            if sub:                     # e.g. "since {time}", "seit {time}", or empty: no second line
                lines.append((sub, FONT_REGULAR, int(26 * s), (255, 255, 255, 200)))
            sp = text_sprite(tuple(lines))
            pw, ph = sp.shape[1] + int(90 * s), sp.shape[0] + int(50 * s)
            x0, y0 = (W - pw) // 2, (H - ph) // 2
            frosted(card, x0, y0, x0 + pw, y0 + ph, tint=(255, 255, 255), tint_a=0.12, radius=26, s=s)
            paste_bgra(card, sp, (W - sp.shape[1]) // 2, (H - sp.shape[0]) // 2)
        if self.k >= 1:
            return card
        return cv2.addWeighted(card, self.k, live, 1 - self.k, 0)


# ---------------------------------------------------------------------------------------------
# lower third
# ---------------------------------------------------------------------------------------------

LOWER_THIRD_COLOR = "#28a0ff"


@lru_cache(maxsize=8)
def hex_bgr(color, default=LOWER_THIRD_COLOR):
    """"#rrggbb" -> (b, g, r); anything else (a typo in the config) gives the default."""
    if not isinstance(color, str) or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
        color = default
    return int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)


class LowerThird:
    """Name (and title) slide in from the left edge on a frosted bar, stay, slide out."""

    def __init__(self, name, title, duration=7.0):
        self.name, self.title, self.duration = name, title, duration
        self.color = LOWER_THIRD_COLOR          # of the line at the left
        self.t0 = time.monotonic()

    def done(self, t):
        return t > self.duration

    def front(self, img, t):
        H, W = img.shape[:2]
        s = H / 720
        lines = [(self.name, FONT_BOLD, int(34 * s), (255, 255, 255, 255))]
        if self.title:
            lines.append((self.title, FONT_REGULAR, int(22 * s), (255, 255, 255, 215)))
        sp = text_sprite(tuple(lines), shadow=False)
        pad = int(22 * s)
        bw, bh = sp.shape[1] + 2 * pad + int(8 * s), sp.shape[0] + int(14 * s)
        margin = int(36 * s)
        # slides in from outside the picture, out again at the end
        k = ease_out(t / 0.6) - ease_in((t - (self.duration - 0.5)) / 0.5)
        x = -bw - 10 + (bw + 10 + margin) * k
        y = H - bh - int(46 * s)
        frosted(img, x, y, x + bw, y + bh, tint=(30, 30, 30), tint_a=0.42, radius=16, s=s)
        acc = int(5 * s)
        x0, y0 = int(x + int(12 * s)), int(y + bh * 0.22)
        if x0 + acc > 0:
            cv2.rectangle(img, (max(0, x0), y0), (max(0, x0 + acc), int(y + bh * 0.78)), hex_bgr(self.color), -1, cv2.LINE_AA)
        paste_bgra(img, sp, x + pad + int(8 * s), y + int(7 * s))


# ---------------------------------------------------------------------------------------------
# microphone muted: a small frosted badge in a corner
# ---------------------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def mic_slash_sprite(d):
    """White microphone with a red slash, d x d pixels, BGRA (drawn 4x larger, then reduced)."""
    q = 4
    D = d * q
    c = np.zeros((D, D, 4), np.uint8)
    white = (255, 255, 255, 255)
    cx = D // 2
    w, top, bot = int(D * 0.22), int(D * 0.14), int(D * 0.56)       # the capsule
    cv2.rectangle(c, (cx - w // 2, top + w // 2), (cx + w // 2, bot - w // 2), white, -1, cv2.LINE_AA)
    cv2.circle(c, (cx, top + w // 2), w // 2, white, -1, cv2.LINE_AA)
    cv2.circle(c, (cx, bot - w // 2), w // 2, white, -1, cv2.LINE_AA)
    t = max(2, int(D * 0.055))                                          # the holder: arc, stem, foot
    r = int(D * 0.2)
    cv2.ellipse(c, (cx, bot - w // 2 - int(D * 0.02)), (r, r), 0, 0, 180, white, t, cv2.LINE_AA)
    cv2.line(c, (cx, bot - w // 2 + r), (cx, int(D * 0.84)), white, t, cv2.LINE_AA)
    cv2.line(c, (cx - int(D * 0.13), int(D * 0.84)), (cx + int(D * 0.13), int(D * 0.84)), white, t, cv2.LINE_AA)
    # the slash: a dark gap first (so it reads on the white), then red
    a, b = (int(D * 0.2), int(D * 0.14)), (int(D * 0.8), int(D * 0.86))
    cv2.line(c, a, b, (0, 0, 0, 0), int(t * 2.6), cv2.LINE_AA)
    cv2.line(c, a, b, (60, 60, 255, 255), int(t * 1.3), cv2.LINE_AA)
    return cv2.resize(c, (d, d), interpolation=cv2.INTER_AREA)


class MuteBadge:
    """Fades in while the microphone is muted (micmute.MicMute), out when it is not."""

    def __init__(self):
        self.k = 0.0
        self.t = time.monotonic()

    def update(self, muted):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        self.k = min(1.0, self.k + dt / 0.25) if muted else max(0.0, self.k - dt / 0.4)
        return self.k > 0

    def front(self, img, position="top-left"):
        if self.k <= 0 or position == "off":
            return
        H, W = img.shape[:2]
        s = H / 720
        d = int(54 * s)
        m = int(24 * s)
        x = W - d - m if "right" in position else m
        y = H - d - m if "bottom" in position else m
        frosted(img, x, y, x + d, y + d, tint=(25, 25, 25), tint_a=0.5, radius=d / 2 / s, opacity=self.k, s=s)
        ic = int(d * 0.62)
        paste_bgra(img, mic_slash_sprite(ic), x + (d - ic) / 2, y + (d - ic) / 2, self.k)


# ---------------------------------------------------------------------------------------------
# soft focus: smoother skin, everything else (eyes, hair, glasses, edges) stays sharp
# ---------------------------------------------------------------------------------------------

SOFT_FOCUS_STILL = 4.0     # mean change per pixel value (0..255) below which the head counts as still


def soft_focus(frame, alpha, box, strength, cache=None):
    """Edge-preserving smoothing on skin inside the person, at half resolution (cheap): small
    blemishes and pores calm down, while eyes, brows, glasses and hair - not skin coloured, or
    strong edges - stay as they are. strength 0..1.
    cache: a dict kept by the caller; then every second frame reuses the last smoothing (corrected
    by what changed since) and the skin mask when the head hardly moved - about a third less work;
    while you move it is always computed fresh."""
    if strength <= 0 or box is None:
        return frame
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    # the head: the top of the person, about as tall as the shoulders are wide (the face is
    # what matters, and smoothing the whole body would cost several times as much)
    y1 = min(y1, y0 + int(0.8 * (x1 - x0)) + 8)
    x0, y0, x1, y1 = max(0, x0) // 2 * 2, max(0, y0) // 2 * 2, min(W, x1) // 2 * 2, min(H, y1) // 2 * 2
    if x1 - x0 < 16 or y1 - y0 < 16:
        return frame
    roi = frame[y0:y1, x0:x1]
    small = cv2.resize(roi, ((x1 - x0) // 2, (y1 - y0) // 2), interpolation=cv2.INTER_AREA)
    key = (x0, y0, x1, y1, W, H, round(strength, 3))
    size = (x1 - x0, y1 - y0)
    if (cache is not None and cache.get("key") == key and not cache.get("reused")
            and cv2.norm(small, cache["small"], cv2.NORM_L1) < SOFT_FOCUS_STILL * small.size):
        # the last smoothing, moved along with what changed since (old smoothing + new - old):
        # the same look, no ghost of the last frame; the skin mask is kept
        smooth = cv2.add(cache["d"], small, dtype=cv2.CV_8U)
        m, im = cache["m"], cache["im"]
        cache["reused"] = True
    else:
        s = H / 720
        smooth = cv2.bilateralFilter(small, max(5, int(7 * s)) | 1, 32, 5 * s)
        ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycc, (40, 133, 77), (250, 175, 128))
        a = cv2.resize(alpha[y0:y1, x0:x1], (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
        m = cv2.GaussianBlur(skin.astype(np.float32) * (a > 0.6) * (min(1.0, strength) / 255), (0, 0), 2)
        m = cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)
        im = 1.0 - m
        if cache is not None:
            cache.update(key=key, small=small, d=cv2.subtract(smooth, small, dtype=cv2.CV_16S),
                         m=m, im=im, reused=False)
    smooth = cv2.resize(smooth, size, interpolation=cv2.INTER_LINEAR)
    out = frame.copy()
    out[y0:y1, x0:x1] = cv2.blendLinear(smooth, roi, m, im)
    return out


# ---------------------------------------------------------------------------------------------
# presenter overlay
# ---------------------------------------------------------------------------------------------

def presenter_large(frame, alpha, size, position, box, state, out_size=None):
    """You, scaled to `size` of the height, standing at the bottom left/right/centre in front of
    the screen: frame and mask are shrunk and moved so that you (your outline, smoothed) stand at
    that spot. out_size: (w, h) of the screen picture (default: the frame's size).
    Returns (frame part, mask part, (x, y)): only the region the shrunk picture covers, and where
    it goes - everything else is the screen."""
    H, W = frame.shape[:2]
    OW, OH = out_size or (W, H)
    s = float(np.clip(size, 0.3, 1.0))
    sx, sy = s * OW / W, s * OH / H
    if box is not None:
        cx, x0, x1 = (box[0] + box[2]) / 2, box[0], box[2]
    else:
        cx, x0, x1 = W / 2, W * 0.3, W * 0.7
    goal = OW * (0.8 if "right" in position else 0.2 if "left" in position else 0.5)
    tx = goal - sx * cx
    tx = float(np.clip(tx, -sx * x0 + OW * 0.01, OW * 0.99 - sx * x1)) if sx * (x1 - x0) < OW * 0.98 else tx
    prev = state.get("tx")
    tx = tx if prev is None else prev + (tx - prev) * 0.08
    state["tx"] = tx
    ty = OH * (1 - s)
    rx0, rx1 = max(0, int(tx)), min(OW, int(np.ceil(tx + sx * W)))
    ry0, ry1 = max(0, int(ty)), OH
    if rx1 - rx0 < 2 or ry1 - ry0 < 2:
        return np.zeros((1, 1, 3), np.uint8), np.zeros((1, 1), np.float32), (0, 0)
    M = np.float32([[sx, 0, tx - rx0], [0, sy, ty - ry0]])
    f = cv2.warpAffine(frame, M, (rx1 - rx0, ry1 - ry0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(alpha, M, (rx1 - rx0, ry1 - ry0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return f, a, (rx0, ry0)


@lru_cache(maxsize=8)
def _circle(d):
    m = np.zeros((d * 4, d * 4), np.uint8)
    cv2.circle(m, (d * 2, d * 2), d * 2 - 2, 255, -1, cv2.LINE_AA)
    return cv2.resize(m, (d, d), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def bubble_crop(box, W, H, CW, CH, state):
    """The part of the camera picture (CW x CH) the bubble shows: head and shoulders, smoothed
    (state["crop"]). W x H is the screen picture's size (not needed: the box is in camera
    coordinates, so the crop is worked out in the camera picture alone). Returns (y0, y1, x0, x1)."""
    if box is not None:
        x0, y0, x1, y1 = box
        side = max(x1 - x0, (CH - y0) * 0.9) * 1.05
        cx, cy = (x0 + x1) / 2, y0 + side * 0.45
    else:
        side, cx, cy = CH * 0.9, CW / 2, CH / 2
    side = float(min(side, CH))
    tgt = np.array([cx, cy, side])
    cur = state.get("crop")
    cur = tgt if cur is None else cur + (tgt - cur) * 0.12
    state["crop"] = cur
    cx, cy, side = cur
    hs = side / 2
    hs = min(hs, CH / 2, CW / 2)
    cx, cy = np.clip(cx, hs, CW - hs), np.clip(cy, hs, CH - hs)
    return int(cy - hs), int(cy + hs), int(cx - hs), int(cx + hs)


def presenter_small(screen, composite, box, size, position, state, cropped=False):
    """The screen (drawn into: pass a copy), with you (the normal composite) in a round bubble in
    a corner. state: dict
    keeping the bubble's smoothed crop. cropped: `composite` is already the bubble_crop part
    (then only that part had to be composed)."""
    H, W = screen.shape[:2]
    s = H / 720
    d = int(H * float(np.clip(size, 0.15, 0.5)))
    if cropped:
        crop = composite
    else:
        CH, CW = composite.shape[:2]                  # the composite may be smaller than the screen
        y0, y1, x0, x1 = bubble_crop(box, W, H, CW, CH, state)
        crop = composite[y0:y1, x0:x1]
    if crop.size == 0:
        return screen
    bub = cv2.resize(crop, (d, d), interpolation=cv2.INTER_AREA)
    m = _circle(d)[..., None]
    margin = int(28 * s)
    goal = np.array([W - d - margin if "right" in position else margin,
                     H - d - margin if "bottom" in position else margin], np.float64)
    pos = state.get("pos")
    if pos is None or state.get("d") != d:
        pos = goal
    elif np.abs(goal - pos).max() > 0.5:
        pos = pos + (goal - pos) * 0.16              # glides to a new corner (~0.5 s at 30 fps)
    state["pos"], state["d"] = pos, d
    bx, by = int(round(pos[0])), int(round(pos[1]))
    out = screen                                      # (the caller's own copy: drawn into)
    # soft shadow, then a thin light ring, then you
    sh = _shadow(d + int(16 * s), round(7 * s, 1))
    sx, sy = bx - int(8 * s), by - int(3 * s)
    _blend_patch(out, np.zeros((sh.shape[0], sh.shape[1], 3), np.uint8), sh, sx, sy)
    ring = _circle(d + int(6 * s))[..., None]
    _blend_patch(out, np.full((ring.shape[0], ring.shape[1], 3), 245, np.uint8), ring, bx - int(3 * s), by - int(3 * s))
    _blend_patch(out, bub, m, bx, by)
    return out


@lru_cache(maxsize=8)
def _shadow(d, sigma):
    return cv2.GaussianBlur(_circle(d), (0, 0), sigma)[..., None] * 0.45


def _blend_patch(dst, patch, m, x, y):
    H, W = dst.shape[:2]
    h, w = patch.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    p = np.ascontiguousarray(patch[y0 - y:y1 - y, x0 - x:x1 - x])
    mm = m[y0 - y:y1 - y, x0 - x:x1 - x]
    mm = np.ascontiguousarray(mm[..., 0] if mm.ndim == 3 else mm, dtype=np.float32)
    dst[y0:y1, x0:x1] = cv2.blendLinear(p, np.ascontiguousarray(dst[y0:y1, x0:x1]), mm, 1.0 - mm)
