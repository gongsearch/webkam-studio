# SPDX-FileCopyrightText: 2026 The WebKam Studio authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""WebKam Studio effects: reactions, studio light, Center Stage and the portrait look.

* Reactions are short animations (hearts, balloons, confetti, fireworks, rain, thumbs, laser
  show). With the person mask they have depth: part of them passes behind you, part in front.
  Every particle follows a closed formula over time, so motion is smooth at any frame rate.
  Everything is drawn here; only the thumbs use the system's Noto Color Emoji font if present.
* Studio light brightens your face and evens it out, dims the room a little, adds a vignette.
* Center Stage frames you: follows you with a smooth zoom and pan (only you move: the
  replacement background stays put).
* Portrait look: the real room with a depth-of-field blur that grows with the distance from you,
  the person cut out first (no halo) and bright spots turned into bokeh discs.
* Gestures: MediaPipe's gesture recognizer (optional package) triggers reactions.

All sizes are given for 720p and scaled to the frame height.
"""
from __future__ import annotations

import functools
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import studio

REACTIONS = {
    "hearts": "Hearts",
    "thumbs_up": "Thumbs up",
    "thumbs_down": "Thumbs down",
    "balloons": "Balloons",
    "confetti": "Confetti",
    "fireworks": "Fireworks",
    "rain": "Rain",
    "lasers": "Laser show",
    "laugh": "Laughing",
    "love": "Love it",
    "wow": "Wow",
    "sad": "Sad",
    "clap": "Applause",
    "fire": "Fire",
    "party": "Party",
    "pray": "Thanks",
    "wave": "Wave",
    "hundred": "100",
    "thinking": "Thinking",
    "rocket": "Rocket",
}

# emoji reactions: name -> (emoji, how the big one moves, glow colour BGR, small copies rising)
EMOJI = {
    "thumbs_up": ("\U0001F44D", "wobble", (255, 200, 120), 0),
    "thumbs_down": ("\U0001F44E", "wobble_down", (120, 120, 255), 0),
    "laugh": ("\U0001F602", "shake", (80, 210, 255), 10),
    "love": ("\U0001F60D", "pulse", (150, 110, 255), 10),
    "wow": ("\U0001F62E", "zoom", (255, 220, 160), 0),
    "sad": ("\U0001F622", "droop", (220, 160, 90), 6),
    "clap": ("\U0001F44F", "clap", (90, 220, 255), 10),
    "fire": ("\U0001F525", "flicker", (40, 140, 255), 12),
    "party": ("\U0001F973", "bounce", (230, 120, 255), 0),
    "pray": ("\U0001F64F", "bow", (180, 230, 255), 0),
    "wave": ("\U0001F44B", "wave", (110, 210, 255), 0),
    "hundred": ("\U0001F4AF", "stamp", (90, 90, 255), 0),
    "thinking": ("\U0001F914", "tilt", (200, 200, 200), 0),
}

EMOJI_FONT = Path(studio.find_font("/usr/share/fonts/noto/NotoColorEmoji.ttf", "Noto Color Emoji", "emoji"))


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------

def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def pop(t, damping=9.0, freq=14.0):
    """Spring 0 -> 1 with a small overshoot (scale of things that pop in)."""
    if t <= 0:
        return 0.0
    return 1.0 - math.exp(-damping * t) * math.cos(freq * t)


def fade(t, life, t_in=0.15, t_out=0.5):
    """Opacity over a lifetime: quick fade in, gentle fade out."""
    if t < 0 or t > life:
        return 0.0
    return float(min(1.0, t / t_in if t_in else 1.0) * min(1.0, (life - t) / t_out if t_out else 1.0))


def drag_motion(p0, v0, g, k, t):
    """Position under gravity g with linear air drag k (closed form)."""
    p0, v0, g = np.asarray(p0, np.float32), np.asarray(v0, np.float32), np.asarray(g, np.float32)
    vt = g / k                                       # terminal velocity
    return p0 + vt * t + (v0 - vt) * (1 - np.exp(-k * t)) / k


class Sprite:
    """BGR + alpha (uint8), drawn centred at a point, with scale / rotation / opacity."""

    def __init__(self, bgra: np.ndarray):
        self.bgr = np.ascontiguousarray(bgra[..., :3])
        self.a = np.ascontiguousarray(bgra[..., 3])

    def draw(self, dst, cx, cy, scale=1.0, angle=0.0, opacity=1.0):
        if opacity <= 0.01 or scale <= 0.02:
            return
        h, w = self.a.shape
        if abs(scale - 1) > 1e-3 or abs(angle) > 0.05:
            # rotate + scale into a canvas that fits the result
            r = math.radians(angle)
            nw = int(abs(w * math.cos(r)) * scale + abs(h * math.sin(r)) * scale) + 2
            nh = int(abs(w * math.sin(r)) * scale + abs(h * math.cos(r)) * scale) + 2
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            M[0, 2] += nw / 2 - w / 2
            M[1, 2] += nh / 2 - h / 2
            bgr = cv2.warpAffine(self.bgr, M, (nw, nh), flags=cv2.INTER_LINEAR)
            a = cv2.warpAffine(self.a, M, (nw, nh), flags=cv2.INTER_LINEAR)
        else:
            bgr, a = self.bgr, self.a
        h, w = a.shape
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        H, W = dst.shape[:2]
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(W, x0 + w), min(H, y0 + h)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        roi = dst[dy0:dy1, dx0:dx1]
        al = a[sy0:sy1, sx0:sx1].astype(np.float32) * (opacity / 255.0)
        out = roi * (1 - al[..., None]) + bgr[sy0:sy1, sx0:sx1] * al[..., None]
        dst[dy0:dy1, dx0:dx1] = out.astype(np.uint8)


def _supersampled(size, ss, fn):
    """Render fn(w, h) -> BGRA float at ss times the size, then shrink (anti-aliasing)."""
    w, h = size
    big = fn(w * ss, h * ss)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    return np.clip(small, 0, 255).astype(np.uint8)


def _grid(w, h, x0, x1, y0, y1):
    xs = np.linspace(x0, x1, w, dtype=np.float32)
    ys = np.linspace(y0, y1, h, dtype=np.float32)
    return np.meshgrid(xs, ys)


def make_heart(size, base=(84, 60, 255), deep=(60, 20, 200)):
    """A glossy heart: gradient body, darker rim, soft highlight on the upper left lobe."""
    def fn(w, h):
        x, y = _grid(w, h, -1.35, 1.35, 1.35, -1.25)          # y up
        f = (x * x + y * y - 1) ** 3 - x * x * y ** 3
        inside = (f <= 0).astype(np.float32)
        dist = cv2.distanceTransform((inside * 255).astype(np.uint8), cv2.DIST_L2, 5) / (w * 0.12)
        rim = np.clip(dist, 0, 1)                             # 0 at the edge, 1 inside
        g = np.clip((1.2 - y) / 2.4, 0, 1)[..., None]         # top -> bottom gradient
        col = np.array(base, np.float32) * (1 - g) + np.array(deep, np.float32) * g
        col *= (0.72 + 0.28 * rim)[..., None]
        hl = np.exp(-(((x + 0.48) / 0.32) ** 2 + ((y - 0.62) / 0.2) ** 2))   # specular spot
        col = col * (1 - 0.75 * hl[..., None]) + 255 * 0.75 * hl[..., None]
        return np.dstack([col, inside * 255])
    return Sprite(_supersampled(size, 3, fn))


def make_balloon(size, color):
    """A balloon lit from the upper left, with knot and a wavy string (sprite is 1:2.1)."""
    w, h = size
    def fn(W, H):
        img = np.zeros((H, W, 4), np.float32)
        bh = int(H * 0.46)                                    # balloon body height
        x, y = _grid(W, bh, -1, 1, -1.08, 1.0)
        r = np.sqrt(x * x + (y * (1 + 0.12 * np.clip(y, 0, 1))) ** 2)   # slight teardrop
        inside = (r <= 0.92).astype(np.float32)
        light = np.clip(1 - np.sqrt((x + 0.38) ** 2 + (y + 0.42) ** 2) / 1.6, 0, 1)
        col = np.array(color, np.float32) * (0.45 + 0.75 * light[..., None])
        hl = np.exp(-(((x + 0.36) / 0.16) ** 2 + ((y + 0.44) / 0.26) ** 2))
        col = col * (1 - 0.8 * hl[..., None]) + 255 * 0.8 * hl[..., None]
        rim = np.clip((0.92 - r) / 0.12, 0, 1)
        col *= (0.8 + 0.2 * rim)[..., None]
        img[:bh, :, :3] = col
        img[:bh, :, 3] = inside * 255
        # knot
        cx = W // 2
        knot = np.array([[cx - W * 0.05, bh - 2], [cx + W * 0.05, bh - 2], [cx, bh + H * 0.025]], np.int32)
        cv2.fillConvexPoly(img, knot, (*[c * 0.7 for c in color], 255), lineType=cv2.LINE_AA)
        # string: a gentle S
        pts = []
        for i in range(60):
            t = i / 59
            pts.append((cx + math.sin(t * 6.0) * W * 0.06 * t, bh + H * 0.02 + t * (H - bh - H * 0.03)))
        cv2.polylines(img, [np.array(pts, np.int32)], False, (225, 225, 225, 170),
                      thickness=max(1, W // 70), lineType=cv2.LINE_AA)
        return img
    return Sprite(_supersampled(size, 2, fn))


def make_sparkle(size, color=(255, 255, 255)):
    """Four-pointed star with a soft glow."""
    def fn(w, h):
        x, y = _grid(w, h, -1, 1, -1, 1)
        star = np.clip(1 - (np.abs(x) ** 0.5 + np.abs(y) ** 0.5) / 0.9, 0, 1) ** 1.2
        glow = np.exp(-(x * x + y * y) / 0.08) * 0.6
        a = np.clip(star * 1.6 + glow, 0, 1)
        col = np.ones((h, w, 3), np.float32) * np.array(color, np.float32)
        return np.dstack([col, a * 255])
    return Sprite(_supersampled(size, 2, fn))


def make_emoji(char, size):
    """A colour emoji from Noto Color Emoji (rendered at its 109 px strike, then scaled)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(str(EMOJI_FONT), 109)
        im = Image.new("RGBA", (160, 160))
        ImageDraw.Draw(im).text((80, 80), char, font=font, embedded_color=True, anchor="mm")
        rgba = np.array(im.crop(im.getbbox()))
    except Exception:
        return None
    bgra = rgba[..., [2, 1, 0, 3]]
    h, w = bgra.shape[:2]
    s = size / max(w, h)
    bgra = cv2.resize(bgra, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC)
    # premultiply-free alpha resize can leave dark fringes: keep colour where alpha is low
    return Sprite(bgra)


def make_thumb(size, up=True):
    """Fallback without the emoji font: a simple thumb drawn from rounded shapes."""
    def fn(w, h):
        img = np.zeros((h, w, 4), np.float32)
        skin = (90, 190, 255, 255)
        dark = (60, 140, 210, 255)
        u = w / 10
        cv2.rectangle(img, (int(3 * u), int(4.5 * u)), (int(8.5 * u), int(9.5 * u)), skin, -1, cv2.LINE_AA)
        for i in range(4):
            y = int((5.2 + i * 1.1) * u)
            cv2.line(img, (int(6.2 * u), y), (int(8.4 * u), y), dark, max(1, int(u * 0.15)), cv2.LINE_AA)
        cv2.ellipse(img, (int(4.6 * u), int(3.2 * u)), (int(1.1 * u), int(2.6 * u)), -12, 0, 360, skin, -1, cv2.LINE_AA)
        cv2.rectangle(img, (int(1.2 * u), int(4.8 * u)), (int(2.8 * u), int(9.5 * u)), (200, 120, 40, 255), -1, cv2.LINE_AA)
        return img if up else img[::-1].copy()
    return Sprite(_supersampled((size, size), 2, fn))


_small_mask = (None, None)


def small_mask(alpha):
    """The mask at 160x90 (area average). Several steps ask for it per frame: it is made once per
    mask (the masks are never changed in place; the last one is kept alive, so `is` is safe)."""
    global _small_mask
    last, small = _small_mask
    if last is not alpha:
        small = cv2.resize(alpha, (160, 90), interpolation=cv2.INTER_AREA)
        _small_mask = (alpha, small)
    return small


def roi_of(alpha, W, H, pad=0.06):
    """Region (x0, y0, x1, y1) around the person (with a margin), or None."""
    small = small_mask(alpha) > 0.02
    rows, cols = np.flatnonzero(small.any(1)), np.flatnonzero(small.any(0))
    if len(rows) == 0:
        return None
    px, py = int(pad * W), int(pad * H)
    # multiples of 4: quarter-size resizes then take OpenCV's fast integer path
    x0, y0 = max(0, int(cols[0] * W / 160) - px) // 4 * 4, max(0, int(rows[0] * H / 90) - py) // 4 * 4
    x1, y1 = min(W, int((cols[-1] + 1) * W / 160) + px), min(H, int((rows[-1] + 1) * H / 90) + py)
    x1, y1 = x0 + (x1 - x0) // 4 * 4, y0 + (y1 - y0) // 4 * 4
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def person_box(alpha):
    """Bounding box (x0, y0, x1, y1) of the person in a mask, or None."""
    small = small_mask(alpha) > 0.5
    rows, cols = np.flatnonzero(small.any(1)), np.flatnonzero(small.any(0))
    if len(rows) < 3 or len(cols) < 3:
        return None
    h, w = alpha.shape[:2]
    return (cols[0] * w / 160, rows[0] * h / 90, (cols[-1] + 1) * w / 160, (rows[-1] + 1) * h / 90)


# ---------------------------------------------------------------------------------------------
# reactions
# ---------------------------------------------------------------------------------------------

class Reaction:
    """One running animation. bg(): changes the background (before you are put in front),
    front(): drawn over everything, tint(): colour/brightness of the whole picture."""
    duration = 3.5

    def __init__(self, W, H, rng, box, sprites):
        self.W, self.H, self.rng, self.box, self.sp = W, H, rng, box, sprites
        self.s = H / 720.0
        self.t0 = time.monotonic()

    def bg(self, img, t):
        pass

    def front(self, img, t):
        pass

    def done(self, t):
        return t > self.duration


class Floaters(Reaction):
    """Hearts / balloons: rise from below with sway, some behind you, some in front."""

    def __init__(self, W, H, rng, box, sprites, kind):
        super().__init__(W, H, rng, box, sprites)
        self.kind = kind
        n = 16 if kind == "hearts" else 18
        self.duration = 4.0
        cx = (box[0] + box[2]) / 2 if box else W / 2
        self.items = []
        for i in range(n):
            spawn = rng.uniform(0, 1.3 if kind == "hearts" else 1.6)
            # hearts gather around you, balloons spread over the width
            x = (cx + rng.normal(0, W * 0.22)) if kind == "hearts" else rng.uniform(0.05, 0.95) * W
            front = rng.random() < (0.4 if kind == "hearts" else 0.25)
            size = rng.uniform(0.75, 1.25) * (1.25 if front else 0.85)
            speed = (rng.uniform(300, 460) if kind == "hearts" else rng.uniform(330, 470)) * self.s * (1.15 if front else 1.0)
            sprite = int(rng.integers(len(sprites)))
            # start fully below the picture: half the drawn height, rotation and sway margin
            half = max(sprites[sprite].a.shape) * size / 2 * 1.2 + 4
            # hearts fade out on the way up, balloons leave at the top
            life = rng.uniform(2.0, 2.6) if kind == "hearts" else (H + 2 * half) / speed
            self.items.append(dict(start=H + half, spawn=spawn, x=float(np.clip(x, 0.03 * W, 0.97 * W)), front=front, size=size,
                                   speed=speed, sway=rng.uniform(15, 40) * self.s,
                                   freq=rng.uniform(1.2, 2.2), phase=rng.uniform(0, 6.28), sprite=sprite,
                                   life=life))
        self.items.sort(key=lambda d: d["size"])      # small ones first (they are farther away)
        self.duration = max(d["spawn"] + d["life"] for d in self.items) + 0.05

    def _draw(self, img, t, front):
        for d in self.items:
            if d["front"] != front:
                continue
            u = t - d["spawn"]
            if u < 0 or u > d["life"]:
                continue
            y = d["start"] - d["speed"] * u
            x = d["x"] + d["sway"] * math.sin(d["freq"] * u + d["phase"])
            ang = 8 * math.sin(d["freq"] * u + d["phase"] + 0.8)
            sc = d["size"] * (pop(u) if self.kind == "hearts" else 1.0)
            op = fade(u, d["life"], 0.1, 0.6) if self.kind == "hearts" else 1.0
            self.sp[d["sprite"]].draw(img, x, y, sc, ang, op)

    def bg(self, img, t):
        self._draw(img, t, False)

    def front(self, img, t):
        self._draw(img, t, True)


@functools.lru_cache(maxsize=32)
def glow_patch(r, col):
    """A soft round glow (4r x 4r, uint8 colour) that fades to exactly zero at its edge."""
    g = np.arange(4 * r, dtype=np.float32) - 2 * r + 0.5
    d2 = g[None, :] ** 2 + g[:, None] ** 2
    edge = math.exp(-4.0 / (2 * 0.81))
    k = np.clip((np.exp(-d2 / (2 * (r * 0.9) ** 2)) - edge) / (1 - edge), 0, 1) * 0.45
    return np.clip(k[..., None] * np.array(col, np.float32), 0, 255).astype(np.uint8)


class Emoji(Reaction):
    """A big emoji pops in beside you with a soft glow and a burst of sparkles, moving in its own
    way (wobble, shake, pulse, ...); for some, small copies fly in from below, behind and in
    front of you."""
    duration = 2.9

    def __init__(self, W, H, rng, box, sprites, style, glow, companions):
        super().__init__(W, H, rng, box, sprites)
        self.style, self.glow_col = style, glow
        if box:
            right = box[2] + 0.14 * W
            # beside you: on the right if there is room, else on the left
            self.x = right if right <= 0.86 * W or box[0] < 0.3 * W else max(box[0] - 0.14 * W, 0.14 * W)
            self.y = max(box[1] + 0.12 * H, 0.22 * H)
        else:
            self.x, self.y = 0.75 * W, 0.35 * H
        # keep the whole emoji in the picture, including its pop, wobble and drift (~75 px at 720p)
        half = max(sprites[0].a.shape[:2]) / 2 * 1.15
        drift = 80 * self.s
        self.x = float(np.clip(self.x, half + 20 * self.s, W - half - 20 * self.s))
        self.y = float(np.clip(self.y, half + drift, H - half - drift))
        self.sparks = [(rng.uniform(0, 6.28), rng.uniform(90, 190) * self.s, rng.uniform(0.35, 0.8)) for _ in range(14)]
        self.small = []
        cx = (box[0] + box[2]) / 2 if box else W / 2
        half = max(sprites[2].a.shape) / 2 * 1.3 + 4 if len(sprites) > 2 else 0
        for _ in range(companions):
            size = rng.uniform(0.7, 1.2)
            speed = rng.uniform(380, 560) * self.s
            self.small.append(dict(spawn=rng.uniform(0, 0.9), x=float(np.clip(cx + rng.normal(0, W * 0.25), 0.04 * W, 0.96 * W)),
                                   start=H + half * size, speed=speed, size=size, front=rng.random() < 0.35,
                                   sway=rng.uniform(10, 30) * self.s, ph=rng.uniform(0, 6.28), life=rng.uniform(1.6, 2.1)))
        if self.small:
            self.duration = max(self.duration, max(d["spawn"] + d["life"] for d in self.small) + 0.05)

    def _small(self, img, t, front):
        if len(self.sp) < 3:
            return
        for d in self.small:
            u = t - d["spawn"]
            if d["front"] != front or u < 0 or u > d["life"]:
                continue
            y = d["start"] - d["speed"] * u
            x = d["x"] + d["sway"] * math.sin(3 * u + d["ph"])
            self.sp[2].draw(img, x, y, d["size"], 10 * math.sin(2.5 * u + d["ph"]), fade(u, d["life"], 0.0, 0.5))

    def bg(self, img, t):
        self._small(img, t, False)

    def motion(self, t):
        """(dx, dy, scale factor, angle) of the big emoji for its style."""
        s, st = self.s, self.style
        damp = math.exp(-3 * t)
        if st == "wobble":
            return 0, -25 * s * t, 1, 10 * damp * math.sin(9 * t)
        if st == "wobble_down":
            return 0, 25 * s * t, 1, -10 * damp * math.sin(9 * t)
        if st == "shake":                       # laughing: quick side to side
            return 7 * s * math.sin(38 * t), 4 * s * abs(math.sin(19 * t)), 1, 7 * math.sin(19 * t)
        if st == "pulse":                       # heartbeat
            beat = max(0.0, math.sin(2 * math.pi * 1.6 * t)) ** 6
            return 0, 0, 1 + 0.12 * beat, 0
        if st == "zoom":                        # wow: grows a little more after popping in
            return 0, 0, 1 + 0.18 * smoothstep(0.2, 1.2, t), 0
        if st == "droop":                       # sad: sinks and tilts
            return 0, 40 * s * smoothstep(0.3, 2.5, t), 1, -8 * smoothstep(0.3, 1.5, t)
        if st == "clap":
            return 0, 0, 1 - 0.1 * abs(math.sin(9 * t)), 0
        if st == "flicker":
            return 2 * s * math.sin(31 * t), 0, 1 + 0.05 * math.sin(23 * t) + 0.04 * math.sin(37 * t), 3 * math.sin(17 * t)
        if st == "bounce":
            return 0, -45 * s * abs(math.sin(5.5 * t)) * math.exp(-0.6 * t), 1, 6 * math.sin(5.5 * t)
        if st == "bow":                          # thanks: a slow nod
            return 0, 18 * s * math.sin(min(t, 1.6) * math.pi / 1.6) ** 2, 1, 0
        if st == "wave":                         # waving hand
            return 0, 0, 1, 22 * math.sin(10 * t) * (1 - smoothstep(1.6, 2.4, t))
        if st == "stamp":                        # comes down large, slams into place
            k = smoothstep(0.0, 0.22, t)
            return 0, 0, 1.8 - 0.8 * k + 0.08 * math.exp(-8 * max(0.0, t - 0.22)) * math.sin(30 * max(0.0, t - 0.22)), -12 * (1 - k)
        if st == "tilt":                         # thinking: slow head tilt
            return 0, 0, 1, 10 * math.sin(1.8 * t)
        return 0, 0, 1, 0

    def front(self, img, t):
        big, sparkle = self.sp[0], self.sp[1]
        op = fade(t, self.duration, 0.05, 0.45)
        sc = (1.0 if self.style == "stamp" else pop(t, 8, 12)) * (1 - 0.25 * smoothstep(self.duration - 0.45, self.duration, t))
        if self.style == "stamp" and t < 0.05:
            op *= t / 0.05
        dx, dy, k, ang = self.motion(t)
        sc *= k
        x, y = self.x + dx, self.y + dy
        # soft glow behind the emoji (additive light)
        r = int(120 * self.s * sc) // 4 * 4
        if r > 2 and op > 0.01:
            patch = glow_patch(r, tuple(self.glow_col))
            x0, y0 = int(x) - 2 * r, int(y) - 2 * r
            xa, ya, xb, yb = max(0, x0), max(0, y0), min(self.W, x0 + 4 * r), min(self.H, y0 + 4 * r)
            if xb > xa and yb > ya:
                roi = img[ya:yb, xa:xb]
                cv2.addWeighted(roi, 1.0, patch[ya - y0:yb - y0, xa - x0:xb - x0], op, 0, dst=roi)
        self._small(img, t, True)
        big.draw(img, x, y, sc, ang, op)
        for a_, dist, size in self.sparks:
            u = t - 0.12
            if u <= 0:
                continue
            kk = 1 - math.exp(-4 * u)
            px = x + math.cos(a_) * (70 * self.s + dist * kk)
            py = y + math.sin(a_) * (70 * self.s + dist * kk)
            sparkle.draw(img, px, py, size * (1 - smoothstep(0.4, 1.3, u)) * (0.8 + 0.2 * math.sin(20 * u + a_)), u * 90, 0.95)


class Rocket(Reaction):
    """A rocket flies in from the lower left, passes behind you and leaves at the upper right,
    with a flame glow and a trail of smoke puffs."""
    duration = 2.6

    def __init__(self, W, H, rng, box, sprites):
        super().__init__(W, H, rng, box, sprites)
        half = max(sprites[0].a.shape) * 0.75 + 10          # fully outside at both ends
        self.p0 = np.array([-half, H * 0.95 + half * 0.6])
        self.p1 = np.array([W + half, H * 0.05 - half * 0.6])
        self.fly = 1.7
        self.puffs = [(rng.uniform(0, 1), rng.normal(0, 8), rng.uniform(0.7, 1.3)) for _ in range(70)]

    def pos(self, u):
        k = np.clip(u / self.fly, 0, 1)
        k = k * k * (3 - 2 * k) * 0.35 + k * 0.65                 # a little ease, mostly steady
        p = self.p0 + (self.p1 - self.p0) * k
        p[1] += -math.sin(math.pi * k) * self.H * 0.12             # a slight arc
        return p

    def bg(self, img, t):
        # smoke: puffs left behind along the path; they grow and fade
        for when, off, size in self.puffs:
            born = when * self.fly
            age = t - born
            if age < 0 or age > 1.1:
                continue
            p = self.pos(born)
            r = int((6 + 26 * min(1.0, age / 0.8)) * size * self.s)
            a = 0.45 * (1 - age / 1.1)
            x, y = int(p[0] - 30 * self.s + off), int(p[1] + 30 * self.s + off)
            x0, y0, x1, y1 = max(0, x - r), max(0, y - r), min(self.W, x + r + 1), min(self.H, y + r + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = img[y0:y1, x0:x1]
            over = roi.copy()
            cv2.circle(over, (x - x0, y - y0), r, (235, 235, 240), -1, cv2.LINE_AA)
            cv2.addWeighted(over, a, roi, 1 - a, 0, dst=roi)
        if t <= self.fly + 0.1:
            p = self.pos(t)
            d = self.pos(t + 0.02) - p                                  # along the arc
            ang = math.degrees(math.atan2(-d[1], d[0])) - 45            # the emoji points up-right (45 deg)
            # flame glow behind the rocket
            fx, fy = int(p[0] - 45 * self.s), int(p[1] + 45 * self.s)
            r = int(50 * self.s)
            x0, y0, x1, y1 = max(0, fx - 2 * r), max(0, fy - 2 * r), min(self.W, fx + 2 * r), min(self.H, fy + 2 * r)
            if x1 > x0 and y1 > y0:
                gx, gy = np.meshgrid(np.arange(x0, x1) - fx, np.arange(y0, y1) - fy)
                g = np.exp(-(gx * gx + gy * gy) / (2 * (r * 0.7) ** 2)).astype(np.float32) * 0.8
                roi = img[y0:y1, x0:x1].astype(np.float32)
                img[y0:y1, x0:x1] = np.clip(roi + np.array((60, 170, 255), np.float32) * g[..., None], 0, 255).astype(np.uint8)
            self.sp[0].draw(img, p[0], p[1], 1.0, ang + 2 * math.sin(30 * t), 1.0)


class Confetti(Reaction):
    """Two cannons in the lower corners; pieces flip and flutter down in front of you."""
    duration = 4.2
    COLORS = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155),
              (34, 126, 230), (255, 255, 255), (156, 188, 26)]

    def __init__(self, W, H, rng, box, sprites):
        super().__init__(W, H, rng, box, sprites)
        n = 260
        s = self.s
        side = rng.random(n) < 0.5
        self.p0 = np.stack([np.where(side, -0.02 * W, 1.02 * W), np.full(n, 1.02 * H)], 1)
        ang = np.radians(rng.uniform(55, 80, n))
        sp = rng.uniform(900, 1500, n) * s
        self.v0 = np.stack([np.where(side, 1, -1) * np.cos(ang) * sp, -np.sin(ang) * sp], 1)
        self.k = rng.uniform(1.4, 2.4, n)
        self.spawn = rng.uniform(0, 0.35, n)
        self.size = rng.uniform(7, 13, n) * s
        self.spin = rng.uniform(4, 12, n)
        self.rot = rng.uniform(0, 6.28, n)
        self.rot_v = rng.uniform(-6, 6, n)
        self.flutter = rng.uniform(20, 50, n) * s
        self.col = rng.integers(len(self.COLORS), size=n)
        self.round = rng.random(n) < 0.18

    def front(self, img, t):
        u = t - self.spawn
        ok = u > 0
        g = np.array([0, 700 * self.s], np.float32)
        layer = img
        op = fade(t, self.duration, 0.01, 0.8)
        over = layer.copy() if op < 0.999 else layer
        for i in np.flatnonzero(ok):
            p = drag_motion(self.p0[i], self.v0[i], g, self.k[i], u[i])
            x = p[0] + self.flutter[i] * math.sin(3 * u[i] + self.rot[i]) * min(1.0, u[i])
            y = p[1]
            if y > self.H + 20 or x < -20 or x > self.W + 20:
                continue
            c = np.array(self.COLORS[self.col[i]], np.float32)
            flip = math.cos(self.spin[i] * u[i] + self.rot[i])
            shade = 0.65 + 0.35 * abs(flip)
            color = tuple(float(v) for v in c * shade)
            if self.round[i]:
                cv2.circle(over, (int(x), int(y)), max(1, int(self.size[i] * 0.4)), color, -1, cv2.LINE_AA)
                continue
            a = self.rot[i] + self.rot_v[i] * u[i]
            hw, hh = self.size[i] * 0.5 * max(0.15, abs(flip)), self.size[i] * 0.8
            ca, sa = math.cos(a), math.sin(a)
            pts = np.array([[x + ca * dx - sa * dy, y + sa * dx + ca * dy]
                            for dx, dy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))], np.int32)
            cv2.fillConvexPoly(over, pts, color, cv2.LINE_AA)
        if over is not layer:
            cv2.addWeighted(over, op, layer, 1 - op, 0, dst=layer)


class Glow(Reaction):
    """Base for light effects: a half-resolution light layer, blurred into a glow and added."""

    def _light_layer(self):
        return np.zeros((self.H // 2, self.W // 2, 3), np.uint8)

    def _add_light(self, img, light, glow_sigma, strength=1.0):
        glow = cv2.GaussianBlur(light, (0, 0), glow_sigma * self.s)
        both = cv2.addWeighted(light, 1.0, glow, 1.8, 0)
        if strength != 1.0:
            both = cv2.convertScaleAbs(both, alpha=strength)
        up = cv2.resize(both, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        cv2.add(img, up, dst=img)


class Fireworks(Glow):
    """Shells rise behind you and burst into glowing, falling sparks; the room goes dark."""
    duration = 4.4
    HUES = [(80, 80, 255), (255, 200, 80), (90, 255, 120), (255, 120, 255), (80, 220, 255), (255, 255, 255)]

    def __init__(self, W, H, rng, box, sprites):
        super().__init__(W, H, rng, box, sprites)
        self.shells = []
        times = [0.0, 0.35, 0.75, 1.2, 1.55, 2.0, 2.4]
        for i, ts in enumerate(times):
            n = 120
            d = rng.normal(size=(n, 3))
            d /= np.linalg.norm(d, axis=1, keepdims=True)                # 3D sphere, seen from the front
            sp = rng.uniform(0.85, 1.0, n) * rng.uniform(300, 420) * self.s
            self.shells.append(dict(
                t=ts, x0=rng.uniform(0.15, 0.85) * W, apex=(rng.uniform(0.15, 0.85) * W, rng.uniform(0.12, 0.38) * H),
                rise=rng.uniform(0.55, 0.75), v=d[:, :2] * sp[:, None], hue=self.HUES[rng.integers(len(self.HUES))],
                hue2=self.HUES[rng.integers(len(self.HUES))], twinkle=rng.uniform(0, 6.28, n)))

    def dark(self, t):
        return 0.5 * smoothstep(0, 0.4, t) * (1 - smoothstep(self.duration - 0.6, self.duration, t))

    def flash(self, t):
        f = 0.0
        for sh in self.shells:
            u = t - sh["t"] - sh["rise"]
            if 0 <= u < 0.5:
                f = max(f, math.exp(-6 * u))
        return f

    def bg(self, img, t):
        d = self.dark(t)
        if d > 0:
            cv2.convertScaleAbs(img, dst=img, alpha=1 - d)
        light = self._light_layer()
        g = np.array([0, 170 * self.s], np.float32)
        for sh in self.shells:
            u = t - sh["t"]
            if u < 0:
                continue
            ax, ay = sh["apex"]
            if u < sh["rise"]:
                k = 1 - (1 - u / sh["rise"]) ** 2                       # rocket slows down
                x = sh["x0"] + (ax - sh["x0"]) * k
                y = self.H + (ay - self.H) * k
                kp = 1 - (1 - max(0, u - 0.06) / sh["rise"]) ** 2
                xp = sh["x0"] + (ax - sh["x0"]) * kp
                yp = self.H + (ay - self.H) * kp
                cv2.line(light, (int(xp / 2), int(yp / 2)), (int(x / 2), int(y / 2)), (120, 200, 255), 1, cv2.LINE_AA)
                continue
            u -= sh["rise"]
            life = 1.7
            if u > life:
                continue
            b = (1 - u / life) ** 1.6
            p1 = drag_motion((ax, ay), sh["v"], g, 1.3, u)
            p0 = drag_motion((ax, ay), sh["v"], g, 1.3, max(0.0, u - 0.08))
            col = np.array(sh["hue"] if u > 0.12 else (255, 255, 255), np.float32)
            col2 = np.array(sh["hue2"], np.float32)
            for j in range(len(p1)):
                tw = 0.7 + 0.3 * math.sin(25 * u + sh["twinkle"][j]) if u > 0.9 else 1.0
                c = (col if j % 3 else col2) * b * tw
                cv2.line(light, (int(p0[j, 0] / 2), int(p0[j, 1] / 2)), (int(p1[j, 0] / 2), int(p1[j, 1] / 2)),
                         tuple(float(v) for v in c), 1, cv2.LINE_AA)
        self._add_light(img, light, 4.0)

    def tint(self, img, t):
        f = self.flash(t) * 0.12
        if f > 0.01:
            cv2.convertScaleAbs(img, dst=img, alpha=1 + f, beta=12 * f)


class Lasers(Glow):
    """Beams fan out from behind you and sweep to the beat; the room becomes a club."""
    duration = 4.6
    COLS = [(80, 255, 80), (255, 80, 255), (255, 255, 60), (60, 80, 255)]

    def __init__(self, W, H, rng, box, sprites):
        super().__init__(W, H, rng, box, sprites)
        cx = (box[0] + box[2]) / 2 if box else W / 2
        self.emitters = [(cx + dx * W, H * 0.62) for dx in (-0.28, 0.0, 0.28)]
        self.beams = []
        for e, (ex, ey) in enumerate(self.emitters):
            for k in range(5):
                self.beams.append(dict(e=e, base=-90 + (k - 2) * 16, amp=rng.uniform(25, 40), w=rng.uniform(1.6, 2.6),
                                       ph=rng.uniform(0, 6.28) if e != 1 else k * 0.4, col=self.COLS[(e + k) % 4]))

    def dark(self, t):
        return 0.62 * smoothstep(0, 0.35, t) * (1 - smoothstep(self.duration - 0.5, self.duration, t))

    def bg(self, img, t):
        d = self.dark(t)
        cv2.convertScaleAbs(img, dst=img, alpha=1 - d)
        on = smoothstep(0.2, 0.6, t) * (1 - smoothstep(self.duration - 0.6, self.duration, t))
        if on <= 0:
            return
        beat = 0.75 + 0.25 * max(0.0, math.cos(2 * math.pi * 2.0 * t)) ** 4
        light = self._light_layer()
        L = 2.2 * self.H
        for b in self.beams:
            ex, ey = self.emitters[b["e"]]
            a = math.radians(b["base"] + b["amp"] * math.sin(b["w"] * t + b["ph"]))
            x1, y1 = ex + math.cos(a) * L, ey + math.sin(a) * L
            c = tuple(float(v) * on * beat for v in b["col"])
            cv2.line(light, (int(ex / 2), int(ey / 2)), (int(x1 / 2), int(y1 / 2)), c, 1, cv2.LINE_AA)
        # a little haze makes the beams visible in the air
        self._add_light(img, light, 6.0, 1.3)

    def tint(self, img, t):
        d = self.dark(t) * 0.35
        if d > 0.01:
            cv2.convertScaleAbs(img, dst=img, alpha=1 - d)


class Rain(Reaction):
    """The room clouds over (cool, darker, a little haze), rain streaks fall behind and in front."""
    duration = 4.5

    def __init__(self, W, H, rng, box, sprites):
        super().__init__(W, H, rng, box, sprites)
        n = 420
        self.x = rng.uniform(-0.2, 1.1, n) * W
        self.y = rng.uniform(0, 1, n) * H
        self.speed = rng.uniform(1300, 1900, n) * self.s
        self.len = rng.uniform(22, 48, n) * self.s
        self.front_mask = rng.random(n) < 0.3
        self.bright = rng.uniform(0.35, 0.8, n)
        self.slant = 0.22

    def amount(self, t):
        return smoothstep(0, 0.6, t) * (1 - smoothstep(self.duration - 0.8, self.duration, t))

    def _streaks(self, img, t, front):
        a = self.amount(t)
        if a <= 0:
            return
        over = img.copy()
        for i in np.flatnonzero(self.front_mask == front):
            span = self.H + self.len[i] + 40
            y = (self.y[i] + self.speed[i] * t) % span - self.len[i]
            x = self.x[i] + self.slant * (self.y[i] + self.speed[i] * t)
            x %= self.W * 1.3
            x -= self.W * 0.15
            l = self.len[i] * (1.4 if front else 1.0)
            c = 150 + 100 * self.bright[i]
            cv2.line(over, (int(x), int(y)), (int(x + self.slant * l), int(y + l)),
                     (c, c * 0.96, c * 0.9), 2 if front else 1, cv2.LINE_AA)
        k = a * (0.6 if front else 0.5)
        cv2.addWeighted(over, k, img, 1 - k, 0, dst=img)

    def bg(self, img, t):
        a = self.amount(t)
        if a > 0:
            # overcast: cooler, darker, a light haze
            g = (1 - a) + a * np.array([0.78, 0.66, 0.58]) * 1.0
            img[:] = cv2.transform(img, np.hstack([np.diag(g), np.full((3, 1), 16 * a)]))
        self._streaks(img, t, False)

    def front(self, img, t):
        self._streaks(img, t, True)

    def tint(self, img, t):
        a = self.amount(t) * 0.15
        if a > 0.01:
            img[:] = cv2.transform(img, np.diag([1.0, 1 - a * 0.6, 1 - a]))


# ---------------------------------------------------------------------------------------------
# the effects engine
# ---------------------------------------------------------------------------------------------

class Effects:
    """Shared by all compositors of the process (reactions survive a rebuild)."""

    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.pending: list[str] = []
        self.running: list[Reaction] = []
        self.rng = np.random.default_rng()
        self._sprites: dict[tuple, list[Sprite]] = {}
        self._box = None
        self._box_t = 0.0
        # Center Stage state: centre x, centre y (fractions), zoom
        self._cs = None
        self._cs_last = time.monotonic()
        self._vignette = {}
        self.last_reaction = None
        self.low_light = studio.LowLight()
        self.brb = studio.Brb()
        self.lower_third = None
        self.screen = None              # screencast.ScreenCast while the presenter overlay runs
        self.window_frame = None        # the output window's picture (presenter_output = "window")
        self._wstate = {}
        self.win_running = []           # reactions across the output window (at its size)
        self._choosing_since = None     # since when a new screen is being chosen
        self._last_sframe = None        # last screen picture, held while another one is chosen
        self._wbrb = studio.Brb()       # the card in the output window (follows self.brb)
        self._scaled = None             # (screen frame, scaled to the camera size)
        self._wlock = threading.Lock()
        self._wev = threading.Event()
        self._wjob, self._wthread, self._wclear = None, None, False
        self.window_sink = None         # called with each output window picture (from its thread)
        self._cstate, self._cbox = {}, None   # presenter layout in the camera picture: state, where you are
        self._card = None               # (text, subtext) of the card being shown
        self.mic = None                 # micmute.MicMute: is the microphone muted?
        self.mute = studio.MuteBadge()
        self._sf_cache = {}             # soft focus: last smoothing, reused every second still frame
        self._wbox = None               # where you are in the output window
        self._bubble = {}
        self.quality = 0                # 0 full, 1 lighter effects, 2 lightest (set by the governor)
        self.person_seen = False

    def show_lower_third(self):
        name = str(getattr(self.a, "lower_third_name", "") or "").strip()
        if not name:
            raise ValueError("no name set for the lower third (lower_third_name)")
        self.lower_third = studio.LowerThird(name, str(getattr(self.a, "lower_third_title", "") or "").strip(),
                                             float(getattr(self.a, "lower_third_seconds", 7.0)))

    def _keep_lower_third(self, now):
        """lower_third_always: the name slides in once and stays (text changes apply at once);
        switched off (or the name emptied), it slides out."""
        a, lt = self.a, self.lower_third
        name = str(getattr(a, "lower_third_name", "") or "").strip()
        title = str(getattr(a, "lower_third_title", "") or "").strip()
        if getattr(a, "lower_third_always", False) and name:
            if lt is None or lt.done(now - lt.t0):
                lt = self.lower_third = studio.LowerThird(name, title, math.inf)
            elif getattr(lt, "permanent", False):
                lt.name, lt.title = name, title
            else:
                lt.duration = math.inf          # a timed one is showing: it simply stays
            lt.permanent = True
        elif lt is not None and getattr(lt, "permanent", False):
            lt.duration, lt.permanent = max(now - lt.t0, 0.6) + 0.5, False

    # ---- reactions
    def trigger(self, name: str):
        if name not in REACTIONS:
            raise ValueError(f"unknown reaction {name!r} (one of {', '.join(REACTIONS)})")
        with self.lock:
            self.pending.append(name)
        self.last_reaction = (name, time.time())

    def active(self) -> list[str]:
        return [type(r).__name__ for r in self.running]

    def _sprites_for(self, kind, H):
        key = (kind, H)
        if key in self._sprites:
            return self._sprites[key]
        s = H / 720
        if kind == "hearts":
            sp = [make_heart((int(78 * s), int(72 * s))),
                  make_heart((int(78 * s), int(72 * s)), base=(150, 90, 255), deep=(110, 40, 230)),
                  make_heart((int(78 * s), int(72 * s)), base=(190, 140, 255), deep=(150, 70, 245))]
        elif kind == "balloons":
            cols = [(60, 60, 235), (230, 140, 40), (40, 200, 250), (90, 200, 80), (200, 80, 180), (40, 140, 255), (220, 220, 230)]
            sp = [make_balloon((int(130 * s), int(275 * s)), c) for c in cols]
        elif kind in EMOJI:
            char, _, glow, companions = EMOJI[kind]
            big = make_emoji(char, int(240 * s))
            if big is None and kind in ("thumbs_up", "thumbs_down"):
                big = make_thumb(int(240 * s), kind == "thumbs_up")
            if big is None:
                big = make_sparkle((int(120 * s), int(120 * s)))     # no emoji font: at least something
            light = tuple(min(255, 160 + c // 2) for c in glow)
            sp = [big, make_sparkle((int(34 * s), int(34 * s)), light)]
            if companions:
                sp.append(make_emoji(char, int(70 * s)) or make_sparkle((int(40 * s), int(40 * s)), light))
        elif kind == "rocket":
            sp = [make_emoji("\U0001F680", int(150 * s)) or make_sparkle((int(80 * s), int(80 * s)))]
        else:
            sp = []
        self._sprites[key] = sp
        return sp

    def _start(self, name, W, H, box=None, into=None):
        box = self._box if into is None else box
        sp = self._sprites_for(name, H)
        if name in ("hearts", "balloons"):
            r = Floaters(W, H, self.rng, box, sp, name)
        elif name in EMOJI:
            _, style, glow, companions = EMOJI[name]
            r = Emoji(W, H, self.rng, box, sp, style, glow, companions)
        elif name == "rocket":
            r = Rocket(W, H, self.rng, box, sp)
        elif name == "confetti":
            r = Confetti(W, H, self.rng, box, sp)
        elif name == "fireworks":
            r = Fireworks(W, H, self.rng, box, sp)
        elif name == "lasers":
            r = Lasers(W, H, self.rng, box, sp)
        else:
            r = Rain(W, H, self.rng, box, sp)
        (self.running if into is None else into).append(r)

    # ---- Center Stage
    def frame_transform(self, frame, alpha):
        """Crop frame and mask to a smooth head-and-shoulders framing (Center Stage)."""
        a = self.a
        now = time.monotonic()
        dt = min(0.2, now - self._cs_last)
        self._cs_last = now
        if not getattr(a, "center_stage", False):
            self._cs = None
            return frame, alpha
        H, W = frame.shape[:2]
        box = person_box(alpha)
        zmax = max(1.0, float(getattr(a, "center_stage_zoom", 1.6)))
        if box is None:
            target = (0.5, 0.5, 1.0)
        else:
            x0, y0, x1, y1 = box
            pw, ph = (x1 - x0) / W, (y1 - y0) / H
            # crop height: head room above, person (to the frame bottom) fills ~80%
            want_h = min(1.0, max((1.0 - y0 / H) / 0.80, pw * 1.5, 0.45))
            z = float(np.clip(1.0 / want_h, 1.0, zmax))
            ch = 1.0 / z
            cy = y0 / H - 0.10 * ch + ch / 2              # 10% of the crop above the head
            cx = (x0 + x1) / 2 / W
            target = (cx, cy, z)
        if self._cs is None:
            self._cs = [target[0], target[1], target[2], 0.0, 0.0, 0.0]
        cs = self._cs
        # dead zone: small movements don't move the camera
        for i, dz in ((0, 0.04), (1, 0.04), (2, 0.06)):
            if abs(target[i] - cs[i]) < dz and abs(cs[3 + i]) < 1e-3:
                continue
            # critically damped spring towards the target (~0.6 s)
            w0 = 5.0
            acc = w0 * w0 * (target[i] - cs[i]) - 2 * w0 * cs[3 + i]
            cs[3 + i] += acc * dt
            cs[i] += cs[3 + i] * dt
        z = float(np.clip(cs[2], 1.0, zmax))
        cw, ch = 1.0 / z, 1.0 / z
        cx = float(np.clip(cs[0], cw / 2, 1 - cw / 2))
        cy = float(np.clip(cs[1], ch / 2, 1 - ch / 2))
        if z < 1.01:
            return frame, alpha
        x0, y0 = int((cx - cw / 2) * W), int((cy - ch / 2) * H)
        x1, y1 = int((cx + cw / 2) * W), int((cy + ch / 2) * H)
        f = cv2.resize(frame[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_LINEAR)
        al = cv2.resize(alpha[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_LINEAR)
        return f, al

    # ---- studio light
    def _studio(self, frame, bg, alpha, box):
        s = float(getattr(self.a, "studio_light", 0.0))
        if s <= 0:
            return frame, bg
        H, W = frame.shape[:2]
        # the room: darker towards the edges (one multiply with a cached map)
        bg = cv2.multiply(bg, self._room_map(W, H, round(s, 2)), dtype=cv2.CV_8U)
        # you: lifted, most on the face (a soft spot on the head) - only where you are
        r = roi_of(alpha, W, H)
        if r is None:
            return frame, bg
        x0, y0, x1, y1 = r
        al = alpha[y0:y1, x0:x1]
        q = 4
        sw, sh = max(1, (x1 - x0) // q), max(1, (y1 - y0) // q)
        w = cv2.resize(al, (sw, sh), interpolation=cv2.INTER_AREA) * 0.7
        if box is not None:
            bx0, by0, bx1, by1 = box
            hx, hy = (bx0 + bx1) / 2, by0 + 0.16 * (by1 - by0 + (H - by1))
            rx, ry = max(30.0, (bx1 - bx0) * 0.32), max(40.0, (bx1 - bx0) * 0.42)
            gx, gy = np.meshgrid((x0 + np.arange(sw) * q - hx) / rx, (y0 + np.arange(sh) * q - hy) / ry)
            spot = np.exp(-(gx * gx + gy * gy) * 0.9).astype(np.float32)
            w = w + 0.6 * cv2.resize(al, (sw, sh), interpolation=cv2.INTER_AREA) * spot
        w = cv2.resize(np.clip(w, 0, 1), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        roi = frame[y0:y1, x0:x1]
        person = frame.copy()
        person[y0:y1, x0:x1] = cv2.blendLinear(cv2.LUT(roi, self._lift_lut(s)), roi, w, 1 - w)
        return person, bg

    def _room_map(self, W, H, s):
        key = ("room", W, H, s)
        if key not in self._vignette:
            # one map at a time (11 MB at 720p, 25 MB at 1080p): a slider drag would pile them up
            for k in [k for k in self._vignette if k[0] == "room"]:
                del self._vignette[k]
            v = self._vignette_map(W, H)
            m = (1 - 0.35 * s) * (1 - 0.45 * s * v)
            self._vignette[key] = cv2.merge([m.astype(np.float32)] * 3)
        return self._vignette[key]

    def _lift_lut(self, s):
        x = np.arange(256, dtype=np.float32) / 255
        y = 1 - (1 - x) ** (1 + 1.3 * s)              # lifts shadows and mids, keeps highlights
        y = y * (1 - 0.1 * s) + 0.1 * s * np.sqrt(x)
        return np.clip(y * 255, 0, 255).astype(np.uint8)

    def _vignette_map(self, W, H):
        if (W, H) not in self._vignette:
            gx, gy = np.meshgrid(np.linspace(-1, 1, W // 4), np.linspace(-1, 1, H // 4))
            v = np.clip((np.sqrt(gx * gx * 0.8 + gy * gy) - 0.55) / 0.75, 0, 1) ** 1.5
            self._vignette[(W, H)] = cv2.resize(v.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        return self._vignette[(W, H)]

    # ---- portrait look
    def portrait_background(self, frame, alpha):
        """The real room, depth-of-field blurred: you are cut out first (no halo), the blur grows
        with the distance from you, bright spots become bokeh discs."""
        H, W = frame.shape[:2]
        q = 4
        sw, sh = W // q, H // q
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
        a = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        keep = np.clip(1 - cv2.dilate(a, np.ones((5, 5), np.uint8)) * 1.3, 0, 1)
        strength = max(0.3, float(getattr(self.a, "blur", 25.0)) / 25.0)

        def nblur(sigma):       # normalised blur: fills where you are from the room around you
            num = cv2.GaussianBlur(small * keep[..., None], (0, 0), sigma)
            den = cv2.GaussianBlur(keep, (0, 0), sigma)[..., None]
            return num / np.maximum(den, 1e-3)
        near = nblur(2.5 * strength)
        # the far layer and the bokeh are soft anyway: computed at half of this size
        small2 = cv2.resize(small, (sw // 2, sh // 2), interpolation=cv2.INTER_AREA)
        keep2 = cv2.resize(keep, (sw // 2, sh // 2), interpolation=cv2.INTER_AREA)
        num = cv2.GaussianBlur(small2 * keep2[..., None], (0, 0), 3.5 * strength)
        far = num / np.maximum(cv2.GaussianBlur(keep2, (0, 0), 3.5 * strength)[..., None], 1e-3)
        # bokeh: bright spots of the room spread into soft discs
        lum = cv2.cvtColor(np.clip(small2, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hi = np.clip((lum - 200) / 55, 0, 1) * keep2
        r = max(1, int(1.5 * strength))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float32)
        disc /= disc.sum() / 6.0
        far = far + 0.35 * cv2.filter2D(small2 * hi[..., None], -1, disc)
        far = cv2.resize(far, (sw, sh), interpolation=cv2.INTER_LINEAR)
        # distance from you decides near / far
        m = (a > 0.5).astype(np.uint8)
        if m.any():
            dist = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) / sw
            k = smoothstep(0.02, 0.22, dist)[..., None]
        else:
            k = np.ones((sh, sw, 1), np.float32)
        room = near * (1 - k) + far * k
        return cv2.resize(np.clip(room, 0, 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)

    # ---- compose
    def wanted(self):
        a = self.a
        return bool(self.pending or self.running or self.lower_third or self.brb.k > 0
                    or (getattr(a, "lower_third_always", False) and str(getattr(a, "lower_third_name", "") or "").strip())
                    or getattr(a, "brb", False) or getattr(a, "brb_auto", 0) > 0
                    or getattr(a, "studio_light", 0) > 0 or getattr(a, "center_stage", False)
                    or getattr(a, "light_wrap", 0) > 0 or getattr(a, "low_light", "off") != "off"
                    or getattr(a, "presenter", "off") != "off" or getattr(a, "soft_focus", 0) > 0
                    or self.mute.k > 0 or self._mic_muted())

    def _mic_muted(self):
        return (self.mic is not None and self.mic.muted
                and getattr(self.a, "mute_indicator", "top-left") != "off")

    def presenting(self):
        return getattr(self.a, "presenter", "off") != "off" and self.screen is not None and self.screen.frame is not None

    def compose(self, frame, alpha, background):
        """frame + mask + background(frame, alpha) -> final picture with every effect."""
        a = self.a
        if self.quality < 1:
            frame = self.low_light(frame, getattr(a, "low_light", "off"), alpha)
        frame, alpha = self.frame_transform(frame, alpha)
        H, W = frame.shape[:2]
        s = H / 720
        now = time.monotonic()
        if self.pending or self.running or now - self._box_t > 0.25:
            self._box, self._box_t = person_box(alpha), now
            self.person_seen = self._box is not None and (self._box[2] - self._box[0]) * (self._box[3] - self._box[1]) > 0.01 * W * H
        sf = float(getattr(a, "soft_focus", 0))
        if sf > 0 and self.quality < 2:
            frame = studio.soft_focus(frame, alpha, self._box, sf, self._sf_cache)
        with self.lock:
            names, self.pending = self.pending, []
        # one look at the screen picture per frame: the capture thread may replace or drop it
        # at any time (another window chosen, capture restarting)
        scr = self.screen
        sframe = scr.frame if scr is not None else None
        wanted = getattr(a, "presenter", "off") != "off"
        # the overlay is wanted, but the screen is being chosen or (re)started: hold up a card
        # (after 0.6 s, so a quick silent restart does not flash it)
        choosing = wanted and sframe is None and (scr is None or scr.state in ("starting", "waiting for you"))
        if sframe is not None:
            self._last_sframe = sframe
        elif not wanted:
            self._last_sframe = None
        if choosing and self._last_sframe is not None:
            # keep the layout with the last screen picture (frozen) - no jump to the full-size
            # you before and after the card
            sframe = self._last_sframe
        if not choosing:
            self._choosing_since = None
        elif self._choosing_since is None:
            self._choosing_since = now
        choosing = choosing and now - self._choosing_since > 0.6
        pmode = getattr(a, "presenter", "off") if sframe is not None else "off"
        to_window = getattr(a, "presenter_output", "camera") == "window"
        if pmode != "off" and not to_window and sframe.shape[:2] != (H, W):
            # the capture runs at the window's size; the camera gets it scaled (once per screen
            # frame - the screen comes at 15 fps, the camera at 30)
            c = self._scaled
            if c is None or c[0] is not sframe or c[1].shape[:2] != (H, W):
                c = self._scaled = (sframe, cv2.resize(sframe, (W, H), interpolation=cv2.INTER_AREA))
            sframe = c[1]
        # reactions made for another picture size (camera mode or window size changed) are dropped
        self.running = [r for r in self.running if (r.W, r.H) == (W, H)]
        # the presenter layout goes into the camera picture or into the output window - the same
        # picture with the same rules, only at another size
        pm_cam = "off" if to_window else pmode
        pm_win = pmode if to_window else "off"
        # reactions: one list per picture (at its size); in a presenter layout they start where you
        # are in it and go across the whole picture
        for n in names:
            self._start(n, W, H, box=self._cbox if pm_cam != "off" else self._box, into=self.running)
        wnames = names if pm_win != "off" else []     # (started by the window thread, at its size)
        manual = bool(getattr(a, "brb", False))
        clean_bg = None
        if self.brb.k > 0 or manual or self.brb.away or choosing:
            # presenting: the card goes over the (blurred) screen, as the picture was the screen
            clean_bg = sframe if pm_cam != "off" else None
        if pm_cam == "large":
            # you in front of the screen: the room background is not needed at all
            lit, _ = self._studio(frame, frame, alpha, self._box)
            out = self._presenter_picture(pm_cam, lit, alpha, None, now, sframe, "running", self._cstate, "_cbox")
            plain = None
        else:
            bg = background(frame, alpha).copy()
            if clean_bg is None and (self.brb.k > 0 or manual or self.brb.away or choosing):
                clean_bg = bg.copy()
            person, bg = self._studio(frame, bg, alpha, self._box)
            lit = person                  # (for the large layout: blended into the screen instead)
            pa = alpha
            if pm_cam == "small":
                # only the bubble's part of the picture is ever seen: compose just that
                y0, y1, x0, x1 = studio.bubble_crop(self._box, sframe.shape[1], sframe.shape[0], W, H, self._cstate)
                person, pbg, pa = person[y0:y1, x0:x1], bg[y0:y1, x0:x1], alpha[y0:y1, x0:x1]
            else:
                pbg = bg
            if self.quality < 2:
                person = studio.blend_in(person, pbg, pa, float(getattr(a, "light_wrap", 0.0)))
        if pm_cam == "large":
            pass
        elif pm_cam == "off":
            # the normal picture; the window's bubble shows you without these reactions
            plain_bg = bg.copy() if pm_win == "small" and self.running else None
            self.running = [r for r in self.running if not r.done(now - r.t0)]
            for r in self.running:
                r.bg(bg, now - r.t0)
            # only around you: everywhere else the result is the background (bg is our own copy)
            out = bg
            r = roi_of(alpha, W, H, pad=0.02)
            if r is not None:
                x0, y0, x1, y1 = r
                # (roi_of rounds to multiples of 4: at sizes like 854x480 that would leave the
                # last 1-3 columns/rows out - reach the edge when the region nearly does)
                x1 = W if W - x1 < 4 else x1
                y1 = H if H - y1 < 4 else y1
                ar = alpha[y0:y1, x0:x1]
                out[y0:y1, x0:x1] = cv2.blendLinear(person[y0:y1, x0:x1], bg[y0:y1, x0:x1], ar, 1.0 - ar)
            for r in self.running:
                t = now - r.t0
                r.front(out, t)
                if hasattr(r, "tint"):
                    r.tint(out, t)
            plain = out if plain_bg is None else cv2.blendLinear(person, plain_bg, alpha, 1.0 - alpha)
        else:
            plain = cv2.blendLinear(person, pbg, pa, 1.0 - pa)   # (the bubble's part)
            out = self._presenter_picture(pm_cam, lit, alpha, plain, now, sframe, "running", self._cstate, "_cbox",
                                          cropped=True)
        if pm_win != "off" and plain is out:
            plain = out.copy()            # (out gets the lower third and the card below)
        self._keep_lower_third(now)
        lt, lt_t = self.lower_third, 0.0
        if lt is not None:
            lt_t = now - lt.t0
            if lt.done(lt_t):
                self.lower_third = lt = None
            else:
                lt.color = getattr(a, "lower_third_color", studio.LOWER_THIRD_COLOR)
                lt.front(out, lt_t)
        k = self.brb.update(manual or choosing, float(getattr(a, "brb_auto", 0)), self.person_seen)
        if manual or self.brb.away:
            self._card = (str(getattr(a, "brb_text", "") or "Be right back"), str(getattr(a, "brb_subtext", "since {time}")))
        elif choosing:
            self._card = (str(getattr(a, "switch_text", "") or "One moment, please"), str(getattr(a, "switch_subtext", "")))
        text, sub = self._card or ("Be right back", "")    # (kept while it fades out)
        if k > 0:
            out = self.brb.render(out, clean_bg if clean_bg is not None else out, getattr(a, "brb_style", "card"),
                                  text, s, sub)
        # microphone muted: a badge in a corner, over everything (in both outputs)
        mpos = str(getattr(a, "mute_indicator", "top-left"))
        if self.mute.update(self._mic_muted()):
            self.mute.front(out, mpos)
        if pm_win != "off":
            # the output window's picture is made in its own thread: the camera never waits for it
            self._window_submit(dict(pm=pm_win, lit=lit, alpha=alpha, plain=plain, now=now, sframe=sframe, names=wnames,
                                     lt=lt, lt_t=lt_t, k=k, since=self.brb.since, text=text, sub=sub,
                                     style=getattr(a, "brb_style", "card"), mute=mpos))
        else:
            with self._wlock:
                self._wjob, self._wclear = None, True
            if to_window and self.window_sink is not None:
                self.window_sink(out)     # no overlay: the window shows the camera picture
        return out

    # ---- the output window (its own thread)
    def _window_submit(self, job):
        with self._wlock:
            self._wjob = job              # only the newest counts
            if self._wthread is None:
                self._wthread = threading.Thread(target=self._window_loop, name="window", daemon=True)
                self._wthread.start()
        self._wev.set()

    def _window_loop(self):
        while True:
            self._wev.wait()
            self._wev.clear()
            with self._wlock:
                job, self._wjob = self._wjob, None
                if self._wclear:
                    self.win_running, self._wclear = [], False
            if job is None:
                continue
            t_start = time.monotonic()
            try:
                win = self._window_picture(job)
            except Exception as e:        # never take the camera down with it
                print("window picture failed:", repr(e), flush=True)
                continue
            self.window_frame = win
            if self.window_sink is not None:
                try:
                    self.window_sink(win)
                except Exception as e:    # (one failed write must not end this thread for good)
                    print("window output failed:", repr(e), flush=True)
            # leave the CPU to the camera: 15 fps (the usual screen sharing rate) while reactions
            # run or the CPU is short, else up to 30
            busy = self.win_running or self.quality >= 1
            rest = (1 / 15 if busy else 1 / 30) - (time.monotonic() - t_start)
            if rest > 0:
                time.sleep(rest)

    def _window_picture(self, j):
        sframe, now = j["sframe"], j["now"]
        SH, SW = sframe.shape[:2]
        self.win_running = [r for r in self.win_running if (r.W, r.H) == (SW, SH)]
        for n in j["names"]:
            self._start(n, SW, SH, box=self._wbox, into=self.win_running)
        win = self._presenter_picture(j["pm"], j["lit"], j["alpha"], j["plain"], now, sframe, "win_running", self._wstate, "_wbox")
        if j["lt"] is not None:
            j["lt"].front(win, j["lt_t"])
        wb = self._wbrb
        if j["k"] == 0:
            wb.frozen = None
        else:
            # its own card over its own picture (the screen behind it)
            wb.k, wb.since = j["k"], j["since"]
            win = wb.render(win, sframe, j["style"], j["text"], SH / 720, j["sub"])
        self.mute.front(win, j["mute"])
        return win

    def _presenter_picture(self, pmode, person, alpha, plain, now, sframe, runs_attr, state, box_attr, cropped=False):
        """A presenter picture at the screen picture's size (the output window: 1080p; the camera:
        its own size): the screen with you in a bubble (small) or in front of it (large), and the
        reactions in `runs_attr` across all of it, behind you and in front."""
        a = self.a
        runs = [r for r in getattr(self, runs_attr) if not r.done(now - r.t0)]
        setattr(self, runs_attr, runs)
        screen = sframe.copy()
        for r in runs:
            r.bg(screen, now - r.t0)
        if pmode == "small":
            out = studio.presenter_small(screen, plain, self._box, getattr(a, "bubble_size", 0.28),
                                         getattr(a, "presenter_position", "bottom-right"), state, cropped)
            pos, d = state.get("pos"), state.get("d")
            if pos is not None:
                setattr(self, box_attr, (int(pos[0]), int(pos[1]), int(pos[0] + d), int(pos[1] + d)))
        else:
            SH, SW = screen.shape[:2]
            f, al, (ox, oy) = studio.presenter_large(person, alpha, getattr(a, "presenter_size", 0.6),
                                                     getattr(a, "presenter_position", "bottom-right"), self._box, state,
                                                     out_size=(SW, SH))
            h, w = al.shape[:2]
            region = screen[oy:oy + h, ox:ox + w]
            if self.quality < 2:
                f = studio.blend_in(f, region, al, float(getattr(a, "light_wrap", 0.0)))
            screen[oy:oy + h, ox:ox + w] = cv2.blendLinear(f, region, al, 1.0 - al)
            out = screen
            b = person_box(al)
            setattr(self, box_attr, None if b is None else (b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy))
        for r in runs:
            t = now - r.t0
            r.front(out, t)
            if hasattr(r, "tint"):
                r.tint(out, t)
        return out


# ---------------------------------------------------------------------------------------------
# hand gestures
# ---------------------------------------------------------------------------------------------

# (gesture, number of hands) -> reaction
GESTURES = {
    ("Thumb_Up", 1): "thumbs_up",
    ("Thumb_Up", 2): "fireworks",
    ("Thumb_Down", 1): "thumbs_down",
    ("Thumb_Down", 2): "rain",
    ("Victory", 1): "balloons",
    ("Victory", 2): "confetti",
    ("ILoveYou", 2): "lasers",
    ("Heart", 2): "hearts",
}
GESTURE_HELP = {
    "hearts": "both hands form a heart",
    "thumbs_up": "thumb up",
    "thumbs_down": "thumb down",
    "balloons": "victory sign",
    "confetti": "victory sign with both hands",
    "fireworks": "both thumbs up",
    "rain": "both thumbs down",
    "lasers": "both hands: thumb, index and little finger out",
}


class Gestures:
    """Runs MediaPipe's gesture recognizer on its own thread (a few times a second) and triggers
    a reaction when a gesture is held steadily (~0.5 s). Needs the mediapipe package and
    models/gesture_recognizer.task. With no hand in view it looks only twice a second (most of
    the time: a third of the work); a hand seen switches to the full rate for a while."""

    IDLE_INTERVAL = 0.5          # seconds between looks with no hand in view
    HAND_KEEP = 3.0              # full rate for this long after a hand was seen

    MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
                 "gesture_recognizer/float16/latest/gesture_recognizer.task")

    def __init__(self, model_path: Path, on_gesture, fps=6.0, hold=3, min_score=0.65, cooldown=4.0, log=print):
        import mediapipe as mp
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions
        self.mp = mp
        opts = vision.GestureRecognizerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                               running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                               min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.rec = vision.GestureRecognizer.create_from_options(opts)
        self.on_gesture, self.log = on_gesture, log
        self.interval, self.hold, self.min_score, self.cooldown = 1.0 / fps, hold, min_score, cooldown
        self._frame = None
        self._ev = threading.Event()
        self._streak = (None, 0)
        self._last_fire = 0.0
        self._armed = True
        self.last_seen = None
        self._hand_t = -1e9
        self.enabled = True
        threading.Thread(target=self._loop, name="gestures", daemon=True).start()

    def submit(self, frame):
        if self.enabled:
            self._frame = frame
            self._ev.set()

    def _classify(self, r):
        hands = [(g[0].category_name, g[0].score) for g in r.gestures if g]
        good = [n for n, s in hands if s >= self.min_score and n not in ("None", "")]
        if len(r.hand_landmarks) == 2 and self._heart(r.hand_landmarks):
            return "Heart", 2
        if not good:
            return None
        if len(good) == 2 and good[0] == good[1]:
            return good[0], 2
        if len(hands) == 1:
            return good[0], 1
        return None

    @staticmethod
    def _heart(lms):
        """Both hands touch at the thumb tips and at the index tips, index tips above."""
        a, b = lms
        d = lambda p, q: math.hypot(p.x - q.x, p.y - q.y)
        span = max(d(a[0], a[9]), d(b[0], b[9]), 1e-3)          # hand size: wrist -> middle knuckle
        return (d(a[4], b[4]) < 0.6 * span and d(a[8], b[8]) < 0.6 * span
                and (a[8].y + b[8].y) / 2 < (a[4].y + b[4].y) / 2 - 0.3 * span)

    def _loop(self):
        ts = 0
        while True:
            self._ev.wait()
            self._ev.clear()
            f, self._frame = self._frame, None
            if f is None:
                continue
            t0 = time.monotonic()
            small = cv2.resize(f, (640, round(640 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            ts = max(ts + 1, int(t0 * 1000))
            try:
                r = self.rec.recognize_for_video(img, ts)
                if r.hand_landmarks:
                    self._hand_t = t0
                g = self._classify(r)
            except Exception as e:
                self.log("gestures:", e)
                g = None
            self.last_seen = g
            name, n = self._streak
            self._streak = (g, n + 1 if g == name else 1)
            if g is None:
                self._armed = True                    # hands down: the next gesture may fire again
            elif (self._armed and self._streak[1] >= self.hold and g in GESTURES
                  and time.monotonic() - self._last_fire > self.cooldown):
                self._last_fire = time.monotonic()
                self._armed = False
                self.on_gesture(GESTURES[g])
            interval = self.interval if t0 - self._hand_t < self.HAND_KEEP else max(self.interval, self.IDLE_INTERVAL)
            time.sleep(max(0.0, interval - (time.monotonic() - t0)))
