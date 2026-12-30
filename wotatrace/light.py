"""Time-domain sweep of moving rods. Distances below use a 1920 px long edge."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from .data import Trace


@dataclass(frozen=True)
class Look:
    seconds: float = 0.0  # 0 lets scene density choose the shutter
    gain: float = 1.0
    width: float = 1.0
    glow: float = 1.0
    trails_only: bool = False

    def __post_init__(self):
        if not (
            0 <= self.seconds <= 2
            and 0 <= self.gain <= 4
            and 0.35 <= self.width <= 3
            and 0 <= self.glow <= 4
        ):
            raise ValueError("参数范围：拖尾 0–2 秒、强度和光晕 0–4、宽度 0.35–3")


@dataclass
class Stroke:
    start: int
    curve: CubicSpline
    bgr: np.ndarray


def strokes(track, times, scale):
    points = np.asarray(track.samples, dtype=float)
    # Never bridge a cut, including gaps in a hand-edited file.
    for p in np.split(points, np.where(np.diff(times[points[:, 0].astype(int)]) > 0.16)[0] + 1):
        if len(p) < 2:
            continue
        ids = p[:, 0].astype(int)
        t = times[ids]
        axis = p[:, 3:5].copy()
        size = norm(axis, axis=1, keepdims=True)
        axis *= (
            np.clip(size - p[:, 5:6] * 0.5, 3 * scale, 48 * scale) * 0.65 / np.maximum(size, 0.01)
        )
        # PCA has a sign ambiguity. Interpolating flipped axes would collapse a stick.
        for i in range(1, len(axis)):
            if axis[i] @ axis[i - 1] < 0:
                axis[i] *= -1
        amp = np.clip((p[:, 6:7] / (146 * scale**2)) ** 0.19, 0.44, 1.08) * np.clip(
            p[:, 7:8] / 230, 0.38, 1
        )
        frame_t = times[ids[0] : ids[-1] + 1]
        vals = CubicSpline(t, np.column_stack([p[:, 1:3], axis, amp]), bc_type="natural")(frame_t)
        if len(frame_t) >= 5:
            vals[:, :2] = savgol_filter(vals[:, :2], 5, 2, axis=0)
        vals[:, 2:] = gaussian_filter1d(vals[:, 2:], 0.86, axis=0, mode="nearest")
        curve = CubicSpline(frame_t, vals, bc_type="natural")
        yield ids[0], ids[-1], Stroke(ids[0], curve, np.float32(track.rgb[::-1]) / 255)


# A brighter filament and two soft edges approximate the emitter's cross-section.
D = np.linspace(-0.5, 0.5, 17)
PROFILE = (
    0.3 + 0.2 * np.exp(-(((np.abs(D) - 0.45) / 0.065) ** 2)) + 1.5 * np.exp(-((D / 0.125) ** 2))
)
PROFILE /= PROFILE.sum()


def segment(stroke, index, scale):
    """Sub-frame samples in arc-length-dependent density, including angular motion."""
    curve = stroke.curve
    j = index - stroke.start
    t0, t1 = curve.x[j - 1 : j + 1]
    start, end = curve([t0, t1])
    length = norm(end[:2] - start[:2]) / scale
    count = min(192, max(6, int(length * 0.76) + 2))
    u = t0 + (t1 - t0) * (np.arange(count) + 0.5) / count
    f = curve(u)
    speed = norm(curve(u, 1)[:, :2], axis=1) / (60 * scale)
    strength = f[:, 4].clip(0, 1.15) * (speed + 1.25) ** 0.75 * 20**0.25 * ((t1 - t0) * 60) / count
    xy = f[:, None, :2] + f[:, None, 2:4] * D[None, :, None]
    flux = strength[:, None] * PROFILE[None, :]
    return xy.reshape(-1, 2), flux.ravel()[:, None] * stroke.bgr


def splat(samples, w, h, scale):
    """Bilinear deposit on a sparse half-size plane. Each flat index occurs once."""
    xy = (np.concatenate([s[0] for s in samples]) + 0.5) / 2 - 0.5
    radiance = np.concatenate([s[1] for s in samples]) * 2.75 * scale**2
    p = np.floor(xy).astype(int)
    x, y = p.T
    dx, dy = (xy - p).T
    weights = np.column_stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])
    keep = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
    addresses = ((y * w + x)[keep, None] + [0, 1, w, w + 1]).ravel()
    values = (weights[keep, :, None] * radiance[keep, None, :]).reshape(-1, 3)
    ii, inv = np.unique(addresses, return_inverse=True)
    energy = np.column_stack([np.bincount(inv, weights=c) for c in values.T])
    return ii, energy.astype(np.float32)


class Exposure:
    """Index splines once, and retain only the most recent sparse emission planes."""

    def __init__(self, trace: Trace):
        src = trace.source
        self.w = (src.width + 1) // 2
        self.h = (src.height + 1) // 2
        self.scale = max(src.width, src.height) / 1920
        self.times = src.seconds
        self.active = [[] for _ in self.times]
        self.cache = OrderedDict()
        for tr in trace.tracks:
            for first, last, stroke in strokes(tr, self.times, self.scale):
                for i in range(first + 1, last + 1):
                    self.active[i].append(stroke)
        counts = np.array([len(t) for t in self.active], float)
        dt = np.median(np.diff(self.times)) if len(self.times) > 1 else 1 / 30
        self.counts = gaussian_filter1d(counts, np.clip(0.25 / dt, 1, 90), mode="nearest")

    def settings(self, index, look):
        crowd = np.clip((self.counts[index] - 10) / 16, 0, 1)
        seconds = look.seconds or 0.45 - 0.225 * crowd
        sigma = max(0.52, (1.13 - 0.24 * crowd) * look.width * self.scale)
        gain = look.gain * (0.88 - 0.31 * crowd)
        air = look.glow * (0.86 - 0.39 * crowd)
        return seconds, sigma, gain, air

    def integrate(self, index, seconds):
        t = self.times[index]
        lo = max(1, np.searchsorted(self.times, t - seconds, side="right"))
        js = np.arange(lo, index + 1)
        age = (t - 0.5 * (self.times[js] + self.times[js - 1])) / seconds
        fade = (1 - 0.29 * age) * np.cos(np.clip((age - 0.58) / 0.42, 0, 1) * np.pi / 2) ** 2
        img = np.zeros((self.h * self.w, 3), np.float32)
        for j, f in zip(js, fade, strict=True):
            if not self.active[j]:
                continue
            if j not in self.cache:
                self.cache[j] = splat(
                    [segment(st, j, self.scale) for st in self.active[j]],
                    self.w,
                    self.h,
                    self.scale,
                )
            idx, energy = self.cache[j]
            img[idx] += energy * np.float32(f)
            self.cache.move_to_end(j)
        while len(self.cache) > max(90, len(js) + 4):
            self.cache.popitem(last=False)
        return img.reshape(self.h, self.w, 3)
