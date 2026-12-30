"""Detect compact emitters, then link them using predicted motion, hue and geometry."""

from __future__ import annotations

import colorsys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.ndimage import percentile_filter
from scipy.optimize import linear_sum_assignment

from .data import Source, Trace, Track, digest, quiet
from .video import open_video, pixels, rotation


@dataclass(frozen=True)
class Detection:
    threshold: int = 190
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    min_motion: float = 0.006
    max_gap: int = 2
    capacity: int = 80

    def __post_init__(self):
        left, t, r, b = self.roi
        if not 0 <= left < r <= 1 or not 0 <= t < b <= 1:
            raise ValueError("ROI 应为 0 到 1 之间的左、上、右、下边界")
        if not (
            30 <= self.threshold <= 245
            and 0 <= self.min_motion <= 1
            and 0 <= self.max_gap <= 6
            and 1 <= self.capacity <= 256
        ):
            raise ValueError("检测参数超出范围")


def detect(frame, opt):
    """Return rows [x,y,axis_x,axis_y,width,area,peak,hue,saturation]."""
    h, w = frame.shape[:2]
    scale = max(w, h) / 1920
    low = opt.threshold
    sm = cv.GaussianBlur(frame, (5, 5), max(0.6, 1.1 * scale))
    b, g, r = cv.split(sm)
    lum = cv.max(cv.max(b, g), r)
    left, top, right, bottom = opt.roi
    x0, y0 = int(left * w), int(top * h)
    mask = cv.threshold(
        lum[y0 : int(np.ceil(bottom * h)), x0 : int(np.ceil(right * w))], low, 255, cv.THRESH_BINARY
    )[1]
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE, offset=(x0, y0))
    hits = []
    for c in contours:
        x, y, bw, bh = cv.boundingRect(c)
        if (
            bw * bh < max(4, 9 * scale**2)
            or bw * bh > w * h * 0.013
            or max(bw, bh) > 0.135 * max(w, h)
        ):
            continue
        m = lum[y : y + bh, x : x + bw]
        if m.max() < min(249, low + 27):
            continue
        inside = np.zeros(m.shape, np.uint8)
        cv.drawContours(inside, [c], -1, 1, cv.FILLED, offset=(-x, -y))
        iy, ix = np.nonzero(inside)
        val = m[iy, ix]
        power = np.clip((val.astype(float) - low + 2) / min(40, 256 - low), 0.01, 1.0) ** 1.75
        area = power.sum()
        if area < max(1.85, 8 * scale**2):
            continue
        p = np.column_stack([ix, iy])
        center = power @ p / area
        cov = ((p - center).T * power) @ (p - center) / area
        d, e = np.linalg.eigh(cov)
        width, length = np.sqrt(np.maximum(d, 0) * 12)
        cx, cy = center + [x, y]
        # A slightly wider neighbourhood recovers the hue of clipped white cores.
        radius = max(3, round(scale * 10))
        a, b = int(cx), int(cy)
        halo = sm[max(0, b - radius) : b + radius + 1, max(0, a - radius) : a + radius + 1]
        B, G, R = cv.mean(halo)[:3]
        hue, sat, _ = colorsys.rgb_to_hsv(R, G, B)
        hits.append([cx, cy, *e[:, 1] * length, width, area, val.max(), hue * 360, sat])
    hits.sort(key=lambda p: -p[5] * p[6])
    return np.asarray(hits[: opt.capacity], float).reshape(-1, 9)


def distance(x):
    return np.linalg.norm(x, axis=-1)


def match(active, obs, frame, times, scale):
    """One dummy column per active track allows any number of terminations."""
    if not active or not len(obs):
        return []
    last = np.array([rows[-1] for rows in active])
    prev = np.array([rows[-2] if len(rows) > 1 else rows[-1] for rows in active])
    first = last[:, 0] == prev[:, 0]
    before = times[prev[:, 0].astype(int)]
    at = times[last[:, 0].astype(int)]
    elapsed = times[frame] - at
    factor = np.clip(elapsed * 60, 0.65, 4)
    velocity = (last[:, 1:3] - prev[:, 1:3]) / np.maximum(0.001, at - before)[:, None]
    pred = (
        last[:, 1:3] + velocity * (elapsed * np.clip(1.025 - 0.073 * factor, 0.63, 0.96))[:, None]
    )
    delta = distance(obs[None, :, :2] - pred[:, None, :])
    shape = np.minimum(
        distance(obs[None, :, 2:4] - last[:, None, 3:5]),
        distance(obs[None, :, 2:4] + last[:, None, 3:5]),
    )
    area = np.abs(np.log((obs[None, :, 5] + 4) / (last[:, None, 6] + 4)))
    hue = np.abs((obs[None, :, 7] - last[:, None, 8] + 180) % 360 - 180)
    chroma = np.minimum(last[:, None, 9], obs[None, :, 8])
    gate = (30 * scale + 0.86 * np.sqrt(last[:, 6])) * (factor**0.75)
    err = delta / gate[:, None]
    gap = frame - last[:, 0] - 1
    cost = (
        err * np.where(first, 0.45, 1)[:, None]
        + 0.13 * shape / gate[:, None]
        + 0.105 * np.minimum(area, 2)
    )
    cost += (
        0.21 * gap[:, None]
        + 0.22 * first[:, None]
        + np.minimum(chroma * 6, 1) * np.minimum(hue / 55, 1.6)
    )
    cost[(hue > 38) & (chroma > 0.11)] = 2
    cost[elapsed > 0.16, :] = 2
    rows, cols = linear_sum_assignment(np.hstack([cost, np.ones((len(active), len(active)))]))
    return [(a, b) for a, b in zip(rows, cols, strict=True) if b < len(obs)]


def to_track(rows, key, scale, opt):
    if len(rows) < 3:
        return
    data = np.array(rows)
    span = distance(np.ptp(data[:, 1:3], axis=0))
    if span < opt.min_motion * 1920 * scale:
        return
    if (
        opt.min_motion
        and len(rows) > 25
        and np.percentile(distance(np.diff(data[:, 1:3], axis=0)), 92) < 1.7 * scale
    ):
        return
    # Average on the colour circle, so 359 and 1 degrees produce red.
    hue, sat = data[:, 8], data[:, 9]
    angle = np.angle(np.sum(np.maximum(0.01, sat) * np.exp(1j * np.radians(hue))))
    saturation = float(np.clip((np.median(sat) - 0.026) * 9, 0, 1))
    rgb = [round(v * 255) for v in colorsys.hsv_to_rgb((angle / (2 * np.pi)) % 1, saturation, 1)]
    samples = [[int(row[0]), *row[1:7], int(row[7])] for row in data.round(3).tolist()]
    return Track(key, rgb, samples)


def link(observations, times, scale, opt, progress=quiet):
    active = []
    all_rows = []
    for i, obs in enumerate(observations):
        if i % 60 == 0:
            progress("link", i, len(observations))
        active = [r for r in active if i - r[-1][0] <= opt.max_gap + 1]
        assigned = set()
        for a, b in match(active, obs, i, times, scale):
            active[a].append([i, *obs[b]])
            assigned.add(b)
        for b, row in enumerate(obs):
            if b not in assigned:
                chain = [[i, *row]]
                active.append(chain)
                all_rows.append(chain)
    return [tr for k, r in enumerate(all_rows) if (tr := to_track(r, k, scale, opt)) is not None]


def track(path, options=Detection(), progress=quiet):
    """Run a bounded decode/detect pipeline; keep only sparse observations in memory."""
    path = Path(path)
    fingerprint = digest(path)
    timestamps = []
    observations = []
    pending = deque()
    cv.setNumThreads(2)
    with open_video(path) as c, ThreadPoolExecutor(3) as pool:
        v = c.streams.video[0]
        unit = Fraction(v.time_base)
        for idx, f in enumerate(c.decode(v)):
            progress("detect", idx, v.frames or 0)
            if f.pts is None or (timestamps and timestamps[-1] >= f.pts):
                raise ValueError("原片时间戳缺失或不连续")
            if idx == 0:
                angle = rotation(f)
                size = f.width, f.height
                w, h = size if angle % 180 == 0 else size[::-1]
                hdr = f.color_trc in (16, 18)
            if size != (f.width, f.height):
                raise ValueError("不支持中途改变分辨率的视频")
            arr = pixels(f, angle, 1920)
            if idx == 0:
                scale = max(w, h) / max(arr.shape[:2])
            timestamps.append(f.pts)
            pending.append(pool.submit(detect, arr, options))
            if len(pending) >= 7:
                observations.append(pending.popleft().result())
        observations.extend(f.result() for f in pending)
    if not timestamps:
        raise ValueError("没有可解码的画面")
    source = Source(w, h, [unit.numerator, unit.denominator], timestamps, fingerprint, angle, hdr)
    progress("detect", len(timestamps), len(timestamps))
    progress("link", 0, len(timestamps))
    for obs in observations:
        obs[:, :5] *= scale
        obs[:, 5] *= scale**2
        obs[:, 0] = np.minimum(obs[:, 0], w - 0.001)
        obs[:, 1] = np.minimum(obs[:, 1], h - 0.001)
    # Use the local high-light level to reject dim spill and reflections in
    # high-contrast scenes. A lower manual threshold also relaxes this gate.
    # Compare like colours only: a bright blue LED should not eliminate a dim red one.
    bins = [((a[:, 7] + 15) // 30).astype(int) % 12 for a in observations]
    best = np.zeros((len(bins), 12))
    for i, (group, a) in enumerate(zip(bins, observations, strict=True)):
        np.maximum.at(best[i], group, a[:, 6])
    window = max(3, int(0.4 / np.median(np.diff(source.seconds)))) if len(best) > 1 else 3
    ceiling = percentile_filter(best, 70, size=(min(91, window), 1))
    observations = [
        a[a[:, 6] >= top[group] - 18 - max(0, 190 - options.threshold)]
        for a, top, group in zip(observations, ceiling, bins, strict=True)
    ]
    tracks = link(observations, source.seconds, max(w, h) / 1920, options, progress)
    progress("link", len(timestamps), len(timestamps))
    return Trace(source, tracks, asdict(options)).validate()
