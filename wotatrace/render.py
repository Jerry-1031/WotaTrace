"""CPU and optional CUDA composition use the same optical response."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .light import Exposure, Look
from .video import seek


def backend(name):
    if name == "cpu":
        return None
    if name not in ("auto", "cuda"):
        raise ValueError("backend 必须为 auto、cpu 或 cuda")
    try:
        import torch

        if torch.cuda.is_available():
            return torch
    except (ImportError, OSError):
        pass
    if name == "cuda":
        raise RuntimeError("找不到支持 CUDA 的 PyTorch，可改选 CPU 或自动模式")
    return None


def optics(img, sigma, gain, air, scale):
    h, w = img.shape[:2]

    def diffuse(div, s):
        small = cv.resize(img, (max(1, w // div), max(1, h // div)), interpolation=cv.INTER_AREA)
        return cv.resize(cv.GaussianBlur(small, (0, 0), max(0.46, s)), (w, h))

    fine = cv.GaussianBlur(img, (0, 0), sigma)
    mid = diffuse(2, 2 * scale)
    hot = (fine + 0.12 * mid) * np.float32(gain)
    glow = (
        mid * 0.42 + diffuse(4, 2.7 * scale) * 0.57 + diffuse(12, 2.9 * scale) * 0.62
    ) * np.float32(gain * air)
    return hot, glow


def cpu(base, hot, glow, hdr):
    size = (base.shape[1], base.shape[0])
    cur = base.astype(np.float32) / 255
    if hdr:
        cur = cur * 0.46 + cv.blur(cur, (3, 3)) * 0.54
        cur = np.maximum(0, cur * 1.23 - 0.013) * (1 + 0.56 / (1 + 10 * cur.max(2, keepdims=True)))

    def full(a):
        return cv.resize(a, size, interpolation=cv.INTER_LINEAR)

    core = full(hot)
    peak = core.max(2, keepdims=True)
    # Bias secondary channels towards the hue at low exposure and towards white
    # where the emitter overlaps itself.
    light = core * core / (peak + 0.00001) * 4.6 + core * 1.8 + 1.32 * peak**2 + full(glow) * 1.37
    out = 1 - (1 - np.minimum(cur, 1)) * np.exp(-light)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def gpu(torch, base, raw, sigma, gain, air, scale, hdr):
    F = torch.nn.functional

    def tensor(a):
        return torch.as_tensor(np.ascontiguousarray(a), device="cuda").permute(2, 0, 1)[None]

    def resize(a, shape):
        return F.interpolate(a, size=shape, mode="bilinear", align_corners=False)

    plane = tensor(raw).squeeze(0).unsqueeze(1).contiguous()

    def blur(f, radius):
        half = int(3 * radius + 0.5)
        v = torch.arange(-half, half + 1, device="cuda", dtype=torch.float32)
        w = torch.exp(-0.5 * (v / radius) ** 2)
        w = (w / w.sum()).reshape(1, 1, -1, 1)
        return F.conv2d(F.conv2d(f, w, padding=(half, 0)), w.transpose(2, 3), padding=(0, half))

    def diffuse(div, radius):
        small = F.avg_pool2d(plane, div, div, ceil_mode=True)
        return resize(blur(small, max(0.46, radius)), raw.shape[:2])

    mid = diffuse(2, 2 * scale)
    hot = (blur(plane, sigma) + 0.12 * mid) * gain
    glow = (
        (mid * 0.42 + diffuse(4, 2.7 * scale) * 0.57 + diffuse(12, 2.9 * scale) * 0.62) * gain * air
    )

    def full(a):
        return resize(a, base.shape[:2]).transpose(0, 1)

    cur = tensor(base).float() / 255
    if hdr:
        cur = cur * 0.46 + F.avg_pool2d(cur, 3, 1, 1, count_include_pad=False) * 0.54
        cur = (cur * 1.23 - 0.013).clamp_min(0) * (1 + 0.56 / (1 + 10 * cur.amax(1, keepdim=True)))
    core = full(hot)
    peak = core.amax(1, keepdim=True)
    light = core * core / (peak + 0.00001) * 4.6 + core * 1.8 + 1.32 * peak**2 + full(glow) * 1.37
    out = 1 - (1 - cur.clamp_max(1)) * torch.exp(-light)
    return (out[0] * 255 + 0.5).clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()


class Renderer:
    def __init__(self, trace, device="auto"):
        self.trace = trace
        self.exposure = Exposure(trace)
        self.torch = backend(device)
        self.device = "cuda" if self.torch else "cpu"
        cv.setNumThreads(3)

    def frame(self, index, base, look=Look()):
        exp = self.exposure
        seconds, sigma, gain, air = exp.settings(index, look)
        raw = exp.integrate(index, seconds)
        if look.trails_only:
            base = np.zeros_like(base)
        hdr = self.trace.source.hdr and not look.trails_only
        if self.torch:
            return gpu(self.torch, base, raw, sigma, gain, air, exp.scale, hdr)
        hot, glow = optics(raw, sigma, gain, air, exp.scale)
        return cpu(base, hot, glow, hdr)

    def preview(self, path, at, look=Look()):
        src = self.trace.source
        if not 0 <= at <= self.exposure.times[-1] + 0.05:
            raise ValueError("预览时刻超出视频范围")
        i = int(np.argmin(np.abs(self.exposure.times - at)))
        base = seek(path, src, i)
        return i, base, self.frame(i, base, look)
