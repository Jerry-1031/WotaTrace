"""Three pairs of virtual penlights. No downloads, footage, or sound."""

from math import cos, pi, sin

import av
import cv2 as cv
import numpy as np

from .data import target


def demo(path, replace=False):
    with target(path, replace=replace) as tmp, av.open(str(tmp), "w", format="mp4") as out:
        v = out.add_stream("libx264", rate=60)
        v.width, v.height = 960, 540
        v.pix_fmt = "yuv420p"
        v.options = {"preset": "veryfast", "crf": "13"}
        stars = np.random.default_rng(88)
        y, x = np.ogrid[:540, :960]
        sky = np.zeros((540, 960, 3), np.float32)
        sky[:] = [13, 5, 4]
        for j, bgr in enumerate([(255, 180, 10), (227, 24, 255), (20, 102, 255)]):
            sky += np.exp(-((x - 175 - 305 * j) ** 2 + (y - 295) ** 2) / 44000)[:, :, None] * (
                np.array(bgr) * 0.075
            )
        for _ in range(390):
            a, b = stars.integers([0, 16], [960, 450])
            sky[b, a] += stars.integers(8, 104)
        for i in range(180):
            f = sky.copy()
            for j, col in enumerate([(255, 170, 0), (221, 6, 255), (0, 100, 255)]):
                t = 2 * pi * i / 40 + (0.46 * j)
                for k in (0, 1):
                    u = t + pi * k
                    r = 88 + 31 * sin(2 * u + 0.7 * j)
                    cx = int(175 + j * 305 + r * cos(u) + 26 * (1 - 2 * k))
                    cy = int(267 + 1.18 * r * sin(u) + 14 * cos(3 * u))
                    dx, dy = round(10 * cos(u + 0.4)), round(10 * sin(u + 0.4))
                    patch = f[cy - 28 : cy + 29, cx - 28 : cx + 29]
                    patch += (
                        np.exp(-((x[:, :57] - 28) ** 2 + (y[:57] - 28) ** 2) / 156)[:, :, None]
                        * np.array(col)
                        * 0.59
                    )
                    cv.line(f, (cx - dx, cy - dy), (cx + dx, cy + dy), col, 8)
                    cv.line(f, (cx - dx, cy - dy), (cx + dx, cy + dy), (255, 255, 255), 3)
            fr = av.VideoFrame.from_ndarray(f.clip(0, 255).astype(np.uint8), format="bgr24")
            for packet in v.encode(fr):
                out.mux(packet)
        for packet in v.encode():
            out.mux(packet)
