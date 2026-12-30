"""Decode into display coordinates, including phone rotation."""

from pathlib import Path

import av
import numpy as np


def open_video(path):
    if not Path(path).is_file():
        raise FileNotFoundError(str(path))
    c = av.open(str(Path(path).resolve()))
    if not c.streams.video:
        c.close()
        raise ValueError("没有找到视频轨道")
    v = c.streams.video[0]
    v.thread_type = "AUTO"
    v.thread_count = 5
    return c


def rotation(f):
    degrees = int(f.rotation) % 360
    if degrees % 90:
        raise ValueError("目前支持 90 度整数倍的旋转")
    return degrees


def pixels(f, angle, limit=None):
    opts = {}
    if f.colorspace in (1, 4, 5, 6, 7, 9):
        opts["src_colorspace"] = f.colorspace
    if limit and max(f.width, f.height) > limit:
        factor = limit / max(f.width, f.height)
        opts.update(width=max(1, round(f.width * factor)), height=max(1, round(f.height * factor)))
    a = f.to_ndarray(format="bgr24", **opts)
    if angle:
        a = np.ascontiguousarray(np.rot90(a, angle // 90))
    return a


def seek(path, source, index):
    with open_video(path) as c:
        v = c.streams.video[0]
        goal = source.pts[index]
        try:
            c.seek(goal, stream=v, backward=True)
        except av.error.FFmpegError:
            c.seek(0)
        for f in c.decode(v):
            if f.pts == goal:
                return pixels(f, source.rotation)
            if f.pts > goal:
                break
    raise ValueError("定位画面失败，请核对视频文件")
