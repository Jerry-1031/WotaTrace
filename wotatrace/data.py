"""Portable track interchange. No absolute paths or executable cache formats."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

SCHEMA = "wotatrace/1"
FIELDS = ["frame", "x", "y", "axis_x", "axis_y", "width", "area", "peak"]


def digest(source):
    with Path(source).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quiet(stage, done, total):
    pass


class Cancelled(Exception):
    """Raised by a progress callback before an output is committed."""


@contextmanager
def target(path, *, replace=False, protect=()):
    """Stage on the destination volume. Never truncate an input, even on failure."""
    path = Path(path).resolve()
    if any(
        path == Path(p).resolve() or (path.exists() and Path(p).exists() and path.samefile(p))
        for p in protect
        if p
    ):
        raise ValueError("输出不能覆盖输入文件")
    if path.exists() and not replace:
        raise FileExistsError(f"文件已存在：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".part" + path.suffix)
    os.close(fd)
    try:
        yield Path(name)
        if replace:
            os.replace(name, path)
        elif os.name == "nt":
            os.rename(name, path)
        else:
            os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@dataclass
class Source:
    width: int
    height: int
    time_base: list[int]
    pts: list[int]
    sha256: str
    rotation: int = 0
    hdr: bool = False

    @property
    def unit(self):
        return Fraction(*self.time_base)

    @property
    def seconds(self):
        return (np.asarray(self.pts, dtype=np.int64) - self.pts[0]) * float(self.unit)


@dataclass
class Track:
    id: int
    rgb: list[int]
    samples: list[list]


@dataclass
class Trace:
    source: Source
    tracks: list[Track]
    detection: dict

    def validate(self):
        s = self.source
        if not isinstance(self.detection, dict) or not isinstance(
            self.detection.get("threshold"), int
        ):
            raise ValueError("缺少识别参数")
        roi = self.detection.get("roi", ())
        if not (len(roi) == 4 and 0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
            raise ValueError("检测区域不合法")
        if not (
            type(s.width) is int
            and type(s.height) is int
            and s.rotation in (0, 90, 180, 270)
            and all(type(x) is int for x in s.time_base)
        ):
            raise ValueError("视频信息无效")
        if not (
            1 <= s.width <= 32768
            and 1 <= s.height <= 32768
            and len(s.time_base) == 2
            and min(s.time_base) > 0
            and s.pts
            and all(type(x) is int for x in s.pts)
            and all(i < j for i, j in zip(s.pts, s.pts[1:], strict=False))
        ):
            raise ValueError("视频尺寸或时间轴无效")
        ids = set()
        for t in self.tracks:
            if (
                type(t.id) is not int
                or t.id in ids
                or len(t.samples) < 2
                or len(t.rgb) != 3
                or not all(type(v) is int and 0 <= v <= 255 for v in t.rgb)
            ):
                raise ValueError("轨迹编号、长度或颜色无效")
            ids.add(t.id)
            prev = -1
            for row in t.samples:
                if len(row) != len(FIELDS) or not all(math.isfinite(x) for x in row):
                    raise ValueError("轨迹数据无效")
                i, x, y, u, v, w, a, p = row
                if not (
                    type(i) is int
                    and prev < i < len(s.pts)
                    and 0 <= x < s.width
                    and 0 <= y < s.height
                    and abs(u) + abs(v) < 4 * max(s.width, s.height)
                    and 0 <= w <= max(s.width, s.height)
                    and a > 0
                    and 0 <= p <= 255
                ):
                    raise ValueError("轨迹坐标、帧号或亮度越界")
                prev = i
        return self

    def check_video(self, path):
        if digest(path) != self.source.sha256:
            raise ValueError("轨迹与原视频不匹配，请选择原文件或重新分析")

    def save(self, path, *, replace=False, protect=()):
        self.validate()
        obj = dict(
            schema=SCHEMA,
            source=asdict(self.source),
            detection=self.detection,
            fields=FIELDS,
            tracks=[vars(t) for t in self.tracks],
        )
        with target(path, replace=replace, protect=protect) as tmp:
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(obj, f, separators=(",", ":"), allow_nan=False)

    @classmethod
    def load(cls, path):
        doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or doc.get("fields") != FIELDS:
            raise ValueError("不支持的 WotaTrace JSON 格式")
        try:
            return cls(
                Source(**doc["source"]), [Track(**t) for t in doc["tracks"]], doc["detection"]
            ).validate()
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("轨迹 JSON 结构错误") from exc
