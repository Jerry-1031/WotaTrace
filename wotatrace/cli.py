"""Command line interface. Use the same services as the desktop studio."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .data import Trace
from .export import export, write_still
from .light import Look
from .render import Renderer, backend
from .tracking import Detection, track


def progress(stage, i, n):
    if i % 120 == 0 or i == n:
        print(f"{stage}  {i}/{n or '?'}", file=sys.stderr, flush=True)


def parser():
    p = argparse.ArgumentParser(prog="wotatrace", description="WotaTrace / 本地光棒追踪与光轨合成")
    p.add_argument("--version", action="version", version=__version__)
    cmd = p.add_subparsers(dest="action")
    cmd.add_parser("doctor", help="检查运行环境")
    demo_cmd = cmd.add_parser("demo", help="生成内置三色测试视频")
    demo_cmd.add_argument("-o", "--output", type=Path, default=Path("example.mp4"))
    ui = cmd.add_parser("studio", help="打开桌面工作台")
    ui.add_argument("video", type=Path, nargs="?")
    for name, desc in [
        ("track", "提取轨迹 JSON"),
        ("preview", "渲染指定时刻的静帧"),
        ("render", "合成 H.264 MP4"),
    ]:
        sub = cmd.add_parser(name, help=desc, description=desc)
        sub.add_argument("video", type=Path)
        sub.add_argument("-o", "--output", type=Path, help="默认在视频旁另存")
        sub.add_argument("--force", action="store_true", help="允许替换已有输出，禁止覆盖输入")
        sub.add_argument("--threshold", type=int, help="光棒亮度门槛，30–245，默认 190")
        sub.add_argument(
            "--roi",
            nargs=4,
            type=float,
            metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
            help="归一化检测范围，默认 0 0 1 1",
        )
        sub.add_argument("--min-motion", type=float, help="相对长边的最小移动幅度，默认 0.006")
        if name == "track":
            continue
        sub.add_argument("--tracks", type=Path, help="复用已经分析的 .wota.json")
        sub.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
        sub.add_argument("--seconds", type=float, default=0, help="拖尾秒数，0 自动，最大 2")
        sub.add_argument("--gain", type=float, default=1, help="光轨强度，0–4")
        sub.add_argument("--width", type=float, default=1, help="轨迹线宽倍数，0.35–3")
        sub.add_argument("--glow", type=float, default=1, help="扩散光倍数，0–4")
        sub.add_argument("--trails-only", action="store_true", help="黑底纯光轨，供后期滤色叠加")
        if name == "preview":
            sub.add_argument("--at", type=float, required=True, help="相对视频首帧的秒数")
        else:
            sub.add_argument("--mute", action="store_true", help="不写入音轨")
            sub.add_argument("--crf", type=int, default=15, help="H.264 CRF，越低越清晰")
    return p


def run(a):
    if a.action == "demo":
        from .demo import demo

        if a.output.suffix.lower() != ".mp4":
            raise ValueError("请使用 .mp4 后缀")
        demo(a.output)
        print(a.output.resolve())
        return
    if a.action in (None, "studio"):
        from .studio import launch

        launch(getattr(a, "video", None))
        return
    if a.action == "doctor":
        import av
        import cv2
        import numpy
        import PIL
        import scipy

        print(f"WotaTrace {__version__} / Python {sys.version.split()[0]}")
        print(f"PyAV {av.__version__} / {av.Codec('libx264', 'w').name} / OpenCV {cv2.__version__}")
        print(f"NumPy {numpy.__version__} / SciPy {scipy.__version__} / Pillow {PIL.__version__}")
        print("Backend:", "CUDA" if backend("auto") else "CPU")
        return
    ext = {"track": ".wota.json", "preview": ".preview.png", "render": ".trails.mp4"}[a.action]
    dst = a.output or a.video.with_suffix(ext)
    allowed = {"track": [".json"], "render": [".mp4"], "preview": [".png", ".jpg", ".jpeg"]}
    if dst.suffix.lower() not in allowed[a.action]:
        raise ValueError(f"请使用 {ext} 后缀")
    if not a.force and dst.exists():
        raise FileExistsError(f"文件已存在：{dst}")
    cache = getattr(a, "tracks", None)
    if cache:
        if any(v is not None for v in (a.threshold, a.roi, a.min_motion)):
            raise ValueError("使用 --tracks 时不能修改检测参数")
        trace = Trace.load(cache)
        trace.check_video(a.video)
    else:
        opts = {
            k: v
            for k, v in vars(a).items()
            if k in ("threshold", "roi", "min_motion") and v is not None
        }
        trace = track(a.video, Detection(**opts), progress)
    print(f"{len(trace.source.pts)} frames / {len(trace.tracks)} tracks")
    if not trace.tracks:
        print("未找到移动光棒，可尝试降低 --threshold 或扩大 --roi", file=sys.stderr)
    if a.action == "track":
        trace.save(dst, replace=a.force, protect=[a.video])
    else:
        look = Look(a.seconds, a.gain, a.width, a.glow, a.trails_only)
        if a.action == "preview":
            _, _, img = Renderer(trace, a.device).preview(a.video, a.at, look)
            write_still(img, dst, replace=a.force, protect=[a.video, cache])
        else:
            export(
                a.video,
                trace,
                dst,
                look,
                device=a.device,
                mute=a.mute,
                crf=a.crf,
                replace=a.force,
                progress=progress,
                protect=[cache],
            )
    print(dst.resolve())


def main():
    args = parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError) as exc:
        print(f"WotaTrace: {exc}", file=sys.stderr)
        return 1
    return 0
