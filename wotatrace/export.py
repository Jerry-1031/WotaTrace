"""Render in presentation order, without resampling the phone's clock."""

import math
from fractions import Fraction
from pathlib import Path

import av
import cv2 as cv

from .data import quiet, target
from .light import Look
from .render import Renderer
from .video import open_video, pixels


def write_still(image, path, *, replace=False, protect=()):
    suffix = Path(path).suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg"):
        raise ValueError("图片请用 PNG 或 JPG")
    with target(path, replace=replace, protect=protect) as tmp:
        ok, encoded = cv.imencode(suffix, image)
        if not ok:
            raise ValueError("保存图片失败")
        tmp.write_bytes(encoded.tobytes())


def export(
    video,
    trace,
    path,
    look=Look(),
    *,
    device="auto",
    mute=False,
    crf=15,
    replace=False,
    progress=quiet,
    renderer=None,
    protect=(),
):
    """Write H.264/MP4, preserving PTS and copying the first compatible audio track."""
    trace.check_video(video)
    if Path(path).suffix.lower() != ".mp4" or crf not in range(0, 52):
        raise ValueError("请选择 MP4 文件，CRF 范围 0–51")
    src = trace.source
    progress("prepare", 0, 1)
    engine = renderer or Renderer(trace, device)
    if engine.trace is not trace:
        raise ValueError("渲染数据与视频轨迹不一致")
    with target(path, replace=replace, protect=[video, *protect]) as temp, open_video(video) as inp:
        v = inp.streams.video[0]
        audio = None if mute or not inp.streams.audio else inp.streams.audio[0]
        if audio and audio.codec_context.name not in ("aac", "mp3", "alac", "ac3", "eac3", "opus"):
            raise ValueError(
                f"音轨 {audio.codec_context.name} 暂不支持直接封装，请转为 AAC 或选静音"
            )
        timescale = math.lcm(src.unit.denominator, audio.time_base.denominator if audio else 1)
        opts = {
            "movflags": "+faststart",
            "movie_timescale": str(timescale if timescale <= 10_000_000 else 1_000_000),
        }
        with av.open(str(temp), "w", format="mp4", options=opts) as out:
            nominal = v.average_rate or v.guessed_rate or Fraction(30)
            if not 1 <= nominal <= 300:
                nominal = Fraction(30)
            dest = out.add_stream("libx264", rate=nominal)
            # 4:2:0 requires even dimensions. Preserve the original coordinates.
            dest.width = src.width + src.width % 2
            dest.height = src.height + src.height % 2
            dest.pix_fmt = "yuv420p"
            dest.time_base = src.unit
            codec = dest.codec_context
            codec.time_base = src.unit
            codec.thread_count = 6
            codec.color_trc = codec.colorspace = codec.color_primaries = 1
            codec.color_range = 1
            codec.options = {
                "crf": str(crf),
                "preset": "medium",
                "x264-params": "aq-mode=3:aq-strength=0.75",
            }
            if audio:
                aud = out.add_stream_from_template(audio)
            n = 0
            durations = {}

            def write(pk):
                if pk.pts in durations:
                    pk.duration = durations.pop(pk.pts)
                out.mux(pk)

            for packet in inp.demux([v, audio] if audio else [v]):
                if audio and packet.stream.index == audio.index:
                    if not packet.size or packet.dts is None:
                        continue
                    # Respect MOV edit-list padding in the final AAC packet.
                    if packet.pts is not None and audio.duration is not None:
                        remaining = (audio.start_time or 0) + audio.duration - packet.pts
                        if 0 < remaining < packet.duration:
                            packet.duration = remaining
                    packet.stream = aud
                    out.mux(packet)
                    continue
                for f in packet.decode():
                    if n >= len(src.pts) or f.pts != src.pts[n] or f.time_base != src.unit:
                        raise ValueError("原片时间戳与轨迹不一致")
                    progress("render", n, len(src.pts))
                    result = engine.frame(n, pixels(f, src.rotation), look)
                    if src.width % 2 or src.height % 2:
                        result = cv.copyMakeBorder(
                            result, 0, src.height % 2, 0, src.width % 2, cv.BORDER_REPLICATE
                        )
                    rgb = av.VideoFrame.from_ndarray(result, format="bgr24")
                    yuv = rgb.reformat(format="yuv420p", dst_colorspace="ITU709")
                    yuv.pts = f.pts
                    yuv.time_base = src.unit
                    duration = src.pts[n + 1] - f.pts if n + 1 < len(src.pts) else f.duration
                    if n + 1 == len(src.pts) and v.duration:
                        last = (v.start_time or 0) + v.duration - f.pts
                        if last > 0:
                            duration = last
                    if duration:
                        durations[f.pts] = duration
                    for pk in dest.encode(yuv):
                        write(pk)
                    n += 1
            if n != len(src.pts):
                raise ValueError("原片帧数与轨迹不一致")
            for pk in dest.encode():
                write(pk)
        progress("render", n, n)
    return n
