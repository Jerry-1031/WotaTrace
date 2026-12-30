"""Sequential, clocked preview. The UI consumes only the latest frame."""

import os
import threading
from bisect import bisect_left
from collections import deque
from fractions import Fraction
from itertools import chain
from time import perf_counter

import av
import cv2 as cv
import numpy as np
from PIL import Image

from .video import open_video, pixels, rotation

RATE = 48000
CHUNK = RATE // 4
SPEEDS = (0.5, 0.75, 1.0, 1.25, 1.5)


def audio_chunks(path, start, stop):
    """Yield stereo PCM aligned to the absolute media time, with silence across gaps."""
    with av.open(str(path)) as c:
        stream = c.streams.audio[0]
        if start > 0:
            c.seek(max(0, int((start - 0.15) / stream.time_base)), stream=stream)
        converter = av.AudioResampler(format="s16", layout="stereo", rate=RATE)
        cursor = round(start * RATE)
        block = bytearray()
        for packet in c.demux(stream):
            if stop.is_set():
                return
            frames = packet.decode()
            if not packet.size:
                frames.append(None)
            for f in frames:
                for a in converter.resample(f):
                    pos = round(a.pts * a.time_base * RATE) if a.pts is not None else cursor
                    if pos + a.samples <= cursor:
                        continue
                    # Never allocate a whole timestamp gap.
                    while pos > cursor:
                        if stop.is_set():
                            return
                        n = min(pos - cursor, CHUNK - len(block) // 4)
                        block.extend(bytes(4 * n))
                        cursor += n
                        if len(block) == CHUNK * 4:
                            yield bytes(block)
                            block.clear()
                    block.extend(a.to_ndarray().tobytes()[4 * (cursor - pos) :])
                    cursor = pos + a.samples
                    while len(block) >= CHUNK * 4:
                        yield bytes(block[: CHUNK * 4])
                        del block[: CHUNK * 4]
        if block:
            yield bytes(block)


def tempo_chunks(blocks, speed, stop):
    """Time-stretch stereo PCM and repack it into fixed wall-clock mixer blocks."""
    if speed == 1.0:
        yield from blocks
        return
    unit = Fraction(1, RATE)
    graph = av.filter.Graph()
    src = graph.add_abuffer(sample_rate=RATE, format="s16", layout="stereo", time_base=unit)
    graph.link_nodes(src, graph.add("atempo", str(speed)), graph.add("abuffersink"))
    graph.configure()
    pending = bytearray()
    pts = 0
    for pcm in chain(blocks, (None,)):
        if stop.is_set():
            return
        frame = None
        if pcm is not None:
            samples = np.frombuffer(pcm, dtype=np.int16).reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="stereo")
            frame.sample_rate, frame.time_base, frame.pts = RATE, unit, pts
            pts += frame.samples
        graph.push(frame)
        while not stop.is_set():
            try:
                out = graph.pull()
            except (av.error.BlockingIOError, av.error.EOFError):
                break
            pending.extend(out.to_ndarray().tobytes())
            while len(pending) >= CHUNK * 4:
                yield bytes(pending[: CHUNK * 4])
                del pending[: CHUNK * 4]
    if pending and not stop.is_set():
        yield bytes(pending)


class Playback:
    def __init__(self, path, engine, at, look, mute=False, original=False, speed=1.0):
        if speed not in SPEEDS:
            raise ValueError("不支持的预览倍速")
        self.speed = speed
        self.path, self.engine, self.at = path, engine, at
        self.look, self.mute, self.original = look, mute, original
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.start = threading.Event()
        self.latest = deque(maxlen=1)
        self.warning = ""
        self.epoch = None

    def clock(self):
        return (
            self.at if self.epoch is None else self.at + (perf_counter() - self.epoch) * self.speed
        )

    def delay(self, target):
        return max(0, (target - self.clock()) / self.speed)

    def audio(self, start):
        """Keep one chunk queued. Correct clock drift at mixer chunk boundaries."""
        channel = None
        chunks = tempo_chunks(audio_chunks(self.path, start, self.stop), self.speed, self.stop)
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            from pygame import mixer

            if not mixer.get_init():
                mixer.init(frequency=RATE, size=-16, channels=2, buffer=1024, allowedchanges=0)
            if mixer.get_init() != (RATE, -16, 2):
                raise RuntimeError("声卡格式不匹配")
            first = next(chunks, None)
            if not first:
                return
            current = mixer.Sound(buffer=first)
            channel = mixer.find_channel()
            if channel is None:
                raise RuntimeError("没有空闲声道")
            self.ready.set()
            self.start.wait()
            if self.stop.is_set():
                return
            channel.set_volume(float(not self.mute))
            channel.play(current)
            self.epoch = perf_counter()
            for i, pcm in enumerate(chunks, 1):
                if self.stop.is_set():
                    return
                following = mixer.Sound(buffer=pcm)
                channel.queue(following)
                while channel.get_sound() is current:
                    if self.stop.wait(0.006):
                        return
                    channel.set_volume(float(not self.mute))
                offset = perf_counter() - i * CHUNK / RATE
                if abs(offset - self.epoch) > 0.025:
                    self.epoch = offset
                current = following
            while channel.get_busy() and not self.stop.wait(0.008):
                channel.set_volume(float(not self.mute))
        except Exception as exc:
            self.warning = f"预览无声，导出不受影响  ·  {exc}"
        finally:
            self.ready.set()
            if channel is not None:
                channel.stop()
            chunks.close()

    def run(self):
        audio = None
        try:
            if self.stop.is_set():
                return
            with open_video(self.path) as c:
                video = c.streams.video[0]
                src = self.engine.trace.source if self.engine else None
                origin = src.pts[0] if src else video.start_time or 0
                goal = origin + round(self.at / video.time_base)
                if src:
                    first = int(np.argmin(np.abs(self.engine.exposure.times - self.at)))
                    goal = src.pts[first]
                if c.streams.audio:
                    start = float(origin * video.time_base) + self.at
                    audio = threading.Thread(target=self.audio, args=(start,), daemon=True)
                    audio.start()
                try:
                    c.seek(goal, stream=video, backward=True)
                except av.error.FFmpegError:
                    c.seek(0)
                prev = None
                next_due = None
                for frame in c.decode(video):
                    if self.stop.is_set():
                        return
                    if frame.pts is None or frame.pts < goal:
                        continue
                    t = float((frame.pts - origin) * video.time_base)
                    if next_due is not None:
                        # Budget 30 frames per real second, including every 60 fps frame at 0.5x.
                        if t < next_due - 0.002 or t < self.clock() - 0.015 * self.speed:
                            continue
                    base = pixels(frame, src.rotation if src else rotation(frame), limit=960)
                    look = self.look
                    seconds = None
                    out = base
                    if self.engine and not self.original:
                        i = bisect_left(src.pts, frame.pts)
                        if i >= len(src.pts) or frame.pts != src.pts[i]:
                            raise ValueError("视频和轨迹时间戳不一致")
                        out = self.engine.frame(i, base, look)
                        seconds = self.engine.exposure.settings(i, look)[0]
                    if self.stop.is_set():
                        return
                    raw = Image.fromarray(cv.cvtColor(base, cv.COLOR_BGR2RGB))
                    final = (
                        raw if out is base else Image.fromarray(cv.cvtColor(out, cv.COLOR_BGR2RGB))
                    )
                    if prev is None:
                        if audio:
                            self.ready.wait(timeout=2)
                        self.epoch = perf_counter()
                        self.start.set()
                    if self.stop.wait(self.delay(t)):
                        return
                    self.latest.append((t, raw, final, seconds))
                    prev = t
                    interval = self.speed / 30
                    if next_due is None or t - next_due >= interval:
                        next_due = t
                    next_due += interval
                if prev is None and not self.stop.is_set():
                    raise ValueError("未找到可播放的画面")
                end = float(video.duration * video.time_base) if video.duration else (prev or 0)
                self.stop.wait(self.delay(end))
        finally:
            self.stop.set()
            self.start.set()
            if audio:
                audio.join()
