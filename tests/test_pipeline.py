"""Generated fixtures only. Real phone recordings must stay outside the repo."""

import json
import threading
from fractions import Fraction

import av
import cv2 as cv
import numpy as np
import pytest

from wotatrace.cli import parser, run
from wotatrace.data import Cancelled, Trace, target
from wotatrace.export import export
from wotatrace.light import Exposure, Look
from wotatrace.playback import CHUNK, RATE, SPEEDS, Playback, audio_chunks, tempo_chunks
from wotatrace.render import Renderer, backend
from wotatrace.tracking import Detection, track


def make_clip(p, angle=0, sound=False):
    with av.open(str(p), "w", options={"movie_timescale": "48000"}) as c:
        v = c.add_stream("libx264", rate=30)
        v.width, v.height = 384, 216
        v.time_base = v.codec_context.time_base = Fraction(1, 600)
        v.pix_fmt = "yuv420p"
        v.set_display_rotation(angle)
        if sound:
            a = c.add_stream("aac", rate=48000)
            a.layout = "stereo"
        for i in range(32):
            img = np.zeros((216, 384, 3), np.uint8)
            cv.circle(img, (15, 15), 6, (255, 255, 255), -1)
            if i != 15:
                cv.circle(img, (34 + 10 * i, 103), 6, (20, 20, 255), -1)
            cv.circle(img, (343 - 10 * i, 119), 6, (255, 100, 10), -1)
            f = av.VideoFrame.from_ndarray(img, format="bgr24")
            f.time_base = Fraction(1, 600)
            f.pts = 20 * i + int(i > 9) - int(i > 23)
            for pk in v.encode(f):
                c.mux(pk)
            if sound:
                silent = av.AudioFrame.from_ndarray(
                    np.zeros((2, 1600), np.float32), format="fltp", layout="stereo"
                )
                silent.sample_rate = 48000
                silent.time_base = Fraction(1, 48000)
                silent.pts = 1600 * i
                for pk in a.encode(silent):
                    c.mux(pk)
        for pk in v.encode():
            c.mux(pk)
        if sound:
            for pk in a.encode():
                c.mux(pk)


@pytest.fixture
def movie(tmp_path):
    p = tmp_path / "活动 样片.mp4"
    make_clip(p)
    return p


def timeline(p):
    with av.open(str(p)) as c:
        return [f.pts * f.time_base for f in c.decode(video=0)]


def packets(p):
    with av.open(str(p)) as c:
        return [(p.pts * p.time_base, bytes(p)) for p in c.demux(audio=0) if p.size]


def test_motion_and_gap(movie):
    doc = track(movie)
    assert len(doc.tracks) == 2
    red = max(doc.tracks, key=lambda tr: tr.rgb[0])
    assert len(red.samples) == 31
    assert red.rgb[0] > 220 and red.rgb[2] < 60
    assert red.samples[-1][1] > 330
    idx, base, out = Renderer(doc, "cpu").preview(movie, 0.667, Look(0.36))
    assert idx == 20 and out[103, 184, 2] > 130 and base[103, 184, 2] < 20
    assert out[119, 180, 0] > out[119, 180, 2]
    assert not np.any(out[50, 250])
    assert np.max(out[103, 44]) < 40


def test_roi(movie):
    doc = track(movie, Detection(roi=(0, 0, 1, 0.51)))
    assert len(doc.tracks) == 1 and doc.tracks[0].rgb[0] > 240
    stationary = track(movie, Detection(roi=(0, 0, 0.1, 0.2)))
    assert not stationary.tracks
    assert not Exposure(stationary).integrate(15, 0.25).any()


def test_trace_serialization(movie, tmp_path):
    doc = track(movie)
    p = tmp_path / "session.json"
    doc.save(p)
    loaded = Trace.load(p)
    assert loaded.tracks == doc.tracks and loaded.source == doc.source
    loaded.check_video(movie)
    assert str(tmp_path) not in p.read_text()
    with pytest.raises(FileExistsError):
        doc.save(p)
    with pytest.raises(ValueError):
        loaded.check_video(p)
    bad = json.loads(p.read_text())
    bad["tracks"][0]["samples"][0][1] = -20
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        Trace.load(p)


def test_vfr_and_audio(tmp_path):
    p = tmp_path / "a.mp4"
    out = tmp_path / "out.mp4"
    make_clip(p, sound=True)
    doc = track(p)
    assert export(p, doc, out, device="cpu") == 32
    assert timeline(p) == timeline(out)
    assert packets(p) == packets(out)
    export(p, doc, out, device="cpu", mute=True, replace=True)
    with av.open(str(out)) as c:
        assert len(c.streams.audio) == 0


def test_playback_audio_seek(tmp_path):
    path = tmp_path / "preview.mp4"
    make_clip(path, sound=True)
    stop = threading.Event()
    samples = list(audio_chunks(path, 0, stop))
    assert all(len(data) == CHUNK * 4 for data in samples[:-1])
    tail = b"".join(audio_chunks(path, 0.45, stop))
    assert len(b"".join(samples)) - len(tail) == int(RATE * 0.45) * 4
    stop.set()
    assert not list(audio_chunks(path, 0, stop))


@pytest.mark.parametrize("speed", SPEEDS)
def test_preview_speed_pitch_and_clock(speed, monkeypatch):
    tone = np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)
    stereo = np.repeat((tone * 8192).astype(np.int16), 2)
    pcm = [frame.tobytes() for frame in np.split(stereo, 8)]
    blocks = list(tempo_chunks(iter(pcm), speed, threading.Event()))
    assert all(len(block) == CHUNK * 4 for block in blocks[:-1])
    if speed == 1:
        assert blocks == pcm
    result = np.frombuffer(b"".join(blocks), np.int16)[::2]
    assert len(result) / RATE == pytest.approx(2 / speed, abs=0.04)
    peak_hz = np.argmax(np.abs(np.fft.rfft(result))) * RATE / len(result)
    assert peak_hz == pytest.approx(440, abs=2)
    player = Playback(None, None, 12, Look(), speed=speed)
    player.epoch = 7
    monkeypatch.setattr("wotatrace.playback.perf_counter", lambda: 9)
    assert player.clock() == 12 + 2 * speed
    assert player.delay(12 + 3 * speed) == 1


def test_preview_raw_and_early_stop(movie):
    player = Playback(movie, None, 0.8, Look())
    player.run()
    t, raw, final, seconds = player.latest.pop()
    assert 0.95 <= t < 1.1 and raw is final and seconds is None
    assert raw.size == (384, 216)
    player = Playback(movie, None, 0, Look())
    player.stop.set()
    player.run()
    assert not player.latest


def test_rotation_and_cli(tmp_path):
    p = tmp_path / "rot.mp4"
    make_clip(p, 90)
    for args in [["track", str(p)], ["preview", str(p), "--at", "0.45"], ["render", str(p)]]:
        if args[0] != "track":
            args.extend(["--tracks", str(p.with_suffix(".wota.json")), "--device", "cpu"])
        run(parser().parse_args(args))
    img = cv.imread(str(p.with_suffix(".preview.png")))
    assert img.shape[:2] == (384, 216)
    with av.open(str(p.with_suffix(".trails.mp4"))) as c:
        f = next(c.decode(video=0))
        assert (f.width, f.height, f.rotation) == (216, 384, 0)
        assert not c.streams.audio


def test_cancel_and_input_guard(movie, tmp_path):
    doc = track(movie)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"keep")

    def cancel(kind, i, n):
        if i == 4:
            raise Cancelled()

    with pytest.raises(Cancelled):
        export(movie, doc, out, replace=True, device="cpu", progress=cancel)
    assert out.read_bytes() == b"keep" and not list(tmp_path.glob("*.part.*"))
    with pytest.raises(ValueError), target(movie, replace=True, protect=[movie]):
        pass
    doc.check_video(movie)


def test_cuda(movie):
    if backend("auto") is None:
        pytest.skip("No CUDA runtime")
    doc = track(movie)
    _, _, gpu = Renderer(doc, "cuda").preview(movie, 0.5)
    _, _, cpu = Renderer(doc, "cpu").preview(movie, 0.5)
    assert np.abs(cpu.astype(float) - gpu).mean() < 2


@pytest.mark.parametrize(
    "args", [{"threshold": 5}, {"min_motion": -1}, {"roi": (0.6, 0, 0.4, 0.8)}]
)
def test_ranges(args):
    with pytest.raises(ValueError):
        Detection(**args)
    with pytest.raises(ValueError):
        Look(seconds=-0.2)
