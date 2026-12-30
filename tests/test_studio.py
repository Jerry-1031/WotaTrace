"""Small UI regression check. Skip Tk only on a headless test host."""

import time

import numpy as np
import pytest

tk = pytest.importorskip("tkinter")
from wotatrace import studio  # noqa: E402


def test_timecode():
    assert studio.parse_time("01:13.20") == 73.2
    assert studio.parse_time("73.2") == 73.2
    assert studio.stamp(59.999) == "01:00.00"
    for value in ("10:60", "NaN", "-4", "01:03:00", "abc"):
        with pytest.raises(ValueError):
            studio.parse_time(value)


def test_open_demo_and_step(monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as e:
        pytest.skip(f"Cannot start Tk on this host: {e}")
    root.withdraw()
    errors = []
    monkeypatch.setattr(studio.messagebox, "showerror", lambda *args: errors.append(args))
    monkeypatch.setattr(studio.messagebox, "askyesno", lambda *args: True)
    monkeypatch.setattr(studio.simpledialog, "askstring", lambda *a, **kw: "00:01.20")
    ui = studio.Studio(root)

    def ready():
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            root.update()
            assert not errors, errors
            if not ui.busy and getattr(ui, "shown_generation", None) == ui.generation:
                return
            time.sleep(0.01)
        pytest.fail(f"Preview timed out, busy={ui.busy}, playing={ui.playing}")

    try:
        ready()
        assert root.title() == "WotaTrace"
        assert ui.b_play["text"] == "播放"
        assert not hasattr(ui, "status") and not hasattr(ui, "bar")
        assert len(ui.engine.trace.tracks) == 6
        ui.jump()
        assert ui.slider.value == 1.2
        ui.step(1)
        assert ui.slider.value == pytest.approx(73 / 60, abs=0.00051)
        ui.step(-1)
        assert ui.slider.value == 1.2
        ready()
        normal = ui.shown.copy()
        ui.trails_only.set(True)
        ui.update()
        ready()
        assert np.mean(ui.shown) < np.mean(normal)
        assert ui.shown.max() > 200
        ui.threshold.set(180, True)
        assert ui.dirty() and str(ui.b_save["state"]) == "disabled"
        ui.threshold.set(190, True)
        assert not ui.dirty() and str(ui.b_save["state"]) == "normal"
        # A held space key must not retrigger play or toggle the focused checkbox.
        ui.space(None)
        ui.space(None)
        ui.release_space(None)
        assert ui.playing and str(ui.b_still["state"]) == "disabled"
        assert ui.b_play["text"] == "暂停"
        limit = time.monotonic() + 10
        while ui.slider.value < 1.35 and time.monotonic() < limit:
            root.update()
            time.sleep(0.005)
        assert 1.35 <= ui.slider.value < 2.9
        before = ui.slider.value
        initial = ui.player
        ui.speed_menu.invoke(1)
        assert initial.stop.is_set() and ui.playing
        assert ui.player.at == before and ui.player.speed == 0.75
        first = ui.player
        ui.slider.set(2.7, True)
        assert ui.playing and first.stop.is_set()
        ready()
        assert not ui.playing and ui.slider.value == pytest.approx(ui.slider.hi, abs=0.00051)
        ui.b_play.invoke()
        assert ui.playing and ui.player.at == 0 and ui.player.speed == 0.75
        ui.space(None)
        ui.release_space(None)
        ready()
        assert not ui.playing and str(ui.b_still["state"]) == "normal"
        assert ui.b_play["text"] == "播放"
        assert ui.shown.shape == (540, 960, 3)
        ui.shift_speed(-1)
        ui.shift_speed(-1)
        assert ui.speed == 0.5 and not ui.playing
        ui.set_speed(1.0)
        assert ui.speed == 1.0 and not ui.playing
    finally:
        ui.close()
