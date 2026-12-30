"""Small offline Tk studio. All worker feedback is consumed on the Tk thread."""

import colorsys
import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog as dialogs
from tkinter import messagebox, simpledialog

import numpy as np
from PIL import Image, ImageTk

from .data import Cancelled, Trace
from .demo import demo
from .export import export, write_still
from .light import Look
from .playback import SPEEDS, Playback
from .render import Renderer
from .tracking import Detection, track
from .video import open_video, pixels, rotation, seek

BG = "#101116"
CARD = "#191b23"
EDGE = "#2e313e"
MUTED = "#a0a5ba"
TEXT = "#f2f4fa"
MINT = "#68ecd3"
VIOLET = "#ac94ff"
FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "sans-serif"
MONO = "Consolas" if sys.platform == "win32" else "monospace"
FULL = (0.0, 0.0, 1.0, 1.0)


def label(host, text, size=13, color=TEXT, bold=False, font=FONT, **kw):
    return tk.Label(
        host,
        text=text,
        font=(font, -size, "bold" if bold else "normal"),
        fg=color,
        bg=host["bg"],
        bd=0,
        **kw,
    )


def row(host, pady=0, **kw):
    f = tk.Frame(host, bg=host["bg"])
    f.pack(fill="x", pady=pady, **kw)
    return f


def button(host, text, fn, kind="normal", **options):
    bg = {"primary": MINT, "normal": EDGE, "subtle": host["bg"]}[kind]
    fg = BG if kind == "primary" else TEXT
    return tk.Button(
        host,
        text=text,
        command=fn,
        font=(FONT, -13, "bold"),
        bg=bg,
        fg=fg,
        disabledforeground="#737789",
        activebackground="#abf4e6" if kind == "primary" else "#414459",
        activeforeground=fg,
        bd=0,
        highlightthickness=0,
        relief="flat",
        padx=options.pop("padx", 12),
        pady=options.pop("pady", 7),
        cursor="hand2",
        **options,
    )


def stamp(t):
    t = round(t * 100)
    return f"{t // 6000:02}:{(t // 100) % 60:02}.{t % 100:02}"


def parse_time(value):
    minutes, sep, seconds = value.strip().rpartition(":")
    sec = float(seconds)
    if not np.isfinite(sec) or sec < 0 or (sep and (sec >= 60 or not minutes.isdecimal())):
        raise ValueError("请输入秒数或 分:秒")
    return sec + (int(minutes) * 60 if sep else 0)


def activity(trace, columns=320):
    """Stack measured track counts by hue in uniformly spaced time bins."""
    times = trace.source.seconds
    columns = min(len(times), columns)
    bins = np.minimum(columns - 1, (times / max(0.001, times[-1]) * columns).astype(int))
    rows = np.zeros((columns, 13))
    for track_item in trace.tracks:
        h, s, _ = colorsys.rgb_to_hsv(*track_item.rgb)
        color = int(h * 12 + 0.5) % 12 if s > 0.12 else 12
        idx = np.array([r[0] for r in track_item.samples])
        np.add.at(rows[:, color], bins[idx], 1)
    return rows


def available(path):
    if not path.exists():
        return path
    suffix = ".wota.json" if path.name.endswith(".wota.json") else path.suffix
    for k in range(2, 10000):
        p = path.with_name(f"{path.name[: -len(suffix)]}-{k}{suffix}")
        if not p.exists():
            return p
    raise FileExistsError("请选择其他输出路径")


class Slider(tk.Frame):
    def __init__(self, parent, name, lo, hi, value, step, fn, fmt):
        super().__init__(parent, bg=parent["bg"])
        self.pack(fill="x", pady=(5, 3))
        self.lo, self.hi, self.value, self.step, self.fn, self.fmt = lo, hi, value, step, fn, fmt
        self.enabled = True
        if name:
            line = row(self)
            self.tag = label(line, name, 13)
            self.tag.pack(side="left")
            self.readout = label(line, "", 14, MINT, True, MONO)
            self.readout.pack(side="right")
        else:
            self.readout = None
        self.canvas = tk.Canvas(
            self, bg=self["bg"], height=21, highlightthickness=0, takefocus=True, cursor="hand2"
        )
        self.canvas.pack(fill="x")
        self.canvas.bind("<Configure>", lambda _: self.paint())
        for e in ("<Button-1>", "<B1-Motion>"):
            self.canvas.bind(e, self.mouse)
        self.canvas.bind("<Left>", lambda e: self.set(self.value - self.step, True))
        self.canvas.bind("<Right>", lambda e: self.set(self.value + self.step, True))
        self.paint()

    def mouse(self, event):
        if self.enabled:
            self.canvas.focus_set()
            self.set(
                self.lo
                + (event.x - 7) / max(1, self.canvas.winfo_width() - 14) * (self.hi - self.lo),
                True,
            )

    def set(self, v, notify=False):
        if notify and not self.enabled:
            return
        self.value = max(self.lo, min(self.hi, round(round(v / self.step) * self.step, 5)))
        self.paint()
        if notify:
            self.fn()

    def paint(self):
        c = self.canvas
        c.delete("all")
        w = max(c.winfo_width() - 14, 1)
        x = 7 + w * (self.value - self.lo) / max(0.00001, self.hi - self.lo)
        tint = MINT if self.enabled else "#62667b"
        c.create_line(7, 11, 7 + w, 11, fill="#414557", width=3)
        c.create_line(7, 11, x, 11, fill=tint, width=3)
        c.create_oval(x - 5, 6, x + 5, 16, fill=tint, outline=tint)
        if self.readout is not None:
            self.readout.config(text=self.fmt(self.value), fg=tint)


class Studio:
    def __init__(self, root, initial=None):
        self.root = root
        root.title("WotaTrace")
        root.configure(bg=BG)
        root.geometry(
            f"{min(1200, root.winfo_screenwidth() - 48)}x{min(780, root.winfo_screenheight() - 85)}"
        )
        root.minsize(930, 662)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.events = queue.SimpleQueue()
        self.abort = threading.Event()
        self.temp = tempfile.TemporaryDirectory(prefix="wotatrace-")
        self.busy = False
        self.generation = 0
        self.preview_task = None
        self.player = self.play_task = self.play_timer = None
        self.playing = self.space_down = self.has_audio = self.silent = False
        self.speed = 1.0
        self.after_id = None
        self.path = self.engine = self.cache = self.img = self.last = self.source_frame = None
        self.roi = FULL
        self.boxing = False
        self.drag = None
        self.mode = "效果"
        self.split = 0.5
        self.checks = []
        self.build()
        # Handle space before Tk's button/checkbutton class bindings.
        for widget in (root, *self.controls(root)):
            widget.bind("<KeyPress-space>", self.space)
            widget.bind("<KeyRelease-space>", self.release_space)
            widget.bind("<FocusOut>", self.release_space, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-o>", lambda e: self.pick())
        root.bind("<Control-g>", lambda e: self.jump())
        root.bind("<bracketleft>", lambda e: self.shift_speed(-1))
        root.bind("<bracketright>", lambda e: self.shift_speed(1))
        root.bind("<backslash>", lambda e: self.set_speed(1.0))
        root.bind("<Escape>", lambda e: self.escape())
        root.after(40, self.poll)
        if initial:
            root.after(80, lambda: self.open(Path(initial)))
        else:
            root.after(80, self.example)

    def build(self):
        top = row(self.root, (16, 13), padx=22)
        logo = tk.Canvas(top, width=40, height=40, bg=BG, highlightthickness=0)
        logo.pack(side="left")
        for j, color in enumerate((MINT, VIOLET, "#ff808f")):
            points = []
            for t in np.linspace(-0.85, 4.6, 45):
                points.extend([12 + 8 * j + 8 * np.cos(t) + 4 * np.sin(t), 20 - 13 * np.sin(t)])
            logo.create_line(points, fill=color, width=2, smooth=True)
        label(top, "WotaTrace", 23, TEXT, True, "Segoe UI").pack(side="left", padx=(10, 10))
        self.b_open = button(top, "＋  打开视频", self.pick, "primary")
        self.b_open.pack(side="right")
        self.b_demo = button(top, "体验示例", self.example, "subtle")
        self.b_demo.pack(side="right", padx=12)
        self.b_load = button(top, "载入轨迹", self.load)
        self.b_load.pack(side="right")
        self.cancel = button(top, "取消", self.escape)
        self.result = button(top, "打开目录", self.folder)
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 16))
        panel = tk.Frame(body, bg=CARD, width=298)
        panel.pack(side="right", fill="y", padx=(14, 0))
        panel.pack_propagate(False)
        controls = tk.Frame(panel, bg=CARD)
        controls.pack(fill="both", expand=True, padx=19, pady=(14, 14))
        export_row = row(controls, (7, 0), side="bottom")
        self.b_still = button(export_row, "存图", self.still)
        self.b_still.pack(side="left", padx=(0, 8))
        self.b_save = button(export_row, "导出 MP4", self.save, "primary")
        self.b_save.pack(side="left", fill="x", expand=True)
        self.mute = tk.BooleanVar(value=False)
        self.trails_only = tk.BooleanVar(value=False)
        options = row(controls, side="bottom")
        self.check(options, "黑底纯光轨", self.trails_only, self.update, side="left")
        self.check(options, "静音导出", self.mute, side="right")
        r = row(controls)
        label(r, "光棒识别", 16, TEXT, True).pack(side="left")
        self.b_reset = button(r, "恢复全画面", self.full, "subtle")
        self.b_reset.pack(side="right")
        self.threshold = Slider(
            controls, "亮度阈值", 30, 245, 190, 1, self.changed, lambda v: str(int(v))
        )
        r = row(controls, (4, 12))
        self.b_roi = button(r, "框选舞台", self.region)
        self.b_roi.pack(side="left", padx=(0, 8))
        self.b_track = button(r, "分析并存轨迹", self.analyze)
        self.b_track.pack(side="left", fill="x", expand=True)
        tk.Frame(controls, height=1, bg=EDGE).pack(fill="x", pady=(1, 9))
        r = row(controls)
        label(r, "光轨调节", 16, TEXT, True).pack(side="left")
        self.b_default = button(r, "重置", self.reset, "subtle")
        self.b_default.pack(side="right")
        self.auto = tk.BooleanVar(value=True)
        self.check(controls, "按光棒密度自动调节时长", self.auto, self.adjust)
        self.seconds = Slider(
            controls, "拖尾时长", 0.04, 2, 0.45, 0.01, self.update, lambda v: f"{v:.2f} s"
        )
        self.seconds.enabled = False

        def mult(v):
            return f"{v:.2f} x"

        self.gain = Slider(controls, "亮度", 0.1, 2.5, 1, 0.05, self.update, mult)
        self.width = Slider(controls, "线宽", 0.35, 2.5, 1, 0.05, self.update, mult)
        self.glow = Slider(controls, "光晕", 0, 3, 1, 0.05, self.update, mult)
        monitor = tk.Frame(body, bg=CARD)
        monitor.pack(side="left", fill="both", expand=True)
        r = row(monitor, (11, 10), padx=14)
        self.tabs = {}
        for mode in ["效果", "对比", "原片"]:
            b = button(r, mode, lambda m=mode: self.select(m), "subtle")
            b.pack(side="right")
            self.tabs[mode] = b
        self.title = label(r, "WotaTrace", 14, TEXT, True, anchor="w")
        self.title.pack(side="left", expand=True, fill="x")
        foot = tk.Frame(monitor, bg=CARD)
        foot.pack(side="bottom", fill="x", padx=18, pady=(11, 10))
        line = row(foot)
        self.b_play = button(line, "播放", self.toggle_play, "primary", pady=3, padx=14)
        self.b_play.pack(side="left", padx=(0, 6))
        self.b_play.config(state="disabled")
        self.b_speed = tk.Menubutton(
            line,
            text="1× ▾",
            width=7,
            font=(MONO, -13, "bold"),
            bg=EDGE,
            fg=MINT,
            activebackground="#414459",
            activeforeground=TEXT,
            cursor="hand2",
            bd=0,
            highlightthickness=0,
            pady=4,
            padx=3,
        )
        self.b_speed.pack(side="left", padx=(0, 9))
        self.speed_menu = tk.Menu(
            self.b_speed,
            tearoff=False,
            font=(FONT, -13),
            bg=CARD,
            fg=TEXT,
            activebackground=EDGE,
            activeforeground=MINT,
        )
        self.b_speed.config(menu=self.speed_menu)
        for speed in SPEEDS:
            name = "1×  正常速度" if speed == 1 else f"{speed:g}×"
            self.speed_menu.add_command(label=name, command=lambda s=speed: self.set_speed(s))
        self.timecode = label(line, "00:00.00", 16, MINT, True, MONO)
        self.timecode.config(cursor="hand2")
        self.timecode.bind("<Button-1>", lambda e: self.jump())
        self.timecode.pack(side="left")
        self.total = label(line, "", 14, MUTED, False, MONO)
        self.total.pack(side="left")
        button(line, "‹", lambda: self.step(-1), "subtle", pady=0, padx=7).pack(
            side="left", padx=(9, 0)
        )
        button(line, "›", lambda: self.step(1), "subtle", pady=0, padx=7).pack(side="left")
        button(line, "跳转", self.jump, "subtle", pady=0, padx=6).pack(side="left")
        self.b_audio = button(line, "无音轨", self.toggle_audio, "subtle", pady=0, padx=6)
        self.b_audio.pack(side="left")
        self.b_audio.config(state="disabled")
        self.info = label(line, "", 12, MUTED)
        self.info.pack(side="right")
        self.description = ""
        line.bind("<Configure>", lambda event: self.show_info(event.width))
        self.slider = Slider(foot, None, 0, 1, 0, 0.001, self.scrub, None)
        self.slider.canvas.bind("<Left>", lambda e: self.step(-1))
        self.slider.canvas.bind("<Right>", lambda e: self.step(1))
        self.profile = None
        self.graph = tk.Canvas(foot, bg=CARD, height=32, highlightthickness=0, cursor="hand2")
        self.graph.pack(fill="x", before=self.slider, pady=(5, 0))
        self.graph.bind("<Configure>", lambda e: self.plot())
        for event in ("<Button-1>", "<B1-Motion>"):
            self.graph.bind(event, self.slider.mouse)
        self.view = tk.Canvas(monitor, bg="#07080b", highlightthickness=0)
        self.view.pack(fill="both", expand=True)
        self.view.bind("<Configure>", lambda e: self.draw())
        self.view.bind("<ButtonPress-1>", self.begin)
        self.view.bind("<B1-Motion>", self.motion)
        self.view.bind("<ButtonRelease-1>", self.end)
        self.select("效果")

    def show_info(self, width):
        desc = self.description if width >= 670 else self.description.split("  /")[0]
        self.info.config(text=desc if width >= 595 else "")

    def plot(self):
        c = self.graph
        c.delete("all")
        width = max(1, c.winfo_width() - 14)
        if self.profile is not None:
            rows = self.profile
            peak = max(1, rows.sum(axis=1).max())
            unit = width / len(rows)
            palette = [
                "#%02x%02x%02x"
                % tuple(round(v * 255) for v in colorsys.hsv_to_rgb(i / 12, 0.65, 0.98))
                for i in range(12)
            ] + ["#e5edff"]
            for i in np.flatnonzero(rows.sum(axis=1)):
                total = rows[i].sum()
                factor = 28 * (total / peak) ** 0.5 / total
                base = 31
                for j in np.flatnonzero(rows[i]):
                    y = base - rows[i, j] * factor
                    c.create_rectangle(
                        7 + i * unit, y, 7 + (i + 1) * unit, base, fill=palette[j], outline=""
                    )
                    base = y
            self.cursor()
        else:
            c.create_text(
                7, 16, text="分析后显示光棒活动分布", fill=MUTED, font=(FONT, -12), anchor="w"
            )

    def cursor(self):
        self.graph.delete("position")
        x = 7 + max(1, self.graph.winfo_width() - 14) * self.slider.value / max(
            0.001, self.slider.hi
        )
        self.graph.create_line(x, 0, x, 32, fill=TEXT, width=2, tags="position")

    def check(self, host, title, var, fn=None, side="top"):
        check = tk.Checkbutton(
            host,
            text=title,
            variable=var,
            command=fn,
            fg=TEXT,
            bg=CARD,
            activebackground=CARD,
            activeforeground=MINT,
            selectcolor=BG,
            highlightthickness=0,
            bd=0,
            anchor="w",
            font=(FONT, -13),
            cursor="hand2",
        )
        check.pack(side=side, fill="x", pady=(5, 3))
        self.checks.append(check)

    def select(self, mode):
        self.mode = mode
        if self.player:
            self.player.original = mode == "原片"
        if not self.boxing:
            self.view.config(cursor="sb_h_double_arrow" if mode == "对比" else "")
        for m, b in self.tabs.items():
            b.config(bg=EDGE if m == mode else CARD, fg=MINT if m == mode else MUTED)
        self.draw()

    def draw(self):
        c = self.view
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if self.img is None:
            c.create_text(
                w / 2, h / 2, text="WotaTrace    /    正在准备画面", fill=MUTED, font=(FONT, -16)
            )
            return
        raw, final = self.img
        ratio = min(w / raw.width, h / raw.height)
        size = (max(1, int(raw.width * ratio)), max(1, int(raw.height * ratio)))
        image = (raw if self.mode == "原片" or self.boxing else final).resize(
            size, Image.Resampling.BILINEAR
        )
        divide = int(self.split * size[0])
        if self.mode == "对比" and not self.boxing:
            image.paste(raw.resize(size, Image.Resampling.BILINEAR).crop((0, 0, divide, size[1])))
        x, y = (w - size[0]) // 2, (h - size[1]) // 2
        self.bounds = (x, y, *size)
        self.photo = ImageTk.PhotoImage(image)
        c.create_image(x, y, image=self.photo, anchor="nw")
        if self.mode == "对比" and not self.boxing:
            c.create_line(x + divide, y, x + divide, y + size[1], fill="#fafafa")
            for dx, title in [(-38, "原片"), (38, "效果")]:
                c.create_text(
                    x + divide + dx, y + 22, text=title, fill=TEXT, font=(FONT, -13, "bold")
                )
        if self.boxing or self.roi != FULL:
            a, b, d, e = self.roi
            c.create_rectangle(
                x + a * size[0],
                y + b * size[1],
                x + d * size[0] - 1,
                y + e * size[1] - 1,
                outline=MINT,
                dash=(4, 4),
                width=2,
            )

    def coord(self, e):
        x, y, w, h = self.bounds
        return round(max(0, min(1, (e.x - x) / w)), 4), round(max(0, min(1, (e.y - y) / h)), 4)

    def begin(self, e):
        if self.boxing and self.img:
            self.drag = self.coord(e)
        elif self.img and self.mode == "对比":
            self.motion(e)

    def motion(self, e):
        if self.img and self.mode == "对比" and not self.boxing:
            self.split = max(0.06, min(0.94, self.coord(e)[0]))
            self.draw()
        if self.drag:
            left, t = self.drag
            r, b = self.coord(e)
            self.roi = min(left, r), min(t, b), max(left, r), max(t, b)
            self.draw()

    def end(self, e):
        if self.drag:
            self.motion(e)
            left, t, r, b = self.roi
            if r - left < 0.025 or b - t < 0.025:
                self.roi = self.old_roi
            self.stop_roi()
            self.changed()

    def stop_roi(self):
        self.drag = None
        self.boxing = False
        self.b_roi.config(text="框选舞台")
        self.view.config(cursor="sb_h_double_arrow" if self.mode == "对比" else "")
        self.draw()

    def region(self):
        self.pause()
        if self.boxing:
            self.escape()
            return
        self.old_roi = self.roi
        self.boxing = True
        self.b_roi.config(text="取消框选")
        self.view.config(cursor="crosshair")
        self.draw()

    def full(self):
        self.roi = FULL
        self.stop_roi()
        self.changed()

    def changed(self):
        if self.path and not self.busy:
            self.enable()

    def adjust(self):
        self.seconds.enabled = not self.auto.get()
        self.seconds.paint()
        self.update()

    def reset(self):
        self.auto.set(True)
        self.trails_only.set(False)
        for s in (self.gain, self.width, self.glow):
            s.set(1)
        self.seconds.set(0.45)
        self.adjust()

    def look(self):
        return Look(
            0 if self.auto.get() else self.seconds.value,
            self.gain.value,
            self.width.value,
            self.glow.value,
            self.trails_only.get(),
        )

    def dirty(self):
        if not self.engine:
            return True
        opts = self.engine.trace.detection
        return self.threshold.value != opts["threshold"] or self.roi != tuple(opts["roi"])

    def enable(self):
        for b in (
            self.b_play,
            self.b_open,
            self.b_demo,
            self.b_track,
            self.b_reset,
            self.b_roi,
            self.b_default,
            self.b_load,
            self.b_still,
            self.b_save,
        ):
            allow = not self.busy and (self.path is not None or b in (self.b_open, self.b_demo))
            if b in (self.b_still, self.b_save):
                allow = allow and not self.dirty()
            if b == self.b_still and (
                self.playing or getattr(self, "shown_generation", None) != self.generation
            ):
                allow = False
            b.config(state="normal" if allow else "disabled")
        for check in self.checks:
            check.config(state="disabled" if self.busy else "normal")
        self.b_audio.config(state="normal" if self.has_audio and not self.busy else "disabled")
        self.b_speed.config(state="disabled" if self.busy else "normal")
        for slider in (self.threshold, self.slider, self.gain, self.glow, self.width, self.seconds):
            slider.enabled = not self.busy and (slider is not self.seconds or not self.auto.get())
            slider.paint()

    def escape(self):
        if self.busy:
            self.abort.set()
            self.cancel.config(text="正在取消…", state="disabled")
        elif self.boxing:
            self.roi = self.old_roi
            self.stop_roi()
        elif self.playing:
            self.pause()

    def close(self):
        if self.busy and not messagebox.askyesno("WotaTrace", "终止当前处理并退出？"):
            return
        self.abort.set()
        self.pause(refresh=False)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.temp.cleanup()
        self.root.destroy()

    def progress(self, kind, i, n):
        if self.abort.is_set():
            raise Cancelled()
        stage = {
            "prepare": "准备编码",
            "detect": "识别光棒",
            "link": "匹配轨迹",
            "render": "渲染视频",
        }[kind]
        if i % 6 == 0 or i == n:
            self.events.put(("progress", stage, i, n))

    def task(self, message, work, callback):
        if self.busy:
            return
        self.pause(refresh=False)
        if self.boxing:
            self.escape()
        self.generation += 1
        self.busy = True
        self.enable()
        self.result.pack_forget()
        self.cancel.config(text=f"{message}  取消", state="normal")
        self.cancel.pack(side="right", padx=(0, 12))
        self.abort.clear()

        def worker():
            try:
                self.events.put(("done", callback, work()))
            except Exception as e:
                self.events.put(("error", e))

        self.pool.submit(worker)

    def poll(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "progress":
                    _, stage, i, n = event
                    if self.abort.is_set():
                        continue
                    progress = f"{min(1, i / n):.0%}" if n else str(i)
                    self.cancel.config(text=f"{stage} {progress}    取消")
                elif event[0] == "preview":
                    _, token, f = event
                    if token != self.generation or self.busy or f.cancelled():
                        continue
                    if f.exception():
                        messagebox.showerror("WotaTrace", str(f.exception()))
                        continue
                    raw, final, sec = f.result()
                    self.img = (
                        Image.fromarray(raw[:, :, ::-1]),
                        Image.fromarray(final[:, :, ::-1]),
                    )
                    self.shown = final
                    self.shown_generation = token
                    self.b_still.config(state="disabled" if self.dirty() else "normal")
                    if self.auto.get() and sec:
                        self.seconds.set(sec)
                    self.draw()
                else:
                    self.busy = False
                    self.cancel.pack_forget()
                    if event[0] == "error":
                        err = event[1]
                        if not isinstance(err, Cancelled):
                            messagebox.showerror("WotaTrace", str(err) or type(err).__name__)
                    else:
                        event[1](event[2])
                    self.enable()
                    self.update()
        except queue.Empty:
            pass
        finally:
            self.root.after(35, self.poll)

    def controls(self, parent):
        for child in parent.winfo_children():
            if isinstance(child, (tk.Button, tk.Checkbutton, tk.Menubutton)):
                yield child
            yield from self.controls(child)

    def space(self, event):
        if not self.space_down:
            self.space_down = True
            self.toggle_play()
        return "break"

    def release_space(self, event):
        self.space_down = False

    def sound_label(self):
        text = ("预览静音" if self.silent else "预览有声") if self.has_audio else "无音轨"
        self.b_audio.config(text=text, fg=MUTED if self.silent else MINT)

    def toggle_audio(self):
        self.silent = not self.silent
        if self.player:
            self.player.mute = self.silent
        self.sound_label()

    def shift_speed(self, step):
        index = SPEEDS.index(self.speed) + step
        self.set_speed(SPEEDS[max(0, min(len(SPEEDS) - 1, index))])

    def set_speed(self, speed):
        if self.busy or speed == self.speed:
            return
        self.speed = speed
        self.b_speed.config(text=f"{speed:g}× ▾")
        if self.playing:
            # Restart both clocks at the frame on screen. Keep the current effect settings.
            self.stop_stream()
            self.start_stream()

    def toggle_play(self):
        if self.busy or not self.path:
            return
        if self.playing:
            self.pause()
            return
        if self.boxing:
            self.escape()
        self.playing = True
        self.generation += 1
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        if self.preview_task:
            self.preview_task.cancel()
        if self.slider.value >= self.slider.hi - 0.001:
            self.slider.set(0)
        self.b_play.config(text="暂停")
        self.b_still.config(state="disabled")
        self.start_stream()

    def start_stream(self):
        self.sound_label()
        self.b_audio.config(state="normal" if self.has_audio else "disabled")
        self.player = Playback(
            self.path,
            self.engine,
            self.slider.value,
            self.look(),
            self.silent,
            self.mode == "原片",
            speed=self.speed,
        )
        self.play_task = self.pool.submit(self.player.run)
        self.play_timer = self.root.after(10, self.tick)

    def tick(self):
        self.play_timer = None
        player = self.player
        done = self.play_task.done()
        if player.latest:
            t, raw, final, seconds = player.latest.popleft()
            self.img = raw, final
            self.slider.set(t)
            self.timecode.config(text=stamp(t))
            self.cursor()
            if seconds and self.auto.get():
                self.seconds.set(seconds)
            if player.warning:
                self.b_audio.config(text="试听不可用", state="disabled")
            self.draw()
        if done:
            error = self.play_task.exception()
            if not error:
                self.slider.set(self.slider.hi)
            self.pause()
            if error:
                messagebox.showerror("WotaTrace", f"播放中断  ·  {error}")
            return
        self.play_timer = self.root.after(8, self.tick)

    def stop_stream(self):
        if self.play_timer:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        if self.player:
            self.player.stop.set()
            self.play_task.cancel()
            self.player = self.play_task = None

    def pause(self, refresh=True):
        if not self.playing:
            return
        self.stop_stream()
        self.playing = False
        self.b_play.config(text="播放")
        self.sound_label()
        self.enable()
        if refresh:
            self.scrub()

    def jump(self):
        if self.busy or not self.path:
            return
        resume = self.playing
        self.pause()
        value = simpledialog.askstring(
            "跳转到指定时间",
            "输入秒数或分:秒，例如 73.20 或 01:13.20",
            parent=self.root,
            initialvalue=stamp(self.slider.value),
        )
        if value is None:
            return
        try:
            goal = parse_time(value)
            if goal > self.slider.hi + 0.05:
                raise ValueError()
        except (ValueError, OverflowError):
            messagebox.showwarning("WotaTrace", f"请输入 0 到 {stamp(self.slider.hi)} 之间的时间")
            return
        self.slider.set(goal, True)
        self.slider.canvas.focus_set()
        if resume:
            self.toggle_play()

    def step(self, offset):
        if self.busy or not self.path:
            return
        self.pause(refresh=False)
        if self.engine:
            times = self.engine.exposure.times
            current = int(np.argmin(np.abs(times - self.slider.value)))
            at = times[max(0, min(len(times) - 1, current + offset))]
        else:
            at = self.slider.value + offset / max(1, self.rate)
        self.slider.set(at, True)
        self.slider.canvas.focus_set()

    def scrub(self):
        self.cursor()
        self.timecode.config(text=stamp(self.slider.value))
        if self.playing:
            self.stop_stream()
            self.play_timer = self.root.after(110, self.start_stream)
            return
        self.update()

    def update(self):
        if not self.path or self.busy:
            return
        if self.playing:
            if self.player:
                self.player.look = self.look()
            return
        self.generation += 1
        self.b_still.config(state="disabled")
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.after_id = self.root.after(95, self.request)

    def request(self):
        self.after_id = None
        if not self.path or self.busy or self.playing:
            return
        if self.preview_task:
            self.preview_task.cancel()
        token = self.generation
        at = self.slider.value
        path = self.path
        renderer = self.engine
        look = self.look()

        def compute():
            if renderer:
                exp = renderer.exposure
                idx = int(np.argmin(np.abs(exp.times - at)))
                key = path, idx
                if not self.source_frame or self.source_frame[0] != key:
                    self.source_frame = key, seek(path, renderer.trace.source, idx)
                raw = self.source_frame[1]
                return raw, renderer.frame(idx, raw, look), exp.settings(idx, look)[0]
            with open_video(path) as c:
                v = c.streams.video[0]
                goal = int(at / v.time_base) + (v.start_time or 0)
                c.seek(goal, stream=v, backward=True)
                selected = None
                for f in c.decode(v):
                    selected = f
                    if f.pts >= goal:
                        break
                if selected is None:
                    raise ValueError("未能定位该画面，试着往前拖一点")
                frame = pixels(selected, rotation(selected))
                return frame, frame, None

        self.preview_task = self.pool.submit(compute)
        self.preview_task.add_done_callback(lambda f: self.events.put(("preview", token, f)))

    def pick(self):
        if self.busy:
            return
        self.pause()
        path = dialogs.askopenfilename(
            title="打开原视频",
            filetypes=[("视频", "*.mov *.mp4 *.mkv *.avi *.m4v *.webm"), ("所有文件", "*.*")],
        )
        if path:
            self.open(Path(path))

    def example(self):
        self.open(Path(self.temp.name) / "WotaTrace.mp4", example=True)

    def open(self, path, example=False):
        path = path.resolve()

        def prepare():
            if example and not path.exists():
                demo(path)
            cache = path.with_suffix(".wota.json")
            with open_video(path) as c:
                video = c.streams.video[0]
                f = next(c.decode(video), None)
                if f is None:
                    raise ValueError("没有可解码的画面")
                h, w = pixels(f, rotation(f)).shape[:2]
                duration = float(
                    video.duration * video.time_base if video.duration else (c.duration or 0) / 1e6
                )
                rate = float(video.average_rate or 30)
                has_audio = bool(c.streams.audio)
                desc = f"{w} × {h}  /  {rate:.2f} fps"
            if example and not cache.exists():
                track(path, progress=self.progress).save(cache)
            engine = None
            if cache.is_file():
                try:
                    trace = Trace.load(cache)
                    trace.check_video(path)
                except (KeyError, ValueError, TypeError, OSError, AttributeError):
                    cache = None
                else:
                    engine = Renderer(trace, "cpu" if example else "auto")
            return engine, cache, desc, duration, rate, has_audio

        def ready(data):
            engine, cache, desc, duration, self.rate, self.has_audio = data
            self.sound_label()
            self.path = path
            self.img = self.engine = self.source_frame = self.cache = None
            self.profile = None
            self.plot()
            self.title.config(text="内置示例   /   三色回旋" if example else path.name)
            self.description = desc
            self.show_info(self.info.master.winfo_width())
            self.threshold.set(190)
            self.roi = FULL
            self.mute.set(False)
            self.slider.hi = max(0.001, duration - 0.005)
            self.slider.set(min(1.15, self.slider.hi * 0.5))
            self.total.config(text="  /  " + stamp(duration))
            self.reset()
            self.select("效果")
            self.scrub()
            if engine:
                self.install((engine, cache))
            elif cache is None:
                messagebox.showwarning(
                    "WotaTrace", "已有 JSON 无效或与原片不匹配。请重新分析或载入其他轨迹文件。"
                )

        self.task("正在载入…", prepare, ready)

    def install(self, pair):
        self.engine, self.cache = pair
        t = self.engine.trace
        self.profile = activity(t)
        self.plot()
        self.threshold.set(t.detection["threshold"])
        self.roi = tuple(t.detection["roi"])
        self.slider.hi = max(0.001, float(t.source.seconds[-1]))
        self.slider.set(min(self.slider.value, self.slider.hi))
        self.scrub()
        if not t.tracks:
            messagebox.showwarning(
                "WotaTrace", "未检测到移动光棒。请降低阈值或扩大选区后重新分析。"
            )

    def load(self):
        self.pause()
        path = dialogs.askopenfilename(
            title="载入当前视频的轨迹", filetypes=[("WotaTrace JSON", "*.json")]
        )
        if not path:
            return

        def work():
            trace = Trace.load(path)
            trace.check_video(self.path)
            return Renderer(trace), Path(path)

        self.task("正在核对原片…", work, self.install)

    def analyze(self):
        self.pause()
        if self.boxing:
            self.escape()
        dest = available(self.path.with_suffix(".wota.json"))
        if self.path.parent == Path(self.temp.name) or dest != self.path.with_suffix(".wota.json"):
            selected = dialogs.asksaveasfilename(
                title="另存轨迹",
                initialfile=dest.name,
                defaultextension=".json",
                filetypes=[("WotaTrace", "*.json")],
            )
            if not selected:
                return
            dest = Path(selected)
            if dest.suffix.lower() != ".json":
                return messagebox.showerror("WotaTrace", "请使用 .json 后缀")
        opt = Detection(int(self.threshold.value), self.roi)

        def work():
            trace = track(self.path, opt, self.progress)
            renderer = Renderer(trace)
            if self.abort.is_set():
                raise Cancelled()
            trace.save(dest, protect=[self.path])
            return renderer, dest

        self.task("正在分析…", work, self.install)

    def folder(self):
        parent = str(self.last.parent)
        if sys.platform == "win32":
            os.startfile(parent)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", parent])

    def saved(self, path):
        self.last = path
        self.result.pack(side="right", padx=(0, 12))

    def destination(self, suffix, title):
        if self.trails_only.get():
            suffix = ".light" + (".png" if suffix.endswith(".png") else ".mp4")
        default = available(self.path.with_suffix(suffix))
        initial = default.parent if self.path.parent != Path(self.temp.name) else Path.home()
        return dialogs.asksaveasfilename(
            title=title,
            initialdir=initial,
            initialfile=default.name,
            defaultextension=default.suffix,
            filetypes=[(title, "*" + default.suffix)],
        )

    def still(self):
        if self.playing:
            self.pause()
            return
        if getattr(self, "shown_generation", None) != self.generation:
            return
        dst = self.destination(".preview.png", "保存效果图")
        if dst:
            try:
                write_still(self.shown, dst, replace=True, protect=[self.path, self.cache])
            except (OSError, ValueError) as exc:
                messagebox.showerror("WotaTrace", str(exc))
            else:
                self.saved(Path(dst))

    def save(self):
        self.pause()
        dst = self.destination(".trails.mp4", "导出 MP4")
        if not dst:
            return
        engine, look, mute = self.engine, self.look(), self.mute.get()

        def work():
            export(
                self.path,
                engine.trace,
                dst,
                look,
                renderer=engine,
                mute=mute,
                replace=True,
                progress=self.progress,
                protect=[self.cache],
            )
            return Path(dst)

        self.task("正在准备视频…", work, self.saved)


def launch(initial=None):
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    Studio(root, initial)
    root.mainloop()
