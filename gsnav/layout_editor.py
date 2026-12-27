"""Edit a fresh layout on the unmodified scan. Changes apply only after validation."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import ImageTk

from ..configuration import DEFAULT_CONFIG
from .layout import BOX_HEIGHT, Layout
from .route_view import BOX, MapView


EXAMPLES = {
    "test2_corridor": {"直线": "corridor_clear", "单箱": "corridor_box",
                       "双箱": "corridor_slalom", "封路": "corridor_wall"},
    "classroom": {"曹西501 · 过道": "classroom_aisle"},
    "atrium": {"中庭11 · 单箱": "atrium_box"},
    "corridor": {"走廊11 · 双箱": "long_corridor"},
}


class LayoutEditor:
    def __init__(self, parent, session, apply):
        self.session, self.apply = session, apply
        win = self.win = tk.Toplevel(parent)
        win.title("Go2 · 编辑起终点与障碍")
        win.transient(parent)
        win.grab_set()
        body = ttk.Frame(win, padding=14)
        body.pack()
        samples = EXAMPLES.get(Path(session.config["prepared"]).name, {})
        if samples:
            bar = ttk.Frame(body)
            bar.pack(fill="x", pady=(0, 10))
            ttk.Label(bar, text="载入示例").pack(side="left", padx=4)
            for name, filename in samples.items():
                path = DEFAULT_CONFIG.parent / "layouts" / f"{filename}.json"
                ttk.Button(bar, text=name, width=max(7, 2*len(name)),
                           command=lambda p=path: self.load(p)).pack(side="left", padx=3)
        tools = ttk.Frame(body)
        tools.pack(fill="x")
        self.mode = tk.StringVar(value="goal")
        self.yaw = tk.StringVar()
        for key, title in (("start", "点击起点"), ("goal", "点击终点"), ("box", "拖出矩形障碍")):
            ttk.Radiobutton(tools, value=key, text=title, variable=self.mode).pack(side="left", padx=4)
        ttk.Label(tools, text="起点朝向 (°)").pack(side="left", padx=(20, 4))
        ttk.Entry(tools, width=8, textvariable=self.yaw).pack(side="left")
        ttk.Button(tools, text="撤销障碍", command=self.undo).pack(side="left", padx=8)
        ttk.Button(tools, text="清空障碍", command=self.clear).pack(side="left")
        self.grid = session.scene.base_map
        self.view = MapView(self.grid, (920, 530))
        self.image = ImageTk.PhotoImage(self.view.background)
        self.canvas = tk.Canvas(body, width=self.view.size[0], height=self.view.size[1],
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(pady=10)
        self.canvas.create_image(0, 0, anchor="nw", image=self.image)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.anchor = None
        self.caption, self.error = tk.StringVar(), tk.StringVar()
        ttk.Label(body, textvariable=self.caption).pack(anchor="w")
        ttk.Label(body, textvariable=self.error, foreground="#ac302e", wraplength=765).pack(anchor="w")
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=(5, 0))
        ttk.Button(controls, text="打开 JSON", command=self.open).pack(side="left")
        ttk.Button(controls, text="保存 JSON", command=lambda: self.confirm(True)).pack(side="left", padx=6)
        live = session.layout is not None and session.status == "paused" and not session.braking_ticks
        caption = "途中更新只允许修改障碍物" if live else "应用后从起点重新仿真  ·  +X 向右，+Y 向上"
        ttk.Label(controls, text=caption).pack(side="left", padx=10)
        if live:
            ttk.Button(controls, text="原位重规划", style="Start.TButton",
                       command=lambda: self.confirm(live=True)).pack(side="right")
        ttk.Button(controls, text="从起点重跑" if live else "应用并重规划",
                   style="TButton" if live else "Start.TButton", width=13,
                   command=self.confirm).pack(side="right", padx=5)
        ttk.Button(controls, text="取消", command=win.destroy).pack(side="right", padx=6)
        win.bind("<Escape>", lambda _: win.destroy())
        if session.layout is not None:
            self.populate(session.layout)
        else:
            self.start = tuple(session.plant.start[:2])
            self.set_yaw(session.plant.start[2])
            self.goal = None
            self.boxes = []
            self.draw()
        self.yaw.trace_add("write", lambda *_: self.draw())

    def populate(self, layout):
        self.start = layout.start[:2]
        self.goal = layout.goal
        self.boxes = list(layout.obstacles)
        self.mode.set("box")
        self.set_yaw(layout.start[2])
        self.draw()

    def set_yaw(self, radians):
        self.original_yaw = radians
        self.yaw.set(f"{np.rad2deg(radians):.3f}")

    def draw(self):
        self.error.set("")
        c = self.canvas
        c.delete("draft")
        x, y = self.view.pixel(self.start)
        if self.goal is not None:
            c.create_line(x, y, *self.view.pixel(self.goal), dash=(5, 4), fill="#52677c", tags="draft")
        try:
            yaw = np.deg2rad(float(self.yaw.get()))
            if np.isfinite(yaw):
                c.create_line(x, y, x + 26*np.cos(yaw), y - 26*np.sin(yaw), width=2,
                              arrow="last", fill="#086962", tags="draft")
        except ValueError:
            pass  # The entry may be empty while the user is typing.
        for x, y, w, h in self.boxes:
            c.create_rectangle(*self.view.pixel([x-w/2, y-h/2]), *self.view.pixel([x+w/2, y+h/2]),
                               fill=BOX, outline="#873100", tags="draft")
        for p, label, color in ((self.start, "起", "#086962"), (self.goal, "终", "#ae293b")):
            if p is not None:
                x, y = self.view.pixel(p)
                c.create_oval(x-10, y-10, x+10, y+10, fill=color, outline="white", tags="draft")
                c.create_text(x, y, text=label, fill="white", tags="draft")
        goal = "请点击地图" if self.goal is None else "%.2f, %.2f" % tuple(self.goal)
        self.caption.set(f"起点 {self.start[0]:.2f}, {self.start[1]:.2f} m     终点 {goal}"
                         f"     障碍 {len(self.boxes)} 个 · 高 {BOX_HEIGHT:g} m")

    def press(self, event):
        if self.mode.get() == "box":
            self.anchor = (event.x, event.y)
            return
        xy = self.view.xy((event.x, event.y))
        if self.mode.get() == "start":
            self.start = xy
            self.mode.set("goal")
        else:
            self.goal = xy
            self.mode.set("box")
        self.draw()

    def drag(self, event):
        if self.anchor is not None:
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*self.anchor, event.x, event.y, outline=BOX, width=3, tags="drag")

    def release(self, event):
        if self.anchor is None:
            return
        a = np.asarray(self.view.xy(self.anchor))
        b = np.asarray(self.view.xy((event.x, event.y)))
        self.anchor = None
        self.canvas.delete("drag")
        if np.min(abs(b-a)) < self.grid.config.resolution_m:
            self.error.set("请拖出至少一个栅格宽的矩形。")
            return
        self.boxes.append(tuple(np.r_[(a+b)/2, abs(b-a)]))
        self.draw()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.draw()

    def clear(self):
        self.boxes.clear()
        self.draw()

    def open(self):
        path = filedialog.askopenfilename(parent=self.win, title="打开布局", filetypes=[("布局", "*.json")])
        if path:
            self.load(path)

    def load(self, path):
        try:
            self.populate(Layout.load(path))
        except (ValueError, OSError) as error:
            self.error.set(str(error))

    def confirm(self, save=False, live=False):
        try:
            if self.goal is None:
                raise ValueError("请先设置终点。")
            yaw = self.original_yaw
            if self.yaw.get() != f"{np.rad2deg(yaw):.3f}":
                yaw = float(np.deg2rad(float(self.yaw.get())))
            layout = Layout((*self.start, yaw), self.goal, tuple(self.boxes))
            if live:
                self.session.layout.check_update(layout)
            layout.apply(self.grid, self.session.config["gsnav"]["safety"])
            if save:
                path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".json", initialdir="runs",
                                                     filetypes=[("布局", "*.json")])
                if path:
                    Path(path).write_text(json.dumps(layout.to_dict(), indent=2)+"\n", encoding="utf-8")
                return
            self.win.destroy()
            self.apply(layout, live=live)
        except (ValueError, OSError) as error:
            self.error.set(str(error))
