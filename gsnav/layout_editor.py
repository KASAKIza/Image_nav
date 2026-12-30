"""Edit a private draft directly in the calibrated 3D view or on a zoomable plan."""
from dataclasses import replace
import json
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import ImageTk

from ..configuration import DEFAULT_CONFIG
from .box_edit import corners, hit_box
from .goal_picker import GoalPicker
from .layout import BOX_HEIGHT, Layout, rasterize
from .layout_draft import Draft, Drag, History
from .layout_overlay import draw_plan, draw_world
from .route_view import MapView


TOOLS = (("start", "放机器狗 / 起点"), ("goal", "放终点"), ("look_at", "观察目标"),
         ("box", "加障碍物"), ("select", "选择 / 移动"))
HINTS = {
    "start": "单击放置机器狗，按住拖出朝向。机器狗的位置就是起点。",
    "goal": "点击浅色地面设置停车终点，也可以从照片匹配终点。",
    "look_at": "点击设置紫色观察目标，终点预览会朝向它。停车位置不变。",
    "box": "单击放置 0.5 m 方箱，或按住拖出矩形。选中后可拖动四角。",
    "select": "拖动机器狗、旗子或箱子。拖绿色箭头转向，拖箱角改尺寸。",
}
PLAN_SIZE = (480, 295)
EXAMPLES = {
    "test2_corridor": {"直线": "corridor_clear", "单箱": "corridor_box",
                       "双箱": "corridor_slalom", "窄道": "corridor_narrow",
                       "西侧门": "corridor_west", "封路": "corridor_wall"},
    "classroom": {"曹西501 · 过道": "classroom_aisle"},
    "atrium": {"中庭11 · 单箱": "atrium_box"},
    "corridor": {"走廊11 · 双箱": "long_corridor"},
}


def button(row, label, action, *, right=False, primary=False):
    widget = ttk.Button(row, text=label, command=action, width=0,
                        style="Start.TButton" if primary else "TButton")
    widget.pack(side="right" if right else "left", padx=3)
    return widget


class LayoutEditor:
    def __init__(self, app):
        self.app, self.session, self.scene = app, app.session, app.scene_view
        self.grid = self.session.scene.base_map
        self.safety = self.session.config["gsnav"]["safety"]
        self.live = (self.session.layout is not None and self.session.status == "paused"
                     and not self.session.braking_ticks and self.session.navigator.tracker.x is not None)
        target = getattr(self.session.navigator.goal, "navigation_position_xy", self.session.goal_marker)
        self.draft = (Draft.from_layout(self.session.layout) if self.session.layout else
                      Draft(tuple(self.session.plant.start), None if target is None else tuple(target)))
        self.preview_map, self.preview_boxes = self.grid, ()
        self.snapped = np.empty((0, 2, 2))
        self.photos = []
        if self.session.photo is not None:
            self.photos.append(self.session.photo)
            self.draft = replace(self.draft, photo_index=0)
        self.history = History(self.draft)
        self.selection = self.drag = self.pan = self.photo_job = None
        self.tip_3d = self.tip_2d = None
        self.tool = "select"
        self.last_render = 0.
        self.yaw, self.help, self.info, self.status = (tk.StringVar() for _ in range(4))
        self.camera = self.scene.camera
        self.previous_camera = self.camera.distance, self.camera.azimuth, self.camera.elevation
        self.panel = ttk.Frame(app.container, padding=(18, 0, 0, 0))
        self.panel.grid(row=0, column=1, sticky="n")
        self.footer = ttk.Frame(app.left)
        self.footer.pack(fill="x")
        self.controls()
        self.shortcuts = {}
        for key, action in (("<Escape>", self.cancel), ("<Delete>", self.delete),
                            ("<Control-z>", self.undo), ("<Control-y>", self.redo)):
            self.shortcuts[key] = app.root.bind(key, lambda e, f=action: self.shortcut(e, f), add="+")
        self.fit(full=self.draft.goal is None)
        self.overview()
        self.refresh()

    @property
    def busy(self):
        return self.photo_job is not None or self.drag is not None

    def shortcut(self, event, action):
        if not isinstance(event.widget, ttk.Entry) or event.keysym == "Escape":
            action()
            return "break"

    def controls(self):
        def row(parent, gap=6):
            bar = ttk.Frame(parent)
            bar.pack(fill="x", pady=(0, gap))
            return bar

        top = row(self.panel, 9)
        ttk.Label(top, text=f"布局编辑   /   {self.app.current_map}", style="Title.TLabel").pack(side="left")
        button(top, "全图", lambda: self.fit(full=True), right=True)
        button(top, "聚焦布局", self.fit, right=True)
        self.canvas = tk.Canvas(self.panel, width=PLAN_SIZE[0], height=PLAN_SIZE[1],
                                highlightthickness=0, background="#21303f")
        self.canvas.pack()
        self.background = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.motion)
        self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<ButtonPress-3>", self.pan_start)
        self.canvas.bind("<B3-Motion>", self.pan_move)
        self.canvas.bind("<ButtonRelease-3>", lambda _: setattr(self, "pan", None))
        self.canvas.bind("<Button-4>", lambda e: self.zoom(e, 1.25))
        self.canvas.bind("<Button-5>", lambda e: self.zoom(e, .8))
        self.canvas.bind("<MouseWheel>", lambda e: self.zoom(e, 1.25 if e.delta > 0 else .8))
        ttk.Label(self.panel, text="浅色可通行   ·   红旗为终点   ·   右键平移，滚轮缩放",
                  style="Hint.TLabel").pack(anchor="w", pady=(5, 12))

        actions = row(self.panel, 10)
        self.undo_button = button(actions, "撤销", self.undo)
        self.redo_button = button(actions, "重做", self.redo)
        self.delete_button = button(actions, "删除所选", self.delete)
        self.clear_button = button(actions, "清空障碍", self.clear)
        self.photo_button = button(actions, "选目标照片", self.pick_photo, right=True)
        samples = EXAMPLES.get(Path(self.session.config["prepared"]).name, {})
        self.example_buttons = {}
        if samples:
            examples = row(self.panel, 10)
            ttk.Label(examples, text="示例布局").pack(side="left", padx=(3, 8))
            for name, filename in samples.items():
                path = DEFAULT_CONFIG.parent / "layouts" / f"{filename}.json"
                self.example_buttons[filename] = button(examples, name, lambda p=path: self.load(p))
        ttk.Separator(self.panel).pack(fill="x", pady=3)
        ttk.Label(self.panel, textvariable=self.info, justify="left").pack(anchor="w", pady=(8, 4))
        self.feedback = ttk.Label(self.panel, textvariable=self.status, wraplength=470, justify="left")
        self.feedback.pack(anchor="w", pady=(5, 13))
        files = row(self.panel)
        button(files, "打开布局", self.open)
        button(files, "保存布局", self.save)
        self.live_button = None
        if self.live:
            self.live_button = button(files, "原位重规划", lambda: self.confirm(live=True), right=True, primary=True)
        self.apply_button = button(files, "从起点重跑" if self.live else "应用并重规划", self.confirm,
                                   right=True, primary=not self.live)
        button(files, "取消", self.cancel, right=True)
        note = "蓝线为已走轨迹。只改障碍物可原位重规划。" if self.live else "应用后从起点准备仿真。Esc 取消本次编辑。"
        ttk.Label(self.panel, text=note, style="Hint.TLabel").pack(anchor="w", pady=2)

        view = row(self.footer, 9)
        button(view, "俯瞰布局", self.overview)
        button(view, "近看机器狗", self.close_up)
        ttk.Label(view, text="左键摆放   ·   右键旋转实景   ·   滚轮缩放", style="Hint.TLabel").pack(side="right")
        lower = row(self.footer, 0)
        self.preview = ttk.Label(lower)
        self.preview.pack(side="left", padx=(0, 14))
        details = ttk.Frame(lower)
        details.pack(fill="both", expand=True)
        ttk.Label(details, textvariable=self.help, wraplength=415, justify="left").pack(anchor="w", pady=(6, 9))
        heading = row(details)
        ttk.Label(heading, text="起点朝向").pack(side="left", padx=(0, 6))
        self.entry = ttk.Entry(heading, width=8, textvariable=self.yaw)
        self.entry.pack(side="left")
        self.entry.bind("<Return>", self.enter_yaw)
        self.entry.bind("<FocusOut>", self.enter_yaw)
        ttk.Label(heading, text="°").pack(side="left")
        button(heading, "左转 15°", lambda: self.turn(15))
        button(heading, "右转 15°", lambda: self.turn(-15))
        self.preview_label = ttk.Label(details, style="Hint.TLabel", wraplength=410)
        self.preview_label.pack(anchor="w", pady=(6, 0))

    def set_tool(self, tool):
        if self.busy:
            return
        self.tool = tool
        self.help.set(HINTS[tool])
        for key, item in self.app.tool_buttons.items():
            item.configure(style="On.Tool.TButton" if key == tool else "Tool.TButton")
        for canvas in (self.canvas, self.app.world):
            canvas.configure(cursor="hand2" if tool == "select" else "crosshair")

    def show(self, text, *, error=False):
        self.feedback.configure(foreground="#a12e27" if error else "#086960")
        self.status.set(text)

    def fit(self, full=False):
        if self.busy:
            return
        focus = None if full else list(self.draft.points())
        if focus and self.live:
            focus.append(self.session.navigator.tracker.x[:2])
        # Leave screen-space room for the flag and arrow even on a 60 m scan.
        if focus is not None:
            low, high = np.min(focus, axis=0), np.max(focus, axis=0)
        else:
            low = self.grid.origin
            high = low + np.array(self.grid.free.shape) * self.grid.config.resolution_m
        extent = np.maximum(high-low, .01)
        self.center = (low+high)/2
        available = np.array(PLAN_SIZE) - (50, 74)
        padded = extent+1.7 if focus is not None else extent
        self.scale = min(min(available/extent), min(PLAN_SIZE/padded))
        self.min_scale = min(available / (np.array(self.grid.free.shape) * self.grid.config.resolution_m))
        self.draw_map()

    def draw_map(self):
        self.view = MapView(self.preview_map, PLAN_SIZE, viewport=(self.center, self.scale))
        self.image = ImageTk.PhotoImage(self.view.background)
        self.canvas.itemconfigure(self.background, image=self.image)
        self.draw_handles()

    def draw_handles(self):
        trace = self.session.trace if self.live else ()
        self.tip_2d = draw_plan(self.canvas, self.view, self.draft, self.selection, trace=trace)

    def zoom(self, event, factor):
        if self.busy:
            return
        xy = np.asarray(self.view.xy((event.x, event.y)))
        scale = np.clip(self.scale * factor, self.min_scale, 400.)
        self.center = xy + (self.center - xy) * (self.scale / scale)
        self.scale = scale
        self.draw_map()

    def pan_start(self, event):
        if not self.busy:
            self.pan = event.x, event.y

    def pan_move(self, event):
        if self.pan is not None:
            xy = event.x, event.y
            self.center += (np.subtract(self.pan, xy) / self.view.axes)
            high = self.grid.origin + np.array(self.grid.free.shape) * self.grid.config.resolution_m
            self.center = np.clip(self.center, self.grid.origin, high)
            self.pan = xy
            self.draw_map()

    def overview(self):
        if self.busy:
            return
        points = list(self.draft.points())
        if self.live:
            points.append(self.session.navigator.tracker.x[:2])
        low, high = np.min(points, axis=0), np.max(points, axis=0)
        self.focus = np.r_[(low+high)/2, .15]
        span = (high - low + 1.8) * [self.scene.height/self.scene.width, 1.]
        fov = math.radians(self.scene.plant.model.vis.global_.fovy)
        self.camera.distance = max(3., .56 * max(span) / math.tan(fov/2))
        self.camera.azimuth, self.camera.elevation = 90, -78
        self.redraw_world = True

    def close_up(self):
        if not self.busy:
            pose = self.session.navigator.tracker.x if self.same_start() and self.live else self.draft.start
            self.focus = np.r_[pose[:2], .25]
            self.camera.distance, self.camera.azimuth, self.camera.elevation = 3.4, 90, -64
            self.redraw_world = True

    def same_start(self):
        return self.session.layout is not None and self.draft.start == self.session.layout.start

    def pixel_to_xy(self, event, *, visible=False, height=0.):
        pixel = (event.x, event.y)
        if event.widget is self.canvas:
            if 0 <= event.x < PLAN_SIZE[0] and 0 <= event.y < PLAN_SIZE[1]:
                return self.view.xy(pixel)
            return None
        return self.scene.ground(pixel, visible=visible, height=height)

    def hit(self, event, xy):
        is_map = event.widget is self.canvas
        pixel = self.view.pixel if is_map else self.scene.pixel
        pointer = (event.x, event.y)

        def near(point, radius):
            return point is not None and math.dist(pointer, point) <= radius

        if near(self.tip_2d if is_map else self.tip_3d, 9):
            return "turn", "start", None, .34
        for key in ("goal", "look_at"):
            point = getattr(self.draft, key)
            if point and (p := pixel(point)) is not None:
                if near(p, 12) or near((p[0]+4, p[1]-22), 11):
                    return "move_" + key, key, None, 0.
        if near(pixel(self.draft.start), 14) or (not is_map and near(pixel(self.draft.start, .32), 20)):
            return "move_start", "start", None, .32
        boxes = self.draft.boxes
        if is_map:
            hit = hit_box(boxes, xy, min(.14, 7 / self.scale))
            if hit is not None:
                i, corner = hit
                return "resize" if corner is not None else "move_box", i, corner, 0.
        else:
            for i, box in reversed(list(enumerate(boxes))):
                for j, point in enumerate(corners(box)):
                    if near(pixel(point, BOX_HEIGHT), 9):
                        return "resize", i, j, BOX_HEIGHT
            for height in (BOX_HEIGHT, BOX_HEIGHT/2, 0.):
                point = self.pixel_to_xy(event, height=height)
                if point is not None and (hit := hit_box(boxes, point, 0.)) is not None:
                    return "move_box", hit[0], None, height
        return None

    def press(self, event):
        if self.busy or self.pan is not None or self.app.drag is not None:
            return
        event.widget.focus_set()
        if event.widget is self.app.world and self.redraw_world:
            self.render()
        xy = self.pixel_to_xy(event, visible=self.tool not in ("select", "look_at"))
        if xy is None or not self.grid.in_bounds(self.grid.cells(xy)):
            self.show("这里不在可见地面上。请点击地面或使用右侧俯视图。", error=True)
            return
        action, corner, height = self.tool, None, 0.
        if action == "select":
            hit = self.hit(event, xy)
            if hit is None:
                self.selection = None
                self.refresh()
                return
            action, self.selection, corner, height = hit
            xy = self.pixel_to_xy(event, height=height)
            if xy is None:
                self.selection = None
                self.show("当前视角过低。请切换俯瞰布局再拖动。", error=True)
                return
        else:
            self.selection = len(self.draft.boxes) if action == "box" else action
        self.drag = Drag(self.draft, action, xy, self.selection if isinstance(self.selection, int) else None, corner)
        self.press_pixel, self.height = (event.x, event.y), height
        self.motion(event)

    def motion(self, event):
        if self.drag is None:
            return False
        xy = self.pixel_to_xy(event, height=self.height)
        if xy is None or not self.grid.in_bounds(self.grid.cells(xy)):
            return False
        moved = math.dist((event.x, event.y), self.press_pixel) >= 4
        self.draft = self.drag.at(xy, moved)
        self.bounds = self.draft.bounds()
        self.draw_handles()
        self.details()
        self.redraw_world = True
        return True

    def release(self, event):
        if self.drag is None:
            return
        ok = self.motion(event)
        old, self.drag = self.drag, None
        if (isinstance(self.selection, int) and old.before.boxes != self.draft.boxes
                and min(self.draft.boxes[self.selection][2:]) < self.grid.config.resolution_m):
            ok = False
        if not ok:
            self.draft, self.selection = old.before, None
            self.refresh()
            self.show("未修改。请在地图内松开，箱子长宽至少各一格。", error=True)
            return
        self.commit(self.draft, self.selection)
        if old.action in ("start", "goal", "look_at", "box"):
            self.set_tool("goal" if old.action == "start" and self.draft.goal is None else "select")
        # Moving across a large map should not leave the manipulated object off screen.
        xy = self.pixel_to_xy(event, height=self.height)
        px, py = self.view.pixel(xy)
        if not (15 < px < PLAN_SIZE[0]-20 and 32 < py < PLAN_SIZE[1]-10):
            self.fit()
        pixel = self.scene.pixel(xy)
        if pixel is None or not (15 < pixel[0] < self.scene.width-20 and 32 < pixel[1] < self.scene.height-10):
            self.overview()

    def commit(self, draft, selection=None):
        if self.busy:
            return
        self.history.push(draft)
        self.draft, self.selection = draft, selection
        self.refresh()

    def undo(self):
        if not self.busy:
            self.commit(self.history.move(-1))

    def redo(self):
        if not self.busy:
            self.commit(self.history.move(1))

    def delete(self):
        self.commit(self.draft.remove(self.selection))

    def clear(self):
        self.commit(replace(self.draft, boxes=()))

    @property
    def photo(self):
        index = self.draft.photo_index
        return self.photos[index] if index is not None else None

    def set_goal(self, point, *, photo=None):
        index = None
        if photo is not None:
            index = len(self.photos)
            self.photos.append(photo)
        self.commit(replace(self.draft, goal=tuple(point), photo_index=index), "goal")
        self.set_tool("select")
        self.fit()
        self.overview()

    def turn(self, degrees):
        x, y, yaw = self.draft.start
        self.commit(replace(self.draft, start=(x, y, yaw+math.radians(degrees))), "start")

    def enter_yaw(self, _event=None):
        if self.busy or self.yaw.get() == self.yaw_text:
            return True
        try:
            angle = float(self.yaw.get())
            if not math.isfinite(angle):
                raise ValueError
        except ValueError:
            self.show("请填写有效的朝向角度，0° 指向地图右方。", error=True)
            return False
        self.commit(replace(self.draft, start=(*self.draft.start[:2], math.radians(angle))), "start")
        return True

    def details(self):
        d = self.draft
        self.yaw_text = f"{math.degrees(d.start[2]):.3f}"
        self.yaw.set(self.yaw_text)
        goal = "未设置" if d.goal is None else "%.2f, %.2f m" % d.goal
        look = "沿起终点方向" if d.look_at is None else "%.2f, %.2f m" % d.look_at
        detail = f"障碍 {len(d.boxes)} 个"
        if isinstance(self.selection, int):
            w, h = d.boxes[self.selection][2:]
            detail = f"第 {self.selection+1} 个箱子  {w:.2f} × {h:.2f} m"
        self.info.set(f"起点  {d.start[0]:.2f}, {d.start[1]:.2f} m      终点  {goal}\n"
                      f"{detail}      观察目标  {look}")

    def refresh(self):
        self.details()
        valid = can_update = False
        try:
            if self.preview_boxes != self.draft.boxes:
                self.preview_map, self.snapped = rasterize(self.grid, self.draft.boxes)
                self.preview_boxes = self.draft.boxes
            grid = self.preview_map
            layout = self.draft.layout()
            layout.validate(grid, self.safety)
            valid = True
            message = "直线可通行" if grid.line_clear(layout.start[:2], layout.goal) else "直线受阻，应用后尝试绕行"
            if self.live:
                self.session.check_obstacle_update(layout, grid)
                can_update = True
            self.show(message)
        except ValueError as error:
            self.show(str(error), error=True)
        if self.preview_boxes != self.draft.boxes:
            self.preview_map, self.preview_boxes = self.grid, None
            self.bounds = self.draft.bounds()
        else:
            self.bounds = self.snapped
        self.draw_map()
        for widget, enabled in ((self.undo_button, self.history.position > 0),
                                (self.redo_button, self.history.position + 1 < len(self.history.steps)),
                                (self.delete_button, self.selection not in (None, "start")),
                                (self.clear_button, self.draft.boxes), (self.apply_button, valid),
                                (self.live_button, can_update)):
            if widget is not None:
                widget.configure(state="normal" if enabled else "disabled")
        self.redraw_world = self.redraw_preview = True

    def render(self):
        live = self.live and self.same_start()
        self.app.put_world(self.scene.render(center=self.focus, start=None if live else self.draft.start,
                                             boxes=self.bounds))
        self.tip_3d = draw_world(self.app.world, self.scene, self.draft, self.selection, show_start=not live)
        self.redraw_world = False

    def tick(self, now):
        if self.photo_job is not None:
            if self.photo_job.done():
                job, self.photo_job = self.photo_job, None
                self.photo_button.configure(state="normal")
                try:
                    photo = job.result()
                    self.set_goal(photo.xy, photo=photo)
                    if self.apply_button.instate(["!disabled"]):
                        self.show("已从照片匹配终点。请核对红旗位置，确认后应用。")
                except (ValueError, RuntimeError, OSError, KeyError) as error:
                    self.show(f"目标照片匹配失败，已保留原布局。{error}", error=True)
                    self.redraw_preview = True
            return
        if self.redraw_world and now-self.last_render >= .06:
            self.render()
            self.last_render = now
        if self.redraw_preview and self.drag is None:
            self.redraw_preview = False
            try:
                pose = self.draft.layout().preview_pose
                view = self.session.scene.render(pose, boxes=self.bounds)
                self.app.put_image("edit_preview", self.preview, view.rgb, (176, 132))
                direction = "面向紫色观察目标" if self.draft.look_at else "沿起点至终点方向"
                self.preview_label.configure(text=f"左图为终点预览，{direction}。")
            except ValueError:
                self.app.put_image("edit_preview", self.preview,
                                   np.full((132, 176, 3), [33, 47, 62], np.uint8))
                self.preview_label.configure(text="设置终点后，这里显示终点视角。")

    def pick_photo(self):
        if not self.busy:
            GoalPicker(self.app.root, self.session.config, self.match_photo, project=True)

    def match_photo(self, rgb, K):
        if not self.busy:
            self.app.put_image("edit_preview", self.preview, rgb, (176, 132))
            self.preview_label.configure(text="正在将左侧照片与当前地图匹配…")
            self.photo_button.configure(state="disabled")
            self.show("正在定位目标照片，完成后请核对红旗的位置。")
            self.photo_job = self.app.worker.submit(self.session.resolve_photo, rgb, K)

    def open(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(parent=self.app.root, title="打开布局", initialdir="runs",
                                          filetypes=[("布局", "*.json")])
        if path:
            self.load(path)

    def load(self, path):
        if self.busy:
            return
        try:
            layout = Layout.load(path)
            layout.apply(self.grid, self.safety)
            self.commit(Draft.from_layout(layout))
            self.set_tool("select")
            self.fit()
            self.overview()
        except (ValueError, OSError) as error:
            self.show(str(error), error=True)

    def save(self):
        if self.busy or not self.enter_yaw():
            return
        try:
            layout = self.draft.layout()
            layout.apply(self.grid, self.safety)
            path = filedialog.asksaveasfilename(parent=self.app.root, title="保存布局", initialdir="runs",
                                                defaultextension=".json", filetypes=[("布局", "*.json")])
            if path:
                Path(path).write_text(json.dumps(layout.to_dict(), indent=2)+"\n", encoding="utf-8")
                self.show(f"布局已保存至 {path}")
        except (ValueError, OSError) as error:
            self.show(str(error), error=True)

    def confirm(self, *, live=False):
        if self.busy or not self.enter_yaw():
            return
        try:
            layout = self.draft.layout()
            grid, _ = layout.apply(self.grid, self.safety)
            if live:
                self.session.check_obstacle_update(layout, grid)
        except ValueError as error:
            self.show(str(error), error=True)
            return
        self.cancel()
        self.app.apply_layout(layout, live=live, photo=self.photo)

    def cancel(self):
        if self.photo_job is not None:
            self.show("请等待照片定位完成，再退出编辑。")
            return
        for key, token in self.shortcuts.items():
            self.app.root.unbind(key, token)
        self.camera.distance, self.camera.azimuth, self.camera.elevation = self.previous_camera
        self.panel.destroy()
        self.footer.destroy()
        self.app.images.pop("edit_preview", None)
        self.app.finish_edit()
