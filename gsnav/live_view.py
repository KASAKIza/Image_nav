"""Desktop controls, a scanned third-person view and navigation previews."""
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile
import time
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from ..configuration import DEFAULT_CONFIG
from ..goal import load_goal
from .fault_snapshot import FaultRecorder
from .map_selection import COURSE_MAPS, prepare_course_map
from .route_view import ACTUAL, COLORS, MapView
from .scene_view import SceneView


class Application:
    def __init__(self, root, session, *, load_map, initial_map, initial_config):
        self.root, self.session = root, session
        self.faults = FaultRecorder(session)
        self.load_map = load_map
        self.initial_config = initial_config
        self.initial_map = self.current_map = initial_map
        self.loading_map = None
        root.title("Go2 导航实验室 · 3DGS 与 MuJoCo")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background="#f4f7fa", foreground="#193247", font=("sans", 10))
        style.configure("Title.TLabel", font=("sans", 12, "bold"))
        style.configure("TButton", padding=(8, 5), background="#ffffff", bordercolor="#cad5de", width=8)
        style.map("TButton", background=[("active", "#dfebf2")])
        style.configure("Start.TButton", background="#087c72", foreground="white", width=12)
        style.map("Start.TButton", background=[("active", "#06665d")])
        self.scene_view = SceneView(session)
        self.show_ceiling = tk.BooleanVar(value=False)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.closed = False
        self.last_draw = 0.
        self.next_tick = time.monotonic()
        self.draw_pending = True
        self.drag = None
        self.images = {}
        self.preview_rgb = {}

        container = ttk.Frame(root, padding=16)
        container.pack()
        left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="n")
        ttk.Label(left, text="Go2   /   3DGS 实时仿真", style="Title.TLabel").pack(anchor="w", pady=(0, 8))
        self.world = ttk.Label(left)
        self.world.pack(pady=(5, 2))
        view_controls = ttk.Frame(left)
        view_controls.pack(fill="x")
        ttk.Label(view_controls, text="拖动旋转 · 滚轮缩放").pack(side="left")
        ttk.Checkbutton(view_controls, text="显示完整扫描（含天花板）", variable=self.show_ceiling,
                        command=self.refresh_view).pack(side="right")
        self.world.bind("<ButtonPress-1>", lambda event: setattr(self, "drag", (event.x, event.y)))
        self.world.bind("<B1-Motion>", self.rotate)
        self.world.bind("<Button-4>", lambda _: self.zoom(.9))
        self.world.bind("<Button-5>", lambda _: self.zoom(1.1))
        self.world.bind("<MouseWheel>", lambda event: self.zoom(.9 if event.delta > 0 else 1.1))

        panel = ttk.Frame(container, padding=(18, 0, 0, 0))
        panel.grid(row=0, column=1, sticky="n")
        map_controls = ttk.Frame(panel)
        map_controls.pack(fill="x")
        ttk.Label(map_controls, text="地图").pack(side="left", padx=(0, 6))
        choices = ["原走廊", *COURSE_MAPS]
        if initial_map != "原走廊":
            choices.insert(0, initial_map)
        self.map_choice = tk.StringVar(value=initial_map)
        self.map_picker = ttk.Combobox(map_controls, textvariable=self.map_choice,
                                       values=choices, state="readonly", width=14)
        self.map_picker.pack(side="left")
        ttk.Button(map_controls, text="编辑布局", command=self.edit_layout).pack(side="left", padx=4)
        self.photo_mode = ttk.Button(map_controls, text="退出布局", command=lambda: self.apply_layout(None))
        self.photo_mode.pack(side="left")
        ttk.Button(map_controls, text="故障 (F8)", command=self.save_fault).pack(side="left", padx=4)
        root.bind("<F8>", self.save_fault)
        self.map_picker.bind("<<ComboboxSelected>>", self.switch_map)
        ttk.Label(panel, text="通行网格 · +X 向右，+Y 向上").pack(anchor="w", pady=(9, 0))
        self.map = tk.Canvas(panel, highlightthickness=0)
        self.map.pack(pady=6)
        self.map.bind("<Button-1>", self.pick)
        self.draw_map()
        self.route_panel = ttk.Frame(panel)
        self.route_panel.pack(fill="x", pady=(0, 6))
        self.route_caption = ttk.Label(self.route_panel, wraplength=455, padding=(0, 6))
        self.route_caption.pack(anchor="w")
        self.route_id = tk.IntVar()
        self.routes = []
        for i, color in enumerate(COLORS):
            self.routes.append(tk.Radiobutton(self.route_panel, value=i, variable=self.route_id,
                                              fg=color, bg="#f4f7fa", font=("sans", 10),
                                              activebackground="#e3edf2", command=self.choose_route, anchor="w"))

        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(0, 8))
        self.open_button = ttk.Button(buttons, text="打开目标图", command=self.open_goal)
        self.open_button.pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text="开始 / 继续", command=self.start, style="Start.TButton").pack(side="left")
        for label, command in (("暂停", self.pause), ("重置起点", self.reset)):
            ttk.Button(buttons, text=label, command=command).pack(side="left", padx=(5, 0))
        previews = ttk.Frame(left)
        previews.pack(pady=(12, 0))
        self.previews = {}
        self.preview_labels = {}
        for column, (key, label) in enumerate((("goal", "目标照片"), ("rgb", "实时 RGB"),
                                                ("subgoal", "当前子目标"))):
            widget = ttk.Label(previews)
            widget.grid(row=1, column=column, padx=5, pady=4)
            self.preview_labels[key] = ttk.Label(previews, text=label)
            self.preview_labels[key].grid(row=0, column=column, sticky="w", padx=5)
            self.previews[key] = widget
        self.show_routes()
        self.status = tk.StringVar()
        self.metrics = tk.StringVar()
        self.notice = tk.StringVar()
        ttk.Label(panel, textvariable=self.status, wraplength=450, style="Title.TLabel").pack(anchor="w", pady=(8, 6))
        ttk.Label(panel, textvariable=self.metrics, wraplength=450).pack(anchor="w")
        ttk.Label(panel, textvariable=self.notice, wraplength=450, foreground="#933b26").pack(anchor="w", pady=(5, 0))
        self.legend = ttk.Label(panel)
        self.legend.pack(anchor="w", pady=(8, 0))
        root.bind("<space>", lambda _: self.pause() if self.session.status == "running" else self.start())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()
        root.after(10, self.tick)

    def save_fault(self, event=None):
        if self.job is not None:
            self.notice.set("正在加载，请稍后再按 F8")
            return
        try:
            folder = self.faults.save(self.current_map)
            self.notice.set(f"已保存到 runs/faults/{folder.name}")
        except Exception as error:
            self.notice.set(f"故障记录保存失败：{error}")

    def draw_map(self):
        s = self.session
        if s.layout is None:
            self.view = MapView(s.scene.map, (458, 265))
        else:
            self.view = MapView.preview(s.scene.map, (458, 226), s.layout,
                                        s.scene.boxes, s.navigator.proposal.routes)
        self.map.configure(width=self.view.size[0], height=self.view.size[1])
        self.map_image = ImageTk.PhotoImage(self.view.background)
        self.map.delete("all")
        self.map.create_image(0, 0, anchor="nw", image=self.map_image)

    def edit_layout(self):
        if self.job is None:
            from .layout_editor import LayoutEditor
            self.pause()
            LayoutEditor(self.root, self.session, self.apply_layout)

    def apply_layout(self, layout, *, live=False):
        if self.job is not None:
            return
        s = self.session
        s.stop()
        self.loading_map = self.current_map
        self.map_picker.configure(state="disabled")
        self.submit(s.change_obstacles if live else s.reconfigure, layout)
        self.status.set("正在更新碰撞模型并重新规划…")

    def show_routes(self):
        s = self.session
        self.open_button.configure(state="disabled" if s.layout else "normal")
        self.preview_labels["goal"].configure(text="终点视角" if s.layout else "目标照片")
        self.preview_labels["subgoal"].configure(text="实时深度 · 近亮远暗" if s.layout else "当前子目标")
        for widget in self.routes:
            widget.pack_forget()
        self.photo_mode.configure(state="disabled" if s.layout is None else "normal")
        if s.layout is None:
            self.route_caption.configure(text="浅色可选目标 · 棕色障碍 · 灰色地面支持 · 深色未确认")
            return
        plan = s.navigator.proposal
        self.route_id.set(s.navigator.selected)
        line = "直线可通行" if plan.line_clear else "直线受阻"
        if s.layout_changes:
            line = "原位重规划 · " + line
        elif not plan.line_clear and s.scene.base_map.line_clear(s.layout.start[:2], s.layout.goal):
            line = "新增障碍阻断直线"
        tip = f"{line} · {plan.planning_ms:.1f} ms · {len(plan.routes)} 条可行 · 低分优先"
        self.route_caption.configure(text=f"无法规划 · {plan.reason}" if plan.reason else tip)
        for i, route in enumerate(plan.routes):
            text = (f"{i+1}   长度 {route.length_m:.2f} m    中心间距 {route.clearance_m:.2f} m"
                    f"    评分 {route.score:.2f}" + ("   推荐" if i == 0 else ""))
            self.routes[i].configure(text=text)
            self.routes[i].pack(anchor="w")

    def choose_route(self):
        s = self.session
        just_changed = (s.status == "paused" and s.layout_changes
                        and s.layout_changes[-1]["at_s"] == s.step_index*s.control_period)
        if self.job is not None or (s.status != "ready" and not just_changed):
            self.route_id.set(s.navigator.selected)
            self.notice.set("请重置起点后再切换路线。")
            return
        s.navigator.selected = self.route_id.get()
        if just_changed:
            s.navigator.follow(s.navigator.proposal.routes[s.navigator.selected])
        self.draw_pending = True

    def switch_map(self, _event):
        name = self.map_choice.get()
        if self.job is not None or name == self.current_map:
            self.map_choice.set(self.current_map)
            return
        self.session.stop()
        self.loading_map = name
        self.map_picker.configure(state="disabled")
        self.notice.set("")
        self.status.set(f"正在加载 {name}，首次使用需要生成地图缓存…")
        self.job = self.worker.submit(self.open_map, name)

    def open_map(self, name):
        if name in COURSE_MAPS:
            path = prepare_course_map(name)
        else:
            path = self.initial_config if name == self.initial_map else DEFAULT_CONFIG
        return self.load_map(path)

    def pick(self, event):
        if self.job is not None:
            return
        xy = self.view.xy((event.x, event.y))
        if self.session.layout is None:
            self.submit(self.session.select_point, xy)
        else:
            self.apply_layout(replace(self.session.layout, goal=xy))

    def open_goal(self):
        if self.job is not None:
            return
        path = filedialog.askopenfilename(title="选择目标照片", filetypes=[("图像", "*.png *.jpg *.jpeg")])
        if path:
            try:
                self.session.select_goal(*load_goal(path, fallback_fov=self.session.config["camera"]["horizontal_fov_deg"]))
                self.notice.set("")
                self.draw()
            except (OSError, ValueError) as error:
                self.notice.set(str(error))

    def submit(self, action, *args):
        if self.job is not None:
            return
        self.notice.set("")
        self.status.set("正在处理目标或准备仿真…")
        self.job = self.worker.submit(action, *args)

    def start(self):
        self.submit(self.session.begin)

    def pause(self):
        if self.job is None:
            self.session.stop()
            self.draw_pending = True

    def reset(self):
        self.submit(self.session.reset)

    def rotate(self, event):
        if self.drag is None:
            return
        x, y = self.drag
        camera = self.scene_view.camera
        camera.azimuth += .4*(event.x-x)
        camera.elevation = np.clip(camera.elevation-.4*(event.y-y), -85, 5)
        self.drag = (event.x, event.y)
        self.refresh_view()

    def zoom(self, factor):
        camera = self.scene_view.camera
        camera.distance = float(np.clip(camera.distance*factor, .8, 22.))
        self.refresh_view()

    def refresh_view(self):
        self.draw_pending = True

    def put_image(self, key, widget, rgb, size=None):
        image = Image.fromarray(rgb)
        if size:
            image.thumbnail(size, Image.Resampling.BILINEAR)
        self.images[key] = ImageTk.PhotoImage(image)
        widget.configure(image=self.images[key])

    def draw(self):
        s = self.session
        target = s.goal_marker if s.goal_marker is not None else getattr(s.navigator.goal, "image_position_xy", None)
        self.put_image("world", self.world, self.scene_view.render(show_ceiling=self.show_ceiling.get()))
        self.map.delete("live")
        def line(points, color, width=2, dash=()):
            if points is not None and len(points) > 1:
                xy = [v for point in points for v in self.view.pixel(point)]
                self.map.create_line(*xy, fill=color, width=width, dash=dash, tags="live")
        def dot(point, color, radius):
            if point is None:
                return
            x, y = self.view.pixel(point)
            self.map.create_oval(x-radius, y-radius, x+radius, y+radius, fill=color, outline="", tags="live")
        if s.layout is None:
            line(s.navigator.route, "#e39c22")
            self.legend.configure(text="蓝线为实际轨迹，橙线为规划路线，绿点为当前子目标。")
        else:
            routes, selected = s.navigator.proposal.routes, s.navigator.selected
            for i, route in enumerate(routes):
                if i != selected:
                    line(route.points, COLORS[i], dash=(6, 3))
            if routes:
                line(routes[selected].points, COLORS[selected], width=4)
            dot(s.layout.start, "#15394a", 5)
            self.legend.configure(text="橙色为新增障碍，粗线为选中路线，蓝线为实际轨迹。\n点击栅格可更换终点。")
        line(s.trace, ACTUAL)
        dot(target, "#e44b46", 5)
        if s.navigator.subgoal_rgb is not None or (s.layout and s.navigator.guide.target is not None):
            dot(s.navigator.guide.target, "#02a977", 4)
        dot(s.plant.xyyaw, "#2478e0", 6)
        third = s.frame.depth_m if s.layout else s.navigator.subgoal_rgb
        for key, rgb in (("goal", s.goal_rgb), ("rgb", s.frame.rgb), ("subgoal", third)):
            if key in self.preview_rgb and self.preview_rgb[key] is rgb:
                continue
            self.preview_rgb[key] = rgb
            if rgb is None:
                rgb = np.full((150, 200, 3), [33, 47, 62], np.uint8)
            elif rgb.ndim == 2:
                rgb = np.where(s.frame.valid, 255-50*np.clip(rgb, 0, 5), 0).astype(np.uint8)
            self.put_image(key, self.previews[key], rgb, (200, 150))
        ready = "请选择目标图或点击地图" if s.goal_rgb is None else "目标已选，点击开始"
        if s.layout is not None:
            ready = "无安全路线，请编辑布局" if s.navigator.proposal.reason else "布局已加载，选择路线后开始"
        labels = dict(ready=ready, paused="已暂停", running="正在实时导航",
                      braking="到达目标附近，停车中", reached="到达目标附近并停车", failed="任务中止")
        estimated, actual = s.goal_distances
        status = labels[s.status]
        if s.status == "braking" and s.reason:
            status = "无可行路径，停车中"
        if s.status == "reached" and actual > s.navigator.stopping_radius:
            status = "定位认为已到达，实际位置偏离目标"
        issue = s.reason or (s.visual_issue if s.status == "running" else None)
        self.status.set(status + (f" · {issue}" if issue else ""))
        vx, wz = s.command
        distances = "" if estimated is None else f"\n目标剩余　估计 {estimated:.2f} m / 实际 {actual:.2f} m"
        counts = s.visual_counts
        visual = f"\n视觉定位　接受 {counts['accepted']} / 未匹配 {counts['no_match']} / 拒绝 {counts['rejected']}"
        motion = ""
        if s.layout is not None:
            motion = (f"\n避障检查　接触 {'有' if s.plant.contact else '无'}"
                      f" / 跌倒 {'有' if s.plant.fallen else '无'}"
                      f" / 途中改图 {len(s.layout_changes)} 次 / 安全重规划 {s.navigator.replans} 次")
        if s.motion is not None:
            modes = dict(passage="窄道对准", reverse="沿原路后退", settle="等待站稳", detour="绕行障碍",
                         normal="常速策略", cruise="直道加速", stop="卡滞停车",
                         scan="转向观察", replan="重新规划", retry="尝试通行", blocked="等待安全动作")
            mode = modes[s.motion.mode] if s.status == "running" else "待命"
            if s.status == "running":
                mode = {"stop": "前方障碍停车", "missing": "深度不足停车", "hold": "等待确认",
                        "slow": "前方障碍减速", "pivot": "避障原地转向"}.get(s.motion.depth_state, mode)
            motion = f"\n运动控制　{mode}　尝试 {s.motion.attempts} 次　恢复移动 {s.motion.resumed} 次"
        self.metrics.set(
            f"仿真 {s.step_index*s.control_period:.1f} s　速度指令 {vx:.2f} m/s / {wz:.2f} rad/s"
            + distances + visual + motion)
        self.draw_pending = False

    def tick(self):
        if self.closed:
            return
        now = time.monotonic()
        if self.job is not None and self.job.done():
            try:
                result = self.job.result()
                if self.loading_map is not None:
                    self.scene_view = self.scene_view.replace(result)
                    self.session = result
                    self.faults = FaultRecorder(result)
                    self.current_map = self.loading_map
                    self.drag = None
                    self.draw_map()
                    self.show_routes()
                elif self.session.layout is not None:
                    self.draw_map()
                    self.show_routes()
            except (ValueError, RuntimeError, OSError, KeyError, BadZipFile) as error:
                self.notice.set(str(error))
            finally:
                if self.loading_map is not None:
                    self.map_choice.set(self.current_map)
                    self.map_picker.configure(state="readonly")
                    self.loading_map = None
                self.job = None
            self.next_tick = now
            self.last_draw = 0.
            self.draw_pending = True
        if self.job is None:
            if now >= self.next_tick and self.session.status in ("running", "braking"):
                period = self.session.control_period
                # Catch up several control ticks after a slow draw. The physics
                # still integrates every tick, with a bounded amount of work
                # before returning to the Tk event loop.
                ticks = min(4, 1+int((now-self.next_tick)/period))
                try:
                    for _ in range(ticks):
                        previous = getattr(self.session.navigator, "proposal", None)
                        self.session.tick()
                        if previous is not getattr(self.session.navigator, "proposal", None):
                            self.draw_map()
                            self.show_routes()
                        self.faults.record()
                        if self.session.status not in ("running", "braking"):
                            break
                except (ValueError, RuntimeError) as error:
                    self.session.finish("failed", str(error))
                self.next_tick = max(self.next_tick + ticks*period, now)
                self.draw_pending = True
            if self.draw_pending and now-self.last_draw >= .10:
                self.draw()
                self.last_draw = now
        self.root.after(5, self.tick)

    def close(self):
        self.closed = True
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.session.stop()
        self.scene_view.close()
        self.root.destroy()


def run(session, *, autostart=False, load_map, initial_map, initial_config):
    root = tk.Tk()
    application = Application(root, session, load_map=load_map,
                              initial_map=initial_map, initial_config=initial_config)
    if autostart:
        root.after(250, application.start)
    root.mainloop()
