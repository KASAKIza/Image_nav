"""Desktop controls, a scanned third-person view and navigation previews."""
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk

from ..configuration import DEFAULT_CONFIG
from .fault_snapshot import FaultRecorder
from .layout_editor import LayoutEditor, TOOLS
from .layout_overlay import marker
from .map_selection import COURSE_MAPS, prepare_course_map
from .route_view import ACTUAL, COLORS, MapView
from .scene_view import SceneView
from .strategy import NavigationOptions, PLANNERS, STRATEGIES


class Application:
    def __init__(self, root, session, *, load_map, initial_map, initial_config):
        self.root, self.session = root, session
        self.faults = FaultRecorder(session)
        self.load_map = load_map
        self.initial_config = initial_config
        self.initial_map = self.current_map = initial_map
        self.loading_map = None
        root.title("Go2 导航实验室 · 3DGS 与 MuJoCo")
        root.configure(background="#f4f7fa")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background="#f4f7fa", foreground="#193247", font=("sans", 10))
        style.configure("Title.TLabel", font=("sans", 12, "bold"))
        style.configure("Hint.TLabel", foreground="#4b6376")
        style.configure("Tool.TButton", padding=(8, 6), width=0)
        style.configure("On.Tool.TButton", foreground="white", background="#0c6e65", bordercolor="#0c6e65")
        style.map("On.Tool.TButton", background=[("active", "#09554e")])
        style.configure("TButton", padding=(8, 5), background="#ffffff", bordercolor="#cad5de", width=8)
        style.map("TButton", background=[("active", "#dfebf2")])
        style.configure("Start.TButton", background="#087c72", foreground="white", width=12)
        style.map("Start.TButton", background=[("active", "#06665d")])
        self.scene_view = SceneView(session)
        self.show_ceiling = tk.BooleanVar(value=False)
        self.auto_camera = tk.BooleanVar(value=True)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.closed = False
        self.last_draw = 0.
        self.next_tick = time.monotonic()
        self.draw_pending = True
        self.drag = None
        self.editor = None
        self.images = {}
        self.preview_rgb = {}

        container = self.container = ttk.Frame(root, padding=16)
        container.pack(expand=True)
        left = self.left = ttk.Frame(container)
        left.grid(row=0, column=0, sticky="n")
        tools = ttk.Frame(left)
        tools.pack(fill="x", pady=(0, 9))
        ttk.Label(tools, text="Go2   /   3DGS", style="Title.TLabel").pack(side="left", padx=(0, 14))
        self.tool_buttons = {}
        for key, label in TOOLS:
            button = ttk.Button(tools, text=label, style="Tool.TButton", command=lambda k=key: self.edit_layout(k))
            button.pack(side="left", padx=2)
            self.tool_buttons[key] = button
        self.world = tk.Canvas(left, width=self.scene_view.width, height=self.scene_view.height,
                               highlightthickness=0, background="#152a38")
        self.world.pack(pady=(0, 4))
        self.world_image = self.world.create_image(0, 0, anchor="nw")
        view_controls = self.view_controls = ttk.Frame(left)
        view_controls.pack(fill="x")
        ttk.Label(view_controls, text="拖动旋转 · 滚轮缩放").pack(side="left")
        ttk.Checkbutton(view_controls, text="自动避开遮挡", variable=self.auto_camera,
                        command=self.refresh_view).pack(side="left", padx=12)
        ttk.Checkbutton(view_controls, text="显示完整扫描（含天花板）", variable=self.show_ceiling,
                        command=self.refresh_view).pack(side="right")
        self.world.bind("<ButtonPress-1>", self.world_press)
        self.world.bind("<B1-Motion>", lambda e: self.editor.motion(e) if self.editor else self.rotate(e))
        self.world.bind("<ButtonRelease-1>", lambda e: self.editor.release(e) if self.editor else self.end_rotate(e))
        self.world.bind("<ButtonPress-3>", self.begin_rotate)
        self.world.bind("<B3-Motion>", self.rotate)
        self.world.bind("<ButtonRelease-3>", self.end_rotate)
        self.world.bind("<Button-4>", lambda _: self.zoom(.9))
        self.world.bind("<Button-5>", lambda _: self.zoom(1.1))
        self.world.bind("<MouseWheel>", lambda event: self.zoom(.9 if event.delta > 0 else 1.1))

        panel = self.panel = ttk.Frame(container, padding=(18, 0, 0, 0))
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
        ttk.Button(map_controls, text="布局示例", command=self.edit_layout).pack(side="left", padx=4)
        ttk.Button(map_controls, text="故障 (F8)", command=self.save_fault).pack(side="left", padx=4)
        root.bind("<F8>", self.save_fault)
        self.map_picker.bind("<<ComboboxSelected>>", self.switch_map)
        choices = ttk.Frame(panel)
        choices.pack(fill="x", pady=(10, 0))
        self.pickers = {}
        fields = (("strategy", "导航策略", STRATEGIES, 22),
                  ("planner", "全局规划", PLANNERS, 10))
        for column, (key, title, labels, width) in enumerate(fields):
            choices.columnconfigure(column, weight=1)
            gap = (0, 8) if column < len(fields) - 1 else 0
            ttk.Label(choices, text=title).grid(row=0, column=column, sticky="w", pady=(0, 3))
            picker = ttk.Combobox(choices, values=list(labels.values()), state="readonly", width=width)
            picker.grid(row=1, column=column, sticky="ew", padx=gap)
            picker.bind("<<ComboboxSelected>>", self.choose_navigation)
            self.pickers[key] = (picker, labels)
        self.sync_choices()
        self.goal_caption = ttk.Label(panel, style="Hint.TLabel")
        self.goal_caption.pack(anchor="w", pady=(9, 0))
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
        self.open_button = ttk.Button(buttons, text="选目标照片", command=self.open_goal)
        self.open_button.pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text="开始 / 继续", command=self.start, style="Start.TButton").pack(side="left")
        for label, command in (("暂停", self.pause), ("重置起点", self.reset)):
            ttk.Button(buttons, text=label, command=command).pack(side="left", padx=(5, 0))
        previews = self.previews_frame = ttk.Frame(left)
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
        root.bind("<space>", self.toggle_run)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.draw()
        self.tick_job = root.after(10, self.tick)
        self.autostart_job = None

    def save_fault(self, event=None):
        if self.editor:
            return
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

    def edit_layout(self, tool="select"):
        if self.job is not None:
            return
        if self.editor is None:
            self.pause()
            self.drag = None
            self.panel.grid_remove()
            self.view_controls.pack_forget()
            self.previews_frame.pack_forget()
            self.editor = LayoutEditor(self)
        self.editor.set_tool(tool)
        return self.editor

    def finish_edit(self):
        self.editor = None
        self.drag = None
        self.panel.grid()
        self.view_controls.pack(fill="x")
        self.previews_frame.pack(pady=(12, 0))
        self.world.configure(cursor="")
        self.world.delete("overlay")
        for button in self.tool_buttons.values():
            button.configure(style="Tool.TButton")
        self.draw_pending = True

    def toggle_run(self, event):
        if self.editor is None and not isinstance(event.widget, ttk.Button):
            self.pause() if self.session.status == "running" else self.start()

    def sync_choices(self):
        for key, (picker, labels) in self.pickers.items():
            picker.set(labels[getattr(self.session.options, key)])

    def choose_navigation(self, _event=None):
        if self.job is not None:
            self.sync_choices()
            return
        if self.session.status in ("running", "paused", "braking"):
            self.sync_choices()
            self.notice.set("请先重置起点再切换导航策略，终点和障碍物会保留。")
            return
        options = NavigationOptions(**{key: list(labels)[picker.current()]
                                       for key, (picker, labels) in self.pickers.items()})
        if options != self.session.options:
            self.apply_layout(self.session.layout, options=options, photo=self.session.photo)

    def apply_layout(self, layout, *, live=False, options=None, photo=None):
        if self.job is not None:
            return
        s = self.session
        s.stop()
        self.loading_map = self.current_map
        self.map_picker.configure(state="disabled")
        if live:
            self.submit(s.change_obstacles, layout)
        else:
            self.submit(s.reconfigure, layout, options, photo)
        self.status.set("正在加载导航策略并规划路线…" if options else "正在更新布局并规划路线…")

    def show_routes(self):
        s = self.session
        if s.layout is None:
            self.goal_caption.configure(text="点击浅色区域设置终点，或选择目标照片")
        else:
            source = "照片匹配终点" if s.photo else "坐标终点"
            x, y = s.layout.goal
            self.goal_caption.configure(text=f"{source}  ({x:.2f}, {y:.2f}) m    ·    点击浅色区域更换终点")
        self.preview_labels["goal"].configure(text="目标照片" if s.photo else "终点视角")
        self.preview_labels["subgoal"].configure(text="当前子目标" if s.options.temporal else "实时深度 · 近亮远暗")
        for widget in self.routes:
            widget.pack_forget()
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
        method = "单路线规划" if s.options.planner == "single" else f"{len(plan.routes)} 条可行 · 低分优先"
        tip = f"{line} · {plan.planning_ms:.1f} ms · {method}"
        self.route_caption.configure(text=f"无法规划 · {plan.reason}" if plan.reason else tip)
        for i, route in enumerate(plan.routes):
            text = (f"{i+1}   长 {route.length_m:.2f} m   间距 {route.clearance_m:.3f} m"
                    f"   转角 {route.turn_rad:.2f} rad")
            if s.options.planner == "multi":
                text += f"   评分 {route.score:.3f}" + ("   推荐" if i == 0 else "")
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
        return self.load_map(path, self.session.options)

    def pick(self, event):
        if self.job is not None:
            return
        xy = self.view.xy((event.x, event.y))
        self.edit_layout("goal").set_goal(xy)

    def open_goal(self):
        if self.job is not None:
            return
        self.edit_layout("goal").pick_photo()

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

    def world_press(self, event):
        if self.editor:
            self.editor.press(event)
        else:
            self.begin_rotate(event)

    def begin_rotate(self, event):
        if self.job is None and (self.editor is None or not self.editor.busy):
            self.drag = (event.x, event.y)

    def end_rotate(self, event):
        self.drag = None

    def rotate(self, event):
        if self.drag is None:
            return
        x, y = self.drag
        camera = self.scene_view.camera
        if not self.editor:
            self.auto_camera.set(False)
        camera.azimuth += .4*(event.x-x)
        camera.elevation = np.clip(camera.elevation-.4*(event.y-y), -85, 5)
        self.drag = (event.x, event.y)
        self.refresh_view()

    def zoom(self, factor):
        if self.job is not None or (self.editor is not None and self.editor.busy):
            return
        camera = self.scene_view.camera
        camera.distance = float(np.clip(camera.distance*factor, .8, 100. if self.editor else 22.))
        self.refresh_view()

    def refresh_view(self):
        if self.editor:
            self.editor.redraw_world = True
        else:
            self.draw_pending = True

    def put_world(self, rgb):
        self.images["world"] = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.world.itemconfigure(self.world_image, image=self.images["world"])
        self.world.delete("overlay")

    def put_image(self, key, widget, rgb, size=None):
        image = Image.fromarray(rgb)
        if size:
            image.thumbnail(size, Image.Resampling.BILINEAR)
        self.images[key] = ImageTk.PhotoImage(image)
        widget.configure(image=self.images[key])

    def draw(self):
        s = self.session
        target = s.goal_marker if s.goal_marker is not None else getattr(s.navigator.goal, "image_position_xy", None)
        self.put_world(self.scene_view.follow(show_ceiling=self.show_ceiling.get(),
                                              avoid_occlusion=self.auto_camera.get()))
        if target is not None and np.linalg.norm(s.plant.xyyaw[:2] - target) > .45:
            marker(self.world, self.scene_view.pixel(target))
        if s.layout and s.layout.look_at is not None:
            marker(self.world, self.scene_view.pixel(s.layout.look_at), landmark=True)
        self.map.delete("live", "overlay")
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
            scoring = ("评分 = 长度 + 0.12 × 累计转角 + 0.30 / 中心间距\n"
                       if s.options.planner == "multi" else "")
            self.legend.configure(text=scoring + "橙色为新增障碍，粗线为选中路线，蓝线为实际轨迹。\n"
                                       "选择左上方工具，可在实景或俯视图中摆放。")
            if s.layout.look_at is not None:
                marker(self.map, self.view.pixel(s.layout.look_at), landmark=True)
        line(s.trace, ACTUAL)
        if target is not None:
            x, y = self.view.pixel(target)
            if y >= 33 and x < self.view.size[0]-19:
                marker(self.map, (x, y))
            else:
                dot(target, "#c23750", 6)
        if s.navigator.subgoal_rgb is not None or (s.layout and s.navigator.guide.target is not None):
            dot(s.navigator.guide.target, "#02a977", 4)
        dot(s.plant.xyyaw, "#2478e0", 6)
        third = s.navigator.subgoal_rgb if s.options.temporal else s.frame.depth_m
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
            ready = ("无法规划，请检查起点和终点" if s.navigator.proposal.reason
                     else "终点已确定，可切换策略或开始导航")
            if s.navigator.tracker.x is None:
                ready = "首帧未能定位，请让相机朝向纹理清晰的区域"
        labels = dict(ready=ready, paused="已暂停", running="正在实时导航",
                      braking="到达目标附近，停车中", reached="到达目标附近并停车", failed="任务中止")
        estimated, actual = s.goal_distances
        status = labels[s.status]
        if s.status == "braking" and s.reason:
            status = "无可行路径，停车中"
        if s.status == "reached" and actual > s.navigator.stopping_radius:
            status = "定位认为已到达，实际位置偏离目标"
        issue = s.reason or (s.visual_issue if s.status == "running" else None)
        issue = {"estimated_arrival_outside_goal": "停车后实际位置超出验收半径",
                 "obstacle_contact": "机身接触障碍物",
                 "time_limit": "达到仿真时间上限",
                 "safety check blocked motion after two replans": "两次重规划后仍无安全动作",
                 "no safe route": "没有可安全执行的路线"}.get(issue, issue)
        self.status.set(status + (f" · {issue}" if issue else ""))
        vx, wz = s.command
        distances = "" if estimated is None else (
            f"\n距终点　估计 {estimated:.3f} m / 实际 {actual:.3f} m / 验收 ≤ {s.navigator.stopping_radius:.2f} m")
        counts = s.visual_counts
        visual = f"\n视觉定位　接受 {counts['accepted']} / 未匹配 {counts['no_match']} / 拒绝 {counts['rejected']}"
        motion = ""
        if s.layout is not None:
            motion = (f"\n避障检查　接触 {'有' if s.plant.contact else '无'}"
                      f" / 跌倒 {'有' if s.plant.fallen else '无'}"
                      f" / 改图 {len(s.layout_changes)} 次 / 重规划 "
                      f"{s.navigator.replans+s.navigator.recovery_replans+len(s.layout_changes)} 次")
        if s.motion is not None:
            modes = dict(passage="窄道对准", reverse="沿原路后退", settle="等待站稳", detour="绕行障碍",
                         normal="常速策略", cruise="直道加速", stop="卡滞停车",
                         scan="转向观察", replan="重新规划", retry="尝试通行", probe="确认前方通道",
                         blocked="等待安全动作")
            mode = modes[s.motion.mode] if s.status == "running" else "待命"
            if s.status == "running":
                mode = {"stop": "前方障碍停车", "missing": "深度不足停车", "hold": "等待确认",
                        "slow": "前方障碍减速", "pivot": "避障原地转向"}.get(s.motion.depth_state, mode)
            motion += f"\n运动控制　{mode}　尝试 {s.motion.attempts} 次　恢复移动 {s.motion.resumed} 次"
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
                    self.sync_choices()
                    self.map_choice.set(self.current_map)
                    self.map_picker.configure(state="readonly")
                    self.loading_map = None
                self.job = None
            self.next_tick = now
            self.last_draw = 0.
            self.draw_pending = True
        if self.editor is not None:
            self.editor.tick(now)
        elif self.job is None:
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
            # Render the final state in the same event that ends the run.
            if self.draw_pending and (self.session.status not in ("running", "braking") or now-self.last_draw >= .10):
                self.draw()
                self.last_draw = now
        self.tick_job = self.root.after(5, self.tick)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.after_cancel(self.tick_job)
        if self.autostart_job is not None:
            self.root.after_cancel(self.autostart_job)
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.session.stop()
        self.scene_view.close()
        self.images.clear()
        self.map_image = None
        self.editor = None
        self.root.destroy()


def run(session, *, autostart=False, load_map, initial_map, initial_config):
    root = tk.Tk()
    application = Application(root, session, load_map=load_map,
                              initial_map=initial_map, initial_config=initial_config)
    if autostart:
        application.autostart_job = root.after(250, application.start)
    root.mainloop()
