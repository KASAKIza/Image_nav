"""Sample real simulation states without advancing physics or the sensor RNG."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .map_selection import COURSE_MAPS
from .recording import _CJK, _INK, _MUTED, _label
from .route_view import ACTUAL, COLORS, MapView
from .scene_view import SceneView


class Snapshots:
    """One still image with synchronized third-person, camera and map views."""

    def __init__(self, session, path):
        self.path = Path(path)
        self.view = SceneView(session)
        self.rows = []
        self.distance = 0.
        plan = session.navigator.proposal
        length = plan.routes[session.navigator.selected].length_m if plan.routes else 0.
        self.marks = [length / 3, 2 * length / 3] if length else []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.view.close()

    def capture(self, s, result=None):
        changed = self.view.plant is not s.plant
        if len(s.trace) > 1:
            self.distance += np.linalg.norm(np.subtract(s.trace[-1][:2], s.trace[-2][:2]))
        milestone = self.marks and self.distance >= self.marks[0]
        if self.rows and not (changed or milestone or result):
            return
        if milestone:
            self.marks.pop(0)
        if changed:
            self.view = self.view.replace(s)
        nav, scene = s.navigator, s.scene
        # Render raw camera RGB at this exact physics tick. Calling Session.capture
        # here would advance the noisy sensors and alter the measured experiment.
        camera = scene.renderer.render(s.plant.transform @ scene.mount, s.sensors.K, *scene.size)
        rgb = scene.composite(camera).rgb
        row = Image.new("RGB", (1280, 354), "#f5f8fb")
        row.paste(Image.fromarray(self.view.follow()).resize((464, 302), Image.Resampling.LANCZOS), (32, 0))
        if s.diagnostics is not None:
            orbit = self.view.camera
            valid = (self.view.scan_alpha > .5) & np.isfinite(self.view.scan_depth) & (self.view.scan_depth > 0.)
            s.diagnostics.write("snapshot", camera_elevation_deg=orbit.elevation,
                                camera_azimuth_deg=orbit.azimuth, camera_distance_m=orbit.distance,
                                lookat_xyz=orbit.lookat.copy(), scan_coverage=float(valid.mean()),
                                initial_visibility=self.view.initial_visibility,
                                robot_visibility=self.view.visible_fraction, layout_changed=changed)
        row.paste(Image.fromarray(rgb).resize((400, 300), Image.Resampling.LANCZOS), (511, 1))
        view = MapView.preview(scene.map, (320, 300), s.layout, scene.boxes, nav.proposal.routes)
        draw = ImageDraw.Draw(view.background)
        if nav.proposal.routes:
            route = nav.proposal.routes[nav.selected]
            draw.line([view.pixel(p) for p in route.points], fill=COLORS[nav.selected], width=4)
        if len(s.trace) > 1:
            draw.line([view.pixel(p) for p in s.trace], fill=ACTUAL, width=3)
        for point, color in ((s.layout.start, _INK), (s.goal_marker, "#bf4337"), (s.plant.xyyaw, ACTUAL)):
            x, y = view.pixel(point)
            draw.ellipse((x-5, y-5, x+5, y+5), fill=color, outline="white")
        row.paste(view.background, (1087-view.size[0]//2, 151-view.size[1]//2))
        draw = ImageDraw.Draw(row)
        x, y, yaw = s.plant.xyyaw
        time = s.step_index*s.control_period
        if result:
            title = ("已到达" if result["status"] == "reached" else "未到达") if _CJK else result["status"]
        elif changed:
            title = ("更新障碍并重规划" if nav.proposal.routes else "道路封闭，开始制动") if _CJK else "Obstacle change"
        elif not self.rows:
            title = "起步" if _CJK else "Start"
        else:
            title = "行进中" if _CJK else "Moving"
        _label(draw, (32, 325), f"{time:5.1f} s    /    {title}", 20, _INK, True)
        _label(draw, (511, 325), f"XY   ({x:.2f}, {y:.2f}) m     /     {np.degrees(yaw):.1f}°", 18, _MUTED)
        remaining = s.goal_distances[1]
        if remaining is not None:
            text = "实际剩余" if _CJK else "Remaining"
            _label(draw, (928, 325), f"{text}   {remaining:.3f} m", 18, _MUTED)
        self.rows.append(row)
        if result:
            self.save(s, result)

    def save(self, s, result):
        height = 202 + 354*len(self.rows)
        sheet = Image.new("RGB", (1280, height), "#f5f8fb")
        draw = ImageDraw.Draw(sheet)
        key = Path(s.config["prepared"]).name
        names = {k: name for name, (k, _) in COURSE_MAPS.items()}
        name = names.get(key, "原走廊" if key == "test2_corridor" else key) if _CJK else key
        _label(draw, (32, 38), f"Go2    /    {name}    /    {s.options.strategy} · {s.options.planner}", 27, _INK, True)
        for x, caption in ((32, "MuJoCo 与 3DGS 合成视图" if _CJK else "MuJoCo + 3DGS"),
                           (511, "机载相机渲染" if _CJK else "Camera RGB"),
                           (928, "规划与实测轨迹（蓝）" if _CJK else "Plan and measured path")):
            _label(draw, (x, 87), caption, 19, _MUTED)
        for i, row in enumerate(self.rows):
            sheet.paste(row, (0, 115+354*i))
        draw.line((32, height-76, 1248, height-76), fill="#cad7e1")
        radius = result["arrival_radius_m"]
        if _CJK:
            footer = (f"验收半径 {radius:.2f} m      重规划 {result['replans']} 次      "
                      f"{'发生碰撞' if result['contact'] else '无碰撞'}      "
                      f"{'已跌倒' if result['fallen'] else '未跌倒'}      "
                      f"机身倾角 RMS {result['rms_tilt_deg']:.2f}°      峰值 {result['peak_tilt_deg']:.2f}°")
        else:
            footer = (f"Radius {radius:.2f} m     Replans {result['replans']}     Contact {result['contact']}     "
                      f"Fall {result['fallen']}     RMS tilt {result['rms_tilt_deg']:.2f}°")
        _label(draw, (32, height-41), footer, 20, _INK)
        with self.path.open("xb") as output:
            sheet.save(output, format="PNG")
