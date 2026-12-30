"""Record real control ticks, third-person MuJoCo and the selected path side by side."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .map_selection import COURSE_MAPS
from .route_view import ACTUAL, COLORS, MapView, font
from .scene_view import SceneView

_CJK = next((p for p in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                         "C:/Windows/Fonts/msyh.ttc") if Path(p).is_file()), None)
_INK = "#153144"
_MUTED = "#415d70"


@lru_cache(maxsize=16)
def _type(size, bold=False):
    return ImageFont.truetype(_CJK, size) if _CJK else font(size, bold)


def _label(draw, xy, text, size=21, color=_INK, bold=False):
    draw.text(xy, text, font=_type(size, bold), fill=color, anchor="lm")


class Recorder:
    def __init__(self, session, path):
        self.scene = SceneView(session, width=864, height=562)
        self.stride = max(1, round(1 / (15 * session.control_period)))
        self.fps = 1 / (self.stride * session.control_period)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, (1440, 810))
        if not self.writer.isOpened():
            self.scene.close()
            raise OSError(f"could not open video writer at {path}")
        self.plan = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.writer.release()
        self.scene.close()

    def _backdrop(self, s):
        nav = s.navigator
        self.plan = nav.proposal
        self.template = Image.new("RGB", (1440, 810), "#f5f8fb")
        draw = ImageDraw.Draw(self.template)
        draw.rectangle((0, 0, 1440, 76), fill="#112b3c")
        title = "多候选路径规划与绕障" if _CJK else "Route selection and navigation"
        _label(draw, (32, 38), "Go2    /    "+title, 30, "white", True)
        key = Path(s.config["prepared"]).name
        names = {k: name for name, (k, _) in COURSE_MAPS.items()}
        names["test2_corridor"] = "原走廊"
        _label(draw, (605, 38), names.get(key, key)[:16] if _CJK else key[:16], 22, "#b5e7df")
        _label(draw, (910, 38), "3DGS     +     MuJoCo", 23, "#b5e7df")
        self.view = MapView.preview(s.scene.map, (480, 300), s.layout, s.scene.boxes, self.plan.routes)
        self.offset = np.array([1168, 249]) - np.array(self.view.size)//2
        draw.rectangle((928, 99, 1408, 399), fill="#212f3e")
        self.template.paste(self.view.background, tuple(self.offset))
        columns = (937, 1001, 1110, 1248)
        if self.plan.routes:
            headers = ("路线", "长度 (m)", "中心间距 (m)", "评分") if _CJK else ("ID", "Length (m)", "Gap (m)", "Score")
            for x, title in zip(columns, headers):
                _label(draw, (x, 466), title, 18, _MUTED)
        else:
            _label(draw, (928, 499), "没有安全路线" if _CJK else "No safe route", 27, "#aa332b", True)
            _label(draw, (928, 545), self.plan.reason if _CJK else "Stopped after replanning", 21)
            _label(draw, (928, 588), "已取消原路线并制动" if _CJK else "Previous path cancelled", 21, _MUTED)
        for i in reversed(range(len(self.plan.routes))):
            candidate = self.plan.routes[i]
            selected = i == nav.selected
            draw.line([self.pixel(p) for p in candidate.points], fill=COLORS[i], width=5 if selected else 2)
            y = 507 + i*49
            draw.rectangle((928, y-15, 934, y+15), fill=COLORS[i])
            values = (str(i+1), f"{candidate.length_m:.2f}", f"{candidate.clearance_m:.2f}",
                      f"{candidate.score:.2f}")
            for x, value in zip(columns, values):
                _label(draw, (x+6, y), value, 22, COLORS[i], True)
            if selected:
                _label(draw, (1335, y), "执行" if _CJK else "RUN", 20, COLORS[i], True)
        for point, name in ((s.layout.start, "S"), (s.layout.goal, "G")):
            x, y = self.pixel(point)
            draw.ellipse((x-11, y-11, x+11, y+11), fill=_INK)
            draw.text((x, y), name, anchor="mm", fill="white", font=_type(15, True))
        state = ("直线可通行" if self.plan.line_clear else "直线受阻") if _CJK else (
            "Direct path clear" if self.plan.line_clear else "Direct path blocked")
        _label(draw, (928, 429), f"{state}    /    {self.plan.planning_ms:.1f} ms", 22, _INK, True)
        note = "蓝线为实际轨迹，橙色为新增障碍" + ("，低分优先" if self.plan.routes else "")
        _label(draw, (928, 649), note if _CJK else
               "Blue: measured track     Orange: added boxes", 18, _MUTED)
        draw.line((32, 686, 1408, 686), fill="#ccd7df", width=2)
        x, y, yaw = s.layout.start
        gx, gy = s.layout.goal
        _label(draw, (32, 722), ("起点" if _CJK else "Start")+f"   ({x:.2f}, {y:.2f})   /   {np.degrees(yaw):.1f}°",
               21, _MUTED)
        _label(draw, (32, 767), ("终点" if _CJK else "Goal")+f"   ({gx:.2f}, {gy:.2f}) m", 21, _MUTED)
        _label(draw, (496, 722), ("新增障碍" if _CJK else "Boxes")+f"    {len(s.layout.obstacles)}", 21, _MUTED)
        _label(draw, (496, 767), ("验收半径" if _CJK else "Radius")+f"    {nav.stopping_radius:.2f} m", 21, _MUTED)

    def pixel(self, point):
        return tuple(self.offset + self.view.pixel(point))

    def capture(self, s, result=None):
        if result is None and s.step_index % self.stride:
            return
        changed = self.scene.plant is not s.plant
        if changed:
            self.scene = self.scene.replace(s)
        if self.plan is not s.navigator.proposal:
            self._backdrop(s)
        canvas = self.template.copy()
        canvas.paste(Image.fromarray(self.scene.follow()), (32, 99))
        draw = ImageDraw.Draw(canvas)
        _label(draw, (1272, 38), f"{s.step_index * s.control_period:5.1f} s", 26, "white", True)
        if len(s.trace) > 1:
            draw.line([self.pixel(p) for p in s.trace], fill=ACTUAL, width=3)
        x, y = self.pixel(s.plant.xyyaw)
        draw.ellipse((x-6, y-6, x+6, y+6), fill=ACTUAL, outline="white", width=2)
        remaining = s.goal_distances[1]
        status = result["status"] if result else s.status
        label = {"running": "导航中", "braking": "制动中", "reached": "已到达", "failed": "未到达"}
        _label(draw, (928, 722), label.get(status, status) if _CJK else status.upper(),
               25, "#a42a23" if status == "failed" else COLORS[0], True)
        _label(draw, (1100, 722), ("距终点" if _CJK else "Remaining")+f"    {remaining:.3f} m", 22)
        touch = ("有接触" if s.plant.contact else "无接触") if _CJK else f"Contact {s.plant.contact}"
        fall = ("跌倒" if s.plant.fallen else "未跌倒") if _CJK else f"Fallen {s.plant.fallen}"
        _label(draw, (928, 767), touch+"    /    "+fall, 21, _MUTED)
        if changed:
            draw.rectangle((32, 99, 896, 152), fill="#112b3c")
            message = "途中更新障碍，已从当前估计位置重新规划" if self.plan.routes else "道路已封闭，停止导航"
            _label(draw, (53, 125), message if _CJK else "Obstacle update / replanning", 22, "white")
        frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        repeat = round(self.fps * 1.6) if result or changed or not s.step_index else 1
        for _ in range(repeat):
            self.writer.write(frame)
