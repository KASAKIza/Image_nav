"""One world-to-pixel transform for the editor, previews and measured tracks."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ("#087c72", "#7748bc", "#c04f73")
ACTUAL = "#1466d7"
BOX = "#eb7629"


def grid_image(grid):
    pixels = np.full((*grid.free.shape, 3), [33, 47, 62], np.uint8)
    pixels[grid.floor] = [146, 162, 173]
    pixels[grid.free] = [229, 238, 235]
    pixels[grid.obstacles] = [100, 80, 70]
    return Image.fromarray(pixels.transpose(1, 0, 2)[::-1])


class MapView:
    def __init__(self, grid, size, *, focus=None, viewport=None):
        low = grid.origin.copy()
        high = low + np.array(grid.free.shape) * grid.config.resolution_m
        if focus is not None:
            points = np.asarray(focus)
            low = np.maximum(low, points.min(axis=0) - .85)
            high = np.minimum(high, points.max(axis=0) + .85)
        self.scale = min(size / (high - low))
        if viewport is not None:
            center, self.scale = viewport
            half = np.array(size) / (2 * self.scale)
            low, high = center - half, center + half
        self.size = tuple(np.maximum(1, np.rint((high-low) * self.scale).astype(int)))
        self.origin = np.array([low[0], high[1]])
        self.axes = np.array([self.scale, -self.scale])
        mpp = grid.config.resolution_m
        left, bottom = (low - grid.origin) / mpp
        right, top = (high - grid.origin) / mpp
        height = grid.free.shape[1]
        self.background = grid_image(grid).transform(
            self.size, Image.Transform.EXTENT, (left, height-top, right, height-bottom),
            resample=Image.Resampling.NEAREST, fillcolor=(33, 47, 62))

    def pixel(self, point):
        return tuple((np.asarray(point)[:2] - self.origin) * self.axes)

    def xy(self, pixel):
        return tuple(self.origin + np.asarray(pixel)/self.axes)

    @classmethod
    def preview(cls, grid, size, layout, boxes, routes):
        focus = [layout.start[:2], layout.goal, *np.reshape(boxes, (-1, 2))]
        if layout.look_at is not None:
            focus.append(layout.look_at)
        for route in routes:
            focus.extend(route.points)
        view = cls(grid, size, focus=focus)
        draw = ImageDraw.Draw(view.background)
        start = routes[0].points[0] if routes else layout.start[:2]
        if not grid.line_clear(start, layout.goal):
            a = np.asarray(view.pixel(start))
            delta = view.pixel(layout.goal) - a
            length = np.linalg.norm(delta)
            for t in np.arange(0., length, 13.):
                draw.line((tuple(a + delta*t/length), tuple(a + delta*min(t+7, length)/length)),
                          fill="#65798a", width=2)
        for low, high in boxes:
            x0, y1 = view.pixel(low)
            x1, y0 = view.pixel(high)
            draw.rectangle((x0, y0, x1, y1), fill=BOX, outline="#8a3a16", width=2)
        return view


def font(size, bold=False):
    for path in (("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
                 ("arialbd.ttf" if bold else "arial.ttf")):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def comparison(grid, layout, boxes, plan, selected=0, trace=(), *, result=None, radius=None):
    """Compare selectable routes with an optional measured trajectory in map metres."""
    from pathlib import Path
    cjk = next((p for p in ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                            "C:/Windows/Fonts/msyh.ttc") if Path(p).is_file()), None)
    canvas = Image.new("RGB", (1200, 1074 if plan.routes else 948), "#f6f8fa")
    draw = ImageDraw.Draw(canvas)
    dark, muted = "#142d3c", "#445d6b"

    def label(x, y, zh, en, size=19, color=muted, bold=False, anchor="la"):
        face = ImageFont.truetype(cjk, size) if cjk else font(size, bold)
        draw.text((x, y), zh if cjk else en, fill=color, font=face, anchor=anchor)

    label(40, 23, "Go2   /   候选轨迹与执行结果" if len(trace) else "Go2   /   候选轨迹对比",
          "Go2   /   Route comparison", 30, dark, True)
    state = ("直线畅通", "Direct path clear") if plan.line_clear else ("直线受阻", "Direct path blocked")
    label(1160, 31, f"{state[0]}     |     规划 {plan.planning_ms:.1f} ms",
          f"{state[1]}     |     {plan.planning_ms:.1f} ms", 20, anchor="ra")
    view = MapView.preview(grid, (1120, 566), layout, boxes, plan.routes)
    offset = np.array([600, 363]) - np.array(view.size)//2
    draw.rectangle((40, 80, 1160, 646), fill="#212f3e")
    canvas.paste(view.background, tuple(offset))

    def pixel(point):
        return tuple(offset + view.pixel(point))

    def line(path, color, width):
        if len(path) > 1:
            draw.line([pixel(p) for p in path], fill=color, width=width, joint="curve")

    for i, route in enumerate(plan.routes):
        if i != selected:
            line(route.points, COLORS[i], 5)
        x = 40+i*380
        draw.rectangle((x, 703, x+7, 780), fill=COLORS[i])
        chosen = ("  ·  已选", "  /  selected") if i == selected else ("", "")
        label(x+19, 701, f"路线 {i+1}   {route.length_m:.2f} m{chosen[0]}",
              f"{i+1}    {route.length_m:.2f} m{chosen[1]}", 22, COLORS[i], True)
        label(x+19, 737, f"中心间距 {route.clearance_m:.3f} m    累计转角 {route.turn_rad:.2f} rad",
              f"Gap {route.clearance_m:.3f} m     Turn {route.turn_rad:.2f} rad", 16)
        label(x+19, 761, f"评分 {route.score:.3f}" + ("    推荐" if i == 0 else ""),
              f"Score {route.score:.3f}" + ("    Recommended" if i == 0 else ""), 17, dark)
        # A shared doorway can hide an entire alternative on the overlay.
        # Show each path separately in the exact same map projection.
        thumb = view.background.copy()
        pen = ImageDraw.Draw(thumb)
        pen.line([view.pixel(p) for p in route.points], fill=COLORS[i], width=12, joint="curve")
        for p, color in ((route.points[0], dark), (route.points[-1], "#ac302e")):
            u, v = view.pixel(p)
            pen.ellipse((u-12, v-12, u+12, v+12), fill=color, outline="white", width=2)
        thumb.thumbnail((356, 122), Image.Resampling.LANCZOS)
        draw.rectangle((x, 795, x+356, 917), fill="#212f3e")
        canvas.paste(thumb, (x+(356-thumb.width)//2, 795+(122-thumb.height)//2))
    if plan.routes:
        line(plan.routes[selected].points, COLORS[selected], 9)
    line(trace, ACTUAL, 4)
    if radius is not None:
        gx, gy = pixel(layout.goal)
        r = radius*view.scale
        draw.ellipse((gx-r, gy-r, gx+r, gy+r), outline="#ac302e", width=2)
    for p, name, color in ((layout.start, "S", "#123649"), (layout.goal, "G", "#ac302e")):
        x, y = pixel(p)
        draw.ellipse((x-14, y-14, x+14, y+14), fill=color, outline="white", width=2)
        draw.text((x, y), name, fill="white", font=font(16, True), anchor="mm")
    if len(trace):
        x, y = pixel(trace[-1])
        draw.ellipse((x-5, y-5, x+5, y+5), fill=ACTUAL, outline="white", width=2)
    label(40, 658, "S 起点      G 终点      橙色为新增障碍      粗线为选中路线" +
          ("      蓝线为实测轨迹" if len(trace) else ""),
          "S  Start      G  Goal      Orange  Added obstacle      Thick line  Selected route" +
          ("      Blue  Measured path" if len(trace) else ""), 17)
    scale = next((m for m in (5., 2., 1., .5, .1) if m*view.scale < 140), .1)
    left = 1160-scale*view.scale
    draw.line((left, 663, left, 670, 1160, 670, 1160, 663), fill=dark, width=2)
    label(left-12, 658, f"{scale:g} m", f"{scale:g} m", 16, dark, anchor="ra")
    if plan.reason:
        label(40, 720, f"未生成安全路线   /   {plan.reason}", "No safe route. Change the layout.",
              21, "#ab352d", True)
    else:
        label(40, 933, "评分 = 路径长度 + 0.12 × 累计转角 + 0.30 / 最小中心间距      优先选择低分路线",
              "Score = length + 0.12 × turn + 0.30 / minimum centre gap      Lower is better", 18)
    y = canvas.height - 74
    draw.line((40, y-25, 1160, y-25), fill="#ccd6de", width=2)
    if result is not None and result.get("actual_remaining_m") is not None:
        ok = result["status"] == "reached"
        distance, seconds = result["actual_remaining_m"], result["elapsed_s"]
        label(40, y, "已到达" if ok else "未到达", "Reached" if ok else "Failed",
              23, "#087c72" if ok else "#ab352d", True)
        label(210, y+3,
              f"用时 {seconds:.1f} s     实际误差 {distance:.3f} m     验收半径 {radius:.2f} m     "
              f"{'发生碰撞' if result['contact'] else '无碰撞'}     {'已跌倒' if result['fallen'] else '未跌倒'}     "
              f"重规划 {result['replans']} 次",
              f"{seconds:.1f} s     Error {distance:.3f} m     Radius {radius:.2f} m     "
              f"Contact {result['contact']}     Fall {result['fallen']}     Replans {result['replans']}", 19, dark)
    else:
        label(40, y+1, "仅显示规划结果，尚未执行仿真。" if plan.routes else "请调整起终点或障碍物后重新规划。",
              "Planning only. No measured run." if plan.routes else "Adjust start, goal or obstacles.", 19, dark)
    return canvas
