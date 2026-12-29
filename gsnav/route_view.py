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


def comparison(grid, layout, boxes, plan, selected=0, trace=()):
    """Export to PNG without display or GPU, also for unreachable cases."""
    view = MapView.preview(grid, (1120, 630), layout, boxes, plan.routes)
    canvas = Image.new("RGB", (1200, 880), "#f6f8fa")
    draw = ImageDraw.Draw(canvas)
    dark, muted = "#142d3c", "#445d6b"
    draw.text((40, 27), "Go2   /   Route comparison", fill=dark, font=font(30, True))
    state = "Direct line clear" if plan.line_clear else "Direct line blocked"
    draw.text((1160, 35), f"{state}     |     {plan.planning_ms:.1f} ms",
              fill=muted, font=font(20), anchor="ra")
    draw.rectangle((40, 90, 1160, 720), fill="#192a39")
    offset = np.array([600, 405]) - np.array(view.size)//2
    canvas.paste(view.background, tuple(offset))

    def pixel(point):
        return tuple(offset + view.pixel(point))

    def line(path, color, width):
        if len(path) > 1:
            draw.line([pixel(p) for p in path], fill=color, width=width, joint="curve")

    for i, route in reversed(list(enumerate(plan.routes))):
        line(route.points, COLORS[i], 8 if i == selected else 4)
        x = 40 + i*380
        draw.rectangle((x, 747, x+9, 816), fill=COLORS[i])
        label = f"{i+1}    {route.length_m:.2f} m"
        if i == selected:
            label += "   /   selected"
        draw.text((x+22, 745), label, fill=COLORS[i], font=font(21, True))
        draw.text((x+22, 783), f"Clearance {route.clearance_m:.2f} m    Score {route.score:.2f}",
                  fill=muted, font=font(17))
    line(trace, ACTUAL, 4)
    for p, label, color in ((layout.start, "S", "#123649"), (layout.goal, "G", "#ac302e")):
        x, y = pixel(p)
        draw.ellipse((x-15, y-15, x+15, y+15), fill=color, outline="white", width=2)
        draw.text((x, y), label, fill="white", font=font(16, True), anchor="mm")
    if plan.reason:
        draw.text((40, 757), "No safe route   /   Change the layout before starting",
                  fill="#ab352d", font=font(21, True))
    note = "Orange: added obstacle     S: start     G: goal"
    if not plan.line_clear:
        note += "     Grey dashes: blocked line"
    if plan.routes:
        note += "     Lowest score recommended"
    if len(trace):
        note += "     Blue: measured motion"
    draw.text((40, 835), note, fill=muted, font=font(17))
    return canvas
